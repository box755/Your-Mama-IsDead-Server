"""IndexTTS2 daemon — loads the model once and serves zero-shot voice clone
via HTTP POST /tts. Runs inside /workspace/venvs/tts (torch 2.8 + transformers
4.52.1), kept isolated from the main env because indextts pins force a
torch upgrade that would invalidate our hand-compiled PyTorch3D/3DGS
kernels.

Endpoints:
    GET  /healthz          -> "ok" if model loaded
    POST /tts              -> body: {"text": str, "ref_wav": optional path,
                                     "speed": optional float}
                              returns: audio/wav (mono, 24 kHz, int16)

Boot it from the host with:
    docker exec -d lam /workspace/venvs/tts/bin/python \
        /workspace/scripts/tts_daemon.py
"""
from __future__ import annotations

import io
import os
import sys
import time
import wave
import tempfile
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel
import uvicorn

CKPT_DIR  = Path("/workspace/weights/IndexTTS-2")
CFG_PATH  = CKPT_DIR / "config.yaml"
DEFAULT_REF = Path("/workspace/outputs/libai.wav")

app = FastAPI(title="indextts2-daemon")
_state = {"tts": None, "ready": False, "ref_default": str(DEFAULT_REF)}
_lock = threading.Lock()


def _load():
    """One-time model load (heavy)."""
    print("[tts] loading IndexTTS2 …", flush=True)
    from indextts.infer_v2 import IndexTTS2
    t0 = time.time()
    tts = IndexTTS2(
        cfg_path=str(CFG_PATH),
        model_dir=str(CKPT_DIR),
        use_fp16=True,
        use_cuda_kernel=False,  # cuda_kernel needs deepspeed-kernels build
    )
    _state["tts"] = tts
    _state["ready"] = True
    print(f"[tts] ready in {time.time()-t0:.1f}s", flush=True)


@app.on_event("startup")
def _on_start():
    threading.Thread(target=_load, daemon=True).start()


@app.get("/healthz")
def healthz():
    return {"ready": _state["ready"]}


class TTSReq(BaseModel):
    text: str
    ref_wav: str | None = None  # absolute path inside container
    speed: float | None = None  # 1.0 = normal


@app.post("/tts")
def tts(req: TTSReq):
    if not _state["ready"]:
        raise HTTPException(503, "model still loading")
    ref = req.ref_wav or _state["ref_default"]
    if not Path(ref).exists():
        raise HTTPException(400, f"ref_wav not found: {ref}")

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        out_path = f.name

    try:
        # Serialize calls — IndexTTS2 isn't designed for concurrent inference
        # on a single GPU and concurrent calls cause CUDA OOM / state races.
        with _lock:
            t0 = time.time()
            _state["tts"].infer(
                spk_audio_prompt=ref,
                text=req.text,
                output_path=out_path,
                verbose=False,
            )
            took = time.time() - t0
        data = Path(out_path).read_bytes()
        print(f"[tts] {len(req.text)}c -> {len(data)/1024:.0f}KB in {took:.2f}s",
              flush=True)
        return Response(content=data, media_type="audio/wav")
    finally:
        try: os.unlink(out_path)
        except FileNotFoundError: pass


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8013, log_level="warning")
