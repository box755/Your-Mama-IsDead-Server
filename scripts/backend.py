"""Avatar chat backend — orchestrates LLM (gpt-4o-mini), TTS (IndexTTS2 daemon
on :8013) and A2E (in-process). Serves a WebSocket at /ws on :8012.

Per user turn:
  1. Open a streaming chat completion with OpenAI.
  2. Accumulate tokens; whenever buffer ends on a sentence delimiter, peel off
     the sentence and dispatch a TTS+A2E job for it.
  3. As each chunk finishes its A2E pass, send it down the WebSocket as a
     binary frame so the browser can queue audio + drive the avatar.
  4. When the LLM stream ends, flush any tail sentence.

Wire-format for chunks (binary WS frames):

    [4 bytes LE uint32: meta_len]
    [meta_len bytes: JSON {type, chunk_id, audio_len, frames_len, num_frames, fps, sentence}]
    [audio_len bytes: WAV (24 kHz mono PCM)]
    [frames_len bytes: float32 little-endian, shape (num_frames, 52) flattened C-order]

Text events still use JSON text frames:
    {"type":"text_delta", "text": "..."}
    {"type":"done"}
    {"type":"error", "msg": "..."}

Static avatar.zip + chat.html are served as /static/* (also via the existing
:8011 http.server) so the page can pull them locally.

Boot:  /usr/bin/python /workspace/scripts/backend.py
Env:   OPENAI_API_KEY in container env, REF_WAV optional path.
"""
from __future__ import annotations

import asyncio
import io
import json
import os
import re
import struct
import sys
import time
import wave
from pathlib import Path

import httpx
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File, Form, HTTPException, Header, Depends, Query
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import subprocess
import re as _re
import jwt as pyjwt

sys.path.insert(0, "/workspace/scripts")
from a2e_service import A2EService

TTS_BASE   = os.environ.get("TTS_BASE", "http://127.0.0.1:8013")
REF_WAV    = os.environ.get("REF_WAV", "/workspace/outputs/libai.wav")
OPENAI_KEY = os.environ.get("OPENAI_API_KEY", "EMPTY")  # vLLM accepts any
MODEL_NAME = os.environ.get("LLM_MODEL", "gpt-4o-mini")
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "")  # e.g. http://127.0.0.1:8014/v1
USE_ARTALK = os.environ.get("USE_ARTALK_POSE", "1") not in ("", "0", "false", "no")
ARTALK_STYLE = os.environ.get("ARTALK_STYLE", "natural_0")
OUTPUTS    = Path("/workspace/outputs")
AVATARS_DIR = OUTPUTS / "avatars"
AVATARS_DIR.mkdir(exist_ok=True)
UPLOADS_DIR = OUTPUTS / "_uploads"
UPLOADS_DIR.mkdir(exist_ok=True)
BUILDER     = "/workspace/scripts/build_avatar_zip.py"

# Built-in avatar zips that we always expose at the top of the dropdown.
BUILTIN_AVATARS = ["my_avatar.zip", "barbara.zip"]


def _envf(name: str, default: float) -> float:
    try: return float(os.environ.get(name, default))
    except (TypeError, ValueError): return default


# Tunables — set per-launch via env.
HEAD_GAIN          = _envf("HEAD_GAIN", 1.0)        # scale ARTalk head pose
JAW_GAIN           = _envf("JAW_GAIN", 0.7)         # ARTalk jaw → jawOpen
BLINK_GAIN         = _envf("BLINK_GAIN", 2.8)       # FLAME blink amplification
IDLE_BLINK_MIN_SEC = _envf("IDLE_BLINK_MIN_SEC", 2.5)
IDLE_BLINK_MAX_SEC = _envf("IDLE_BLINK_MAX_SEC", 5.0)
EYE_LOOK_DAMPING   = _envf("EYE_LOOK_DAMPING", 0.0) # 0 = lock gaze ahead
EYE_SQUINT_DAMPING = _envf("EYE_SQUINT_DAMPING", 0.3)
EYE_WIDE_DAMPING   = _envf("EYE_WIDE_DAMPING", 0.3)
BROW_DAMPING       = _envf("BROW_DAMPING", 0.7)     # subtle brow expression
# A2E predicts left/right asymmetric jaw + mouth shifts from audio with
# weak correlation, producing a visible "twist" during speech. Default
# zero — clamp the mouth to symmetric movement only.
MOUTH_LR_DAMPING   = _envf("MOUTH_LR_DAMPING", 0.0)  # mouthLeft (32), mouthRight (37)
JAW_LR_DAMPING     = _envf("JAW_LR_DAMPING", 0.0)    # jawLeft (23), jawRight (25)
JAW_FWD_DAMPING    = _envf("JAW_FWD_DAMPING", 0.3)   # jawForward (22)
VOICES_DIR = OUTPUTS / "voices"
VOICES_DIR.mkdir(exist_ok=True)
DEFAULT_VOICE_LABEL = "libai"  # virtual label that maps to libai.wav

# ----- JWT auth ---------------------------------------------------------------
# JWT_SECRET empty == auth disabled (legacy /ws still works without a token,
# /render still accepts any token). Set to a shared HMAC secret when wiring
# this server up to your project backend.
JWT_SECRET = os.environ.get("JWT_SECRET", "")
JWT_ALG    = os.environ.get("JWT_ALG", "HS256")
# Optional comma-separated allowed audiences (e.g. "ymid-render")
JWT_AUDS   = [a.strip() for a in os.environ.get("JWT_AUDIENCE", "").split(",") if a.strip()]

# CORS origins (comma-separated). Use "*" to allow any origin in dev.
CORS_ORIGINS = [o.strip() for o in os.environ.get("CORS_ORIGINS", "*").split(",") if o.strip()]


def _verify_jwt(token: str | None) -> dict:
    """Validate JWT and return decoded claims dict.
    If JWT_SECRET is unset, returns an empty dict and skips validation
    (auth disabled mode)."""
    if not JWT_SECRET:
        return {}
    if not token:
        raise HTTPException(401, "missing token")
    try:
        opts = {"verify_aud": bool(JWT_AUDS)}
        kw = {"audience": JWT_AUDS} if JWT_AUDS else {}
        return pyjwt.decode(token, JWT_SECRET, algorithms=[JWT_ALG], options=opts, **kw)
    except pyjwt.ExpiredSignatureError:
        raise HTTPException(401, "token expired")
    except pyjwt.InvalidTokenError as e:
        raise HTTPException(401, f"invalid token: {e}")


def _bearer_from_header(authorization: str | None) -> str | None:
    if not authorization: return None
    parts = authorization.split()
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1]
    return authorization.strip()


async def require_jwt(authorization: str | None = Header(None)) -> dict:
    """FastAPI dependency for HTTP endpoints."""
    return _verify_jwt(_bearer_from_header(authorization))

SYSTEM_PROMPT = (
    "你是一個友善的中文 AI 助手，請用自然流暢的繁體中文回答使用者問題。"
    "回答簡潔，盡量在 3-5 句內，每句結尾用句號、問號或驚嘆號。"
    " /no_think"  # Qwen3 thinking-mode opt-out; ignored by gpt-4o-mini
)

# ----- sentence boundary detection --------------------------------------------
_SENT_RE = re.compile(r"([^。！？!?\.]*[。！？!?\.])")

def split_sentences(buf: str) -> tuple[list[str], str]:
    """Peel complete sentences off ``buf``; return (sentences, remainder)."""
    out = []
    while True:
        m = _SENT_RE.match(buf)
        if not m: break
        s = m.group(1).strip()
        if s: out.append(s)
        buf = buf[m.end():]
    return out, buf


# ----- audio helpers ----------------------------------------------------------
def _wav_to_pcm_mono_16k(wav_bytes: bytes) -> np.ndarray:
    import librosa
    return librosa.load(io.BytesIO(wav_bytes), sr=16000, mono=True)[0]


def _is_wav(data: bytes) -> bool:
    return len(data) > 12 and data[:4] == b"RIFF" and data[8:12] == b"WAVE"


# ----- app / state ------------------------------------------------------------
app = FastAPI(title="avatar-chat-backend")
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
state = {"a2e": None, "artalk": None, "tts_client": None}


@app.on_event("startup")
async def _startup():
    print("[backend] loading A2E …", flush=True)
    t0 = time.time()
    state["a2e"] = A2EService()
    print(f"[backend] A2E ready in {time.time()-t0:.1f}s", flush=True)
    if USE_ARTALK:
        print("[backend] loading ARTalk …", flush=True)
        t0 = time.time()
        from artalk_service import ARTalkService
        try:
            state["artalk"] = ARTalkService(
                style_motion=ARTALK_STYLE,
                blink_gain=BLINK_GAIN,
                idle_blink_sec=(IDLE_BLINK_MIN_SEC, IDLE_BLINK_MAX_SEC),
            )
            print(f"[backend] ARTalk ready in {time.time()-t0:.1f}s "
                  f"(head_gain={HEAD_GAIN} jaw_gain={JAW_GAIN} "
                  f"blink_gain={BLINK_GAIN} idle=[{IDLE_BLINK_MIN_SEC},{IDLE_BLINK_MAX_SEC}]s "
                  f"eye_look={EYE_LOOK_DAMPING})", flush=True)
        except Exception as e:
            print(f"[backend] ARTalk load failed: {e!r}; head pose disabled",
                  flush=True)
            state["artalk"] = None
    state["tts_client"] = httpx.AsyncClient(base_url=TTS_BASE, timeout=120)


@app.get("/healthz")
async def healthz():
    tts_ok = False
    try:
        r = await state["tts_client"].get("/healthz", timeout=2)
        tts_ok = r.json().get("ready", False)
    except Exception:
        pass
    return {
        "a2e": state["a2e"] is not None,
        "tts": tts_ok,
        "artalk": state["artalk"] is not None,
        "auth": "jwt-hs256" if JWT_SECRET else "open",
        "llm_model": MODEL_NAME,
        "llm_endpoint": LLM_BASE_URL or "openai-cloud",
    }


# Serve the avatar assets (zip, audio, json) from /static; chat.html separately.
app.mount("/static", StaticFiles(directory=str(OUTPUTS)), name="static")


@app.get("/")
async def index():
    return FileResponse(str(OUTPUTS / "chat.html"))


# ----- voice library ---------------------------------------------------------
_SAFE_NAME = _re.compile(r"[^A-Za-z0-9_\-]+")


def _resolve_voice(label_or_path: str | None) -> str:
    """Resolve a voice label like 'libai' or 'myvoice' to an absolute wav path.
    Absolute paths under /workspace/outputs are passed through unchanged."""
    if not label_or_path:
        return REF_WAV
    p = label_or_path.strip()
    if p.startswith("/"):
        # Absolute path — must be inside outputs for safety
        ap = Path(p).resolve()
        if not str(ap).startswith(str(OUTPUTS)):
            raise HTTPException(400, "voice path must be under /workspace/outputs")
        return str(ap)
    if p == DEFAULT_VOICE_LABEL:
        return REF_WAV
    cand = VOICES_DIR / f"{_SAFE_NAME.sub('_', p)}.wav"
    if not cand.exists():
        raise HTTPException(404, f"voice '{p}' not found")
    return str(cand)


@app.get("/voices")
async def list_voices():
    voices = [{"label": DEFAULT_VOICE_LABEL, "path": REF_WAV, "default": True}]
    for f in sorted(VOICES_DIR.glob("*.wav")):
        voices.append({"label": f.stem, "path": str(f), "default": False})
    return {"voices": voices}


@app.post("/upload_voice")
async def upload_voice(
    file: UploadFile = File(...),
    label: str = Form(...),
    claims: dict = Depends(require_jwt),
):
    """Save an uploaded reference clip (any audio container ffmpeg can read)
    as 22.05 kHz mono WAV under VOICES_DIR. Returns the stored label."""
    safe = _SAFE_NAME.sub("_", label.strip())
    if not safe:
        raise HTTPException(400, "invalid label")
    if safe == DEFAULT_VOICE_LABEL:
        raise HTTPException(400, f"'{DEFAULT_VOICE_LABEL}' is reserved")
    raw = await file.read()
    if len(raw) > 25 * 1024 * 1024:
        raise HTTPException(413, "file too large (>25 MB)")
    # Pipe raw upload through ffmpeg -> 22.05 kHz mono PCM16 WAV
    out_path = VOICES_DIR / f"{safe}.wav"
    proc = subprocess.run(
        ["ffmpeg", "-y", "-i", "pipe:0",
         "-ac", "1", "-ar", "22050", "-acodec", "pcm_s16le",
         "-f", "wav", str(out_path)],
        input=raw, capture_output=True,
    )
    if proc.returncode != 0 or not out_path.exists():
        # leave nothing partial
        try: out_path.unlink()
        except FileNotFoundError: pass
        return JSONResponse(
            {"error": "ffmpeg failed", "stderr": proc.stderr.decode("utf-8","ignore")[-500:]},
            status_code=400,
        )
    size = out_path.stat().st_size
    print(f"[upload] voice '{safe}' = {size//1024}KB", flush=True)
    return {"label": safe, "path": str(out_path), "size": size}


# ----- avatar library --------------------------------------------------------
# LAM single-image 3DGS reconstruction takes ~35–45 s on the RTX 5090; we
# serialize builds with a lock so concurrent uploads don't trample the
# shared runtime_data folder inside the LAM repo.
_avatar_build_lock = asyncio.Lock()


def _ext_from_upload(filename: str | None, content_type: str | None) -> str:
    if filename:
        suf = Path(filename).suffix.lower()
        if suf in (".png", ".jpg", ".jpeg", ".webp"):
            return suf
    if content_type:
        if "jpeg" in content_type or "jpg" in content_type: return ".jpg"
        if "png"  in content_type: return ".png"
        if "webp" in content_type: return ".webp"
    return ".png"


@app.get("/avatars")
async def list_avatars():
    items = []
    for name in BUILTIN_AVATARS:
        p = OUTPUTS / name
        if p.exists():
            items.append({"label": p.stem, "url": f"/static/{p.name}",
                          "builtin": True, "size": p.stat().st_size})
    for p in sorted(AVATARS_DIR.glob("*.zip")):
        items.append({"label": p.stem, "url": f"/static/avatars/{p.name}",
                      "builtin": False, "size": p.stat().st_size})
    return {"avatars": items}


@app.post("/upload_avatar")
async def upload_avatar(
    file: UploadFile = File(...),
    label: str = Form(...),
    claims: dict = Depends(require_jwt),
):
    safe = _SAFE_NAME.sub("_", label.strip())
    if not safe:
        raise HTTPException(400, "invalid label")
    if safe in ("my_avatar", "barbara"):
        raise HTTPException(400, f"'{safe}' is reserved")
    raw = await file.read()
    if len(raw) > 20 * 1024 * 1024:
        raise HTTPException(413, "image too large (>20 MB)")

    ext = _ext_from_upload(file.filename, file.content_type)
    inp = UPLOADS_DIR / f"{safe}{ext}"
    inp.write_bytes(raw)
    out_zip = AVATARS_DIR / f"{safe}.zip"

    async with _avatar_build_lock:
        print(f"[avatar] building '{safe}' from {len(raw)//1024}KB image …",
              flush=True)
        t0 = time.time()
        proc = await asyncio.create_subprocess_exec(
            "python", BUILDER, str(inp), str(out_zip), safe,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            cwd="/workspace/repos/LAM",
        )
        stdout, _ = await proc.communicate()
        rc = proc.returncode
        took = time.time() - t0

    log_tail = (stdout or b"").decode("utf-8", "ignore")[-2000:]
    if rc != 0 or not out_zip.exists():
        print(f"[avatar] FAILED rc={rc} in {took:.1f}s\n{log_tail}", flush=True)
        return JSONResponse(
            {"error": "build failed", "rc": rc, "log_tail": log_tail},
            status_code=500,
        )
    size = out_zip.stat().st_size
    print(f"[avatar] '{safe}' built in {took:.1f}s -> {size//1024}KB",
          flush=True)
    return {
        "label": safe,
        "url": f"/static/avatars/{out_zip.name}",
        "took_sec": round(took, 1),
        "size": size,
    }


@app.delete("/avatars/{label}")
async def delete_avatar(label: str, claims: dict = Depends(require_jwt)):
    if label in ("my_avatar", "barbara"):
        raise HTTPException(400, "builtin avatar cannot be deleted")
    safe = _SAFE_NAME.sub("_", label)
    p = AVATARS_DIR / f"{safe}.zip"
    if p.exists():
        p.unlink()
        return {"deleted": safe}
    raise HTTPException(404, "not found")


@app.delete("/voices/{label}")
async def delete_voice(label: str, claims: dict = Depends(require_jwt)):
    if label == DEFAULT_VOICE_LABEL:
        raise HTTPException(400, "default voice cannot be deleted")
    safe = _SAFE_NAME.sub("_", label)
    p = VOICES_DIR / f"{safe}.wav"
    if p.exists():
        p.unlink()
        return {"deleted": safe}
    raise HTTPException(404, "not found")


# ----- per-sentence TTS + A2E (no WS write here — sender serialises that) -----
async def synthesize(chunk_id: int, sentence: str, ref_wav: str) -> bytes:
    """Run TTS + A2E and return the framed binary chunk payload."""
    t0 = time.time()
    r = await state["tts_client"].post("/tts", json={"text": sentence, "ref_wav": ref_wav})
    r.raise_for_status()
    wav_bytes = r.content
    if not _is_wav(wav_bytes):
        raise RuntimeError("TTS daemon did not return a WAV")

    # Run A2E + (optional) ARTalk in parallel — both eat the same wav.
    expr_task = asyncio.to_thread(state["a2e"].infer_wav, wav_bytes)
    if state["artalk"] is not None:
        pose_task = asyncio.to_thread(state["artalk"].infer_wav, wav_bytes)
        expr, art = await asyncio.gather(expr_task, pose_task)
    else:
        expr = await expr_task
        art = None

    expr = expr.astype(np.float32, copy=False).copy()

    # Damp A2E's eye-look / squint / wide / brow channels — A2E predicts these
    # from audio with weak correlation, so they read as random eyeball darting.
    # eyeLook* (10..17): drop to gaze-ahead by default (EYE_LOOK_DAMPING=0).
    expr[:, 10:18] *= EYE_LOOK_DAMPING
    expr[:, 18:20] *= EYE_SQUINT_DAMPING
    expr[:, 20:22] *= EYE_WIDE_DAMPING
    # Brow channels are indices 0..4 (browDown L/R, browInnerUp, browOuter L/R).
    expr[:, 0:5]   *= BROW_DAMPING
    # Lateral / forward jaw + mouth shifts — A2E noise, kills the "twist".
    expr[:, 23]    *= JAW_LR_DAMPING
    expr[:, 25]    *= JAW_LR_DAMPING
    expr[:, 22]    *= JAW_FWD_DAMPING
    expr[:, 32]    *= MOUTH_LR_DAMPING
    expr[:, 37]    *= MOUTH_LR_DAMPING

    pose_bytes = b""
    pose_len = 0
    if art is not None:
        n_e = expr.shape[0]

        def _align(a, dim):
            n_a = a.shape[0]
            if n_a == 0:
                return np.zeros((n_e, dim), dtype=np.float32)
            if n_a > n_e:
                return a[:n_e]
            pad = np.repeat(a[-1:], n_e - n_a, axis=0)
            return np.concatenate([a, pad], axis=0)

        hp      = _align(art["head_pose"], 3) * HEAD_GAIN
        blink_l = _align(art["blink_l"][:, None], 1)[:, 0]
        blink_r = _align(art["blink_r"][:, None], 1)[:, 0]
        jaw     = art["jaw_pose"]
        jaw     = _align(jaw, 3) if jaw.size else np.zeros((n_e, 3), dtype=np.float32)

        # Override ARKit eyeBlinkLeft (8) and eyeBlinkRight (9) with ARTalk's
        # FLAME-derived blinks. A2E doesn't produce natural blinks; this is
        # the main perceptual gap vs the paper demo.
        expr[:, 8] = np.maximum(expr[:, 8], blink_l)
        expr[:, 9] = np.maximum(expr[:, 9], blink_r)

        # Boost jawOpen (24) from ARTalk jaw pitch. |pitch| max ~0.3 rad → 1.0.
        jaw_open_artalk = np.clip(np.abs(jaw[:, 0]) / 0.30, 0.0, 1.0).astype(np.float32)
        expr[:, 24] = np.maximum(expr[:, 24], jaw_open_artalk * JAW_GAIN)

        pose_bytes = hp.astype(np.float32, copy=False).tobytes(order="C")
        pose_len = len(pose_bytes)

    expr_bytes = expr.tobytes(order="C")

    meta = {
        "type": "chunk",
        "chunk_id": chunk_id,
        "audio_len": len(wav_bytes),
        "frames_len": len(expr_bytes),
        "pose_len": pose_len,
        "pose_dim": 3 if pose_len else 0,
        "num_frames": int(expr.shape[0]),
        "fps": 30,
        "sentence": sentence,
    }
    meta_json = json.dumps(meta, ensure_ascii=False).encode("utf-8")
    payload = (struct.pack("<I", len(meta_json)) + meta_json
               + wav_bytes + expr_bytes + pose_bytes)
    print(f"[chunk {chunk_id}] '{sentence[:18]}…' "
          f"wav={len(wav_bytes)/1024:.0f}KB frames={expr.shape[0]} "
          f"pose={pose_len//12 if pose_len else 0}fr "
          f"({time.time()-t0:.2f}s)", flush=True)
    return payload


# ----- Shared chat-turn orchestrator -----------------------------------------
# Streams LLM tokens, peels sentences, runs TTS+A2E+ARTalk per sentence in
# parallel tasks, and writes them to the WS in original order. Both /ws (the
# legacy demo endpoint) and /render (the Your-Mama-IsDead-facing endpoint)
# call this; the only difference is whose messages array we feed to the LLM.
async def run_chat_turn(
    ws: WebSocket,
    *,
    messages: list[dict],
    ref_wav: str,
    request_id: str | None = None,
    temperature: float = 0.7,
) -> str:
    buf = ""
    assistant_text = ""
    chunk_id = 0
    sender_queue: asyncio.Queue = asyncio.Queue()

    def _err(payload):
        if request_id: payload["request_id"] = request_id
        return payload

    async def sender():
        cur = 0
        buffered: dict[int, asyncio.Task] = {}
        while True:
            item = await sender_queue.get()
            if item is None:
                while buffered:
                    try:
                        payload = await buffered.pop(cur)
                        await ws.send_bytes(payload)
                    except Exception as e:
                        await ws.send_json(_err({"type": "error",
                                                 "msg": f"chunk {cur} failed: {e}"}))
                    cur += 1
                break
            cid, task = item
            buffered[cid] = task
            while cur in buffered:
                try:
                    payload = await buffered.pop(cur)
                    await ws.send_bytes(payload)
                except Exception as e:
                    await ws.send_json(_err({"type": "error",
                                             "msg": f"chunk {cur} failed: {e}"}))
                cur += 1

    sender_task = asyncio.create_task(sender())

    async def dispatch(s: str):
        nonlocal chunk_id
        cid = chunk_id; chunk_id += 1
        t = asyncio.create_task(synthesize(cid, s, ref_wav))
        await sender_queue.put((cid, t))

    from openai import AsyncOpenAI
    client = AsyncOpenAI(api_key=OPENAI_KEY, base_url=LLM_BASE_URL or None)
    stream = await client.chat.completions.create(
        model=MODEL_NAME, messages=messages, stream=True, temperature=temperature
    )
    in_think = False  # Qwen3 wraps a possibly-empty <think>…</think> block
    async for ev in stream:
        delta = (ev.choices[0].delta.content if ev.choices else None) or ""
        if not delta: continue
        assistant_text += delta
        kept = []
        i = 0
        while i < len(delta):
            if in_think:
                j = delta.find("</think>", i)
                if j < 0: i = len(delta); break
                i = j + len("</think>")
                in_think = False
            else:
                j = delta.find("<think>", i)
                if j < 0:
                    kept.append(delta[i:]); break
                kept.append(delta[i:j])
                i = j + len("<think>")
                in_think = True
        visible = "".join(kept)
        if not visible: continue
        buf += visible
        await ws.send_json(_err({"type": "text_delta", "text": visible}))
        sentences, buf = split_sentences(buf)
        for s in sentences:
            await dispatch(s)

    tail = buf.strip()
    if tail:
        await dispatch(tail)

    await sender_queue.put(None)
    await sender_task
    return assistant_text


# ----- /render (Your-Mama-IsDead-facing) -------------------------------------
# Stateless WebSocket. Client builds messages[] each turn (system + history +
# RAG hits + new user). JWT in ?token=… (HS256, secret = JWT_SECRET).
@app.websocket("/render")
async def ws_render(ws: WebSocket):
    token = ws.query_params.get("token") or ""
    try:
        claims = _verify_jwt(token)
    except HTTPException as e:
        await ws.close(code=4401, reason=str(e.detail)[:120])
        return

    await ws.accept()
    # Defaults pulled from JWT claims; per-request `voice`/`avatar` override.
    default_voice  = claims.get("voice")
    print(f"[render] connected (sub={claims.get('sub')}, "
          f"voice={default_voice})", flush=True)

    try:
        while True:
            raw = await ws.receive_text()
            msg = json.loads(raw)
            t = msg.get("type")

            if t == "ping":
                await ws.send_json({"type": "pong"}); continue

            if t != "chat":
                await ws.send_json({"type": "error", "msg": f"unknown type {t}"})
                continue

            messages = msg.get("messages") or []
            if not isinstance(messages, list) or not messages:
                await ws.send_json({"type": "error",
                                    "msg": "messages must be a non-empty list",
                                    "request_id": msg.get("request_id")})
                continue
            voice_label = msg.get("voice") or default_voice
            request_id  = msg.get("request_id")
            try:
                ref_wav = _resolve_voice(voice_label)
            except HTTPException as e:
                await ws.send_json({"type": "error", "msg": e.detail,
                                    "request_id": request_id})
                continue

            print(f"[render] req={request_id}  msgs={len(messages)}  "
                  f"voice={Path(ref_wav).stem}", flush=True)
            try:
                await run_chat_turn(
                    ws, messages=messages, ref_wav=ref_wav,
                    request_id=request_id,
                    temperature=float(msg.get("temperature", 0.7)),
                )
                await ws.send_json({"type": "done", "request_id": request_id})
            except Exception as e:
                print(f"[render] turn error: {e!r}", flush=True)
                await ws.send_json({"type": "error", "msg": str(e),
                                    "request_id": request_id})

    except WebSocketDisconnect:
        print("[render] disconnected", flush=True)
    except Exception as e:
        print(f"[render] error: {e!r}", flush=True)
        try: await ws.send_json({"type": "error", "msg": str(e)})
        except Exception: pass


# ----- /ws (legacy demo endpoint, no auth) -----------------------------------
@app.websocket("/ws")
async def ws_handler(ws: WebSocket):
    await ws.accept()
    history: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
    print("[ws] connected", flush=True)

    try:
        while True:
            raw = await ws.receive_text()
            msg = json.loads(raw)

            if msg.get("type") == "reset":
                history = [{"role": "system", "content": SYSTEM_PROMPT}]
                await ws.send_json({"type": "reset_ok"})
                continue

            if msg.get("type") != "user":
                await ws.send_json({"type": "error", "msg": f"unknown type {msg.get('type')}"})
                continue

            user_text = msg.get("text", "").strip()
            if not user_text:
                continue

            history.append({"role": "user", "content": user_text})
            try:
                ref_wav = _resolve_voice(msg.get("ref_wav") or msg.get("voice"))
            except HTTPException as e:
                await ws.send_json({"type": "error", "msg": e.detail})
                history.pop()  # undo the user push we already did
                continue
            print(f"[ws] user: {user_text[:60]}  voice={Path(ref_wav).stem}", flush=True)

            assistant_text = await run_chat_turn(
                ws, messages=history, ref_wav=ref_wav,
            )
            history.append({"role": "assistant", "content": assistant_text})
            await ws.send_json({"type": "done"})
            print(f"[ws] done", flush=True)

    except WebSocketDisconnect:
        print("[ws] disconnected", flush=True)
    except Exception as e:
        print(f"[ws] error: {e!r}", flush=True)
        try: await ws.send_json({"type": "error", "msg": str(e)})
        except Exception: pass


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8012, log_level="warning")
