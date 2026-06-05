"""Reusable wrapper around LAM_Audio2Expression streaming inference.

Loads the streaming Audio2Expression model once and exposes a single method
``infer_wav(path_or_bytes) -> np.ndarray[N, 52]`` returning the 52-d ARKit
blendshape sequence at 30 fps.

The upstream inference_streaming_audio.py drives the model in 1-second
windows with a recurrent ``context`` argument; we replicate that exactly so
output matches what we already verified on libai.wav.

Run from the main env (NOT the tts venv) — A2E was built against the same
torch 2.7.1+cu128 that LAM depends on.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Union

import numpy as np
import librosa

# Ensure the LAM_Audio2Expression repo is importable
A2E_REPO = "/workspace/repos/LAM_Audio2Expression"
if A2E_REPO not in sys.path:
    sys.path.insert(0, A2E_REPO)


class A2EService:
    def __init__(self):
        # Set CWD so configs/ relative imports resolve like upstream does
        cwd = os.getcwd()
        os.chdir(A2E_REPO)
        try:
            from engines.defaults import default_config_parser, default_setup
            from engines.infer import INFER
        finally:
            os.chdir(cwd)

        # Simulate `default_argument_parser` outputs minimally
        class _A: pass
        args = _A()
        args.config_file = "configs/lam_audio2exp_config_streaming.py"
        args.options = None

        os.chdir(A2E_REPO)
        try:
            cfg = default_config_parser(args.config_file, args.options)
            cfg = default_setup(cfg)
            self.infer = INFER.build(dict(type=cfg.infer.type, cfg=cfg))
            self.infer.model.eval()
        finally:
            os.chdir(cwd)

        print(f"[a2e] loaded streaming model", flush=True)

    def infer_wav(self, wav: Union[str, bytes]) -> np.ndarray:
        """Return (N, 52) float32, 30 fps."""
        if isinstance(wav, (bytes, bytearray)):
            import io as _io
            audio, sr = librosa.load(_io.BytesIO(wav), sr=16000, mono=True)
        else:
            audio, sr = librosa.load(str(wav), sr=16000, mono=True)

        assert sr == 16000
        n = audio.shape[0] // 16000 + 1
        gap = 16000
        ctx = None
        all_exp = []
        for i in range(n):
            chunk = audio[i * gap : (i + 1) * gap]
            if chunk.size == 0:
                continue
            output, ctx = self.infer.infer_streaming_audio(chunk, sr, ctx)
            all_exp.append(output["expression"])
        return np.concatenate(all_exp, axis=0) if all_exp else np.zeros((0, 52), dtype=np.float32)


# Self-test: python a2e_service.py /path/to/wav
if __name__ == "__main__":
    svc = A2EService()
    if len(sys.argv) > 1:
        t0 = time.time()
        arr = svc.infer_wav(sys.argv[1])
        print(f"[a2e] {arr.shape} in {time.time()-t0:.2f}s; max={arr.max():.3f}")
