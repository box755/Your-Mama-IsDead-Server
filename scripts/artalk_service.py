"""Reusable wrapper around the ARTalk autoregressive head-motion model.

We use ONLY the head-pose channel (first 3 dims of pose = global head
rotation as axis-angle) and resample it from ARTalk's 25 fps to 30 fps so
it lines up with our A2E expression stream. Expression coefficients (100 d)
and jaw pose (3 d) are returned but currently unused by the browser
pipeline — they are output so a future FLAME→ARKit projection can plug in.

Load in the same process as A2E (main env, torch 2.7 + transformers 4.45).
"""
from __future__ import annotations

import io
import json
import os
import sys
import time
from pathlib import Path
from typing import Union

import numpy as np
import torch
import torchaudio

ARTALK_REPO = "/workspace/repos/ARTalk"
if ARTALK_REPO not in sys.path:
    sys.path.insert(0, ARTALK_REPO)


class ARTalkService:
    # Eyelid landmark indices in the FLAME 70-point landmark layout
    # (per app/flame_model/FLAME.py reselect_eyes — these are the four
    # upper/lower lid points for right and left eye respectively).
    _RIGHT_UPPER = (37, 38)
    _RIGHT_LOWER = (40, 41)
    _LEFT_UPPER  = (43, 44)
    _LEFT_LOWER  = (46, 47)

    def __init__(self, device: str = "cuda",
                 style_motion: str | None = "natural_0",
                 blink_gain: float = 2.8,
                 idle_blink_sec: tuple[float, float] = (2.5, 5.0)):
        self.blink_gain = blink_gain
        self.idle_blink_min, self.idle_blink_max = idle_blink_sec
        # Keep CWD swap local — the module reads relative asset paths
        cwd = os.getcwd()
        os.chdir(ARTALK_REPO)
        try:
            from app import BitwiseARModel
            from app.flame_model import FLAMEModel
            ckpt = torch.load("assets/ARTalk_wav2vec.pt", map_location="cpu",
                              weights_only=True)
            configs = json.load(open("assets/config.json"))
            configs["AR_CONFIG"]["AUDIO_ENCODER"] = "wav2vec"
            self.model = BitwiseARModel(configs).eval().to(device)
            self.model.load_state_dict(ckpt, strict=True)

            # FLAME model — we need landmarks to derive eye-blink scalars.
            self.flame = FLAMEModel(n_shape=300, n_exp=100, scale=1.0,
                                    no_lmks=False, lmks_type="lmks70").to(device).eval()

            # Optional style condition (50 × 106 frame seed)
            self.style_motion = None
            if style_motion:
                sp = Path("assets/style_motion") / f"{style_motion}.pt"
                if sp.exists():
                    sm = torch.load(str(sp), map_location="cpu",
                                    weights_only=True)
                    assert sm.shape == (50, 106), \
                        f"unexpected style_motion shape {sm.shape}"
                    self.style_motion = sm[None].to(device)
        finally:
            os.chdir(cwd)

        self.device = device
        self.src_fps = 25.0  # ARTalk's frame rate

        # Pre-compute the resting eyelid distance with zero exp/pose so blink
        # is normalized to [0, 1] per-frame as 1 - cur/rest, clamped.
        with torch.no_grad():
            zero_shape = torch.zeros(1, 300, device=device)
            zero_exp   = torch.zeros(1, 100, device=device)
            zero_pose  = torch.zeros(1, 6,   device=device)
            _, lmks = self.flame(zero_shape, zero_exp, zero_pose)
            self._rest_dist_r = self._lid_distance(lmks, self._RIGHT_UPPER, self._RIGHT_LOWER).item()
            self._rest_dist_l = self._lid_distance(lmks, self._LEFT_UPPER,  self._LEFT_LOWER ).item()
        print(f"[artalk] loaded (style={style_motion}); "
              f"rest eyelid R={self._rest_dist_r:.4f} L={self._rest_dist_l:.4f}",
              flush=True)

    @staticmethod
    def _lid_distance(lmks: torch.Tensor, upper_idx, lower_idx) -> torch.Tensor:
        """lmks: (B, 70, 3) — return (B,) avg vertical distance of upper to lower lid."""
        u = lmks[:, list(upper_idx), :].mean(dim=1)   # (B, 3)
        l = lmks[:, list(lower_idx), :].mean(dim=1)
        return torch.linalg.vector_norm(u - l, dim=-1)

    @torch.no_grad()
    def infer_wav(self, wav: Union[str, bytes], target_fps: float = 30.0) -> dict:
        """Run the model on a wav and return a dict with head pose (and the
        raw FLAME exp / jaw, retained for future use)."""
        # Load + resample to 16 kHz mono
        if isinstance(wav, (bytes, bytearray)):
            wav_arr, sr = torchaudio.load(io.BytesIO(wav))
        else:
            wav_arr, sr = torchaudio.load(str(wav))
        if sr != 16000:
            wav_arr = torchaudio.functional.resample(wav_arr, sr, 16000)
        audio = wav_arr.mean(dim=0).to(self.device)

        pred = self.model.inference(
            {"audio": audio[None], "style_motion": self.style_motion},
            with_gtmotion=False,
        )[0]                                   # (T, 106)
        # Compute blinks FROM THE 25 fps prediction (use FLAME landmarks),
        # THEN resample to target fps so motion + blink stay in sync.
        with torch.no_grad():
            B = pred.shape[0]
            shape0 = torch.zeros(B, 300, device=self.device)
            exp_t  = pred[:, :100]
            pose_t = pred[:, 100:106]
            _, lmks = self.flame(shape0, exp_t, pose_t)      # (B, 70, 3)
            dist_r = self._lid_distance(lmks, self._RIGHT_UPPER, self._RIGHT_LOWER)
            dist_l = self._lid_distance(lmks, self._LEFT_UPPER,  self._LEFT_LOWER)
            blink_r = ((1.0 - dist_r / max(self._rest_dist_r, 1e-6))
                       * self.blink_gain).clamp(0.0, 1.0)
            blink_l = ((1.0 - dist_l / max(self._rest_dist_l, 1e-6))
                       * self.blink_gain).clamp(0.0, 1.0)

        pred = pred.detach().cpu().numpy()      # (T_25, 106)
        blink_r = blink_r.detach().cpu().numpy()
        blink_l = blink_l.detach().cpu().numpy()
        T = pred.shape[0]

        # 25 → target fps linear resample (apply to motion AND blinks)
        if abs(target_fps - self.src_fps) > 1e-3:
            t_src = np.arange(T) / self.src_fps
            n_tgt = max(1, int(round(T / self.src_fps * target_fps)))
            t_tgt = np.arange(n_tgt) / target_fps
            t_tgt = np.clip(t_tgt, 0, t_src[-1])
            pred_rs = np.empty((n_tgt, pred.shape[1]), dtype=np.float32)
            for k in range(pred.shape[1]):
                pred_rs[:, k] = np.interp(t_tgt, t_src, pred[:, k])
            pred    = pred_rs
            blink_r = np.interp(t_tgt, t_src, blink_r).astype(np.float32)
            blink_l = np.interp(t_tgt, t_src, blink_l).astype(np.float32)

        # Inject idle blinks every 2.5–5 s if ARTalk's own track was sparse.
        # Each idle blink: 150 ms triangle (close in 75 ms, open in 75 ms),
        # max amplitude 0.9. Triggered only when no ARTalk blink already
        # exceeds 0.4 within ±100 ms.
        n = pred.shape[0]
        fps = target_fps
        if n > 0:
            half_ms = int(0.075 * fps)
            spacing = int(np.random.uniform(self.idle_blink_min, self.idle_blink_max) * fps)
            i = max(1, int(1.2 * fps))   # first blink ~1.2 s in
            while i < n - half_ms:
                win = slice(max(0, i - 3), min(n, i + 3))
                already = max(blink_l[win].max(), blink_r[win].max())
                if already < 0.4:
                    for d in range(-half_ms, half_ms + 1):
                        if 0 <= i + d < n:
                            amp = 0.9 * (1.0 - abs(d) / max(1, half_ms))
                            blink_l[i + d] = max(blink_l[i + d], amp)
                            blink_r[i + d] = max(blink_r[i + d], amp)
                i += spacing
                spacing = int(np.random.uniform(self.idle_blink_min, self.idle_blink_max) * fps)

        return {
            "head_pose": pred[:, 100:103].astype(np.float32),  # (T, 3)
            "jaw_pose":  pred[:, 103:106].astype(np.float32),  # (T, 3)
            "exp":       pred[:, :100].astype(np.float32),     # (T, 100)
            "blink_l":   blink_l.astype(np.float32),           # (T,)
            "blink_r":   blink_r.astype(np.float32),           # (T,)
            "fps":       target_fps,
        }


# CLI self-test
if __name__ == "__main__":
    svc = ARTalkService()
    if len(sys.argv) > 1:
        t0 = time.time()
        out = svc.infer_wav(sys.argv[1])
        print(f"[artalk] head_pose={out['head_pose'].shape}  "
              f"jaw={out['jaw_pose'].shape}  exp={out['exp'].shape}  "
              f"in {time.time()-t0:.2f}s")
        print(f"  head abs max: {np.abs(out['head_pose']).max():.3f}")
        print(f"  jaw abs max:  {np.abs(out['jaw_pose']).max():.3f}")
        print(f"  blink R: min={out['blink_r'].min():.3f} max={out['blink_r'].max():.3f} "
              f"mean={out['blink_r'].mean():.3f}")
        print(f"  blink L: min={out['blink_l'].min():.3f} max={out['blink_l'].max():.3f} "
              f"mean={out['blink_l'].mean():.3f}")
        # threshold count for sanity
        peaks_r = int((out['blink_r'] > 0.5).sum())
        print(f"  R peaks (>0.5): {peaks_r} of {out['blink_r'].shape[0]}")
