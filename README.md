# Your-Mama-IsDead Render Server

Self-hosted AI avatar rendering server for the
[Your-Mama-IsDead](https://github.com/box755/Your-Mama-IsDead) project.

Single GPU box that turns text into a streamed virtual-character chat:

```
client text  ──▶ vLLM (Qwen3-14B-AWQ)        — LLM
              ──▶ IndexTTS2 (voice clone)    — audio
              ──▶ LAM_Audio2Expression       — 52-d ARKit @ 30 fps
              ──▶ ARTalk                     — head pose + blink @ 30 fps
              ──▶ binary WS chunks out
```

All inference, **zero training**. Persona = a one-shot photo + voice sample
+ system prompt sent per request.

## Documentation

| Audience | Read |
| --- | --- |
| Your-Mama-IsDead backend / frontend devs integrating with this server | **[YMID-RENDER-API.md](YMID-RENDER-API.md)** |
| Whoever runs/maintains the box (you) | **[SERVER.md](SERVER.md)** |

## TL;DR — what's where

```
.
├── Dockerfile / docker-compose.yml    # container definition
├── scripts/
│   ├── backend.py            # FastAPI orchestrator (port 8012) — the API
│   ├── tts_daemon.py         # IndexTTS2 wrapper (port 8013, internal)
│   ├── a2e_service.py        # LAM_Audio2Expression wrapper
│   ├── artalk_service.py     # ARTalk wrapper
│   ├── build_avatar_zip.py   # LAM 3DGS reconstruction
│   ├── start_backend.sh      # reads .env, restarts backend without container recreate
│   ├── ensure_main_env.sh    # reinstalls main-env pip deps after a recreate
│   ├── setup_lam.sh          # one-time LAM weights download
│   └── smoke_*.py            # WS smoke tests
└── outputs/
    └── chat.html             # reference browser UI (also useful as integration reference)
```

## Quick start (deploy from scratch)

Follow [SERVER.md §6 "First boot"](SERVER.md#6-starting--stopping--restarting).
Briefly:

1. `docker compose up -d`
2. `docker exec lam bash /workspace/scripts/setup_lam.sh`         (download ~23 GB of weights, ~30 min)
3. `docker exec lam bash /workspace/scripts/ensure_main_env.sh`   (pip deps)
4. Recompile CUDA modules for your GPU arch (Blackwell sm_120: see SERVER.md §6 step 3)
5. Launch TTS daemon, vLLM, then backend (see SERVER.md §6)

## What's NOT in this repo

- Model weights (~23 GB) — downloaded via `setup_lam.sh` and HuggingFace
- `repos/` (`LAM`, `LAM_Audio2Expression`, `ARTalk`, `index-tts`) — cloned via `setup_lam.sh`
- `.env` — your `JWT_SECRET` and runtime tunables. **Generate a fresh one
  per deployment** — see [SERVER.md §7](SERVER.md#7-env-reference).
- User-uploaded voices / avatars — PII, lives in `outputs/voices/` and
  `outputs/avatars/` at runtime.

## License

This repo is internal infrastructure. Upstream models retain their original
licenses:

- LAM (3DGS reconstruction) — see https://github.com/aigc3d/LAM
- LAM_Audio2Expression — Apache 2.0, https://github.com/aigc3d/LAM_Audio2Expression
- ARTalk — MIT, https://github.com/xg-chu/ARTalk
- IndexTTS2 — Bilibili custom license, https://github.com/index-tts/index-tts
- Qwen3-14B — Apache 2.0, https://huggingface.co/Qwen/Qwen3-14B-AWQ
