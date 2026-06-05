#!/usr/bin/env bash
# Main-env deps that LAM + A2E + backend need.
# pip-install layer is lost whenever the container is `docker compose up -d`
# recreated (only /workspace/{repos,weights,inputs,outputs,scripts,venvs}
# survive). Re-run this if you see ModuleNotFoundError after a recreate.
set -e

pip install --quiet \
    librosa \
    "transformers==4.41.2" \
    huggingface_hub \
    fastapi uvicorn \
    openai httpx \
    "numpy<2" \
    mcubes tensorboard addict yapf

python - <<'PYEOF'
import librosa, transformers, huggingface_hub, fastapi, uvicorn, openai, httpx
print("[main env] all imports ok; transformers", transformers.__version__)
PYEOF
