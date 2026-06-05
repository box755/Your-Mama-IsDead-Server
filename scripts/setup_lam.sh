#!/usr/bin/env bash
# LAM setup — clone repos + download model weights.
# Runs ONCE inside the lam container after the image is built.
#
# Layout produced:
#   /workspace/repos/LAM                 (single-image 3DGS reconstruction)
#   /workspace/repos/LAM_Audio2Expression (audio → 52-d ARKit @ 30fps)
#   /workspace/weights/LAM-20K/          (3DAIGC/LAM-20K — reconstruction net)
#   /workspace/weights/LAM-assets/       (FLAME templates, third-party models)
#   /workspace/weights/LAM_audio2exp/    (streaming A2E weights)
#
# Sentinel file at /workspace/.lam_ready short-circuits the whole thing.
set -e

SENTINEL=/workspace/.lam_ready
if [ -f "$SENTINEL" ]; then
    echo "[setup] sentinel present — skipping"
    exit 0
fi

cd /workspace/repos

echo "=== [1/5] clone LAM ==="
if [ -d LAM/.git ]; then
    git -C LAM pull --ff-only
else
    git clone https://github.com/aigc3d/LAM.git
fi

echo ""
echo "=== [2/5] clone LAM_Audio2Expression ==="
if [ -d LAM_Audio2Expression/.git ]; then
    git -C LAM_Audio2Expression pull --ff-only
else
    git clone https://github.com/aigc3d/LAM_Audio2Expression.git
fi

echo ""
echo "=== [3/5] download LAM weights from HuggingFace ==="
mkdir -p /workspace/weights
cd /workspace/weights

# huggingface_hub 1.x renamed the CLI to `hf` but the Python API is stable
# across versions — drive snapshot_download directly to avoid the
# breaking-change footgun.
python - <<'PYEOF'
from huggingface_hub import snapshot_download
for repo, dst in [
    ("3DAIGC/LAM-20K",     "/workspace/weights/LAM-20K"),
    ("3DAIGC/LAM-assets",  "/workspace/weights/LAM-assets"),
    ("3DAIGC/LAM_audio2exp","/workspace/weights/LAM_audio2exp"),
]:
    print(f"[hf] downloading {repo} -> {dst}")
    snapshot_download(repo_id=repo, local_dir=dst, max_workers=4)
    print(f"[hf] done {repo}")
PYEOF

echo ""
echo "=== [4/5] extract LAM-assets tarballs ==="
cd /workspace/weights/LAM-assets
for tar in thirdparty_models.tar*; do
    [ -f "$tar" ] && tar -xf "$tar"
done
# A2E streaming weights bundle (per upstream README)
cd /workspace/weights/LAM_audio2exp
for tar in *streaming*.tar*; do
    [ -f "$tar" ] && tar -xzf "$tar"
done

echo ""
echo "=== [5/5] symlink weights into LAM repo's expected paths ==="
# LAM's app_lam.py looks under ./model_zoo/lam_models/releases/lam/lam-20k/step_045500
LAM=/workspace/repos/LAM
mkdir -p "$LAM/model_zoo/lam_models/releases/lam"
ln -sfn /workspace/weights/LAM-20K \
        "$LAM/model_zoo/lam_models/releases/lam/lam-20k"
# Third-party (FLAME etc.)
ln -sfn /workspace/weights/LAM-assets/thirdparty_models \
        "$LAM/thirdparty_models" 2>/dev/null || true

echo ""
echo "=== verify ==="
MISS=0
for path in \
    "$LAM/app_lam.py" \
    "/workspace/weights/LAM-20K" \
    "/workspace/weights/LAM_audio2exp" \
    "/workspace/weights/LAM-assets"
do
    if [ -e "$path" ]; then
        echo "  OK   $path"
    else
        echo "  MISS $path"; MISS=1
    fi
done

if [ "$MISS" -eq 0 ]; then
    touch "$SENTINEL"
    echo ""
    echo "=== LAM ready ==="
else
    exit 1
fi
