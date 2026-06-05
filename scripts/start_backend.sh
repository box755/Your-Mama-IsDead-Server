#!/usr/bin/env bash
# Restart the avatar backend with env vars loaded from lam/.env.
# Disable MSYS path mangling so /workspace/... stays /workspace/... when
# passed to docker exec from git bash on Windows.
export MSYS_NO_PATHCONV=1
#
# Why not just `docker compose up -d`?  Recreating the container wipes the
# writable layer (pip installs, compiled CUDA modules, etc — see
# memory/project_lam_container_recreate.md). We keep the existing container
# running and only restart the backend process inside it.
#
# Usage:   bash scripts/start_backend.sh
set -e

cd "$(dirname "$0")/.."
[ -f .env ] || { echo "ERROR: .env missing"; exit 1; }

# Read .env, drop comments + blanks, build "-e KEY=VAL" args for docker exec.
ENV_ARGS=()
while IFS='=' read -r key val; do
    [[ -z "$key" || "$key" =~ ^# ]] && continue
    # strip surrounding whitespace
    key="${key//[[:space:]]/}"
    ENV_ARGS+=( -e "${key}=${val}" )
done < .env

echo "[start] passing $((${#ENV_ARGS[@]}/2)) env vars to backend"
# pkill returns 1 if no process matched — ignore with `|| true`
docker exec lam bash -c 'pkill -f scripts/backend.py 2>/dev/null; sleep 0.5; exit 0'
docker exec -d "${ENV_ARGS[@]}" lam \
    bash -c 'exec python /workspace/scripts/backend.py > /workspace/outputs/_chat_logs/backend.log 2>&1'

# Wait for readiness
echo "[start] waiting for healthz …"
for i in $(seq 1 30); do
    out=$(docker exec lam curl -fs http://127.0.0.1:8012/healthz 2>/dev/null || true)
    case "$out" in
        *'"a2e":true'*) echo "[start] $out"; break ;;
    esac
    sleep 1
done
