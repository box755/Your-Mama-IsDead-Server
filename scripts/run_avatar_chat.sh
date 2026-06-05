#!/usr/bin/env bash
# Boot TTS daemon (port 8013, tts venv) + main backend (port 8012, main env)
# inside the lam container. Idempotent — kills prior instances first.
#
# Run from host:
#   docker exec -d -e OPENAI_API_KEY=$KEY lam /workspace/scripts/run_avatar_chat.sh
# or interactively to see logs:
#   docker exec -e OPENAI_API_KEY=$KEY lam /workspace/scripts/run_avatar_chat.sh
set -e

LOGS=/workspace/outputs/_chat_logs
mkdir -p "$LOGS"

echo "[boot] killing prior daemons …"
pkill -f tts_daemon.py 2>/dev/null || true
pkill -f scripts/backend.py 2>/dev/null || true
sleep 0.5

echo "[boot] starting TTS daemon (tts venv, :8013) …"
nohup /workspace/venvs/tts/bin/python /workspace/scripts/tts_daemon.py \
    > "$LOGS/tts.log" 2>&1 &
TTS_PID=$!
echo "[boot]   TTS pid=$TTS_PID  log=$LOGS/tts.log"

echo "[boot] starting backend (main env, :8012) …"
nohup env OPENAI_API_KEY="${OPENAI_API_KEY:?need OPENAI_API_KEY}" \
         LLM_MODEL="${LLM_MODEL:-gpt-4o-mini}" \
         REF_WAV="${REF_WAV:-/workspace/outputs/libai.wav}" \
     python /workspace/scripts/backend.py \
     > "$LOGS/backend.log" 2>&1 &
BACK_PID=$!
echo "[boot]   backend pid=$BACK_PID  log=$LOGS/backend.log"

echo "[boot] waiting for backend health …"
for i in $(seq 1 30); do
    if curl -fs http://127.0.0.1:8012/healthz >/dev/null 2>&1; then
        echo "[boot] backend up"
        break
    fi
    sleep 1
done

echo "[boot] waiting for TTS health …"
for i in $(seq 1 60); do
    state=$(curl -fs http://127.0.0.1:8013/healthz 2>/dev/null || true)
    case "$state" in
        *true*) echo "[boot] TTS ready"; break ;;
    esac
    sleep 2
done

curl -s http://127.0.0.1:8012/healthz
echo
echo "[boot] Open  http://localhost:8012/  in your browser."
