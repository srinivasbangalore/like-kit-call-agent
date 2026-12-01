#!/usr/bin/env bash
# Run the LiveKit phone agent on AWS CloudShell.  Run cloudshell/setup.sh once first.
#
#   bash cloudshell/run.sh check    connection test: starts a fake model server + the agent, waits
#                                   for "registered worker" with LiveKit, then stops both. No LLM needed.
#   bash cloudshell/run.sh start    starts the agent in the background (log: logs/agent.log)
#   bash cloudshell/run.sh status   is it running? last log lines
#   bash cloudshell/run.sh logs     follow the agent log (Ctrl-C to stop following)
#   bash cloudshell/run.sh stop     stops the agent and the fake model server
#
# Settings come from .env in the repo root (see .env.example):
#   LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET   required
#   MODEL_SERVER_URL   URL of a running model_server.py (GPU machine); or FAKE_MODELS=1 to use the
#                      built-in fake server (canned transcript + a beep instead of speech)
#   LLM_BASE_URL, LLM_MODEL, LLM_API_KEY   any OpenAI-compatible chat endpoint (Ollama needs no key)
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${VENV:-$HOME/.lk-agent-venv}"
PY="$VENV/bin/python"
LOGS="$REPO_DIR/logs"
FAKE_PORT="${MODEL_SERVER_PORT:-8765}"
cd "$REPO_DIR"
mkdir -p "$LOGS"

die() { echo "error: $*" >&2; exit 1; }
[ -x "$PY" ] || die "Python environment not found at $VENV. Run: bash cloudshell/setup.sh"
[ -f .env ] || die ".env not found. Run: bash cloudshell/setup.sh, then edit .env"

set -a; # shellcheck disable=SC1091
. ./.env
set +a
for k in LIVEKIT_URL LIVEKIT_API_KEY LIVEKIT_API_SECRET; do
  v="${!k:-}"
  [ -n "$v" ] || die "$k is empty in .env"
  case "$v" in *your-*|*your_*) die "$k in .env still has the placeholder value";; esac
done
export AGENT_HTTP_PORT="${AGENT_HTTP_PORT:-0}" LOAD_THRESHOLD="${LOAD_THRESHOLD:-inf}"

clock_check() {
  # LiveKit rejects tokens (HTTP 401) when this machine's clock is more than ~60 s off.
  local d skew
  d="$(curl -sI --max-time 10 "${LIVEKIT_URL/wss:/https:}" | tr -d '\r' | awk -F': ' 'tolower($1)=="date"{print $2}')"
  [ -n "$d" ] || { echo "warn: could not reach ${LIVEKIT_URL} to compare clocks"; return 0; }
  skew=$(( $(date -u +%s) - $(date -u -d "$d" +%s) ))
  if [ "${skew#-}" -gt 30 ]; then echo "warn: clock is ${skew}s off from LiveKit's; expect HTTP 401"; fi
}

pid_alive() { [ -f "$1" ] && kill -0 "$(cat "$1")" 2>/dev/null; }

start_fake_models() {
  if ! pid_alive "$LOGS/model_server.pid"; then
    nohup "$PY" model_server.py --fake --port "$FAKE_PORT" > "$LOGS/model_server.log" 2>&1 &
    echo $! > "$LOGS/model_server.pid"
  fi
  export MODEL_SERVER_URL="http://127.0.0.1:$FAKE_PORT"
  for _ in $(seq 1 20); do
    curl -sf --max-time 2 "$MODEL_SERVER_URL/health" >/dev/null && { echo "==> fake model server up"; return 0; }
    sleep 1
  done
  die "fake model server did not start; see $LOGS/model_server.log"
}

stop_all() {
  for f in agent model_server; do
    if pid_alive "$LOGS/$f.pid"; then kill "$(cat "$LOGS/$f.pid")" 2>/dev/null || true; fi
    rm -f "$LOGS/$f.pid"
  done
  pkill -f "agent.py start" 2>/dev/null || true   # also its job subprocesses / leftovers
}

start_agent() {   # $1 = seconds to wait for registration
  pkill -f "agent.py start" 2>/dev/null || true; sleep 1
  nohup "$PY" agent.py start > "$LOGS/agent.log" 2>&1 &
  echo $! > "$LOGS/agent.pid"
  for _ in $(seq 1 "$1"); do
    sleep 1
    grep -q "registered worker" "$LOGS/agent.log" && { echo "==> registered worker with $LIVEKIT_URL"; return 0; }
    pid_alive "$LOGS/agent.pid" || break
  done
  echo "error: agent did not register; last log lines:" >&2
  tail -n 15 "$LOGS/agent.log" >&2
  return 1
}

case "${1:-}" in
  check)
    clock_check
    start_fake_models
    if start_agent 60; then ok=1; else ok=0; fi
    stop_all
    [ "$ok" = 1 ] && echo "==> check passed: CloudShell can run the agent and reach LiveKit" || exit 1
    ;;
  start)
    clock_check
    if [ "${FAKE_MODELS:-0}" = 1 ]; then
      start_fake_models
      echo "warn: FAKE_MODELS=1, callers will hear beeps instead of speech"
    else
      [ -n "${MODEL_SERVER_URL:-}" ] || die "set MODEL_SERVER_URL in .env (a model_server.py on a GPU machine), or FAKE_MODELS=1"
      curl -sf --max-time 10 "$MODEL_SERVER_URL/health" >/dev/null \
        || die "model server not reachable at $MODEL_SERVER_URL/health"
      echo "==> model server reachable at $MODEL_SERVER_URL"
    fi
    llm_url="${LLM_BASE_URL:-${OLLAMA_URL:-}}"
    [ -n "$llm_url" ] || die "set LLM_BASE_URL (and LLM_MODEL, LLM_API_KEY) in .env; CloudShell has no GPU for the LLM"
    auth=(); [ -n "${LLM_API_KEY:-}" ] && auth=(-H "Authorization: Bearer $LLM_API_KEY")
    if curl -sf --max-time 10 "${auth[@]}" "${llm_url%/}/models" >/dev/null; then
      echo "==> LLM endpoint reachable at $llm_url (model ${LLM_MODEL:-qwen2.5:7b})"
    else
      echo "warn: could not list models at ${llm_url%/}/models; calls will fail if the LLM is unreachable"
    fi
    start_agent 60
    echo "==> agent running in the background. Follow it with: bash cloudshell/run.sh logs"
    echo "    CloudShell ends idle sessions (about 20-30 min) and the agent stops with it."
    ;;
  status)
    if pid_alive "$LOGS/agent.pid"; then echo "agent: running (pid $(cat "$LOGS/agent.pid"))"; else echo "agent: stopped"; fi
    if pid_alive "$LOGS/model_server.pid"; then echo "fake model server: running"; fi
    [ -f "$LOGS/agent.log" ] && grep -E "registered worker|caller:|error|ERROR" "$LOGS/agent.log" | tail -n 10 || true
    ;;
  logs)
    tail -n 30 -f "$LOGS/agent.log"
    ;;
  stop)
    stop_all
    echo "==> stopped"
    ;;
  *)
    sed -n '2,16p' "$0"
    exit 2
    ;;
esac
