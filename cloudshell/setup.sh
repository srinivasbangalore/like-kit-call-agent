#!/usr/bin/env bash
# One-time setup of the LiveKit phone agent on AWS CloudShell.
#
# CloudShell is 1 vCPU, 2 GiB RAM, no GPU, and only $HOME (1 GB) survives between sessions.
# That is enough for the *agent* (LiveKit connection, VAD, turn-taking, tools), but not for the
# Qwen models: see the README section "Running the agent on AWS CloudShell".
#
# Usage:  bash cloudshell/setup.sh
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${VENV:-$HOME/.lk-agent-venv}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/uv-cache}"                         # cache outside the 1 GB home
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$HOME/.lk-agent-python}"  # LiveKit Agents needs Python >= 3.10

echo "==> repo: $REPO_DIR"
if ! command -v uv >/dev/null 2>&1; then
  echo "==> installing uv (Python package manager) into ~/.local/bin"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

echo "==> creating Python 3.12 environment at $VENV"
uv venv --quiet --allow-existing --python 3.12 "$VENV"

echo "==> installing LiveKit Agents (about 350 MB)"
uv pip install --quiet --python "$VENV/bin/python" "livekit-agents[openai,silero]~=1.9" numpy aiohttp

"$VENV/bin/python" - <<'PY'
import livekit.agents, livekit.plugins.silero, livekit.plugins.openai  # noqa: F401
print("==> livekit-agents", livekit.agents.__version__, "OK")
PY

if [ ! -f "$REPO_DIR/.env" ]; then
  cp "$REPO_DIR/.env.example" "$REPO_DIR/.env"
  echo "==> created $REPO_DIR/.env from .env.example"
fi
chmod 600 "$REPO_DIR/.env"
rm -rf "$UV_CACHE_DIR"

echo "==> disk use in \$HOME (limit 1 GB):"
du -sh "$VENV" "$UV_PYTHON_INSTALL_DIR" 2>/dev/null || true
cat <<EOF

Next:
  1. Edit $REPO_DIR/.env and fill in LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET
     (e.g. with:  nano $REPO_DIR/.env).
  2. bash cloudshell/run.sh check    # proves CloudShell can reach your LiveKit project
  3. bash cloudshell/run.sh start    # runs the agent (needs model + LLM endpoints, see README)
EOF
