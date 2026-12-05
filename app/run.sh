#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
export PYTORCH_ENABLE_MPS_FALLBACK=1

if ! command -v uv >/dev/null 2>&1; then
  echo "Installing uv (no admin privileges required)..."
  if command -v curl >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
  elif command -v wget >/dev/null 2>&1; then
    wget -qO- https://astral.sh/uv/install.sh | sh
  else
    echo "Error: Neither curl nor wget is installed. Install uv from https://docs.astral.sh/uv/ and rerun." >&2
    exit 1
  fi
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi

if [ -n "${FACEMOE_EXTRA:-}" ]; then
  EXTRA="$FACEMOE_EXTRA"
elif [ "$(uname -s)" = "Linux" ] && command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
  EXTRA="cu128"
else
  EXTRA="cpu"
fi

echo "Using uv environment extra: $EXTRA ($(uname -s) $(uname -m))"
uv python install 3.12
uv sync --locked --extra "$EXTRA"

exec uv run --locked --extra "$EXTRA" python app/server.py "$@"
