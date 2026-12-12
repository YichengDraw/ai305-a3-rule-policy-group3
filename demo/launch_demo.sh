#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PORT="${1:-8785}"
HOST="${DEMO_HOST:-127.0.0.1}"

# Auto-select local .venv_demo or active python
if [[ -x "${ROOT_DIR}/.venv_demo/bin/python" ]]; then
  PY="${ROOT_DIR}/.venv_demo/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PY="python3"
else
  echo "Error: Python 3.12+ not found. Create ${ROOT_DIR}/.venv_demo first." >&2
  exit 1
fi

# On Linux headless servers (e.g. pro5000), default MUJOCO_GL=egl unless overridden,
# and default Mesa llvmpipe threads to 4 for OSMesa/software rendering (keep OMP_NUM_THREADS=1).
# On macOS (Apple Silicon), leave MUJOCO_GL unset to use native CGL offscreen OpenGL.
if [[ "$(uname -s)" == "Linux" ]]; then
  if [[ -z "${MUJOCO_GL:-}" ]]; then
    export MUJOCO_GL="egl"
  fi
  export LP_NUM_THREADS="${LP_NUM_THREADS:-${A3_VIEW_THREADS:-4}}"
fi

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONPATH="${ROOT_DIR}:${PYTHONPATH:-}"

exec "${PY}" -u "${SCRIPT_DIR}/server.py" --host "${HOST}" --port "${PORT}"
