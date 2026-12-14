#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PATH="$PWD/bin:$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
command -v uv >/dev/null || { echo "Install uv first: https://docs.astral.sh/uv/getting-started/installation/"; exit 1; }
exec uv run --no-project --python 3.12 python studio.py "$@"
