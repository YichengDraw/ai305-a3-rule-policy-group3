#!/bin/bash
set -eu
cd "$(dirname "$0")"
if [[ -d ../../policy_v23/.venv_demo ]]; then
  PY=../../policy_v23/.venv_demo/bin/python
  out="studio-${1:-on}.dylib"
else
  PY=../../.venv_demo/bin/python
  out=studio.dylib
fi
M="$("$PY" -c 'from pathlib import Path; import mujoco; assert mujoco.mj_version()==3017000; print(Path(mujoco.__file__).parent)')"
xcrun clang -std=c11 -O3 -Wall -Wno-unused-function -Wno-unused-parameter -fno-math-errno -ffp-contract="${1:-on}" -mcpu=apple-m1 -fPIC -dynamiclib -I"$M/include" contact.c "$M/libmujoco.3.17.0.dylib" -Wl,-rpath,@loader_path/../../.venv_demo/lib/python3.12/site-packages/mujoco -o "$out"
