# Third-party software and provenance

- **A3 Dual-Arm Simulation** by Eter0109, [upstream](https://github.com/Eter0109/a3_dual_arm_sim), source revision `0729068ee1e75a562cfbc4f2c83ab9539cf75081`.
- The upstream simulator is MIT licensed. Its full copyright and license text is preserved at `third_party/A3_SIM_LICENSE.txt`. The full simulator, assets, and datasets are **not** vendored into this submission; install the upstream repository separately. Three unmodified source files from the pinned revision are included under `results/a1_regression_20261110/upstream_mode_evidence/` for the fixed/random mode audit, under the same MIT license.
- The frozen rule-policy code is preserved without refactoring. The repository is prepared for course evaluation; no separate reuse license has been selected for original student-authored components.

## Studio launch packages

The platform downloads include the uv executable from [Astral uv 0.13.15](https://github.com/astral-sh/uv/tree/0.13.15). Its MIT and Apache-2.0 notices are shipped alongside it in `bin/`. The [MuJoCo](https://github.com/google-deepmind/mujoco) code used for the optional Mac accelerator retains its [license](demo/mac/LICENSE-MuJoCo). The Windows launcher can fetch [Mesa 26.3.1](https://github.com/pal1000/mesa-dist-win/releases/tag/26.3.1) as an application-local software rendering fallback. The Windows archive contains no Mesa binaries. The Studio simulator dependency and Python packages are specified in `requirements-studio.txt`.

## Browser build

The two compact scene files and initial states in `website/runtime/` derive from the MIT-licensed [A3 simulator at 2c36be4](https://github.com/Eter0109/a3_dual_arm_sim/tree/2c36be484fe4f3eb5abc1c73c03597a887ef68fd) and Studio scene definitions. The generator simplifies visual meshes and preserves the collision geometry. The web build includes the MuJoCo 3.17.0 WebAssembly package and Three.js 0.180.0. Licenses are included under `runtime/` in the site and accessible via Licenses in the self-contained HTML.

## Camera-based browser edition

The optional browser controller loads [Pyodide 0.29.3](https://github.com/pyodide/pyodide/tree/0.29.3), CPython, NumPy, SciPy, OpenBLAS and OpenCV. The unmodified runtime downloads are pinned in `website/vision/deps.sha256`. Pyodide, CPython and OpenBLAS notices are in `website/vision/notices/`. The NumPy, SciPy and OpenCV packages contain their own licenses. The `website/vision/torch/` adapter is a NumPy implementation of the subset of tensor operations used by Studio. The website does not ship a PyTorch binary.

## Browser contact acceleration
The website ships a modified MuJoCo 3.17.0 WebAssembly build with an alternative sparse contact projection derived from the team's demo/mac/contact.c. See website/fast/proj.c and rebuild.py. MuJoCo is licensed under Apache 2.0. The original license is included in runtime/LICENSE-MuJoCo.
