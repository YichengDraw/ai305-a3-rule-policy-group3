# AI305 A3 Dual-Arm Cookie Transfer — Unified Public-Observation Policy (`V25` / `V26`)

> **Repository Status**: Private team repository (`YichengDraw`, `dove667`, `Gao-Ruilin`) targeting the official AI305 **`course-v1`** benchmark (`a3_dual_arm_sim`, commit `2c36be484fe4f3eb5abc1c73c03597a887ef68fd`).  
> Legacy `0729068` V10 code & paper remain preserved intact in `frozen_policy_v10/`, `history/`, `report/`, `README_LEGACY_V10.md`, and git tag `archive-legacy-v10`.

---

## 1. Headline Verified Results (`course-v1`, Unmodified Simulator `2c36be48`)

All policies strictly obey the **public-observation-only contract** (3 RGB cameras + robot joint state/velocity/eef pose/force + published URDF/CAD geometry; **zero** simulator ground truth, **zero** seed/task/profile leakage, **no** `bind_env()`).

### Official Standard 140-Episode Blind Evaluation (`V26Policy`, Untouched `seed-start 100000`)

Ran via unmodified `python -m a3_dual_arm_sim.examples.course_benchmark` (`is_standard_assessment: true`, `status: complete`, all 25 `protocol_source_sha256` verified against `2c36be48`, `MUJOCO_GL=egl`, `A3_NN_DEVICE=cpu`, `A3_NN_THREADS=1`, `--workers 10`, total wall time **91.1 min**):

| Group | Completed / Expected | Full Success | Rate | Notes |
| --- | :---: | :---: | :---: | --- |
| **Standard** (`2x5` / `2x10` × `basic/medium/advanced` × 10) | 60 / 60 | **58 / 60** | **96.67%** | `2x5@basic` **10/10**, `2x10@{basic,medium,advanced}` **30/30**, `2x5@medium` **9/10**, `2x5@advanced` **9/10** |
| **Expanded** (12 tasks × `basic` × 5) | 60 / 60 | **58 / 60** | **96.67%** | 10/12 tasks **5/5** (`50/50`); `sparse-exact-ten` **4/5**, `2x10-sparse-exact-twenty` **4/5** |
| **Base Total** (18 cells) | 120 / 120 | **116 / 120** | **96.67%** | — |
| **Bonus** (4 tasks × `basic` × 5) | 20 / 20 | **20 / 20** | **100.00%** | `prefilled`, `two-boxes`, `rotated-target`, `variable-prefill` all **5/5**, official **`bonus.points = 20`** |
| **Overall** (22 cells) | **140 / 140** | **136 / 140** | **97.14%** | Mean `1458.3` steps (max `4046` vs `6000/12000` cap), mean `236.3 s/ep` ([JSON](results/course_v1/v26_official_cli140_s100000_full.json) · [Log](results/course_v1/v26_official_cli140_s100000_full.log)) |

### Full Multi-Suite Progression (`V22` → `V25` → `V26`)

| Policy | Suite / Seeds | Standard | Expanded | Bonus | Overall |
| --- | --- | :---: | :---: | :---: | :---: |
| `dove667` `hybrid_baseline` | `dev140` (`s=30000`) | 46/60 | 53/60 | 19/20 | **118/140 (84.29%)** |
| `FastV22Policy` | `dev140` (`s=30000`) | 55/60 | 60/60 | 20/20 | **135/140 (96.43%)** |
| `V23Policy` | `dev140` (`s=30000`) | 60/60 | 60/60 | 20/20 | **140/140 (100.00%)** |
| `V24Policy` | `dove_dev100` (`quota=10`) / `blind140_A` (`s=50000`) | 79/80 | 119/120 | 39/40 | **237/240 (98.75%)** |
| **`V25Policy` (frozen)** | **`dev140` (`s=30000`) + `dove_dev100` + `blindA` (`s=50000`) + `blindB` (`s=70000`) + Official CLI (`s=90000`)** | **206/206** | **252/252** | **84/84** | **542/542 (100.00%)** |
| **`V26Policy` (latest)** | **Official CLI 140 (`s=100000`, untouched)** | **58/60** | **58/60** | **20/20** | **136/140 (97.14%)** |
| **`V26Policy` (latest)** | **Extended `rotated-target@basic` (30 seeds EGL) + CPU+OSMesa (`s=95000`, 5 cells)** | — | — | **30/30** | **30/30 EGL + 5/5 CPU+OSMesa (100%)** |

*(Strict untouched blind aggregate across `s=70000`, `s=90000`, `s=100000`: **298 / 302 = 98.68%**, Bonus **44 / 44 = 100.00%**.)*

---

## 2. Quickstart & Reproduction Guide (for Teammates)

### Step 1: Environment Setup (Linux + NVIDIA GPU recommended)
Base `a3_dual_arm_sim` does not install `torch` unless installed with `.[train]`. Install both repos in the same Python 3.12 environment:

```bash
# 1. Official simulator (exact pinned commit 2c36be48)
git clone https://github.com/Eter0109/a3_dual_arm_sim.git
cd a3_dual_arm_sim
git checkout 2c36be484fe4f3eb5abc1c73c03597a887ef68fd
pip install -e .

# 2. This policy repository
cd /path/to/ai305-a3-rule-policy-v10
pip install -r requirements.txt
pip install -e .
```

### Step 2: Verify Anti-Cheating Public Contract & Integrity Tests
```bash
python tests/test_public_contract.py
python tests/test_v26_steep_yaw.py
```

### Step 3: Reproduce Full Official 140-Episode Assessment (`~91 min` with `--workers 10`)
> **Important Performance Note**: Always use **`MUJOCO_GL=egl`** (GPU rendering) together with **`A3_NN_DEVICE=cpu` + `A3_NN_THREADS=1`** + **`--workers 10`** (or `--workers 5`). Do **NOT** set `A3_NN_DEVICE=cuda` — `batch=1` PyTorch kernel-launch overhead makes CUDA **5%–17% slower** than single-thread CPU. Also omit `--episodes` so `is_standard_assessment: true` and `bonus.points` are populated.

```bash
MUJOCO_GL=egl \
A3_NN_DEVICE=cpu \
A3_NN_THREADS=1 \
OMP_NUM_THREADS=1 \
MKL_NUM_THREADS=1 \
python -m a3_dual_arm_sim.examples.course_benchmark \
  --policy native_nn.v26_policy:make_v26_policy \
  --seed-start 100000 \
  --workers 10 \
  --output results/course_v1/repro_v26_s100000.json
```

Single-episode smoke test via official CLI:
```bash
MUJOCO_GL=egl A3_NN_DEVICE=cpu A3_NN_THREADS=1 \
python -m a3_dual_arm_sim.cli run \
  --policy native_nn.v26_policy:make_v26_policy \
  --task 2x10 --profile advanced --seed 100000
```

---

## 3. Architecture Summary (`native_nn/`)

1. **`native_nn/fast_forward.py` (`FastCompactActor`)**: Exact bit-equivalent phase-gated fast path skipping dead vision subgraphs (`0.0` numerical diff vs base actor, 2.2–2.7× faster).
2. **`native_nn/v25_policy.py` (`V25Policy`, frozen)**:
   - 2D Hough-consensus outermost-rim front camera calibration with 0.75 px outlier trim, partial-occlusion span tolerance, decoupled persistent wrist/source calibration cache, and front-clear seek waypoints.
   - Rigid-body source–target non-interpenetration constraint (eliminates false `2x10` box overlaps).
   - Unified interleaved two-boxes scheduling (satisfies both official `box_quota=5` and `box_quota=10` without mode flags).
   - `ReachablePitch` 80-slot reachability scoring, sparse far-corner col-1 routing, pick-failure backoff, and observe-phase clear-view retreat.
3. **`native_nn/v26_policy.py` (`V26Policy`, recommended)**: Wraps frozen `V25Policy` cleanly (strictly `max_action_diff = 0.000e+00` on non-rotated and `two-boxes` scenes) and adds two steep-yaw (`|target_yaw| > 0.7 rad`) kinematic guards:
   - Low-pitch source column priority (`col 0/1` preferred over `-35°` `col 2/3` to avoid shoulder J2 `+90°` saturation).
   - Phase-9 vertical insertion guard (holds altitude above box rim until `||eef_xy - place_xy|| <= 2.0 mm` and `rot_err <= 1.5°` while `q5 -> -180°` unwinds, preventing rim-clip tipping).

---

## 4. Frozen SHA256 Manifest

- `native_nn/v25_policy.py`: `655f8512fa6e5f8861e64eb82cf7b9fa3f9a79bd0be5e2275a05e0f62c59695c`
- `native_nn/fast_forward.py`: `fe0a7c3fb6735203a69ab8fec73bd9e2e4f450316aed29f76ac7842e61a4e5a8`
- `native_nn/v26_policy.py`: `82a4ebe72508bab3a1081bc6eb6cb461587204e69a5a66825d2badc0a7f2bc11`
- `results/course_v1/v26_official_cli140_s100000_full.json`: `a27858af5a8350a70d114f22baea44c81dd2e9791b9306fcc815145830b51753`

---

## 5. Legacy `0729068` V10 Archive

All original V10 files (`frozen_policy_v10/`, `candidates/`, `evaluation/`, `history/`, `report/`, `results/`, `scripts/`) are untouched; see [README_LEGACY_V10.md](README_LEGACY_V10.md) for the legacy `0729068` documentation and reproduction commands.
