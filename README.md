<p align="center">
  <a href="https://yichengdraw.github.io/ai305-a3-rule-policy-group3/"><img src="docs/showcase/play.svg" width="320" alt="▶ 在线试玩 · Live Demo"></a>
  <br><strong>尽管捣乱！运行中可以挪动和旋转盒子、增删饼干，甚至把饼干放倒。</strong>
  <br>浏览器免安装　·　选 <strong>Vision β → DUO → 3× → Start</strong>
</p>

[![点击进入在线试玩。左侧借盘壁扶起饼干，中间用三角蛋糕拼出 AI，右侧两次侧推救回饼干](docs/showcase/highlights.webp)](https://yichengdraw.github.io/ai305-a3-rule-policy-group3/)

<p align="center">
  <strong>借壁扶正</strong>　·　<strong>20 块蛋糕拼 AI</strong>　·　<strong>两次推回 5 块</strong>
</p>

<h1 align="center">Code as Policy · Dual-Arm Cookie Packing</h1>

<p align="center">
  <a href="#course-results"><strong>V27 99.64%（558/560）</strong></a> · Bonus 80/80 ·
  <a href="evaluation/Studio_placement.md"><strong>Studio&nbsp;决策约&nbsp;3&nbsp;ms/步</strong></a>
</p>

<p align="center">
  <a href="#studio">本机版</a> ·
  <a href="#course-results">评测</a> ·
  <a href="report/Group3_Report.pdf">报告</a> ·
  <a href="https://github.com/YichengDraw/ai305-a3-rule-policy-group3/blob/codex/agent-plugin-control/demo/CODING_AGENT.md">Coding&nbsp;Agent</a>
</p>

## [试试看，能让机械臂手忙脚乱吗？](https://yichengdraw.github.io/ai305-a3-rule-policy-group3/)

机械臂靠相机画面定位，用夹爪开度和受力判断有没有抓稳。你可以在同一局里叠加干扰，看它怎么调整下一步。

- **半路挪盒**　等第一排饼干离开托盘，在 **Scene** 里拖动目标盒、转动角度，或点 **Nudge** 轻推一下。看手腕如何在空中转向，重新对准盒口。
- **抽走下一排**　点 **Remove 1** 随机拿走一块，或用 **Add / remove** 拖着增删。试试只留几组散开的饼干，看它每趟改抓几块。
- **制造倒伏**　选 **Tilt**，连点同一块，让它从直立变成倾斜、再到平躺。留意夹爪会不会借盘壁扶正，再换个角度夹起。
- **自己出题**　换配色、预放几块、把双盒摆成不同朝向。暂停后用 **Step** 逐步看夹指，用 **Replay** 回看，或在运行时点 **Record** 录成视频。

夹爪已经伸进盒子时，挪盒会等到抬手再生效。下方是答辩中的仿真回放，拼字摆盘等扩展实验另见[演示说明](#demo-notes)。

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/showcase/moving-box.webp" width="100%" alt="夹起第一排后，目标盒转向，料盘中排又被取走四块。机械臂改抓旁边的一排。">
      <br><strong>半路转了 59°</strong><br>
      盒子平移约 10 厘米并旋转，料盘中排又被抽走 4 块。下一趟改抓旁边完整的 5 块。
    </td>
    <td width="50%" valign="top">
      <img src="docs/showcase/second-chance.webp" width="100%" alt="两段恢复回放。夹空后换排抓取，途中饼干被放倒后扶起一块补齐空位。">
      <br><strong>松手后换一排</strong><br>
      第一局，夹爪提前松开，改抓另一排的 4 块。第二局，先装好 9 块，再扶起一块补齐。
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/showcase/grip.webp" width="100%" alt="夹指伸进绿色饼干与盘壁的缝隙，分批夹走散放的饼干，给半满的盒子补齐另一排。">
      <br><strong>从窄缝里下爪</strong><br>
      贴壁时先收窄夹爪。散放时每趟依次夹 4、3、2、1 块。盒里已有 5 块，就只补空排。
    </td>
    <td width="50%" valign="top">
      <img src="docs/showcase/trays.webp" width="100%" alt="三角形与五边形容器、T 字形双盒、四组不同配色的装盒回放。">
      <br><strong>换个形状也能装</strong><br>
      三角盒和五边盒各装 5 块，T 字形双盒各装 10 块。四组配色都由本地视觉算法处理。
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/showcase/sensor.webp" width="100%" alt="同一帧相机图像对照，左图有噪点，右图经过双边滤波，饼干之间的边界仍然清晰。">
      <br><strong>滤掉噪点，保住细缝</strong><br>
      左右是同一段相机画面。右侧经过双边滤波，盘底的噪点减少了，饼干边缘依然清晰。
    </td>
    <td width="50%" valign="top">
      <img src="docs/showcase/pose.webp" width="100%" alt="同场同噪声下，直接采用夹爪位姿读数的一侧装入 5 块，用关节角重算位姿的一侧装入 10 块。">
      <br><strong>位置偏了 6 毫米</strong><br>
      两边都做了图像滤波。左边第二批连抓三次都落空，右边用关节角重算夹爪位姿，两趟装满 10 块。
    </td>
  </tr>
</table>

<a name="demo-notes"></a>
<details>
<summary><strong>看课程四场联播与演示条件</strong> · 10 块、20 块、料盘缺列、双盒分装</summary>

![课程仿真中的四个装盒任务与五块一抓的近景](docs/showcase/benchmark.webp)

- **课程评测**　AI305 A3 · Group 3 的 V27 在四轮课程测试中完成 558/560 局（99.64%），其中标准任务 240/240，拓展任务 238/240，Bonus 80/80。[逐轮结果与原始记录](#course-results)
- **交互演示**　动图来自答辩中的仿真回放，部分按记录轨迹在 Blender 中重渲染，并做了变速剪辑。Studio 在 [Mac 四局中的每步平均决策耗时](evaluation/Studio_placement.md)为 2.55–3.33 毫秒，渲染和物理仿真另计。
- **摆盘扩展**　首图中间是独立的离线编程演示。给定供料位置和托盘尺寸，沿用机械臂运动学模型，用 11 块三角蛋糕摆 A、9 块摆 I。摆盘、异形盒和抗噪演示均在课程评测之外。
- **抗噪对照**　两侧使用相同的场景和噪声序列，只切换夹爪位姿校正。画面中关闭校正时装入 5/10，开启后装入 10/10。另一组两边都装满，分别用了 548 步和 336 步。

</details>

---

<a name="studio"></a>

## 双臂交互演示 · mac390

[四局实测与操作说明](evaluation/Studio_placement.md) · [浏览器版与发布](website/README.md) · [提速记录](evaluation/Studio_speed.md)

**在线试玩**　打开 [Live Studio](https://yichengdraw.github.io/ai305-a3-rule-policy-group3/)，选择 **Vision β → DUO → 3× → Start**。等机械臂提起第一排，拖动目标盒或点 **Nudge**，看下一次放置如何调整。浏览器在本机处理相机图像和物理仿真。

**离线体验**　从 [GitHub Actions](https://github.com/YichengDraw/ai305-a3-rule-policy-group3/actions/workflows/pages.yml) 最近一次成功构建下载 **A3-Studio-offline**，完整解压，用桌面 Chrome 或 Edge 打开 `A3-Studio.html`。轻量下载 **A3-Studio-Lite** 只支持两个固定演示。

**`mac390` 是 Windows 和 Mac 共用的版本号。** 想先试一局，打开本机版，左上方选 DUO，选 3×，点击 Start。目标是两个盒子各装 5 块。

- 从网页下载的 Windows x64 和 Apple Silicon 版已带 uv。先完整解压，再双击对应启动器。首次启动需要联网，后续会复用原环境。
- 从 GitHub 获取源代码时，首次使用先克隆仓库。已有本地仓库时，保留自己的修改并在 main 分支执行 `git pull --ff-only`。

从源码启动时先安装 [uv](https://docs.astral.sh/uv/getting-started/installation/)，再从仓库根目录启动。首次需要联网下载 Python 3.12、课程仿真器与推理依赖。启动器使用仓库内的 `.venv_demo`，在本机 CPU 推理，浏览器连接本机随机端口。无需课程服务器或 API 密钥。

| 平台 | 启动方式 |
|---|---|
| macOS | 双击 [本机启动.command](本机启动.command)，或在终端执行 `bash 本机启动.command`。Apple Silicon 安装 Xcode 命令行工具后会自动编译可选加速模块。 |
| Windows 64 位 | 双击 [Start-Windows.cmd](Start-Windows.cmd)。首次使用可在 PowerShell 执行 `winget install --id astral-sh.uv -e` 安装 uv，重新打开终端。 |
| 通用命令 | `uv run --no-project --python 3.12 python studio.py` |

浏览器打开后，确认版本为 **mac390**。默认场景 **Corner · 3×** 有 4 块预放，点 **Start** 开始。可拖动盒子、修改摆放和颜色，按空格暂停。在 **More options → Layout & edits → Save run** 保存当前局。保持终端打开，按 Ctrl+C 结束。

网页版点 **Save layout** 保存的 JSON 可拖进空闲的本机 Studio 页面。确认新布局后点 **Start**。

### 本机自检与复现

```bash
uv run --no-project --python 3.12 python studio.py --check
```

自检从独立端口核对版本、预设、网页资源和 WebSocket，并实际执行一步。出现 `Step passed 1 mac390` 即通过。加 `--install` 可重新检查依赖。无浏览器自动打开时，复制终端中的本机网址。已有本地环境请勿随项目上传。Windows x64 在系统 OpenGL 初始化失败时会尝试下载校验过的 Mesa 软件渲染组件，保存在本项目的虚拟环境中。Apple Silicon 版在缺少加速图形上下文时会申请兼容的离屏渲染环境。

复跑保存的观察记录时，在 macOS 用 `.venv_demo/bin/python -m demo.reproduce evaluation/mac390/duo390/run.json --finish`，Windows PowerShell 用 `.\.venv_demo\Scripts\python.exe -X utf8 -m demo.reproduce evaluation/mac390/duo390/run.json --finish`。不同设备和渲染后端可能产生不同抓取轨迹。

**速度设置**　机械臂保留 1×、2×、3×，课程模式锁定 1×。演示推荐 DUO 选 3×，默认按 20 Hz 运行，每个控制步保留 50 个物理子步。旧布局的 Sprint 恢复为 20 Hz。旧布局的 5× 和 10× 会降到 3×。Windows x64 的 Actions 下载包带有 MuJoCo 3.17.0 接触计算加速库。只从源码启动时可用标准求解器和每步接触缓存。Windows 使用 Mesa 软件渲染时默认主画面为 800 × 600，两个预览窗口为 320 × 320，策略相机仍为 256 × 256。

### 助教评测包

| 下载 | 入口与用途 |
|---|---|
| [mac390 自适应策略](submit/AI305_A3_mac390_Eval.zip) | `demo.demo_policy:make_demo_policy`，来自 Studio 最新版，使用官方 1× 环境。[单局验证](evaluation/mac390/official_basic_283190.json) 在官方 2×5 basic、种子 283190 下 350 步装满 10 块，完整 140 局待测。 |
| [V27 官方基线](submit/AI305_A3_v27_Eval.zip) | `native_nn.v27_policy:make_v27_policy`，[种子 283190 的单机 EGL 记录](evaluation/V27_283190_EGL_pro5000.csv) 为 140/140，含 Bonus 20/20。 |

任选一个包，在装好课程仿真器的 Python 3.12 环境解压并进入包目录，按包内 README 安装依赖，然后运行 `bash run_benchmark.sh`。可用 `python tools/package390.py` 重新生成 mac390 包。下方历史评测对应各自的策略版本。

---

<a name="course-results"></a>

## 1. Headline Verified Results (`V27Policy`, Official `course-v1` Unmodified Simulator `2c36be48`)

This team project targets the official AI305 **`course-v1`** benchmark (`a3_dual_arm_sim`, commit `2c36be484fe4f3eb5abc1c73c03597a887ef68fd`).
[Full technical report (V1–V27 & Studio)](report/Group3_Report.pdf) · [LaTeX source](report/main.tex)

All policies strictly obey the **public-observation-only contract** (3 RGB cameras + robot joint state/velocity/eef pose/force + published URDF/CAD geometry; **zero** simulator imports, **zero** privileged attributes/keys, **zero** seed/task/profile leakage, **no** `bind_env()`).

### 1.1 Official Standard 140-Episode CLI Evaluation (`V26` → `V27`, 4 Independent Seeds = 560 Episodes)

Ran via unmodified `python -m a3_dual_arm_sim.examples.course_benchmark` (`is_standard_assessment: true`, `status: complete`, all 25 `protocol_source_sha256` verified against `2c36be48`, `MUJOCO_GL=egl`, `A3_NN_DEVICE=cpu`, `A3_NN_THREADS=1`, `--workers 10`):

| Policy | Official CLI Seed Start | Standard (60) | Expanded (60) | Bonus (20) | Overall (140) | Total Steps | Wall Time | Official JSON |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| `V26Policy` (frozen) | `100000` (untouched) | 58/60 | 58/60 | 20/20 | **136/140 (97.14%)** | 204,159 | 91.1 min | [v26_s100000.json](results/course_v1/v26_official_cli140_s100000_full.json) |
| **`V27Policy` (recommended)** | **`100000`** | **60/60** | **60/60** | **20/20** | **140/140 (100.00%)** | **66,212** | **35.7 min** | [v27_s100000.json](results/course_v1/v27_official_cli140_s100000_full.json) |
| **`V27Policy` (recommended)** | **`120000` (blind)** | **60/60** | **60/60** | **20/20** | **140/140 (100.00%)** | **74,572** | **~38 min** | [v27_s120000.json](results/course_v1/v27_official_cli140_s120000_blind.json) |
| **`V27Policy` (recommended)** | **`140000` (untouched)** | **60/60** | 59/60\* | **20/20** | **139/140 (99.29%)** | **73,801** | **~39 min** | [v27_s140000.json](results/course_v1/v27_official_cli140_s140000_untouched.json) |
| **`V27Policy` (recommended)** | **`160000` (untouched)** | **60/60** | 59/60† | **20/20** | **139/140 (99.29%)** | **70,117** | **~44 min** | [v27_s160000.json](results/course_v1/v27_official_cli140_s160000_untouched.json) |
| **`V27Policy` 4-Suite Total** | **560 Episodes** | **240/240 (100%)** | **238/240 (99.17%)** | **80/80 (100%)** | **558/560 (99.64%)** | **284,702** | — | **Both rare sparse misses fixed & verified 0-retry** |

- \*`s=140000` single miss (`sparse-exact-ten s=140001`): resolved by the far-reach radial IK speed guard (`r_pick_xy > 0.56 m`), verified **`5/5` (`0` retries)** on `sparse-exact-ten s=140000..140004`.
- †`s=160000` single miss (`2x10-sparse-exact-twenty s=160001`): final 20th cookie under idle-arm shadow (`ev=0.262 < 0.34`); resolved by the zero-regression shadowed-cookie rescue (`0.0` change on all normal episodes), verified **`20/20` (`0` retries, 1,088 steps)** on `s=160001`.

### 1.2 Paired Efficiency Benchmark (`NeuralPolicy` → `V26Policy` → `V27Policy`)

Measured apples-to-apples on `pro5000` (`A3_NN_DEVICE=cpu`, `A3_NN_THREADS=1`, `OMP_NUM_THREADS=1`, `MUJOCO_GL=egl`) via [benchmark_v26_vs_v27_efficiency.py](scripts/course_v1/benchmark_v26_vs_v27_efficiency.py) ([JSON](results/course_v1/v26_vs_v27_efficiency_benchmark.json)). Original unaccelerated `NeuralPolicy` (`CompactActor`) reference: **`584.52 ms/step`** overall (`570.35 ms/step` motion phases).

| Task (`s=100000`) | `V26` Steps / Policy CPU / Motion / Wall | `V27` Steps / Policy CPU / Motion / Wall | Motion Speedup (`vs V26`) | Policy CPU (`vs V26`) | Step Reduction | E2E Wall Speedup |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `2x5@basic` | 3332 / 73.53 s / 9.26 ms / 355.1 s | **1420 / 2.185 s / 0.0252 ms / 130.3 s** | **368×** | **33.7×** | 2.35× | 2.73× |
| `2x5@advanced` | 3418 / 75.66 s / 9.47 ms / 371.4 s | **318 / 0.524 s / 0.0245 ms / 43.7 s** | **386×** | **144.4×** | **10.75×** | **8.50×** |
| `2x10@basic` | 900 / 21.92 s / 11.62 ms / 218.0 s | **423 / 0.554 s / 0.0237 ms / 92.9 s** | **490×** | **39.5×** | 2.13× | 2.35× |
| `2x10@advanced` | 877 / 19.83 s / 12.58 ms / 213.1 s | **411 / 0.564 s / 0.0230 ms / 86.8 s** | **547×** | **35.2×** | 2.13× | 2.45× |
| `rotated-target@basic` | 756 / 20.77 s / 10.91 ms / 122.3 s | **415 / 0.607 s / 0.0253 ms / 51.9 s** | **431×** | **34.2×** | 1.82× | 2.35× |
| `sparse-exact-ten@basic` | 1341 / 33.66 s / 10.24 ms / 138.3 s | **646 / 0.946 s / 0.0250 ms / 49.5 s** | **410×** | **35.6×** | 2.08× | 2.80× |
| **6-Case Aggregate** | **10,624 / 245.37 s / 10.02 ms / 1418.2 s** | **3,633 / 5.380 s / 0.0246 ms / 455.1 s** | **408.4×** (`23,136×` vs base) | **45.6×** (`1,154×` vs base) | **2.92×** | **3.12×** |

- **Exact Fast/Slow Parity** (`V27Policy(fast_path=True)` vs `V27Policy(fast_path=False)`): `max_action_diff = 8.345e-7` (`2x5@advanced`), `1.311e-6` (`whole-row-lean`), `2.400e-6` (`2x10@advanced`), `2.575e-6` (`2x10@basic`).
- Policy CPU is now only **`1.18%`** of total end-to-end simulation wall time (`98.82%` is MuJoCo `mj_step` + RGB rendering).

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
cd /path/to/ai305-a3-rule-policy-group3
pip install -r requirements.txt
pip install -e .
```

### Step 2: Verify Anti-Cheating Public Contract & Unit Tests
```bash
python tests/test_public_contract.py
python tests/test_v26_steep_yaw.py
python tests/test_v27_fixes.py
```

### Step 3: Reproduce Full Official 140-Episode Assessment (`~36–40 min` with `--workers 10`)
> **Performance Note**: Always use **`MUJOCO_GL=egl`** (GPU rendering) together with **`A3_NN_DEVICE=cpu` + `A3_NN_THREADS=1`** + **`--workers 10`**. Do **NOT** set `A3_NN_DEVICE=cuda` (`batch=1` CUDA launch overhead is slower than single-thread CPU). Omit `--episodes` so `is_standard_assessment: true` and `bonus.points` are populated.

```bash
MUJOCO_GL=egl \
A3_NN_DEVICE=cpu \
A3_NN_THREADS=1 \
OMP_NUM_THREADS=1 \
MKL_NUM_THREADS=1 \
OPENBLAS_NUM_THREADS=1 \
python -m a3_dual_arm_sim.examples.course_benchmark \
  --policy native_nn.v27_policy:make_v27_policy \
  --seed-start 120000 \
  --workers 10 \
  --output results/course_v1/repro_v27_s120000.json
```

Single-episode smoke test via official CLI:
```bash
MUJOCO_GL=egl A3_NN_DEVICE=cpu A3_NN_THREADS=1 \
python -m a3_dual_arm_sim.cli run \
  --policy native_nn.v27_policy:make_v27_policy \
  --task 2x10 --profile advanced --seed 100000
```

Reproduce paired `V26` vs `V27` efficiency benchmark:
```bash
MUJOCO_GL=egl A3_NN_DEVICE=cpu A3_NN_THREADS=1 OMP_NUM_THREADS=1 \
python scripts/course_v1/benchmark_v26_vs_v27_efficiency.py \
  --output results/course_v1/repro_efficiency.json
```

---

## 3. Architecture Summary (`native_nn/`)

1. **`native_nn/fast_forward.py` (`FastCompactActor`, frozen)**: Exact bit-equivalent phase-gated fast path.
2. **`native_nn/v25_policy.py` (`V25Policy`, frozen)**: 2D Hough-consensus front camera calibration, decoupled wrist cache, rigid source–target non-overlap constraint, `ReachablePitch`, pick-failure backoff, clear-view retreat.
3. **`native_nn/v26_policy.py` (`V26Policy`, frozen)**: Wraps `V25Policy` with steep-yaw (`|target_yaw| > 0.7 rad`) low-pitch column priority and Phase-9 vertical insertion guard.
4. **`native_nn/v27_policy.py` & `native_nn/v27_fast_actor.py` (`V27Policy`, recommended)**: Leaves `v25_policy.py`, `fast_forward.py`, `v26_policy.py`, and `control.py` byte-identical and adds:
   - **CAD-Clearance-Certified Grasp Bank (`V27ReachablePitch`)**: Keeps Robotiq 2F-85 base cylinder strictly above source rim (`>= 0.7795 m`) and target col-0 tops (`>= 0.7825 m`) even at extreme far-corner `col 3` rows.
   - **Packing & Robustness Hardening**: Non-destructive source-grasp recovery opening, settled single-cookie fill-edge update + `2.0 mm` final-slot cushion, `+1.0 mm` minimax inward target column centering (`4.0 mm` equalized wall/column margin), `ph=5` compaction continuation up to safe `2.2 N` cap, multi-cookie deadlock breaker, far-reach radial IK guard (`r_pick_xy > 0.56 m`), and zero-regression shadowed-cookie rescue (`source_evidence > 0.12` only when `valid == 0` & `empty > 0`).
   - **2–4 OoM Acceleration (`V27Fast v6`)**: Tier-1 pure-Python scalar motion stepper outside `torch.inference_mode()` (`24.6 μs/step` on `ph in {3..11, 13}`), Tier-2 zero-`Conv2d` `uint8` color features + exact binary-mask `(neutral, cookie)` caching + 24-probe lean prefilter + visible-only `grid_sample` + scalar `ph=1, 2` control, plus safe fast dynamics & `0°`-vertical `col 0` batching (`2.92×` fewer steps, `3.12×` faster wall clock).

---

## 4. Frozen SHA256 Manifest

- `native_nn/v25_policy.py` (frozen): `655f8512fa6e5f8861e64eb82cf7b9fa3f9a79bd0be5e2275a05e0f62c59695c`
- `native_nn/fast_forward.py` (frozen): `fe0a7c3fb6735203a69ab8fec73bd9e2e4f450316aed29f76ac7842e61a4e5a8`
- `native_nn/v26_policy.py` (frozen): `82a4ebe72508bab3a1081bc6eb6cb461587204e69a5a66825d2badc0a7f2bc11`
- `native_nn/control.py` (frozen): `19b6c4b6a1c4994e59c412d00e81039ceef46ad3195475b63627c90c383e18fd`
- `native_nn/v27_policy.py`: `160b0f498a473e59f39ec2977cdac31075c173cad176d581b992201b4e7e3afa`
- `native_nn/v27_fast_actor.py`: `45c777a553431a3c66f2455177192f4aa49d2d6b8397eda44a731a1ae6f0bd0c`

---

## 5. Legacy `0729068` V10 Archive

The original paper is available in [report/group3_rule_policy_v10.pdf](report/group3_rule_policy_v10.pdf). The Git tag is `archive-legacy-v10`.

All original V10 files (`frozen_policy_v10/`, `candidates/`, `evaluation/`, `history/`, `report/`, `results/`, `scripts/`) are untouched; see [README_LEGACY_V10.md](README_LEGACY_V10.md) for the legacy `0729068` documentation and reproduction commands.
