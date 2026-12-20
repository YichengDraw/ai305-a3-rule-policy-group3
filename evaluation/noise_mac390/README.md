# mac390 双臂装盒 | 闭环噪声压力测试

**先处理延迟和定位误差。** 在 2×5 basic 两个场景中，无新增扰动的对照均成功。原策略在全部 50 局中完成 33 局，13 局达到 600 步上限，4 局出现同一个视觉异常。去掉对照，扰动条件下完成 31/48。对称选取的压力点并不代表真实设备上各类噪声的发生概率。

按失效类型分别启用修复后，17 个未完成案例中有 **11 个在相同场景、同一噪声序列和相同的 600 步上限下完成**。其余 6 个是 200 ms 延迟、高档 RGB 和高档组合扰动，未复测修复效果。各项修复是按已知条件选择的实验，不能把 11 局直接加回基线宣称为统一策略成绩。

[50 局原版记录](grid.jsonl) · [19 局复核记录](checks.jsonl) · [单元测试](../../tests/test_noise.py)

| 原版条件 | 低档成功 | 中档成功 | 高档成功 | 最值得注意的现象 |
|---|---:|---:|---:|---|
| 指令延迟 | 0/2 | 0/2 | 0/2 | 延后一拍就没能进入闭爪 |
| 固定偏差 | 2/2 | 2/2 | 0/2 | 6 mm 时两局分别装入 1、5 块 |
| 位姿抖动 | 2/2 | 2/2 | 1/2 | 未完成案例按原时限复核仍失败 |
| RGB 噪声 | 2/2 | 0/2 | 0/2 | 中档触发代码异常，高档全程停在观察 |
| 力觉噪声 | 2/2 | 2/2 | 2/2 | 高档两局用了 388、346 步 |
| 动作误差 | 2/2 | 2/2 | 2/2 | 1.5 mm 时两局仍成功 |
| 滑动摩擦 | 2/2 | 2/2 | 2/2 | 降至原值 40% 时仍成功 |
| 组合扰动 | 2/2 | 0/2 | 0/2 | 高档两局 600 步全部处于观察阶段 |

复核包含 1 次原时限复跑和 18 次干预实验，含无噪声回归及同一案例下的不同修复，去重后按上文计数。初次批跑因视觉异常中断，已保留 40 条完成记录，补跑剩余 10 条。归档时补全早期记录中默认关闭的开关和读取模块哈希。共核对 69 条轨迹、31,195 个实际控制步，未将调试、重复复现或短时冒烟测试计入样本。

## 研究设计

主要问题是感知、通信和动作误差会不会破坏原有专家规则。测试对象为 `demo.demo_policy:make_demo_policy` 默认 freedrag、1×。原版使用 [a35f334](https://github.com/YichengDraw/ai305-a3-rule-policy-v10/commit/a35f334) 的策略。除明确标出的读取修复外，其他对照均使用同一版本。评测工具也支持 `--policy v27`，本次没有测 V27。课程包与 `native_nn` 保持原样，噪声和各项补偿只在评测入口启用。

### 为什么选这些扰动

- [Dactyl · Learning Dexterous In-Hand Manipulation，§3.2 和表 1](https://arxiv.org/pdf/1808.00177) 将整局固定的观测误差与逐步独立误差分开，还测试了动作延迟、执行误差和物理参数变化。其摩擦倍率为 0.7–1.3。本实验取其中低摩擦一侧，另加 0.4 倍极端压力点。
- [Sim-to-Real Transfer of Robotic Control with Dynamics Randomization](https://arxiv.org/abs/1710.06537) 在机械臂推物任务中改变动力学条件。这里保留原任务并用相同初始种子比较不同摩擦倍率。摩擦在 reset 前改变，初始沉降也可能受影响。
- [SIMPLER](https://simpler-env.github.io/) 将外观变化与控制差异纳入评估。[LIBERO-Plus](https://arxiv.org/abs/2510.13626) 将摄像机视角、光照与传感器噪声分项比较。本项目原有 basic 已包含盒子位置、偏航和饼干扰动，advanced 还会改变相机和光照。本轮锁定 basic，在每次读取相机时额外扰动像素。

### 各档参数

除上述参考范围外，档位按本任务控制量、阈值和几何尺度选取。它们是可复现的压力点，尚未根据真实相机、力传感器、控制器或材料测量标定。

| 条件 | 低 | 中 | 高 | 注入方式 |
|---|---:|---:|---:|---|
| rgb | 2 | 8 | 20 | 三路 RGB 各像素各通道高斯标准差，8 位灰度单位，四舍五入并饱和到 0–255 |
| pose | 0.2 mm / 0.05° | 0.8 mm / 0.2° | 2 mm / 0.5° | 每步双臂 XYZ 和局部旋转向量各轴标准差，乘回单位四元数 |
| bias | 0.5 mm | 2 mm | 6 mm | 双臂各自抽取各向同性方向，整局固定，数值为平移向量长度 |
| force | 0.03 N | 0.15 N | 0.5 N | 腕力及指尖触觉标准差，腕矩标准差为该值乘 0.05 m，触觉下限为 0，保留最后两个执行器信号 |
| action | 0.1 mm | 0.5 mm | 1.5 mm | 活动臂笛卡尔平移增量的逐轴高斯标准差，IK 前按每单位 25 mm 换算并限幅，保留开合、旋转和静止臂 |
| delay | 50 ms | 100 ms | 200 ms | 整条 14 维指令延后 1 / 2 / 4 个控制步执行，队列未满时保持初始开度、零运动 |
| friction | 0.9× | 0.7× | 0.4× | 各接触几何体的滑动摩擦共同缩放，扭转和滚动摩擦保持原值 |
| mixed | 低档叠加 | 中档叠加 | 高档叠加 | 同档 rgb、pose、bias、force、action、friction 共同作用，单独考察固定延迟 |

### 实验边界与计分

- 使用课程仿真器 [2c36be48](https://github.com/Eter0109/a3_dual_arm_sim/tree/2c36be484fe4f3eb5abc1c73c03597a887ef68fd)，`course-v1`、2×5 basic、20 Hz 控制、1 kHz 物理。环境按原有规则判定放稳、松爪、每列 5 块且连续保持 5 步。保留原安全停止条件。以 `run_episode` 返回的 success 为准，入盒数取终态，不能只看某一帧中的峰值。
- 场景种子取 283190 与 283191，噪声种子分别为 1283190 与 1283191。每个场景只抽一条噪声序列，同一通道各档共用标准化样本，换档只改变幅值。图像按种子、控制步和相机编号生成。各通道互相独立。两局不足以估计总体成功率或严格的安全阈值。
- 主筛选为 25 个条件 × 2 局，每局最多 600 步（30 秒仿真时间）。课程 2×5 原时限为 6000 步。筛选超时只说明在规定时间窗内没有完成。此次结果不计入官方 140 局榜单。
- 专家只接收公开观测与统一指令。评测器负责扰动、渲染与计分，不向策略传递隐藏状态、种子或扰动参数。默认读取相机时才渲染当前物理帧，同一步重复读取复用同一图像。`--eager` 可强制始终渲染三路。阶段取决策前的策略缓存，`entries` 表示进入阶段的次数，不能直接当成成功抓取次数。

## 修复实验与优先顺序

### 1. 对延迟先降低增益，再验证预测控制

50 / 100 / 200 ms 三档原策略在 600 步内均为 0/2，六局均未进入闭爪。50 ms 两局各有 567 步在 approach + align，100 ms 两局仅 approach 就用了 576 和 577 步，200 ms 为 590 和 586 步。状态机在到达抓取位之前就已消耗预算，优先改夹爪力度不对症。

接近控制使用目标位置误差和相邻两步位移，达到约 3 mm 的位置容差才允许转移，见 [接近与对准](../../native_nn/v27_policy.py#L535) 和 [运动控制](../../native_nn/v27_fast_actor.py#L634)。动作有积压时，控制器可能对同一误差重复发出纠正量。阶段统计与这个解释一致，尚未记录误差时序来证明发生振荡。

- **已测试**　`--gain 0.5` 在指令进入队列前将双臂的平移和旋转增量减半，保持夹爪目标、20 Hz 频率、相机和成功条件不变。50 ms 两局用 505 和 496 步完成，100 ms 两局用 572 和 569 步完成，4 局都从 0/10 恢复到 10/10。代价是较无延迟原策略多用 145–223 步。100 ms 只剩 28–31 步余量，尚未验证此增益在 200 ms 时是否够用。
- **下一步**　为命令记录序号、发送时刻和预计执行时刻，保存尚未执行的控制量。用已辨识的运动响应向前推到执行时刻，对预测误差做限幅反馈。接触阶段缩短预测时域，用实际触觉重新校正。参考[机械臂抓放中的输入延迟预测控制](https://flyingv.ucsd.edu/mostafa/papers/10104301.pdf)和[延时决策中的在途动作建模](https://arxiv.org/abs/2101.11992)。还提供 `--gap N` 可用于对照，每发一次增量后等待 N 拍并保持开度，只做过单元测试，未计入成绩。

### 2. 区分几何偏差和测量抖动

高档 pose 在种子 283190 上仍成功，但 place 从 42 步升到 118 步。283191 在 600 步内两次进入 recover，终态只计 1 块。以课程原始 6000 步上限复跑后，策略在第 4047 步结束，期间 9 次恢复，终态两列各 1 块，明确未完成。高档 bias 两局分别触发 5 次和 2 次 recover。平均多帧可以降低独立抖动，持续偏差需要另一套参考或重新标定。

- **已测试**　`--fk` 用[公开左臂运动学](../../native_nn/v27_fast_actor.py#L176)和 7 个可观测关节角重算左臂位姿，保持四元数符号与传感器一致。右臂、图像、力觉和动作都不变。无新增噪声、高档 pose、高档 bias 三组共 6 局全部通过，每组两个种子各需 348 和 358 步。修复前高档 pose 与 bias 合计 1/4，修复后 4/4。
- **适用边界**　实验没有同时破坏关节角和运动学标定。三组修复结果相同，原因是左臂位姿由相同关节流重建。这不能证明编码器有噪声、机械臂挠曲或两路误差相关时也能恢复。后续应先同时扰动编码器和外部位姿，再测试带偏置状态的扩展卡尔曼滤波，按创新量和协方差决定是否信任某一路。[工业机械臂实时位姿估计](https://doi.org/10.1109/TMECH.2006.876515)提供了利用外部测量在线修正运动学误差的思路。

### 3. RGB 失效和异常修复

中档 rgb 在两个种子上都于第 164 步后抛出异常，mixed 中档两局都在第 166 步后抛出同一异常。问题可独立复现。[原始视觉模块](../../native_nn/vision.py#L632) 把整盘定位分数存放在 `source_score`，正常的逐槽识别会用 80 个分数替换它。当图像无法通过有效性检查时，旧版提前返回，导致 [Survey](../../demo/stock_survey.py#L164) 尝试将单个数值重排成 4×20。

[修复](../../demo/source_reader.py#L91) 将提前返回时的单值分数保留为 `source_pose_score`，下游使用已有的逐槽占用回退逻辑。已有 80 槽分数照常使用。该修复对本分支的 Python 演示策略直接生效，未重新打包已有的 ZIP 或浏览器版。评测器只把已确认的原版形状异常记作 `policy_error`，记录最后执行完的控制步和计分，其他异常会报告未完成的评测。

相机分割依赖[颜色阈值](../../native_nn/v27_fast_actor.py#L1954)。为减少噪点、尽量保留轮廓，增加 [Tomasi 与 Manduchi 的双边滤波](https://users.cs.duke.edu/~tomasi/papers/tomasi/tomasiIccv98.pdf) 作为可选预处理。`--bilateral` 对策略接收到的 RGB 调用 OpenCV，邻域直径 5、颜色标准差 55、空间标准差 1.3。滤波器只能读取当前观测，没有访问加噪前的参考图像。

| 同一 600 步上限 | 283190 | 283191 | 解释 |
|---|---:|---:|---|
| 中档 rgb 原版 | 异常，164 步 | 异常，164 步 | 两局均未入盒 |
| 中档 rgb 只修复读取 | 成功，492 步 | 成功，490 步 | 两局 observe 都占 146 步 |
| 中档 rgb 修复读取并滤波 | 成功，342 步 | 成功，350 步 | 两局 observe 都降至 6 步 |
| 中档 mixed 原版 | 异常，166 步 | 异常，166 步 | 两局均未入盒 |
| 中档 mixed 修复读取、滤波并用 FK | 成功，349 步 | 成功，342 步 | 此组没有单独拆分三项贡献 |
| 无新增扰动，修复读取、滤波并用 FK | 成功，356 步 | 成功，352 步 | 相比原对照多 7 步和 1 步 |

修复读取可以避免形状异常，双边滤波在此基础上节省了观察步骤。若更高噪声下定位持续失败，建议先做相机静止时的多帧一致性检查，按重投影残差剔除异常观测。若仍失败，再用[视觉域随机化](https://arxiv.org/abs/1703.06907)训练分割或箱沿关键点检测器，同时保留几何可达性和接触保护规则。训练集、阈值调参集和最终测试集需要按布局及噪声种子分开。

### 4. 接触条件与学习型修复

单独改变腕力和触觉、动作平移、滑动摩擦共 18 局都能完成。现有证据支持保留主要规则。力觉门限依然值得监测，例如 [松爪判定](../../native_nn/v27_fast_actor.py#L652) 会用到 0.12 N。若后续发现接触判定抖动，先比较双门限滞回、连续多帧确认和触觉与开度联合判断，并检查响应滞后。

若在更大的留出集上仍有明确的滑落或装盒接触失败，可参考[动态柔顺控制](https://www.research.autodesk.com/publications/sim-to-real-gap-dynamic-compliance-tuning-industrial-insertion/)调节接触阶段增益。再考虑[残差强化学习](https://arxiv.org/abs/1812.03201)，冻结目标选择与阶段切换，仅让网络在抓取、插入阶段输出有界的位姿或夹爪修正量。上述预测器、滤波和学习方案均未在此项目中训练或验证。

## 复现

从仓库根目录使用已安装 [Studio 依赖](../../requirements-studio.txt) 的 Python 3.12。本机为 Windows、MuJoCo 3.17.0、NumPy 2.5.5、PyTorch 2.15.0 CPU、SciPy 1.18.1。渲染后端和机器负载会影响轨迹或墙钟时间，应按控制步比较。下例为 Windows PowerShell，可按内存将 workers 调至 1–6。每次使用新的输出文件名。先运行单元测试，再临时让 Python 优先导入原策略快照，避免切换分支或覆盖其他工作。

```powershell
$py = ".\.venv_demo\Scripts\python.exe"
& $py -m unittest discover -s tests -p test_noise.py
$snapshot = Join-Path $PWD ("outputs/replay-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $snapshot
git archive --format=zip -o "$snapshot/source.zip" a35f334 -- demo native_nn
Expand-Archive -LiteralPath "$snapshot/source.zip" -DestinationPath $snapshot
$previous = $env:PYTHONPATH
$env:PYTHONPATH = "$snapshot;$PWD"
try {
  $oldSafePath = $env:PYTHONSAFEPATH
  $env:PYTHONSAFEPATH = "1"
  & $py -m evaluation.noise_sweep --seeds 283190 283191 --budget 600 --workers 6 --output outputs/grid.jsonl
  & $py -m evaluation.noise_summary outputs/grid.jsonl
  & $py -m evaluation.noise_sweep --seeds 283191 --families pose --levels high --output outputs/pose_full.jsonl
  & $py -m evaluation.noise_sweep --seeds 283191 283190 --fk --families pose bias clean --levels high --budget 600 --output outputs/fk.jsonl
  & $py -m evaluation.noise_sweep --seeds 283190 283191 --gain 0.5 --families delay --levels low mid --budget 600 --output outputs/gain.jsonl
  Copy-Item demo/source_reader.py "$snapshot/demo/source_reader.py"
  & $py -m evaluation.noise_sweep --seeds 283190 283191 --families rgb --levels mid --budget 600 --output outputs/reader.jsonl
  & $py -m evaluation.noise_sweep --seeds 283190 283191 --families rgb --levels mid --budget 600 --bilateral --output outputs/filter.jsonl
  & $py -m evaluation.noise_sweep --seeds 283190 283191 --families mixed clean --levels mid --budget 600 --bilateral --fk --output outputs/combined.jsonl
} finally {
  $env:PYTHONPATH = $previous
  $env:PYTHONSAFEPATH = $oldSafePath
}
```

不传 `--budget` 时使用课程完整时限。通过 `--families`、`--levels` 选择条件，`--offset` 改变噪声序列，`--profile advanced` 或 `--task 2x10` 扩展任务。使用 [注入模块](../noise.py)、[评测入口](../noise_sweep.py)、[可选修复](../noise_guards.py) 和 [汇总校验](../noise_summary.py)。
