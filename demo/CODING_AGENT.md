# Studio Coding Agent

双击 [Start-Coding-Agent.cmd](../Start-Coding-Agent.cmd)，在 Adaptive 里运行场景。启动器使用当前登录的 Codex CLI 和它配置的模型。**Adaptive → DUO → Teal → Start** 可以触发初始识别失败。初始观测无法定位时先等待可用的首个控制指令。执行期间出现持续故障时，Codex 在后台修订候选，控制器继续使用当前插件。

| 启动方式 | 出现故障时的行为 |
|---|---|
| [Start-Coding-Agent.cmd](../Start-Coding-Agent.cmd) 或 `A3_CODING_AGENT=1` | 先用已有规则、已保存插件和内置自适应算法。仍无法处理时才请求 Codex 改代码。 |
| [Start-Windows.cmd](../Start-Windows.cmd) 或 `A3_CODING_AGENT=reuse` | 离线查找已保存的 Python 规则，失败后走[内置恢复](RECOVERY.md)。 |
| `A3_CODING_AGENT=0` | 跳过 Python 规则库和编程过程。 |
| Course frozen 或 `A3_RECOVERY_AGENT=0` | 跳过整个恢复层。 |

模型能够看到它读取的源代码、失败时的前视和左腕 RGB、公开机器人信号和实际运行反馈。每局通过独立的会话 ID 续接上下文。CLI 会在本机保留会话记录。Codex 使用独立工作目录，按已登录账户的用量计费或消耗额度。无须把密钥写入仓库。只有选择编程模式时才会启动 CLI。原有可选本机调色模型由 `A3_AGENT_MODEL` 单独控制。

## 规则、后台巡检与 RUA

一次 RUA 介入从调用编程 CLI 开始。监控、原生规则、内置自适应、历史插件复用都不计入 RUA。只有编程模式会请求修改。双击编程启动器也会启用只读 Codex 巡检，**正常局的巡检也会发送相机画面、任务描述和公开测量，并可能消耗模型额度**。普通离线启动保留按需渲染，可在启动前设置环境变量开启本地巡检。

| 变量 | 作用 |
|---|---|
| `A3_RUA_MONITOR` | `local` 本地检查，`off` 关闭采样，`codex` 仅编程模式可用。编程启动器默认 `codex`，直接设 `A3_CODING_AGENT=1` 默认 `local`。离线复用模式默认 `off`，可设为 `local`。 |
| `A3_RUA_SAMPLE_S` | 默认每 3 秒在下一个控制步采集一对前视与左腕 RGB，最多保留 6 对。暂停期间不采。 |
| `A3_RUA_REVIEW_S` | 默认 12 秒。上一轮还在执行时不排队。超时或出错后本地检查继续运行，模型调用退避两个周期。 |

[巡检器](rua_monitor.py)在后台制作拼图，同时提供时间、控制步、阶段、末端位置、夹爪开度、接触力、上一条动作、批次、剩余工作量估计和核验步数。只读巡检使用独立临时会话，只接收分类和简短依据。一次告警不会修改控制。两次一致的告警仍须与控制停滞或反复恢复相符。确认放置、切换方案或重置会清除旧判断。

首帧检查标定、物料、目标及明确的任务约束。缺少明确要求的容器、要求原生装盒规划不支持的分配或图案等情形也会检索相应插件。自然语言匹配只涵盖明确表达，不能判断任意需求。抓取连续失败两次后先试内置运动调整，失败才升级。以下情况可以提前诊断。

- **库存不足**。在不同控制步中，腕部持续看到至少 3 个相同槽位有物料，而库存未记录这些物料。只有矛盾覆盖腕部可见物料的多数、现有估计不能满足剩余需求且缺口能由重复观测解释时，才提前查找库存插件。单帧重放不增加证据次数。
- **释放核验失配**。前后视野清楚、出现新物料、夹爪受力已解除，原核验器连续 6 步仍然拒绝时，系统可以提前修订。如果视野清楚但持续 8 步未见交付，也会检查此前的抓取与搬运。缺少可靠证据时保留原来的核验超时和恢复判断。触发修订不会增加已完成数量。
- **按当前批量预计超时**。已完成过搬运后，在接近或对齐期间连续 3 步得到相同的工作量与批量，且按实测周期无法按时完成，才请求重新检查分批和选取。

`incident.json` 的 `diagnosis` 把实际选取数量、夹持开度、接触丢失和释放后变化与上次搬运对照。故障发生的阶段和最早异常可能不同。`stage_effects` 区分插件调用次数和实际改变输出的次数。库存阶段的 `source_seen_age` 表示腕部上次看到占用距今的控制步数，负数表示未知。腕部明确看到空位、料盘移位或编辑场景会使旧证据失效。所有信息都来自公开观测和控制器记忆。

Studio 的 **Task changes & active plugins** 展示规则事件、巡检次数、RUA 原因和前后台编程用时。`state.policy.agent.coding.rua` 对应本局调用次数和计时。每次调用的 UTC 起点、控制步、原因、阶段、结果与单调时钟耗时写入 `outputs/coding-agent/<首轮任务>/rua.json`。计时包含 CLI 启动、连接等待及超时，不含插件检索、验证或巡检。后台时间与机械臂运行重叠。最新拼图和逐轮记录在 `outputs/coding-agent/monitor/episode-*/views.png`、`reviews.jsonl`。本地日志包含实验画面与观测，请按需保存。

在 `rua.json` 中，`trigger` 保存发起修订时的检查数据，`rule_attempts` 保留最近尝试的规则。可以据此区分首帧目标不足、连续抓取失败和核验超时等情形。每次重试都单独计时。状态 `returned` 只表示 CLI 返回，插件执行结果见同一任务的 `execution.json`。导出自定义场景时，`end.rua` 和 `end.monitor` 分别保留编程和巡检统计，无编程调用时 RUA 耗时为零。

库存和核验故障的首次后台调用最多分配 55 秒，其余首次后台修订最多 105 秒。重试最多 90 秒。实际额度受本局剩余时间和实测搬运周期限制。`execution.json` 的 `ready for live use`、`prepared for activation`、`motion trial` 和 `first live hook` 分别标记代码生成、后台准备、注册和独立库存或核验插件的首次调用。

若库存或时间不足，且修订已在后台执行，空载夹爪可以在下探前等一次。等待上限取一次实测搬运周期、55 秒和剩余时间四分之一的最小值，同时预留执行时间。恢复到观察阶段时，相关修订另有最多 12 秒的等待上限。同一次修订只等待一次。`selection_wait_s` 与后台编程时间重叠。重新观察沿用原有的高度和阶段条件，并检查指尖无接触、没有停机请求。已开始抓取或搬运时等下一轮规划。重新观察不会记录为抓取失败。

如果正在修订当前批次的可见放置失配，控制器最多在修订开始后的 32 秒内暂缓静止画面的提前退出。若剩余时间只够约一次搬运，则恢复原来的提前退出逻辑。每步仍使用实时观测，原生超时、连续确认和整局时限均不变。新核验插件从首次调用起单独统计失败次数。反复未能修复失配时，即使插件从未改变输入，也可再次修订。

## 需求与插件组合

本机 Studio 的 Adaptive 共用一条 mac390 控制流程。展开 **Task changes & active plugins**，启动前填写变化，例如“青色八边形目标盒，紫色三角形蛋糕”。留空则只根据公开观测诊断。输入文字会随自定义运行记录保存。也可以传入 `make_agent_policy(requirement="...")` 或设置 `A3_REQUIREMENT`。描述提供诊断依据，实际模拟场景仍需在编辑器或实验程序中创建。仅有变化描述或进入搬运阶段不会启动编程。

以下命令只在本地预览映射，不启动仿真器或模型。加 `--json` 可以读取已发布的组合记录。

```powershell
.\.venv_demo\Scripts\python.exe -X utf8 -m demo.plugin_catalog "只改变颜色"
.\.venv_demo\Scripts\python.exe -X utf8 -m demo.plugin_catalog "圆形盒"
.\.venv_demo\Scripts\python.exe -X utf8 -m demo.plugin_catalog "青色八边形目标盒，紫色三角形蛋糕"
```

[需求映射](requirement_map.json) 给出需要复查的范围和检查依据。关键词用于快速定位，未命中的新描述会触发全阶段分析。历次故障线索保留在 `signals` 中，未经证实的猜测记录在 `inferred`。带总分的目标和单盒配额分别记录，文本不会改写任务完成条件。每次编程时，[常驻记忆](AGENT_MEMORY.md) 同时作为稳定提示前缀和工作目录的 `AGENTS.md`。

`plan.json` 中的 `impact` 提供各阶段的检查依据和样本情况。`edit_candidates` 标出优先检查的阶段。模型在 `candidate/plugin.json` 的 `review` 里说明关键判断，`plugins` 列出本次实际加载的阶段。在 Studio 展开任务面板可查看当前组合、剩余预算和控制器已确认的批次。

| 需求变化 | 首先检查 | 继续使用的能力举例 |
|---|---|---|
| 纯颜色或照明变化 | 外观、库存、放置证据 | 容器尺寸、原抓取与运动 |
| 源盒变化 | 标定、源几何、库存、边缘抓取 | 未变化的目标容器 |
| 目标盒变形 | 轮廓、可用空间、放置和核验 | 原物料抓取与机械臂控制 |
| 三角柱物料 | 占用、接触面、批量、落点与可见投影 | 未变化的相机与机械臂 |

### 插件接口

原生安装顺序与可写字段见 [plugin_spec.py](plugin_spec.py)。[plugin_hooks.py](plugin_hooks.py) 把插件接入原控制器的中间结果，保留原有运动缓存。每个 Python 模块在 `candidate/` 下，用相对导入共享算法。阶段间按下表顺序，同一阶段按清单顺序传递输出。清单只列出实际修改的插件。

| 阶段 | Python 入口 | 输出 |
|---|---|---|
| appearance | `adapt(obs, context)` | 前视与左腕图像副本，在原生检测之前运行 |
| geometry | `refine(data, context)` | 目标盒的 boxes、valid，投影料位之前生效 |
| inventory | `refine(data, context)` | source_occupancy、target_occupancy |
| grasp | `refine(data, context)` | 选定批次的 source_center |
| placement | `refine(data, context)` | target_center、placement_local_y、target_yaw、release_limit |
| motion | `control(action, obs, context)` | 14 维动作，仅使用左臂前六维 |
| verification | `refine(data, context)` | 当前和放置前的可见轮廓，原生核验器仍负责确认 |

首次识别失败和后续执行失败都可以触发跨阶段修改。清单顶层的 `"scope": "pipeline"` 允许同一次提交修改任意阶段。相同形状的输出可用上表的接口。在 `active/` 中可以查阅已经生效的插件，后续插件接收这些插件的处理结果。每个阶段的名字见 `context["stage"]`。

### 底层控制程序

[任务装配器](task_program.py)将物料与容器的投影、布局、接触和运动、批次分配、核验及控制入口都纳入同一份插件清单。原始 mac390 源码是默认实现。未启用底层修改时直接调用默认类，无需复制策略或运行另一个控制器。仅使用底层时可设 `"plugins":[]`，也能同时保留局部插件。首次或后续编程都可以改动下表的内容。

| `program` 字段 | 用法 | 生效位置 |
|---|---|---|
| `bindings` | 以模块名为键，值为常量名和值的映射 | 在缓冲区、投影模板、派生常量构造前绑定 |
| `edits` | 按顺序提供 `module`、`old`、`new` 和匹配次数 `count`，默认一次 | 直接修改函数、公式、张量布局及状态迁移等 Python 源码 |
| `modules` | 从 `candidate/core/demo/` 和 `candidate/core/native_nn/` 中发现同名替代模块 | 整体替换源文件，或通过 `plugin_*.py` 引入辅助模块 |
| `order` | 裁剪或重排 `plan.json` 中的原生安装列表 | 决定哪些原生扩展包裹控制器，及其装配次序 |
| `entry` | 值为 `flow` 时，`candidate/core/flow.py` 的 `compose(Base)` 返回定制策略类 | 覆写 `act`，在运行时增删和重排观测、接触、搬运、核验和恢复步骤 |

`plan.json` 的 `program.review` 标出优先核查的模块组，`assumptions` 指向具体实现。仅改一处常量不会同步修改其他模块中的独立公式。改变形状、布局或维度时，Agent 需要逐一检查相关生产者和使用者。新入口可以用 `task_cameras` 控制相机请求，用 `task_observation` 返回首轮证据或新任务的观测故障，用 `task_phase` 和 `task_batches` 把内部状态映射到反馈事件，用 `task_command` 调整动作，用 `task_telemetry` 提供显示数据。详细签名见[常驻手册](AGENT_MEMORY.md)。

完成装配后切换唯一的当前策略。运行中只在观察或恢复边界替换底层，保留已确认的批次、抓取失败记录、库存、目标占用及运动状态。状态形状变化时定义 `migrate_task_state(self, previous)`。无法装配的候选不替换当前策略。重置时卸载本局私有模块。环境接口目前为 14 维有限动作，范围为 [-1, 1]。保留停机、仿真和外部成功判定。更换机械臂自由度或仿真物理环境仍需对应的驱动和环境适配。

### 持久化与复用

按同一需求和故障检索存档。连续修改时只对代码与依赖保持不变的阶段保留实际使用记录。整局成功后，存档可同时按库存和核验等多个已处理的故障检索。离线复用模式无需登录。库存和核验观察只在编程模式或库中存在运动插件时额外启用。

新需求下，`plan.json` 的 `experience.references` 提供相关旧任务中整局成功且实际生效的阶段。模型可用 `reuse_stages` 显式选择不同来源的插件，与新写的 `stages` 合并为一个包。加载时复查源码摘要。回滚留下的故障原因和调用效果只用于后续诊断，不能作为可执行插件加载。

摆放图案、分拣等新目标需要 `flow` 实现 `task_progress(self, observation)`。返回可见性 `visible`、约束总数 `required`、匹配数 `matched`、多余物体数 `extra`、违规数 `violations`，看不清时返回 `None`。也可提供 `visible`、`targets`、`observed` 和 `tolerance`，由宿主执行一对一位置匹配。连续三帧符合目标后，还需由自定义场景的独立 `task_evaluator(front_rgb)` 验收。可用 [LayoutJudge](task_goal.py) 配置参照点、图像检测器和容差。未配置验收器时，面板会提示，默认装盒得分不能让新目标成功或入库。

已验收的[两插件样例](../learned_rules/401f6ec49b826504-1797672436389195400/composition.json)把原有模型生成的调色代码拆成[青色盒沿](../learned_rules/401f6ec49b826504-1797672436389195400/candidate/tray.py)和[紫色物料](../learned_rules/401f6ec49b826504-1797672436389195400/candidate/stock.py)，共享连通域与混色边缘计算。拆分前后同帧两路 RGB 逐像素一致。这个组合只验收了感知和进入接近阶段。

在 PowerShell 里设置需求后，可以离线复跑这个组合。

```powershell
$env:A3_REQUIREMENT = "青色八边形目标盒，紫色三角形蛋糕"
.\.venv_demo\Scripts\python.exe -X utf8 -m evaluation.cake_challenge --reuse --steps 4
Remove-Item Env:A3_REQUIREMENT
```

## 直接执行与后台修订

1. [策略入口](recovery_policy.py) 根据首帧公开观测决定是否启动 Agent。无变化且状态正常时沿用默认流程。首轮加载[项目手册](AGENT_MEMORY.md)，[观测摘要](agent_brief.py)提供原生检测公式、颜色统计、目标、阶段样本、末端轨迹与接触情况。源码每局只复制一次，模型可以按需查阅。
2. [会话管理](coding_agent.py)使用非临时 Codex CLI 会话，记录程序实际收到的 thread.started，后续请求显式执行 `codex exec resume` 并指定本局 ID。每局使用独立的临时编辑目录，续接时保持目录不变。公开输入、模型日志及候选副本保存在 `outputs/coding-agent/<首轮任务>/`，每轮新增材料保存在 `updates/<任务>/`。重置和关闭都会取消后台任务，每局独立。
3. 模型可直接返回 JSON 元数据和完整 Python 模块，宿主将其写入候选包。复杂修改也可在候选目录内写多个文件。在线编程模式直接使用修改，没有独立检查进程、双曝光回放或预先运动试算。初始观测只用来计算实际将要执行的首条动作。原有离线复用模式保留历史包的兼容流程。
4. 规则与历史插件失效后，[后台线程](background_edit.py)使用已复制的公开观测和近期巡检资料进行修订。发生执行失败时，同一会话获取新轨迹和观测、上轮结论以及失败代码。一次仅有一个模型请求在写入。后台同时负责启动插件进程和加载修改后的底层程序。独立库存、核验插件可以在搬运中注册，在相应阶段首次调用。涉及运动、底层程序或替换现有运动控制的修改只在观察或恢复阶段交接实时状态。新批次已经确认时，依赖旧批次的结果会作废。
5. [控制循环](coding_loop.py)保留运行时数组接口、停机与异常撤回机制。局部批次只作为执行反馈。只有仿真会话实际报告整局成功，才把本局使用过的修订发布到 [learned_rules](../learned_rules/)。计分和模拟器内部状态不传给模型。中止或失败的候选保留在实验目录。日志包含相机输入、模型输出和源码片段，请按本地实验数据保管。

### 动态时间预算

当原生控制器提供有效估计时，会把未确认的配额、当前批量、实测周期、预计搬运时间以及整局剩余秒数交给模型。自定义程序可用 `task_workload()` 改写这项估计。估算只用于规划，不参与计分。候选的顶层字段 `lifetime` 决定等待安装时的有效期。使用实时观测重新计算的整局算法标为 `episode`，允许跨批次等待，到下一次合适的阶段边界再接入当前账本。依赖原批次的候选标为 `batch`，确认新批次时作废。底层程序默认按整局处理，单独的局部插件默认按批次处理。需求变化、重置或超时仍会使候选过期。

[预算管理器](episode_budget.py) 默认从首次控制调用起计 300 秒，可提前设置 `A3_AGENT_BUDGET_S`。实验脚本可在加载前记录单调时钟并在首步前调用 `session.policy.agent.code.budget.begin(start)`，把环境加载也纳入预算。首轮保留后续执行时间。后台修订按剩余时间与测得的搬运周期动态预留切换窗口。后台工作与仿真同时发生，不能把两者时长相加。面板分别显示前台阻塞时间和后台状态。`execution.json` 中的 `overlap_steps` 记录一次模型请求期间经过的控制步数。严格截止的评测按最后一个限时内完整控制步取分。

## 控制输入与隔离

启用在线编程或离线插件复用时，[Studio 适配器](policy_process.py)启动独立的[控制进程](policy_worker.py)。单个控制器负责本局的视觉、规划、动作、核验和恢复。Agent 可以替换这些控制算法，修改底层模块与启动顺序，或实现新的 `act()`。七个局部阶段继续使用独立的插件工作进程。进程启动和数据传输会产生额外开销。

| 数据 | 怎么处理 |
|---|---|
| 相机 RGB、关节状态与速度、末端位姿、力传感器、时间和停机信号 | 按[公开字段](public_contract.py)逐项序列化数值，不传递环境对象或任意 Python 对象 |
| 物体坐标、容器几何、库存、抓取成功及放置进度 | 从相机、机器人测量和控制器记忆推断，允许 Agent 自行修改估计算法 |
| 用户需求文字、机械臂速度和自定义模式显式选择的双盒 10+10 目标 | 作为公开任务参数。课程预设不使用场景元数据推断这个选项 |
| 场景文件、物体真实位姿、真实库存、种子、任务 ID、随机化配置、逐步得分 | 留在仿真和展示端，不能作为控制输入 |
| 终局是否成功 | 仅在回合结束后用于决定是否发布有效插件，之后须重置才能继续控制 |

[源码目录](task_program.py)只向模型提供控制模块。CLI 与原始项目分目录运行。只接收候选插件包中的源码和清单，修改参考源码不会覆盖宿主。CLI 日志中发现访问仿真数据的命令时，丢弃该会话的回复。动态加载时检查代码依赖和最终修改后的 Python 源码。工作进程还会拦截仿真模块导入、已知评测记录文件读取及向 Studio 查询状态的连接。

这些措施用于落实公开观测协议。它们不提供操作系统级恶意代码沙箱，不能保证挡住刻意绕过检查的本地原生代码。仅使用可信代码。CLI 时间预算不限制任意 Python 函数的执行时间。

本地检查可运行 `python check_policy.py` 和 `python -m unittest discover -s tests -p "test_policy_boundary.py"`。

## 空库计时与离线复用

以下命令会调用已登录的 Codex CLI。每次 `--empty` 都创建独立的空库，原有 `learned_rules` 和其他实验的失败记录不会参与本次检索。原生控制器与内置自适应规则正常开启。

```powershell
$env:A3_RUA_MONITOR = "codex"
$request = "紫色三角形蛋糕，两个青色八边形目标盒，每盒装 5 块，整局目标 10/10"
.\.venv_demo\Scripts\python.exe -X utf8 -m evaluation.cake_challenge --empty --code --steps 6000 --seconds 300 --request $request
```

计时包括场景初始化、模型等待、插件加载和实际执行。评测端在 `outputs/rua-evaluations/<运行编号>/` 单独记录 `observed_steps.jsonl` 和 `result.json`。只取截止前最后一个完整控制步，超时的控制步不会触发发布。查看 `status`、`boxes`、`stable`、`t_s` 和 `published` 判断结果。控制端的候选、编程记录、巡检和插件库位于 `outputs/coding-agent/trials/<library_id>/`。

若该局已发布插件，可将 `result.json` 中的 `library_id` 传给 `--reuse-trial` 替代 `--empty --code`，保留相同的 `--request`。这次运行禁用模型调用，另建评测记录。未发布任何插件的库不能用作成功复用的证据。

### 一次空库运行及其离线复跑

以下是[两次运行的摘要](../evaluation/cake_evidence/rua_run.json)。两次都使用 Studio 双盒场景的 3 倍机械臂速度、Windows 原生接触计算模块和 CPU 控制器，限时均为 300 秒。这是额外的仿真实验，课程评测仍使用官方设置。

| 运行 | 含启动的总用时 | 稳定入盒 | 编程调用 | 只读模型巡检 |
|---|---:|---:|---:|---:|
| 空库，启用编程 | 210.000 秒 | 5 + 5 | 3 次，合计 59.000 秒 | 8 次 |
| 新进程，离线加载上局组合 | 192.609 秒 | 5 + 5 | 0 次 | 0 次 |

空库运行时，内置规则先适配颜色。原库存估计与腕部观测冲突后，Coding Agent 在同一个会话中依次处理库存、释放核验和第二趟批量不足，最后保存一个含库存与核验阶段的插件包。离线复跑时，第 2 步加载这个包。首盒装满后，连续两次接近失败，第 161 步撤回该包，原有规则完成余下搬运。离线复跑的 `available_at_start` 与本局新增的 `published` 分开记录。

本次开发中，前四次使用不同修订的空库测试都曾超时，分别装入 3、6、8、3 块。上表只记录一次限时完成及其复跑，不能据此估计稳定成功率。用于复跑的插件保存在实验目录，仓库不预装该场景的解法。

## 三角柱蛋糕与八边形盒的早期实验记录

[实验程序](../evaluation/cake_challenge.py) 使用 MuJoCo 重新构建三角柱的可见网格与碰撞网格。目标盒有八边形底面及四面斜切角壁，接触几何同步变化。保留原来的双盒布局、物料外包尺寸、质量和课程评分条件。这个场景属于额外压力测试。

| 初始观察 | 第 80 步搬运 | 第 148 步放置后 |
|---|---|---|
| ![紫色切片与青色八边形盒](../evaluation/cake_evidence/front.png) | ![机械臂夹持切片](../evaluation/cake_evidence/transfer.png) | ![第一块进入目标盒](../evaluation/cake_evidence/placed.png) |

两次离线运行分别记录了[抓取时的夹爪与接触力](../evaluation/cake_evidence/pickup.txt)和[较长回放的阶段与计分](../evaluation/cake_evidence/reuse.txt)。

```powershell
.\.venv_demo\Scripts\python.exe -m evaluation.cake_challenge --baseline --steps 4
.\.venv_demo\Scripts\python.exe -m evaluation.cake_challenge --reuse --steps 150
.\.venv_demo\Scripts\python.exe -m evaluation.cake_challenge --code
.\.venv_demo\Scripts\python.exe -m unittest discover -s tests -p "test_*agent.py"
.\.venv_demo\Scripts\python.exe -m unittest discover -s tests -p "test_plugins.py"
```

- 原控制器首帧找到源盒，目标盒和物料位置均为 0。真实 Codex 会话读取了托盘和料源识别源码，编写了[连通域筛选与混色边沿处理](../learned_rules/401f6ec49b826504-1797667848092541800/candidate/rule.py)。可查看[源码差异](../learned_rules/401f6ec49b826504-1797667848092541800/change.diff)及[回放证据](../learned_rules/401f6ec49b826504-1797667848092541800/accepted.json)。
- 本次开发验收分两段执行。CLI 编程与独立测试约 61 秒，另用已载入的控制器回放验收。合计活动时间约 69 秒，未计入两段之间的开发等待和模型环境启动。两档曝光下均找到 2 个目标盒、75 个物料位置。第 4 步进入接近阶段。
- 新进程离线复用该规则，首次搬运后第 120 步观察到计分 1。第 350 步仍为 1/10。三角形切片被逐个抓取，放入后旧版视觉核验有时无法及时确认。该版本是已验收的视觉修复，尚未完成整局。后续的放置超时触发、运动规则回退与保存通过离线自动化测试，尚未用真实模型完成第二轮运动修复。
