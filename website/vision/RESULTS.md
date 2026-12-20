# Vision β 验证记录

## 3× 与 Sprint 跨平台复测

[离线浏览器测试](https://github.com/YichengDraw/ai305-a3-rule-policy-group3/actions/runs/50572797914)使用 b111e15 的完整 HTML，Chromium 强制使用 SwiftShader 软件渲染，禁网。每局启动后暂停，打开相机、切换视角、执行单步再继续。两端两局都达到 10/10，连续稳定 5 步。时间为点击恢复后的耗时，不含初始化和此前操作。

| GitHub 托管环境 | DUO 控制步 / 秒 | CORNER 控制步 / 秒 |
|---|---:|---:|
| Windows Server 2025 | 243 / 204.62 | 366 / 401.16 |
| macOS 15 | 247 / 51.44 | 368 / 50.09 |

两个后续试验版本 [bc12424](https://github.com/YichengDraw/ai305-a3-rule-policy-group3/actions/runs/50573645504) 和 [72fddf6](https://github.com/YichengDraw/ai305-a3-rule-policy-group3/actions/runs/50574428391) 尝试在软件渲染时切换预览尺寸、阴影和消息调度。Windows CORNER 均在 650 秒超时，分别停在第 82 和 158 步。后者 DUO 花了 483.91 秒。不同作业的 CPU 条件可能不同。交付时恢复 b111e15 的浏览器代码，Linux 软件渲染另测连续暂停和单步 10 次通过。

[原生 Windows 同机对照](https://github.com/YichengDraw/ai305-a3-rule-policy-group3/actions/runs/50573434336)使用 caf538e 的 Windows x64 启动包，Mesa 软件渲染，DUO 3× Sprint。开启接触加速库 93.53 秒，关闭 108.56 秒，均为 233 步、5+5、盒外 0、稳定 5 步。用环境变量 A3_WIN_ACCEL=0 可关闭加速库。[原生 Mac 对照](https://github.com/YichengDraw/ai305-a3-rule-policy-group3/actions/runs/50572794692)同一布局为 243 步、42.94 秒。原生计时从启动回合到终局，和网页的恢复计时区别统计。以上每项仅一局，用于演示验收。

## 早期 Linux 验证

2026-12-14，Linux Chromium，CPU 软件渲染，机械臂 3×。以下记录用于 Studio 演示验收，课程分数看官方评测包。

## 实时控制

浏览器每步根据新的关节状态和按需渲染的 RGB 画面重新计算动作。每局独立启动，连续 5 步达到浏览器的稳定检查才显示完成。

| 场景 | 变化 | 入盒 | 控制步 |
|---|---|---:|---:|
| DUO | 原始双盒 | 5 + 5 | 243 |
| CORNER | 角落单盒，预填 4 块 | 10 | 366 |
| BERRY | 莓色饼干，斜放目标盒 | 10 | 1,435 |
| N12 | 每盒 10 块 | 10 + 10 | 584 |
| U10 | 稀疏 20 块，按场景上限 2,200 步执行 | 20 | 2,021 |
| DUO | 主目标盒向 x 正方向移 5 毫米，转 5° | 5 + 5 | 243 |
| CORNER | 同样的位移和旋转 | 10 | 374 |
| E04 | 同样的位移和旋转 | 10 | 241 |
| DUO | 滑杆增加 0.1°，第一步后点 Nudge 和 Remove 1 | 5 + 5 | 247 |

U10 的第一轮限步检查在 1,500 步时装入 17/20。随后用完整的 2,200 步预算从头重跑，1,960 步时为 19/20，第 2,021 步装满并满足连续 5 步稳定。所有 23 个预设均已实际执行首次推理与一个控制步。上表仅列完成的指定样例，包含调试时用过的场景，不宜由此估计未知布局的成功率。

在断网 Chromium 里，单文件 Vision 的 DUO 用了 243 步，Quick 的 DUO 用了 239 步。网页 Vision 的 CORNER 用了 366 步。另测了暂停、单步、镜头切换、恢复、重新运行、切换预设和布局导出。主界面相机用于展示，策略相机按课程模型的两个聚光灯和头灯单独渲染。

## 跨平台启动

[私有构建 96055fb](https://github.com/YichengDraw/ai305-a3-rule-policy-group3/actions/runs/49227154748) 的 Windows Server 2025 与 macOS 15 均从构建产物解压完整版，断网打开，完成 Python 环境初始化、MuJoCo 模型加载与初始帧渲染。两项验收均在执行策略动作之前结束。以上完整抓放和动态编辑使用 Linux Chromium。仓库保持私有，Pages 部署跳过。

## 原生输入上的动作对照

把同一组原生相机图像、关节和传感器输入按原顺序送给浏览器策略。每步计算双臂 14 个动作分量里最大的绝对差。此项检查隔离了策略计算的数值差异，因为输入不受浏览器输出影响。

| 输入序列 | 步数 | 最大绝对差 | 差值超过 0.00001 的步数 |
|---|---:|---:|---:|
| DUO | 239 | 0.0000007431 | 0 |
| CORNER | 362 | 0.0000007431 | 0 |
| SHIFT | 500 | 0.00103326 | 6 |

SHIFT 来自 BERRY，主目标盒 x 增加 5 毫米，角度从 −54.5° 改为 −49.5°，种子改为 100319。原生输入采集到第 500 步时为 6/10。第一次超过容差发生在索引 480，索引从 0 开始。这组结果和上表中的实时闭环场景分开统计。

## 复现

在仓库根目录执行。构建使用 Python 3.12。浏览器测试需要 Playwright 与 Chromium，采集原生输入需要 Studio 依赖和课程仿真器。测试命令自行创建仅监听本机的临时文件服务。

```bash
python3 website/build.py
python -m website.vision.check DUO CORNER BERRY N12
python -m website.vision.check --move DUO CORNER E04
python -m website.vision.check U10
python -m website.vision.capture cases.json /path/to/new-observations
python -m website.vision.check --records /path/to/new-observations DUO CORNER SHIFT
```

动态扰动的位移和移除对象随机选择。更换浏览器、图形驱动或操作系统后可能得到不同轨迹和步数。离线包内含本项目策略源码、参数和课程场景，团队同意公开前请勿转发给未授权人员。
