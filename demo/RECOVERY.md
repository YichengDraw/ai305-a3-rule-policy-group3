# 本机 Studio 故障恢复 Agent

本页介绍内置的快速恢复逻辑。需要大模型自主读写 Python、运行测试和持久化规则时，使用 [Coding Agent](CODING_AGENT.md)。普通启动器可离线复用已验证的 Python 规则。

双击 [Start-Windows.cmd](../Start-Windows.cmd)，选择 **Adaptive → DUO → Teal → Start**。Teal 是一个超出基础检测器色表的物料颜色。阶段条下方的 **Recovery agent** 显示最近一次决策和视觉修复用时。把鼠标放在这一行可以查看本局的触发记录。正常局显示 monitoring。

默认无需密钥、模型权重或 AutoRUN 服务。入口为 [make_agent_policy](recovery_policy.py)。重置场景会清除本局内存状态，保留已经验证的 Python 文件。若要对照旧版，在启动 Studio 前于 PowerShell 设置 `$env:A3_RECOVERY_AGENT="0"`，关闭终端或把值设回 `"1"` 可恢复。Course frozen、原有 `demo.demo_policy:make_demo_policy`、已发布的评测包和纯浏览器 Vision β 保持原行为。

## 如何决定修改

- **起始观测**。原策略先读取相机和机器人状态。标定失败、找不到目标盒、物料计数为零或首帧出现 OpenCV / 浮点异常时，Agent 才会尝试恢复。它根据公开相机模型把桌面投影到盒沿平面，用轮廓尺寸、位置和盒内颜色分布生成颜色及小缺口修补规则，应用在前视、左腕 RGB 副本上。
- **试验与回退**。用同一个观测重新运行原视觉和控制逻辑，不推进仿真。候选必须同时找回源盒、目标盒及物料，已识别的盒子位置偏差须小于约 12 mm，动作的 14 个数必须有限且在 [-1, 1] 内。没有合格规则就重放原始帧，恢复原策略的标定缓存。首次搜索最多试 3 次，12 秒后停止发起新试验。已经开始的推理和恢复操作可以超过此预算。
- **执行中**。在观察、核验等阶段用已锁定位置检查物料及盒沿的像素支持度。明显丢失时才在当前帧重新拟合，保留已放置记录。每局最多重估 3 次，连续尝试至少间隔 32 步。
- **抓取与运动**。连续两次抓取失败后，对滑落尝试减慢提起和运输，对空抓、遮挡等尝试减慢接近与下降。再次失败撤回该调整，确认新一批放置后清除失败计数。用公开末端位置和前一步指令检查高处移动的实际响应，连续 5 个异常样本触发降速或缩短步幅。保留夹爪、旋转、右臂指令以及原控制器的接触保护。
- **可见性**。Studio 通过 `state.policy.agent` 返回已采用的规则、视觉耗时、当前运动修正及最近 12 条事件。规则只对当前实例有效，未接入仿真器真值、任务标签或随机种子，未改写源码和冻结权重。

## 可选的本机视觉语言模型

内置候选均未通过时，可以让已部署的本机视觉语言模型根据前视图、左腕图、失败原因与已试规则补充一个候选。该功能需要显式设置 `A3_AGENT_MODEL` 为服务中的实际模型名。`A3_AGENT_PORT` 默认 1234。接口固定为本机回环地址 `127.0.0.1` 的 `POST /v1/chat/completions`，要求支持图片消息，单次网络超时最多 6 秒。请使用受信任的本地服务。未配置模型时不发送请求。

[模型接口](recovery_planner.py) 仅接受 RGB 样本、色度半径和闭运算核尺寸这几项。模型返回的候选与内置候选通过相同的验证流程。连接失败、格式错误或非法参数会进入回退流程。测试使用模拟服务响应，尚未实测具体模型。

## 复现与实测范围

在仓库根目录使用本机 Studio 的 Python 环境运行以下命令。每次仿真都从 [DUO 记录](../evaluation/mac390/duo390/run.json) 的初始布局开始，3× 速度。加 `--steps 4` 只检查起始阶段。其他可选用例有 `clean`、`objects`、`tray` 和 `both`。

```powershell
.\.venv_demo\Scripts\python.exe -m evaluation.agent_recovery mixed --baseline --steps 4
.\.venv_demo\Scripts\python.exe -m evaluation.agent_recovery mixed
.\.venv_demo\Scripts\python.exe -m evaluation.agent_recovery outline
.\.venv_demo\Scripts\python.exe -m unittest discover -s tests -p test_recovery_agent.py
```

| DUO 可见变化 | Agent 修复 | 完成步数 | 结果 | 从首步到结束 |
|---|---:|---:|---:|---:|
| 蓝色源盒、紫红色目标盒、青绿色物料 | 4.04 秒 | 243 | 10/10 | 176.43 秒 |
| 蓝色盒、目标盒可见侧壁缩短 6%、青绿色物料 | 3.85 秒 | 241 | 10/10 | 166.77 秒 |

[实测记录](../evaluation/agent_recovery_results.json) 中每例运行一次。耗时受设备和并行负载影响，未计入环境启动。测试程序只改变可见外观，物理碰撞体、质量和评分保持原样。两个结果只覆盖这一布局。机械臂响应和抓取失败分支用合成反馈验证。任意异形容器、不同尺寸和材质的真实物体、新关节拓扑、夹具或不同控制接口仍需要额外的几何、控制适配和独立验证。
