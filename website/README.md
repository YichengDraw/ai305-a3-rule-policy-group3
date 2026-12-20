# 双臂装盒实验室

## 从浏览器开始

1. 打开 [私有构建记录](https://github.com/YichengDraw/ai305-a3-rule-policy-group3/actions/workflows/pages.yml)，从最近一次成功运行下载 **A3-Studio-offline**，解压。下载需要仓库访问权限。文件过期后可以重新运行构建。
2. 电脑可用 Chrome 或 Edge 打开 `A3-Studio.html`，手机可用支持 WebGL 2、WebAssembly 和 Worker 内 OffscreenCanvas 的浏览器打开网站。先选 **Vision**、**DUO** 和 **3×**，点 **Start**。首次启动会加载浏览器内的 Python 环境。单文件运行时可以断网。
3. 在 **Scene** 拖动托盘、旋转目标盒或编辑饼干。运行中可换速、暂停、单步、用 **Nudge** 轻推目标盒或用 **Remove 1** 移走一块饼干。夹爪伸到盒内时，相关移动会等待抬手。暂停后先继续运行，排队的改动才有机会生效。**Reset** 保留自定义布局，选预设可重新载入初始布局。
4. 暂停或结束后可用 **Replay** 回看动作，拖动时间轴逐步查看。回放保留最近一段画面，长度取决于设备与场景。**Record** 按实际显示时间录制主画面，浏览器支持时可下载 MP4 或 WebM。手机上单指旋转视角，双指缩放或平移。

| 版本 | 使用方式 | 控制策略 |
|---|---|---|
| Vision β | 网页或单文件约 67 MiB | 本机处理相机图像，运行 mac390 策略源码。支持 23 个演示预设、22 个课程布局样例和自定义编辑。|
| Quick | 网页或 A3-Studio-Lite，约 20 MiB | 两个按示范拟合的关节反馈控制器，限原始 DUO 和 CORNER、3×。|
| 原生 Studio | Windows x64 或 Apple Silicon 启动包 | Python、PyTorch、课程仿真器。可使用原生视觉加速库与完整的布局检查。|

网页与本机版复用 [同一份 HTML](../demo/static/index.html)。点击开始前，右侧图片显示原始预设。仿真开始后大图和两个相机窗口实时更新。调整机械臂速度会改变运动轨迹。切换运行速率只改变节奏。机械臂可选 1×、2×、3×。默认运行速率为 20 Hz。**Run traces** 单独展示四局历史曲线。

## 调整布局

- 在 **Vision** 开局前点 **Fix it**。网页会检查两列各自的悬停和放置姿态，在附近搜索能放下盒子的位置。双盒一起搜索，保留两个角度和源盘位置。找不到合适位置时可以先旋转盒子，再点一次。正常运行期间不会反复做这项计算。
- 示例选择框末尾有 **Course layouts**，按 Standard、Expanded、Bonus 分组。每组任务和难度组合取课程环境种子 100001 的一个布局，供网页编辑和演示。安装好原生依赖后，在仓库根目录运行 `python -m website.vision.course_examples` 可以重新导出这些布局。其他种子的精确课程环境请使用原生 Studio 的 Official。
- 运行时改变倾斜角度会按实际位置重新检查间距，库存不足时会保留必要的饼干。单盒 2×10 和 2×10 sparse 的演示上限为 12,000 步，其余模式为 6,000 步。连续 80 步在高处张爪停留、仍有空位且允许观察时，网页最多额外发起一轮腕部检查。

## 视觉控制与验证

浏览器在独立的 [Web Worker](https://pyodide.org/en/stable/usage/webworker.html) 里运行 Python。使用 [Pyodide](https://pyodide.org/en/stable/usage/loading-packages.html) 加载 NumPy、SciPy 和 OpenCV。Python 策略按需读取正面与左腕相机 RGB、双臂关节、末端位姿、力传感器和时间，输出双臂 14 维动作。逆运动学将动作变成关节指令。MuJoCo 3.17.0 每个控制步执行 50 个 1 毫秒物理子步，Three.js 从新状态生成相机画面。计数和碰撞信息留在仿真层。Vision 不加载 Quick 的控制器权重。

**与原生版的差别**　浏览器用 NumPy 适配策略所需的张量操作，用 WebGL 复现相机与灯光。编辑后的场景使用现有模型和浏览器内的布局计算，重新稳定 160 个物理子步。中、高难度按课程顺序采样相机与照明参数。视图渲染、初始稳定过程和数值运算仍可能影响抓取轨迹。浏览器以自己的入盒、姿态、速度、接触和连续 5 步稳定检查显示终局。正式评测仍使用课程 runner。

[查看逐步动作对照和浏览器实跑记录](vision/RESULTS.md)

## 构建和复现

- 仓库根目录运行 `python3 website/build.py` 生成静态站点与两个离线 HTML。构建机需要 Python 3.12 和 curl。引擎首次下载后按固定版本缓存。直接打开 `_site/A3-Studio.html`，或用 `python3 -m http.server 8000 --bind 127.0.0.1 --directory _site` 测试完整网站。
- 在装有 Python Playwright 和 Chromium 的环境运行 `python website/test_browser.py`。加 `--engine quick` 验证轻量模式，也可以传静态站点 URL。它会测试暂停、单步、视角、重新运行、切换预设、布局下载和窄屏宽度。只检查断网加载时用 `python website/check_portable.py _site/A3-Studio.html`。
- 原生 Studio 环境加装 `fast-simplification==0.2.0` 后，运行 `python -m website.vision.export_scenes cases.json website/runtime <输出目录>` 可重建 23 份预设和 3 份补充模板。导出结果相对两份基础模型存储。更换基础模型后应一起更新 `website/vision/scenes/`。单独用 `python -m website.train_policy <输出目录>` 生成两份基础模型和 Quick 权重。预设相机预览由 `python -m website.capture` 更新。
- 网页资源包含课程模型、策略源文件和权重。私有阶段只在团队内部分享。两个离线 HTML 不依赖 Pages 或本地 Python 服务。

## 发布与验收

`python3 website/build.py --downloads` 构建与上线相同的站点，包含 Windows x64 和 Apple Silicon 下载包。首次构建从 PyPI 下载固定版本的 uv，检查摘要后提取启动程序和许可文件。下载包首次运行仍需联网获取 Python、仿真器和依赖。用 `python3 website/verify.py` 核验页面及打包内容。

在 GitHub CLI 已登录、有仓库管理权限、main 分支与远端一致的环境运行。直接推送不发布。

1. 私有演练用 `bash website/publish.sh --check`。检查构建并在 Windows、macOS 离线跑完 DUO 和 CORNER，部署任务保持跳过。另可手动运行 Actions → Studio launch check，分别在 Windows x64 与 Apple Silicon 环境解压、启动并完成 DUO。
2. **仅在团队明确同意公开整个仓库和历史之后**，运行 `bash website/publish.sh --publish`。该命令会将 YichengDraw/ai305-a3-rule-policy-group3 设为公开，启用 Pages，触发部署并匿名检查站点首页、两份下载、初始图和回放。若网络中断，先检查工作流状态，可用 `python3 website/verify_public.py <站点地址>` 单独检查成品。
3. 默认地址为 https://yichengdraw.github.io/ai305-a3-rule-policy-group3/ ，实际链接以 GitHub Pages 返回值为准。

仓库历史包含课程报告、成员署名、提交者邮箱和旧实验路径。仓库变为公开后这些内容也会公开。只想发布编辑器时，保留本仓库私有并另建获准的公开仓库。
