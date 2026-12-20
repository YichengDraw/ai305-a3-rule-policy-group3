# 双臂装盒实验室

## 从浏览器开始

1. 打开 [私有构建记录](https://github.com/YichengDraw/ai305-a3-rule-policy-v10/actions/workflows/pages.yml)，从最近一次成功运行下载 **A3-Studio-offline**，解压。下载需要仓库访问权限。文件过期后可以重新运行构建。
2. 用桌面版 Chrome 或 Edge 直接打开 `A3-Studio.html`。保留 **Vision β**、**DUO** 和 **3×**，点 **Start**。首次启动需要解压浏览器内的 Python 环境。单文件运行时可以断网。
3. 运行前可在左侧拖动托盘、旋转目标盒、更改库存或预填。运行中可暂停、单步、旋转视角、用 **Nudge** 轻推目标盒，或用 **Remove 1** 移走一块自由饼干。需要改布局时先点 **Reset**。需要保存布局时点 **Save layout**，随后可把 JSON 拖入[本机版](../README.md)。
4. 运行需要 WebAssembly、WebGL 2 和支持 Worker 内 OffscreenCanvas 的桌面浏览器。加载失败时请先确认已解压、使用浏览器打开原文件且允许 WebGL。内存紧张时可选轻量版。

| 版本 | 使用方式 | 控制策略 |
|---|---|---|
| Vision β | 网页或单文件约 84 MiB | 本机处理相机图像，运行 mac390 策略源码。支持 23 个预设和布局编辑。|
| Quick | 网页或 A3-Studio-Lite，约 28 MiB | 两个按示范拟合的关节反馈控制器，限原始 DUO 和 CORNER、3×。|
| 原生 Studio | Windows x64 或 Apple Silicon 启动包 | Python、PyTorch、课程仿真器。适合需要原生视觉、录制、回放和完整实时编辑的场合。|

网页与本机版复用 [同一份 HTML](../demo/static/index.html)。点击开始前，右侧图片显示原始预设。仿真开始后大图和两个相机窗口实时更新。调整机械臂速度会改变运动轨迹。切换运行速率只改变节奏。机械臂可选 1×、2×、3×。点击 3× 旁的 Sprint 解除仿真限速，再点恢复 20 Hz。网页中的 Max 与 Sprint 均解除速率限制。Sprint 检测到软件渲染时仅把运行中的主预览降为 560 × 420 并关闭预览阴影，暂停和终局恢复 800 × 600。策略相机始终独立渲染。**Run traces** 单独展示四局历史曲线。

## 视觉控制与验证

浏览器在独立的 [Web Worker](https://pyodide.org/en/stable/usage/webworker.html) 里运行 Python。使用 [Pyodide](https://pyodide.org/en/stable/usage/loading-packages.html) 加载 NumPy、SciPy 和 OpenCV。Python 策略按需读取正面与左腕相机 RGB、双臂关节、末端位姿、力传感器和时间，输出双臂 14 维动作。逆运动学将动作变成关节指令。MuJoCo 3.17.0 每个控制步执行 50 个 1 毫秒物理子步，Three.js 从新状态生成相机画面。计数和碰撞信息留在仿真层。Vision 不加载 Quick 的控制器权重。

**与原生版的差别**　浏览器用 NumPy 适配策略所需的张量操作，用 WebGL 复现相机与灯光。编辑后的场景使用现有模型和浏览器内的布局计算，重新稳定 160 个物理子步。随机抖动、拥挤库存的间距处理、图像和浮点运算均可能与原生版不同。浏览器以自己的入盒、姿态、速度、接触和连续 5 步稳定检查显示终局。正式评测仍使用课程 runner。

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
2. **仅在团队明确同意公开整个仓库和历史之后**，运行 `bash website/publish.sh --publish`。该命令会将 YichengDraw/ai305-a3-rule-policy-v10 设为公开，启用 Pages，触发部署并匿名检查站点首页、两份下载、初始图和回放。若网络中断，先检查工作流状态，可用 `python3 website/verify_public.py <站点地址>` 单独检查成品。
3. 默认地址为 https://yichengdraw.github.io/ai305-a3-rule-policy-v10/ ，实际链接以 GitHub Pages 返回值为准。

仓库历史包含课程报告、成员署名、提交者邮箱和旧实验路径。仓库变为公开后这些内容也会公开。只想发布编辑器时，保留本仓库私有并另建获准的公开仓库。
