# 双臂装盒实验室

## 直接体验

从仓库的 Actions → Publish A3 Studio → 最近一次成功构建中下载 **A3-Studio-offline**，解压后用桌面版 Chrome 或 Edge 打开 `A3-Studio.html`。这个单文件包含全部运行资源。打开后选 **DUO** 或 **CORNER**，保留 **3×**，点击 **Start**。可以断网运行、暂停、单步、重新开始、切换镜头和拖动视角。需要浏览器支持 WebGL 2 和 WebAssembly。

| 场景 | 初始状态 | 浏览器实测终局 | 控制步 |
|---|---|---|---|
| DUO | 两个空盒 | 各 5 块 | 239 |
| CORNER | 角落单盒已放 4 块 | 两列各 5 块 | 362 |

这两局在 Linux 的 Chromium 上用 CPU 软件渲染实测。浏览器按位置、姿态、相对速度和夹爪接触检查饼干是否放稳，连续 5 步达标后结束。这里只验证这两个固定场景的演示效果。课程成绩以官方 Python 评测为准。

**自定义布局和视觉重规划**请使用[本机 Studio](../README.md)。网页可编辑全部 23 个预设。其他场景、改动布局或更换机械臂速度后，主按钮会切换为 **Save layout**。将下载的 JSON 拖到本机 Studio，点 **Start**。编辑期间右侧显示原始预设图。站点的 **Run traces** 另外提供四局实测曲线。

## 浏览器里运行的内容

- 首页复用本机版的 [HTML](../demo/static/index.html)、布局约束和饼干间距脚本。构建时插入 `preview.js`，用 Web Worker 在浏览器内计算。Three.js 根据仿真结果绘制主视图和两个相机视图。
- MuJoCo 3.17.0 的 WebAssembly 版加载课程模型。仅简化显示网格和纹理，保留碰撞几何和质量参数。每个控制步执行 50 次 1 毫秒物理计算。
- 每个场景各用 mac390 的一次成功示范拟合一个径向基函数控制器。输入是左臂关节、夹爪开度、上一条控制指令和关节历史的滑动平均。输出是下一步的关节与夹爪目标。右臂保持原位。控制器按传感器状态插值，在示范轨迹附近工作。相机画面只用于显示。没有用这两局验证未知布局或动态干扰下的泛化能力。
- 完整版 mac390 使用 Python、PyTorch 和 OpenCV 处理图像并重新规划。两版共享界面，运行的策略不同。

## 本地构建与测试

运行 `python3 website/build.py` 生成静态站点和 `_site/A3-Studio.html`。构建时下载校验过的 MuJoCo 和 Three.js 固定版本。模型和控制器参数已随仓库提供。单文件可复制到其他电脑。需要更新预设的初始相机画面时，在 Studio 环境执行 `python -m website.capture`。

在有 Python Playwright 和 Chromium 的环境运行 `python website/test_browser.py` 可关闭网络重测两局，也可传入静态站点 URL。测试覆盖暂停、单步、重启、切换场景、布局下载和窄屏宽度。重新生成模型时，在原生 Studio 环境额外安装 `fast-simplification==0.2.0`，用 `python -m website.train_policy <输出目录>` 分别采集两局并拟合参数。替换 `website/runtime/` 里的对应文件后重新构建和测试。

## 发布与验收

`python3 website/build.py --downloads` 构建与上线相同的站点，包含 Windows x64 和 Apple Silicon 下载包。首次构建从 PyPI 下载固定版本的 uv，检查摘要后提取启动程序和许可文件。下载包首次运行仍需联网获取 Python、仿真器和依赖。用 `python3 website/verify.py` 核验页面及打包内容。

在 GitHub CLI 已登录、有仓库管理权限、main 分支与远端一致的环境运行。直接推送不发布。

1. 私有演练用 `bash website/publish.sh --check`。只运行构建测试，部署任务保持跳过。另可手动运行 Actions → Studio launch check，分别在 Windows x64 与 Apple Silicon 环境解压、启动并执行一步。
2. **仅在团队明确同意公开整个仓库和历史之后**，运行 `bash website/publish.sh --publish`。该命令会将 YichengDraw/ai305-a3-rule-policy-v10 设为公开，启用 Pages，触发部署并匿名检查站点首页、两份下载、初始图和回放。若网络中断，先检查工作流状态，可用 `python3 website/verify_public.py <站点地址>` 单独检查成品。
3. 默认地址为 https://yichengdraw.github.io/ai305-a3-rule-policy-v10/ ，实际链接以 GitHub Pages 返回值为准。

仓库历史包含课程报告、成员署名、提交者邮箱和旧实验路径。仓库变为公开后这些内容也会公开。只想发布编辑器时，保留本仓库私有并另建获准的公开仓库。
