# 双臂装盒实验室

运行 `python3 website/build.py`，直接打开 `_site/index.html`。首页使用本机 Studio 的 [同一份 HTML](../demo/static/index.html)、布局约束和饼干间距脚本。构建时只插入 `preview.js`，接管本机版原来通过 WebSocket 处理的操作。23 个预设均来自 `cases.json`。需要更新预设的初始相机画面时，在 Studio 环境执行 `python -m website.capture` 后再构建。

- 在网页切换预设，拖动盒子、调整角度、颜色和库存，选好机械臂与显示速度。左边编辑器随操作更新，右边三张相机画面显示所选预设的初始状态。
- 点 **Save layout** 下载 JSON。启动[本机 Studio](../README.md)，把文件拖进空闲的 Studio 页面，确认布局后点 **Start**。物理仿真和实时推理由本机 Python 运行。
- **Run traces** 打开单独的实测曲线页面，可分享 `replay.html#duo`、`replay.html#corner`、`replay.html#berry` 或 `replay.html#nb103Mac`。

## 发布与验收

`python3 website/build.py --downloads` 构建与上线相同的站点，包含 Windows x64 和 Apple Silicon 下载包。首次构建从 PyPI 下载固定版本的 uv，检查摘要后提取启动程序和许可文件。下载包首次运行仍需联网获取 Python、仿真器和依赖。用 `python3 website/verify.py` 核验页面及打包内容。

在 GitHub CLI 已登录、有仓库管理权限、main 分支与远端一致的环境运行。直接推送不发布。

1. 私有演练用 `bash website/publish.sh --check`。只运行构建测试，部署任务保持跳过。另可手动运行 Actions → Studio launch check，分别在 Windows x64 与 Apple Silicon 环境解压、启动并执行一步。
2. **仅在团队明确同意公开整个仓库和历史之后**，运行 `bash website/publish.sh --publish`。该命令会将 YichengDraw/ai305-a3-rule-policy-v10 设为公开，启用 Pages，触发部署并匿名检查站点首页、两份下载、初始图和回放。若网络中断，先检查工作流状态，可用 `python3 website/verify_public.py <站点地址>` 单独检查成品。
3. 默认地址为 https://yichengdraw.github.io/ai305-a3-rule-policy-v10/ ，实际链接以 GitHub Pages 返回值为准。

仓库历史包含课程报告、成员署名、提交者邮箱和旧实验路径。仓库变为公开后这些内容也会公开。只想发布编辑器时，保留本仓库私有并另建获准的公开仓库。
