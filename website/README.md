# 双臂装盒实验室

运行 `python3 website/build.py`，直接打开 `_site/index.html`。首页使用本机 Studio 的 [同一份 HTML](../demo/static/index.html)、布局约束和饼干间距脚本。构建时只插入 `preview.js`，接管本机版原来通过 WebSocket 处理的操作。23 个预设均来自 `cases.json`。需要更新预设的初始相机画面时，在 Studio 环境执行 `python -m website.capture` 后再构建。

- 在网页切换预设，拖动盒子、调整角度、颜色和库存，选好机械臂与显示速度。左边编辑器随操作更新，右边三张相机画面显示所选预设的初始状态。
- 点 **Save layout** 下载 JSON。启动[本机 Studio](../README.md)，把文件拖进空闲的 Studio 页面，确认布局后点 **Start**。物理仿真和实时推理由本机 Python 运行。
- **Run traces** 打开单独的实测曲线页面，可分享 `replay.html#duo`、`replay.html#corner`、`replay.html#berry` 或 `replay.html#nb103Mac`。

## 公开获准后发布

私有阶段可以本地构建，推送代码不会部署。仓库的公开权限由团队单独处理。公开前确认课程代码、历史记录和依赖的发布许可。公开仓库会暴露整个仓库和提交历史，网站构建只会复制白名单里的素材。

1. 确认目标仓库已公开、默认分支为 main，并使用有管理 Pages 权限的账号登录 GitHub CLI。
2. 在该仓库根目录执行 `bash website/publish.sh`。脚本只在仓库已公开时启用 Pages 的 GitHub Actions 来源，并触发手动发布工作流。它不会更改仓库可见性。
3. 在 Actions → Publish A3 Studio 查看部署给出的实际地址。打开四个场景并验证下载和启动指南。后续更新可从同一工作流点击 Run workflow。

如需保留团队仓库私有，可将获准发布的文件另建公开仓库。构建脚本会按 GitHub Actions 的 GITHUB_REPOSITORY 生成链接。如果只公开回放，先将下载、指南和测试记录链接改为获准公开的地址。
