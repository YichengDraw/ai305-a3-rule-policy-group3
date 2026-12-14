# mac390 演示提速对照

在本机打开 Studio，加载 DUO，选择机械臂 10×，再点齿轮 → Display frame-rate cap → Sprint，点击 Start。默认保留 3× 与 20 Hz。高倍率提高了机械臂每步允许的关节变化、平移和旋转上限，夹爪开合有独立上限，接触和落座仍需要时间。复杂摆放优先使用 3×。

## 同场双盒实测

2026-12-14，pro5000 CPU，OSMesa 软件渲染，MuJoCo 3.17.0。四个本地 WebSocket 客户端同时启动，各跑一次。计时从客户端发送 Start 到收到终局，含仿真、相机、显示渲染、编码和本机传输，不含创建环境或浏览器绘制。四局都装满 5+5，盒外 0，连续稳定 5 步。

| 机械臂上限 | 显示模式 | 控制步 | 收到的步进画面 | 用时 |
|---|---|---:|---:|---:|
| 3× | 20 Hz | 239 | 239 | 71.35 秒 |
| 3× | Sprint | 239 | 192 | 70.02 秒 |
| 5× | Sprint | 227 | 184 | 69.44 秒 |
| 10× | Sprint | 203 | 169 | 64.03 秒 |

这一局减少了 36 个控制步（15.1%），端到端耗时缩短 7.32 秒（10.3%）。Sprint 保留任务相机、逐步决策和物理子步，只在显示渲染繁忙时跳过中间预览。录制时恢复逐帧输出。另一对同机 3× 对照中，Max 为 74.69 秒，Sprint 为 70.80 秒。共享 CPU 负载有波动，每档单次成绩只说明本次运行。

原 [Mac 实测](Studio_placement.md) 使用 Apple Silicon 专用步进加速，3× DUO 实测 232 步、13.90 秒，平均决策约 2.90 毫秒。不同主机的渲染、接触求解和轨迹均可能变化。以上对照限于模拟演示，助教评测使用原始 1× 仿真配置。

## 复现

在仓库根目录，用已安装 Studio 依赖的 Python 3.12 执行。Linux 无显示器时先设置 `MUJOCO_GL=osmesa`、`PYOPENGL_PLATFORM=osmesa`、`LIBGL_ALWAYS_SOFTWARE=1` 和 `LP_NUM_THREADS=1`。

```bash
export A3_SOURCE_SPACING=1 A3_MAC_LOCAL=1 A3_NN_DEVICE=cpu A3_NN_THREADS=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m tools.speed_check realtime 3 DUO
python -m tools.speed_check sprint 3 DUO
python -m tools.speed_check sprint 5 DUO
python -m tools.speed_check sprint 10 DUO
```

客户端依次打印运行状态、控制步、收到的步进画面、各盒数量、盒外数量、稳定步数和用时。使用 `CORNER` 或 `BERRY` 可测试其他场景。
