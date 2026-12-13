# Mac 自定义场景加速

[本机启动.command](../../本机启动.command) 只在这台 Mac 的自定义场景打开加速。官方评测走课程原版入口。策略仍从相机和传感器读取观测。

- macOS arm64，MuJoCo 3.17.0，Python 3.12。运行 `bash demo/mac/build.sh` 可从源码重建动态库。文件缺失或 MuJoCo 版本变化时回到原版步进。用 `A3_MAC_LOCAL=0` 可手动选择原版步进。
- `contact.c` 把具有相同非零列的约束分组，按原加法顺序计算投影，各块写入独立行。求解时先由 MuJoCo 做一次牛顿求解，再按独立接触组并行完成 NoSlip 校正。传给牛顿求解器的局部副本关闭内联 NoSlip，后续并行调用使用原始模型的迭代上限、容差和组内顺序。原模型、每个控制周期的 50 个物理子步和逐子步检查均保留。
- `noslip.inc` 取自 [MuJoCo 3.17.0](https://github.com/google-deepmind/mujoco/tree/3.17.0/src/engine) 的 engine_solver.c、engine_util_solve.c 和 engine_util_sparse.h。将内部入口设为本地函数，临时数组改用各线程独立的栈空间。原版权标记和 Apache 2.0 许可见文件头及 [LICENSE-MuJoCo](LICENSE-MuJoCo)。
- `../fast_local.py` 在每个仿真步内合并重复的源盒边界和手指接触查询。目标盒先排除中心已越界的饼干，候选继续交给课程函数判定。移动盒子后重新计算。
- 主摄的局部候选匹配只在投影参数、来源位置、候选位姿、采样区图像和遮挡掩码均一致时复用。角度或图像变化后立即用新像素计算。控制步骤、图像刷新速度和机械臂速度为三个独立量。
