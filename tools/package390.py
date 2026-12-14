"""Build the Studio adaptive policy alone for the course runner."""
import ast
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

root=Path(__file__).resolve().parents[1]
name="AI305_A3_mac390_Eval"
assert (root/"studio-version").read_text().strip()=="mac390"
pending={"native_nn.__init__","demo.__init__","demo.demo_policy"}
files={}
while pending:
    mod=pending.pop()
    path=mod.replace(".","/")+".py"
    if path in files: continue
    files[path]=(root/path).read_bytes()
    for node in ast.walk(ast.parse(files[path])):
        if isinstance(node,ast.ImportFrom):
            base=mod.split(".")[:-node.level] if node.level else []
            parts=base+(node.module or "").split(".") if node.module else base
            if not parts or parts[0] not in ("native_nn","demo"):continue
            if len(parts)>1:pending.add(".".join(parts))
            else:
                for alias in node.names:
                    if (root/parts[0]/(alias.name+".py")).exists():pending.add(parts[0]+"."+alias.name)
        elif isinstance(node,ast.Import):
            pending.update(n.name for n in node.names if n.name.startswith(("native_nn.","demo.")))
assert not any(x in files for x in ("demo/server.py","demo/scene_session.py","demo/live_scene.py"))
for p in (root/"demo").glob("*.npz"):files[p.relative_to(root).as_posix()]=p.read_bytes()
files["requirements.txt"]=b"numpy>=2,<3\ntorch>=2.2\nopencv-python>=4.10,<5\n"
files["run_benchmark.sh"]=b"""#!/bin/bash
set -eu
cd -- "$(dirname "$0")"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export A3_NN_DEVICE=cpu A3_NN_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec python -m a3_dual_arm_sim.examples.course_benchmark --policy demo.demo_policy:make_demo_policy "$@"
"""
files["README.md"]="""# A3 自适应装盒策略 · mac390

入口为 `demo.demo_policy:make_demo_policy`。沿用 Studio 自定义场景的自适应策略，速度固定为官方 1×，由课程环境提供观测并执行动作。无界面、编辑或仿真修改代码。

在 Python 3.12 和课程仿真器 a3-dual-arm-sim（2c36be4，MuJoCo 3.17.0）环境解压，使用本机可用的渲染后端。在包目录运行以下命令。Linux 无显示器且已安装 OSMesa 时可设置 MUJOCO_GL=osmesa 和 PYOPENGL_PLATFORM=osmesa。

```bash
python -m pip install -r requirements.txt
bash run_benchmark.sh --dry-run --seed-start 283190 --output plan.json
bash run_benchmark.sh --workers 1 --seed-start 283190 --output report.json
```

完整评测按课程默认 22 组、140 局运行。换文件名后可重跑。独立评测结果以本次生成的 report.json 为准。此前 V27 的分数只适用于 V27 包。
""".encode()
with ZipFile(root/"submit"/(name+".zip"),"w") as z:
    for path,data in sorted(files.items()):
        item=ZipInfo(name+"/"+path)
        item.external_attr=(0o100755 if path.endswith(".sh") else 0o100644)<<16
        z.writestr(item,data,compress_type=ZIP_DEFLATED,compresslevel=9)
print(len(files),"files",sorted(k for k in files if k.startswith("demo/")))
