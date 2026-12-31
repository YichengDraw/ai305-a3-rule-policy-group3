"""Package the original CPU Studio with a pinned uv binary. No local environment is shipped."""
import hashlib
import io
import os
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
WHEELS = {
    "Windows-x64": (
        "c6/3b/0c1e2fe29bb0d87f6ba80b278c70f1d6b773646b548c56e8c99c5e48ac4c/uv-0.13.15-py3-none-win_amd64.whl",
        "6183584b554ee33119f58fde4fb7b30bbabc31515a8b4f6bcc7933dc9810c97b",
        "uv.exe", "Start-Windows.cmd"),
    "Mac-Apple-Silicon": (
        "11/e6/4aa347863e6dfd61e834e529ea8b0d16e357cc798ced8af406cc13cb1f35/uv-0.13.15-py3-none-macosx_11_0_arm64.whl",
        "ad07db18d9b73584fdd080232756121175c8444f09a1c2198c5652f5ff28a796",
        "uv", "本机启动.command"),
}

def wheel(path, digest):
    cache = Path(os.environ.get("A3_WHEEL_CACHE", Path.home()/".cache"/"a3-studio"))
    cache.mkdir(parents=True, exist_ok=True)
    local = cache/path.split("/")[-1]
    if not local.exists() or hashlib.sha256(local.read_bytes()).hexdigest() != digest:
        subprocess.run(["curl.exe" if os.name=="nt" else "curl", "-fsSL", "--retry", "3",
                        "https://files.pythonhosted.org/packages/"+path, "-o", str(local)], check=True)
    data = local.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Unexpected uv wheel digest")
    return ZipFile(io.BytesIO(data))

def build(target, dest):
    path, digest, binary, launcher = WHEELS[target]
    files = ["studio.py","studio-version","cases.json","requirements-studio.txt",launcher,
             "THIRD_PARTY_NOTICES.md","third_party/A3_SIM_LICENSE.txt"]
    tracked = subprocess.check_output(["git","ls-files","-z","demo","native_nn"],cwd=ROOT).decode().split("\0")
    for item in tracked:
        if not item or item=="demo/launch_demo.sh" or (target=="Windows-x64" and item.startswith("demo/mac/")):
            continue
        if item.endswith((".py",".npz",".json",".html",".js",".c",".inc",".md",".sh","LICENSE-MuJoCo")):
            files.append(item)
    dest.mkdir(parents=True,exist_ok=True)
    archive = dest/("A3-Studio-"+target+".zip")
    with wheel(path,digest) as uv, ZipFile(archive,"w") as z:
        def write(name, data, executable=False):
            meta=ZipInfo("A3-Studio/"+name)
            meta.create_system=3
            meta.external_attr=(0o100755 if executable else 0o100644)<<16
            z.writestr(meta, data, compress_type=ZIP_DEFLATED, compresslevel=5)
        if target=="Windows-x64" and os.environ.get("A3_WINDOWS_DLL"):
            write("demo/studio-win64.dll",Path(os.environ["A3_WINDOWS_DLL"]).read_bytes())
            for name in ("LICENSE-MuJoCo","contact.c","noslip.inc","vision.inc"):
                write("demo/mac/"+name,(ROOT/"demo/mac"/name).read_bytes())
        for name in sorted(files):
            data=(ROOT/name).read_bytes()
            if name.endswith(".cmd"):
                data=data.replace(b"\r\n",b"\n").replace(b"\n",b"\r\n")
            write(name,data,name.endswith((".command",".sh")))
        uvbin, = [f for f in uv.namelist() if f.endswith("/scripts/"+binary)]
        write("bin/"+binary,uv.read(uvbin),True)
        licenses = [f for f in uv.namelist() if "/licenses/" in f and not f.endswith("/")]
        if not licenses:
            raise RuntimeError("uv license missing")
        for f in licenses:
            write("bin/"+f.split("/licenses/")[1],uv.read(f))
        write("START.txt",f"""A3 Live Studio · mac390 · {target}
Extract the entire folder, then open {launcher}. Keep the terminal open.
The first run downloads Python 3.12 and the simulator dependencies. Later runs reuse .venv_demo.
Choose DUO, select 3x and click Start. To use a web layout, drag A3-layout.json onto the idle Studio window.
This package includes uv 0.13.15 from Astral (https://github.com/astral-sh/uv). See bin for notices.

请先完整解压，再打开 {launcher}。首次运行需要联网，后续会复用本地环境。
网页保存的布局 JSON 可拖入空闲的 Studio 窗口。点 Start 开始，关闭终端会停止服务。
""".encode())
    with ZipFile(archive) as z:
        assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))
        for name in (launcher,"bin/"+binary,"demo/static/index.html","native_nn/v27_policy.py","demo/lean_assist.py"):
            assert "A3-Studio/"+name in z.namelist()
    print(archive)
    return archive.name

if __name__=="__main__":
    build(sys.argv[1],Path(sys.argv[2]))
