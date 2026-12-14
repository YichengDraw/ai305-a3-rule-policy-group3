"""Collect pinned browser engines, with no network requests from the running app."""
from pathlib import Path
import hashlib, os, shutil, subprocess, tarfile
from concurrent.futures import ThreadPoolExecutor

SOURCES=[
    ("mujoco","@mujoco/mujoco/-/mujoco-3.17.0.tgz","c240f833453c506dc31bf743771b4a484d475e30b989d2fd7be00ad953fdaa79",("mujoco.js","mujoco.wasm")),
    ("three","three/-/three-0.180.0.tgz","ad66d724565ee29a2467277fa84daa5ed0211d6b8d446e9ef29f6bae0cd14144",("build/three.module.min.js","build/three.core.min.js","LICENSE")),
]

def build_runtime(root,out):
    runtime=out/"runtime"
    runtime.mkdir()
    for asset in (root/"website/runtime").iterdir():
        if asset.suffix in (".state",".js",".rbf",".mjb"):
            shutil.copyfile(asset,runtime/asset.name)
    for path in ["demo/mac/LICENSE-MuJoCo","third_party/A3_SIM_LICENSE.txt","THIRD_PARTY_NOTICES.md"]:
        shutil.copyfile(root/path,runtime/Path(path).name)
    cache=Path(os.environ.get("A3_WASM_CACHE",Path.home()/".cache"/"a3-studio"))
    cache.mkdir(exist_ok=True,parents=True)
    def extract(record):
        name,path,digest,members=record
        archive=cache/(name+".tgz")
        if not archive.exists() or hashlib.sha256(archive.read_bytes()).hexdigest()!=digest:
            subprocess.run(["curl.exe" if os.name=="nt" else "curl","-fsSL","--retry","3",
                            "https://registry.npmjs.org/"+path,"-o",str(archive)],check=True)
        if hashlib.sha256(archive.read_bytes()).hexdigest()!=digest:
            raise ValueError("Package integrity error: "+name)
        with tarfile.open(archive) as tg:
            for member in members:
                data=tg.extractfile("package/"+member).read()
                (runtime/("LICENSE-Three" if member=="LICENSE" else Path(member).name)).write_bytes(data)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(extract,SOURCES))
