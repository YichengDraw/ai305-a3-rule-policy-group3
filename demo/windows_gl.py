"""Per-environment OpenGL fallback for Windows x64 machines with no usable driver."""
import ctypes
import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

VERSION = "26.3.1"
URL = f"https://github.com/pal1000/mesa-dist-win/releases/download/{VERSION}/mesa3d-{VERSION}-release-msvc.7z"
SHA256 = "64e84cf13d67dd354640bf443ed0445e6a83afd06a5729f0750b3744d633b3f1"
FILES = ["opengl32.dll","libgallium_wgl.dll"]

def prepare(directory):
    if all((directory/f).is_file() for f in FILES):
        return
    print("Preparing the Studio Windows software renderer (Mesa)",flush=True)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)/"mesa.7z"
        subprocess.run(["curl.exe","-fLsS","--connect-timeout","15","--max-time","180","--retry","1","-o",str(path),URL],check=True)
        with path.open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=SHA256:
                raise RuntimeError("Unexpected Mesa archive digest")
        members = ["x64/"+name for name in FILES]
        print("Verified Mesa archive, extracting Windows x64 libraries",flush=True)
        if shutil.which("7z"):
            result = subprocess.run(["7z","x","-y",str(path),"-o"+folder,*members],timeout=75)
        else:
            result = subprocess.run(["tar.exe","-xf",str(path),"-C",folder,*members],timeout=75)
        if result.returncode or not all((Path(folder)/item).is_file() for item in members):
            subprocess.run(["uv","run","--no-project","--with","py7zr","python","-c",
                    "import sys,py7zr; py7zr.SevenZipFile(sys.argv[1]).extract(path=sys.argv[2], targets=sys.argv[3:])",
                    str(path),folder,*members],check=True)
        directory.mkdir(parents=True,exist_ok=True)
        for member in members:
            shutil.copy2(Path(folder)/member,directory/Path(member).name)

def activate(directory):
    global _search_path, _driver
    os.environ.setdefault("GALLIUM_DRIVER","llvmpipe")
    # Each view has its own rendering context. Do not let all of them
    # start one rasterizer thread per CPU while the physics solver runs.
    os.environ.setdefault("LP_NUM_THREADS", "1")
    os.environ.setdefault("A3_VIEW_MSAA", "0")
    _search_path = os.add_dll_directory(str(directory))
    _driver = ctypes.WinDLL(str(directory/"opengl32.dll"))
    # Display only. The policy camera resolution belongs to the simulation.
    os.environ.setdefault("A3_VIEW_RES", "800x600")
    os.environ.setdefault("A3_PIP_RES", "320")
    print("Using Mesa software rendering for this Studio process.",flush=True)
