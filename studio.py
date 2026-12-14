"""Start the private team demo using the repository's isolated environment."""
import os, platform, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
venv = ROOT / ".venv_demo"
py = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
if "--serve" not in sys.argv:
    if not py.exists():
        subprocess.run(["uv","venv","--python","3.12",str(venv)],check=True)
    req = ROOT / "requirements-studio.txt"
    marker = venv / ".studio-installed"
    if not marker.exists() or marker.read_bytes()!=req.read_bytes() or "--install" in sys.argv:
        subprocess.run(["uv","pip","install","--python",str(py),"-r",str(req)],check=True)
        marker.write_bytes(req.read_bytes())
    if sys.platform == "darwin" and platform.machine()=="arm64":
        import shutil
        m = ROOT / "demo/mac"
        lib = m / "studio.dylib"
        if not lib.exists() or any((m/f).stat().st_mtime > lib.stat().st_mtime for f in ("build.sh","contact.c","noslip.inc")):
            if shutil.which("xcode-select") and subprocess.call(["xcode-select","-p"],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)==0:
                if subprocess.call(["bash","demo/mac/build.sh"]):
                    print("Using standard MuJoCo without the optional Apple Silicon accelerator.")
    os.environ.update(PYTHONUTF8="1",A3_MAC_LOCAL="1",A3_SOURCE_SPACING="1",A3_NN_DEVICE="cpu",
                      A3_NN_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
    os.environ.setdefault("A3_START_EXAMPLE","CORNER")
    os.environ.pop("PYTHONPATH",None)
    if sys.platform in ("darwin","win32"):
        for k in ("MUJOCO_GL","PYOPENGL_PLATFORM","LIBGL_ALWAYS_SOFTWARE"):
            os.environ.pop(k,None)
    raise SystemExit(subprocess.call([str(py),"-u",__file__,"--serve",*sys.argv[1:]]))

import asyncio, webbrowser
from aiohttp import web, ClientSession
from demo.server import DemoServer

async def main():
    host = "127.0.0.1"
    server = DemoServer(host=host,port=0)
    app = server.create_app()
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        await web.TCPSite(runner,host,0).start()
        url = f"http://{host}:{runner.addresses[0][1]}/"
        print("A3 Studio",url,flush=True)
        if "--check" in sys.argv:
            async with ClientSession() as client:
                async with client.get(url+"api/presets") as r:
                    data = await r.json()
                    assert data["studio_revision"]==(ROOT/"studio-version").read_text().strip()
                    assert "BERRY" in data["examples"]
                for path in ("","layout_constraints.js","source_spacing.js"):
                    async with client.get(url+path) as r:
                        assert await r.read()==(ROOT/"demo/static"/(path or "index.html")).read_bytes()
                async with client.ws_connect(url+"ws",max_msg_size=16000000) as ws:
                    async with asyncio.timeout(75):
                        while True:
                            msg=await ws.receive_json()
                            if msg.get("status")=="design":
                                print("Design ready",msg.get("target_counts"))
                                break
                        await ws.send_json({"type":"step"})
                        while True:
                            msg=await ws.receive_json()
                            if msg.get("step",0)>0:
                                print("Step passed",msg["step"],data["studio_revision"])
                                break
            return
        if "--no-open" not in sys.argv:
            webbrowser.open(url)
        await asyncio.Event().wait()
    finally:
        await runner.cleanup()

try:
    asyncio.run(main())
except KeyboardInterrupt:
    pass
