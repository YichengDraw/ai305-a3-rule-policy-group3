"""Launch Live Studio in its own Python environment."""
import os, platform, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
venv = ROOT / ".venv_demo"
py = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
windows_x64 = sys.platform=="win32" and platform.machine().lower() in ("amd64","x86_64")
mesa = venv / "studio-mesa-26.3.1"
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
        if not lib.exists() or any((m/f).stat().st_mtime > lib.stat().st_mtime for f in ("build.sh","contact.c","noslip.inc","vision.inc")):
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
    launch = [str(py),"-u",__file__,"--serve",*sys.argv[1:]]
    rc = subprocess.call(launch)
    if windows_x64 and rc == 86:
        print("OpenGL unavailable. Retrying with a local software renderer.", flush=True)
        rc = subprocess.call([*launch, "--software-gl"])
    raise SystemExit(rc)

if "--check" in sys.argv and "--full" not in sys.argv and os.environ.get("GITHUB_ACTIONS")=="true":
    import faulthandler
    faulthandler.dump_traceback_later(100, repeat=False)

if windows_x64 and "--software-gl" in sys.argv:
    from demo.windows_gl import prepare, activate
    prepare(mesa)
    activate(mesa)

if sys.platform == "darwin":
    from demo.mac_gl import allow_software_surface
    allow_software_surface()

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
                    async with asyncio.timeout(480 if "--full" in sys.argv else 75):
                        while True:
                            msg=await ws.receive_json()
                            if msg.get("status")=="design":
                                print("Design ready",msg.get("target_counts"))
                                break
                        if "--full" in sys.argv:
                            if os.getenv("A3_START_EXAMPLE")!="DUO" or msg.get("hw_speed")!=3:
                                raise RuntimeError("Full check requires DUO at 3×")
                            if os.getenv("A3_CPU_BASELINE"):
                                from demo.cpu_bench import capture_duo
                                compare = capture_duo()
                            await ws.send_json({"type":"set_speed","speed":"realtime"})
                            start=asyncio.get_running_loop().time()
                            await ws.send_json({"type":"start"})
                            while True:
                                state=await ws.receive_json()
                                if state.get("type")=="error":
                                    raise RuntimeError(state.get("message"))
                                if state.get("status") in ("success","failed") or state.get("step",0)>500:
                                    elapsed=asyncio.get_running_loop().time()-start
                                    print("DUO",state["status"],state["step"],state["target_counts"],
                                          state["stable_steps"],round(elapsed,2),"seconds",flush=True)
                                    assert state["speed_mode"]=="realtime" and state["hw_speed"]==3
                                    assert state["status"]=="success" and state["stable_steps"]>=5
                                    assert state["target_counts"]==[5,5] and state["outside"]==0
                                    if os.getenv("A3_CPU_BASELINE"):
                                        compare(state["step"])
                                    return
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
except Exception as exc:
    if (windows_x64 and "--software-gl" not in sys.argv
            and any(reason in str(exc) for reason in ("gladLoadGL", "OpenGL platform library", "WGL:"))):
        print("Windows OpenGL startup:", exc, flush=True)
        raise SystemExit(86)
    raise
