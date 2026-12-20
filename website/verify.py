"""Verify a Pages build without starting a simulator or exposing the repository."""

import json
import gzip
import hashlib
from pathlib import Path
from zipfile import ZipFile

root = Path(__file__).resolve().parents[1]
site = root / "_site"
html = (site / "index.html").read_text(encoding="utf-8")
head=(root / "website/mobile_head.html").read_text()
assert html.count(head)==1 and "phone.html" not in html
assert (site/"runtime/mujoco.wasm").read_bytes()==(root/"website/fast/mujoco.wasm").read_bytes()
assert html.replace(head,"<title>A3 Live Studio · On this Mac</title>").replace('\n<script src="./preview.js"></script>', "") == (
    root / "demo/static/index.html"
).read_text(encoding="utf-8")
for name in ("layout_constraints.js", "source_spacing.js"):
    assert (site / name).read_bytes() == (root / "demo/static" / name).read_bytes()
config = json.JSONDecoder().raw_decode(
    (site / "preview.js").read_text(encoding="utf-8").split("Object.assign(window,", 1)[1]
)[0]
assert len({(e["spec"]["preset_task"],e["spec"]["profile"]) for e in config["studioCourse"]}) == 22
assert len(config["studioCases"]) == len(config["studioLabels"]) == 23
assert (site / "replay.html").is_file()
for key in config["studioCases"]:
    for cam in ("hd", "front", "left"):
        assert (site / "views" / f"{key}-{cam}.jpg").read_bytes().startswith(b"\xff\xd8")
for target, entry in [("Mac-Apple-Silicon", "本机启动.command"), ("Windows-x64", "Start-Windows.cmd")]:
    with ZipFile(site / config["studioInstallers"][target]) as z:
        assert (
            z.read("A3-Studio/demo/static/index.html") == (root / "demo/static/index.html").read_bytes()
        )
        assert z.read("A3-Studio/studio-version").decode().strip() == config["studioRevisionName"]
        assert z.read("A3-Studio/" + entry)
        assert not any(
            set(name.split("/")) & {"report", "submit", "results", ".git", ".venv_demo", ".env"}
            for name in z.namelist()
        )
runtime = site / "runtime"
assert (runtime / "mujoco.wasm").read_bytes()[:4] == b"\0asm"
for key in ("DUO", "CORNER"):
    model = runtime / (key + ".mjb")
    assert model.stat().st_size > 0
    assert not any(prefix in model.read_bytes() for prefix in (b"/Users/", b"/home/", b"/tmp/"))
    assert len(json.loads((runtime / (key + ".state")).read_text())["ctrl"]) == 18
    size = (runtime / (key + ".rbf")).stat().st_size
    assert size > 0 and size % (33 * 8) == 0
offline = (site / "A3-Studio.html").read_text(encoding="utf-8")
assert "<script src=" not in offline and "window.studioWorkerURL =" in offline
assert "window.studioBinary =" in offline and "window.studioViewURL =" in offline
assert "window.visionWorkerURL=" in offline
assert (site / "A3-Studio-Lite.html").is_file()
vision = site / "vision"
from vision.runtime_packages import TRIM, inventory
def hashes(filename):
    return {line.split()[1]:line.split()[0] for line in (root / "website/vision" / filename).read_text().splitlines()}
original = hashes("deps.sha256")
trimmed = hashes("runtime.sha256")
manifest = json.loads((vision / 'pyodide-lock.json').read_text())
for key in TRIM:
    package = manifest['packages'][key]
    name = package['file_name']
    assert hashlib.sha256((vision/name).read_bytes()).hexdigest()==package['sha256'],name
    assert inventory(vision/name)==trimmed[name],name
    package['sha256']=original[name]
assert hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()==trimmed['pyodide-lock.json']
for name,digest in original.items():
    if name not in trimmed:
        assert hashlib.sha256((vision / name).read_bytes()).hexdigest()==digest,name
with ZipFile(vision / "mac390-port.zip") as z:
    for name in z.namelist():
        if name.startswith(("demo/", "native_nn/")):
            assert z.read(name) == (root / name).read_bytes()
    assert {"demo/source_spacing.py", "demo/prop.py", "demo/stand.py", "demo/stock_survey.py",
            "demo/demo_policy.py", "native_nn/v27_policy.py", "torch/__init__.py", "runner.py"} <= set(
        z.namelist()
    )
for key in list(config["studioCases"]) + ["DUON", "SPARSEN", "WIDE20"]:
    payload = gzip.decompress((vision / "scenes" / (key + ".bin")).read_bytes())
    size = int.from_bytes(payload[:4], "little")
    meta = json.loads(payload[4 : 4 + size])
    base = (runtime / (meta["base"] + ".mjb")).read_bytes()
    assert len(payload) - 4 - size == len(base)
    assert len(meta["_active"]) == 80 and len(meta["ctrl"]) == 18
    if key in config["studioCases"]:
        assert meta["spec"] == config["studioCases"][key]["spec"]
    if key in ("DUO", "CORNER"):
        assert not any(payload[4 + size :])
print(
    "Verified original policy sources, 26 models, both browser modes, portable HTML and native downloads."
)
