"""Verify a Pages build without starting a simulator or exposing the repository."""
import json
from pathlib import Path
from zipfile import ZipFile

root = Path(__file__).resolve().parents[1]
site = root / "_site"
html = (site/"index.html").read_text(encoding="utf-8")
assert html.replace('\n<script src="./preview.js"></script>', '') == (root/"demo/static/index.html").read_text(encoding="utf-8")
for name in ("layout_constraints.js","source_spacing.js"):
    assert (site/name).read_bytes()==(root/"demo/static"/name).read_bytes()
config = json.JSONDecoder().raw_decode((site/"preview.js").read_text(encoding="utf-8").split('Object.assign(window,',1)[1])[0]
assert len(config["studioCases"]) == len(config["studioLabels"]) == 23
assert (site/"replay.html").is_file()
for key in config["studioCases"]:
    for cam in ("hd","front","left"):
        assert (site/"views"/f"{key}-{cam}.jpg").read_bytes().startswith(b"\xff\xd8")
for target, entry in [("Mac-Apple-Silicon","本机启动.command"), ("Windows-x64","Start-Windows.cmd")]:
    with ZipFile(site/config["studioInstallers"][target]) as z:
        assert z.read("A3-Studio/demo/static/index.html")== (root/"demo/static/index.html").read_bytes()
        assert z.read("A3-Studio/studio-version").decode().strip()==config["studioRevisionName"]
        assert z.read("A3-Studio/"+entry)
        assert not any(set(name.split("/")) & {"report","submit","results",".git",".venv_demo",".env"} for name in z.namelist())
print("Verified the shared editor, preset views, replay and both Studio downloads.")
