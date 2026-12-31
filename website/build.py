"""Build a relocatable, offline-capable Pages demo from the four mac390 receipts."""
import ast
import json
import os
import re
import shutil
import sys
from pathlib import Path

from browser_build import build_runtime
from offline import bundle
from vision.bundle import build_vision
from vision.runtime_packages import trim

root = Path(__file__).resolve().parents[1]
source = root / "evaluation"
out = root / "_site"
repo = os.environ.get("GITHUB_REPOSITORY", "YichengDraw/ai305-a3-rule-policy-group3")
if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
    raise ValueError(repo)
base = f"https://github.com/{repo}"
html = (source / "Studio_mac390.html").read_text(encoding="utf-8")
shots = json.JSONDecoder().raw_decode(html.split("const shots=")[1])[0]
assert [s["key"] for s in shots] == ["duo", "corner", "berry", "nb103Mac"]
# A clean, explicit file list keeps Python modules, logs and private notes out of Pages.
if out.exists():
    if not (out / ".nojekyll").is_file() and any(out.iterdir()):
        raise RuntimeError("Use an empty _site directory")
    shutil.rmtree(out)
out.mkdir()
(out / ".nojekyll").touch()
build_runtime(root, out)
web = root / "website"
shutil.copyfile(web / "fast/mujoco.wasm", out / "runtime/mujoco.wasm")
build_vision(out,os.environ.get("A3_WASM_CACHE",Path.home()/".cache"/"a3-studio"))
trim(out / "vision")
for sample in shots:
    case = Path("mac390") / (sample["key"] + "390")
    (out / case).mkdir(parents=True)
    for name in ("end.png", "timeline.json", "summary.json"):
        path = source / case / name
        if path.suffix == ".json":
            data = json.loads(path.read_text(encoding="utf-8"))
            if name == "summary.json":
                assert data["revision"]=="mac390" and not data["errors"]
        shutil.copyfile(path, out / case / name)
    assert sample["rows"][-1][1] == sample["total"]
shutil.copyfile(source / "Studio_placement_trials.csv", out / "Studio_placement_trials.csv")
html = html.replace('href="Studio_placement.md"', f'href="{base}/blob/main/evaluation/Studio_placement.md"')
html = html.replace("<nav>", '<nav><a href="./index.html">← Studio</a>')
html = html.replace('<div class="legend">','<div class="legend"><button id="play" style="order:1;margin-left:auto">播放曲线</button>')
html = html.replace("function load(i){", "function load(i){\n stopReplay();")
html = html.replace("load(0)\n</script>", (root / "website" / "replay.js").read_text(encoding="utf-8") + "\n</script>")
assert "function stopReplay()" in html and 'id="play"' in html
(out / "replay.html").write_text(html, encoding="utf-8")

# The same editor, styling, keyboard controls and layout constraints as the native app.
static = root / "demo" / "static"
for name in ("layout_constraints.js", "source_spacing.js"):
    shutil.copyfile(static/name, out/name)
studio = (static/"index.html").read_text(encoding="utf-8")
cases = json.loads((root/"cases.json").read_text(encoding="utf-8"))
tree = ast.parse((root/"demo/server.py").read_text(encoding="utf-8"))
labels = next(ast.literal_eval(node.value) for node in tree.body if isinstance(node,ast.AnnAssign)
              and isinstance(node.target,ast.Name) and node.target.id=="EXAMPLES")
assert set(labels) == set(cases)
(out/"views").mkdir()
for key in labels:
    for cam in ("hd","front","left"):
        name = f"{key}-{cam}.jpg"
        shutil.copyfile(root/"website"/"views"/name,out/"views"/name)
course = json.loads((web / "vision/course_examples.json").read_text(encoding="utf8"))
config = {"studioCourse": course, "studioCases":cases,"studioLabels":labels,"studioRepo":base,
          "studioRevisionName":(root/"studio-version").read_text().strip()}
if "--downloads" in sys.argv:
    from desktop import build, WHEELS
    config["studioInstallers"] = {target:build(target,out) for target in WHEELS}
settings = "Object.assign(window," + json.dumps(config).replace("<",r"\u003c") + ");\n"
(out/"preview.js").write_text(settings+(web/"browser_media.js").read_text()+"\n"+(root/"website/preview.js").read_text(encoding="utf-8"),encoding="utf-8")
tag = '<script src="./source_spacing.js"></script>'
assert studio.count(tag)==1
studio = studio.replace(tag,tag+'\n<script src="./preview.js"></script>')
studio = studio.replace('<title>A3 Live Studio · On this Mac</title>', (web / 'mobile_head.html').read_text())
(out/"index.html").write_text(studio,encoding="utf-8")
for path in out.rglob("*"):
    if path.suffix in (".html",".csv",".json"):
        assert not re.search(r"/Users/|/home/|/tmp/|127\.0\.0\.1|localhost|github_pat_|ghp_",path.read_text(encoding="utf-8")),path
bundle(out,vision=False)
bundle(out)
print("Built Studio with 23 scene presets and four traces:",out / "index.html")
