"""Build a relocatable, offline-capable Pages demo from the four mac390 receipts."""
import json
import os
import re
import shutil
from pathlib import Path

root = Path(__file__).resolve().parents[1]
source = root / "evaluation"
out = root / "_site"
repo = os.environ.get("GITHUB_REPOSITORY", "YichengDraw/ai305-a3-rule-policy-v10")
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
html = html.replace("双臂装盒 · 抓取与入盒记录", "双臂装盒实验室 · A3 Studio")
html = html.replace("</style>", (root / "website" / "intro.css").read_text(encoding="utf-8") + "</style>")
html = html.replace("</nav>", f"""</nav>
<header>
 <div><h1>双臂装盒实验室</h1>
 <p>回放四局实测数据，观察夹爪何时合拢、饼干何时入盒。下载 Studio 后，可以在本机拖动盒子，让双臂实时重新规划。</p></div>
 <div class="actions"><a class="download" href="{base}/archive/refs/heads/main.zip">下载本机版 ↓</a><a href="{base}#readme">启动指南 ↗</a></div>
</header>""")
html = html.replace("<h1>夹爪开度与入盒数量</h1>","<h2>夹爪开度与入盒数量</h2>")
html = html.replace('<div class="legend">','<div class="legend"><button id="play">播放曲线</button>')
html = html.replace("function load(i){", "function load(i){\n stopReplay();")
html = html.replace("load(0)\n</script>", (root / "website" / "replay.js").read_text(encoding="utf-8") + "\n</script>")
assert "function stopReplay()" in html and 'id="play"' in html
(out / "index.html").write_text(html, encoding="utf-8")
for path in out.rglob("*"):
    if path.suffix in (".html",".csv",".json"):
        assert not re.search(r"/Users/|/home/|/tmp/|127\.0\.0\.1|localhost|github_pat_|ghp_",path.read_text(encoding="utf-8")),path
print("Built four interactive traces:",out / "index.html")
