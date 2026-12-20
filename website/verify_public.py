"""Check the actual public URL with no credentials after deployment."""

import json
import sys
import time
from urllib.request import urlopen
from urllib.error import URLError
from pathlib import Path

url = sys.argv[1].rstrip("/") + "/"


def fetch(path, limit=0):
    with urlopen(url + path, timeout=30) as response:
        return response.read(limit) if limit else response.read()


for attempt in range(6):
    try:
        home = fetch("")
        assert b'src="./preview.js"' in home and b"A3 Live Studio" in home
        assert b"phone.html" not in home and b"studio-layout" in home
        data = json.JSONDecoder().raw_decode(
            fetch("preview.js").decode().split("Object.assign(window,", 1)[1]
        )[0]
        assert (
            data["studioRevisionName"]
            == (Path(__file__).resolve().parents[1] / "studio-version").read_text().strip()
        )
        assert len(data["studioInstallers"]) == 2
        for name in data["studioInstallers"].values():
            assert fetch(name, 4) == b"PK\x03\x04"
        assert fetch("views/DUO-hd.jpg", 2) == b"\xff\xd8"
        assert fetch("runtime/mujoco.wasm", 4) == b"\0asm"
        assert b"<!doctype html" in fetch("A3-Studio.html", 100).lower()
        for name in ("DUO", "CORNER"):
            assert fetch("runtime/" + name + ".mjb", 4)
            assert fetch("runtime/" + name + ".rbf", 4)
        assert fetch("vision/pyodide.asm.wasm", 4) == b"\0asm"
        assert fetch("vision/mac390-port.zip", 4) == b"PK\x03\x04"
        assert fetch("vision/scenes/E04.bin", 2) == b"\x1f\x8b"
        assert b"const shots=" in fetch("replay.html")
        print("Live Studio verified:", url)
        break
    except (URLError, TimeoutError, AssertionError, IndexError, ValueError, KeyError):
        if attempt == 5:
            raise
        time.sleep(10)
