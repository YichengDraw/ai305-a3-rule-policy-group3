"""Capture the actual Studio start views. Run with the Studio environment as python -m website.capture."""
import base64
import json
import sys
from pathlib import Path

from demo.scene_session import InteractiveCookieSession, CustomSceneSpec
from demo.server import EXAMPLES

root = Path(__file__).resolve().parents[1]
assets = root / "website" / "views"
assets.mkdir(exist_ok=True)
cases = json.loads((root/"cases.json").read_text(encoding="utf-8"))
s = InteractiveCookieSession(640, 480, own_hd_renderer=True, source_spacing=True)
try:
    for key in (sys.argv[1:] or list(EXAMPLES)):
        entry = cases[key]
        s.set_hw_speed(entry["hw_speed"])
        s.apply_scene(CustomSceneSpec(**entry["spec"]), quick_preview=False)
        s._ensure_hd_renderer()
        s._refresh_all_views()
        view = s.build_state_payload(include_images=True,include_hd=True,force_all_images=True)
        for name in ("hd","front","left"):
            buf = base64.b64decode(view[name+"_jpg"])
            assert buf.startswith(b"\xff\xd8")
            (assets/f"{key}-{name}.jpg").write_bytes(buf)
        print(key,flush=True)
finally:
    s.close()
