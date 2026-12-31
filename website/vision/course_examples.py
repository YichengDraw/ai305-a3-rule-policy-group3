"""Export editable examples for the web designer from the course-v1 reset API.

Run from the repository root with the native Studio dependencies available.
This exports only the layout. Exact seeded evaluations use the course runner.
"""
import json
from pathlib import Path

from demo.scene_session import InteractiveCookieSession, OFFICIAL_PRESETS


def main():
    session = InteractiveCookieSession(0, 0, own_hd_renderer=False, defer_design_cameras=True)
    layouts = []
    try:
        for item in OFFICIAL_PRESETS:
            for profile in item["profiles"]:
                session.load_official_preset(item["task"], profile, 100001)
                layout = session.spec.to_dict()
                layout["kind"] = "custom"
                layouts.append({"group": item["group"], "spec": layout})
                print(item["task"], profile, layout["source_layout"], sum(map(sum, layout["source_mask"])))
    finally:
        session.close()
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(layouts, separators=(",", ":")) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
