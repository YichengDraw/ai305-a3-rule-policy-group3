"""Exercise either a static Studio URL or the portable file using Chromium and software rendering."""

import argparse
import time
from pathlib import Path
from urllib.parse import urlparse

from playwright.sync_api import sync_playwright


def exercise(page, key, expected_step, engine, sprint):
    page.select_option("#demoExample", key)
    page.select_option("#browserEngine", engine)
    assert page.locator("#hwSpeedSeg button").all_text_contents() == ["1×", "2×", "3×"]
    if sprint and page.get_attribute("#sprintToggle","aria-pressed")!="true":
        page.click("#sprintToggle")
    if sprint:
        assert page.get_attribute("#sprintToggle","aria-pressed")=="true"
    page.click("#startBtn")
    def wait(status):
        try:
            page.wait_for_function(
                "state => document.getElementById('statusPill').textContent === state",
                arg=status, timeout=650000 if status=="success" else 120000,
            )
        finally:
            print(key, status, page.evaluate("""['statusPill','startBtn','stepClockLabel','scoreBig']
                .map(id=>document.getElementById(id).textContent.trim())"""),flush=True)
    wait("running")
    page.locator('#startBtn[data-k="pause"]').click()
    wait("paused")
    page.wait_for_function("document.getElementById('wasmView').width===800")
    page.locator(".pip-card").first.click()
    page.wait_for_function("document.getElementById('cameraDetailImage').naturalWidth===260")
    page.keyboard.press("Escape")
    page.click("[data-cam=top]")
    step = page.locator("#stepClockLabel").inner_text()
    page.click('button[title^="Advance one"]')
    page.wait_for_function("s => document.getElementById('stepClockLabel').textContent !== s", arg=step)
    assert int(page.locator("#stepClockLabel").inner_text().split()[1]) == int(step.split()[1]) + 1
    page.click("[data-cam=overview]")
    page.click("#startBtn")
    resume=time.monotonic()
    wait("success")
    page.wait_for_function("document.getElementById('wasmView').width===800")
    assert page.locator("#scoreBig").inner_text() == "10 / 10"
    assert page.locator("#scoreSub").inner_text() == "Stable 5 / 5"
    if engine == "quick":
        assert page.locator("#stepClockLabel").inner_text().startswith(f"Step {expected_step} ")
    else:
        assert int(page.locator("#visSub").inner_text().split()[0]) > 0
    print(
        key, round(time.monotonic()-resume,2), "seconds after resume",
        page.locator("#stepClockLabel").inner_text(),
        page.locator("#transferSub").inner_text(),
        flush=True,
    )
    page.click("#victoryRunBtn")
    wait("running")
    page.select_option("#demoExample", "BERRY")
    assert not page.locator("#wasmView").count()
    assert page.locator("#startBtn").inner_text() in ["Start", "Save layout"]
    with page.expect_download() as event:
        page.evaluate("document.querySelector('#saveBrowserLayout').click()")
    assert event.value.suggested_filename == "A3-layout.json"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "url",
        nargs="?",
        default=(Path(__file__).resolve().parents[1] / "_site/A3-Studio.html").as_uri(),
    )
    parser.add_argument("--engine", choices=["vision", "quick"], default="vision")
    parser.add_argument("--case", choices=["DUO", "CORNER"])
    parser.add_argument("--sprint", action="store_true")
    parser.add_argument("--portable", type=Path)
    args = parser.parse_args()
    if args.portable:
        args.url = args.portable.resolve().as_uri()
    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
        page = browser.new_page(viewport=dict(width=1440, height=960))
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("websocket", lambda ws: errors.append(ws.url))

        def check(request):
            url = urlparse(request.url)
            if url.scheme in ("http", "https") and (
                url.netloc != urlparse(args.url).netloc or "/api/" in url.path
            ):
                errors.append(request.url)

        page.on("request", check)
        if args.url.startswith("file:"):
            page.context.set_offline(True)
        page.goto(args.url)
        for key, step in [("DUO", 239), ("CORNER", 362)]:
            if not args.case or args.case == key:
                exercise(page, key, step, args.engine, args.sprint)
        page.set_viewport_size(dict(width=390, height=844))
        page.select_option("#demoExample", "DUO")
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    main()
