"""Reproduce browser-only control and observation comparisons on the built site.

Run as python -m website.vision.check DUO CORNER or add --records <capture root>
to feed native public observations to the browser policy. No RPC inference endpoint.
"""

import argparse
import io
import json
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading
from zipfile import ZipFile

from playwright.sync_api import sync_playwright

root = Path(__file__).resolve().parents[2]


class LocalFiles(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path == "/records.zip" and self.server.records is not None:
            self.send_response(200)
            self.send_header("Content-Type", "application/zip")
            self.end_headers()
            self.wfile.write(self.server.records)
        else:
            super().do_GET()


def records_archive(folder, keys):
    buf = io.BytesIO()
    with ZipFile(buf, "w") as archive:
        for key in keys:
            current = folder / key
            for name in [current / "sequence.json", *current.glob("*.npz")]:
                archive.write(name, Path("records") / key / name.name)
    return buf.getvalue()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("keys", nargs="+")
    parser.add_argument("--records", type=Path, help="Native sequences, for open-loop comparison only")
    parser.add_argument("--steps", type=int, help="Limit for smoke testing")
    parser.add_argument(
        "--move", action="store_true", help="Translate target 5 mm in x and turn it 5 degrees"
    )
    parser.add_argument("--arm", type=int, choices=(1, 2, 3, 5, 10), default=3)
    args = parser.parse_args()
    if not all(k.isascii() and k.isalnum() for k in args.keys):
        parser.error("Expected scene keys")
    if args.records and args.move:
        parser.error("Record comparison uses the exact saved inputs")
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(LocalFiles, directory=str(root / "_site")))
    server.records = records_archive(args.records, args.keys) if args.records else None
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
            page = browser.new_page()
            page.goto(f"http://127.0.0.1:{server.server_port}/")
            if args.records:
                page.add_script_tag(url="./vision/pyodide.js")
                page.evaluate("""async()=>{
                  window.py=await loadPyodide({indexURL:new URL('./vision/',location.href).href})
                  await py.loadPackage(['numpy','opencv-python'])
                  for(const path of ['./vision/mac390-port.zip','./records.zip']){
                    const raw=await (await fetch(path)).arrayBuffer()
                    py.unpackArchive(new Uint8Array(raw),'zip')
                  }
                  py.runPython('import parity, json')
                }""")
            for key in args.keys:
                if args.records:
                    result = page.evaluate(
                        """({key,limit})=>JSON.parse(py.runPython(
                      "json.dumps(parity.compare('records/"+key+"',"+(limit||'None')+"))"))
                    """,
                        dict(key=key, limit=args.steps),
                    )
                else:
                    result = page.evaluate(
                        """async({key,move,limit,arm})=>{
                      const worker=new Worker('./vision/bridge.js')
                      try{
                        const spec=structuredClone(window.studioCases[key].spec)
                        if(move){spec.target_x+=.005;spec.target_yaw_deg+=5}
                        return await new Promise((resolve,reject)=>{
                          worker.onerror=e=>reject(Error(e.message))
                          worker.onmessage=({data:x})=>{
                            if(x.type==='error'){reject(Error(x.message));return}
                            if(x.type!=='frame')return
                            if(!x.step)worker.postMessage({type:'start'})
                            if(x.finished||x.step===limit)resolve({steps:x.step,counts:x.counts,
                              capacity:x.capacity,hold:x.hold,vision:x.visionSteps,finished:x.finished})
                          }
                          worker.postMessage({type:'init',key,arm,speed:'max',layout:move?spec:null})
                        })
                      }finally{worker.terminate()}
                    }""",
                        dict(key=key, move=args.move, limit=args.steps, arm=args.arm),
                    )
                print(json.dumps({"key": key, **result}), flush=True)
            browser.close()
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
