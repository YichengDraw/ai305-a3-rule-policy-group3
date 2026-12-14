"""Check the downloaded file under file:// with no network or action inference."""

from pathlib import Path
import sys
from playwright.sync_api import sync_playwright

with sync_playwright() as p:
    browser = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
    page = browser.new_page()
    page.context.set_offline(True)
    errors = []
    page.on("pageerror", lambda err: errors.append(str(err)))
    page.on(
        "request",
        lambda r: (
            errors.append(r.url) if r.url.startswith(("http:", "https:", "ws:", "wss:")) else None
        ),
    )
    page.goto(Path(sys.argv[1]).resolve().as_uri(), timeout=120000)
    assert page.locator("#browserEngine").input_value() == "vision"
    assert page.locator("#demoExample option").count() == 24
    info = page.evaluate("""async()=>{
      const {StudioView}=await import(window.studioViewURL);
      const files=window.visionBinary("DUO");
      const engine=new Worker(window.visionWorkerURL);
      let view;
      try {
        return await new Promise((resolve,reject)=>{
          const timer=setTimeout(()=>reject(Error('Offline initialization timed out')),120000);
          engine.onerror=e=>reject(Error(e.message||'Worker failed'));
          engine.onmessage=({data:x})=>{
            try{
              if(x.type==='error') throw Error(x.message);
              if(x.type==='model')view=new StudioView(x.geometry);
              if(x.type==='frame'){
                view.update(x);
                clearTimeout(timer);
                resolve([x.step,x.capacity,x.visionSteps,document.querySelector('#wasmView').width]);
              }
            }catch(e){reject(e)}
          };
          engine.postMessage({type:'init',key:'DUO',arm:3,speed:'realtime',embedded:files},Object.values(files));
        });
      }finally{engine.terminate();view?.close()}
    }""")
    assert info == [0, 10, 0, 800], info
    assert not errors, errors
    page.set_viewport_size({"width": 390, "height": 844})
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
    print(
        sys.platform,
        browser.version,
        "Offline Python runtime, WASM model and first frame loaded. No policy actions executed.",
    )
    browser.close()
