"""Bundle all executable modules, weights and model assets into one portable HTML."""

import base64
import json
from pathlib import Path


def bundle(site, vision=True):
    runtime = site / "runtime"
    files = {
        p.name: base64.b64encode(p.read_bytes()).decode("ascii")
        for p in sorted(runtime.iterdir())
        if p.is_file()
    }
    if vision:
        for path in sorted((site / "vision").rglob("*")):
            if path.is_file():
                files[path.name] = base64.b64encode(path.read_bytes()).decode("ascii")
        files["portable.js"] = base64.b64encode(
            (Path(__file__).parent / "vision" / "portable.js").read_bytes()
        ).decode("ascii")
    images = {
        "views/" + p.name: "data:image/jpeg;base64," + base64.b64encode(p.read_bytes()).decode("ascii")
        for p in sorted((site / "views").glob("*.jpg"))
    }
    code = """
(() => {
  const assets = FILES;
  function binary(name){
    if(Uint8Array.fromBase64)return Uint8Array.fromBase64(assets[name]);
    const s=atob(assets[name]),a=new Uint8Array(s.length);
    for(let i=0;i<s.length;i++)a[i]=s.charCodeAt(0);
    return a;
  }
  const text = name=>new TextDecoder().decode(binary(name));
  const module = source=>URL.createObjectURL(new Blob([source],{type:'text/javascript'}));
  const core = module(text('three.core.min.js'));
  const three = module(text('three.module.min.js').replaceAll('./three.core.min.js',core));
  window.studioViewURL = module(text('view.js').replaceAll('./three.module.min.js',three));
  const engine = text('mujoco.js').replace('export default loadMujoco;', 'const init = loadMujoco;');
  const src = text('worker.js').replace(/^import .*$/gm,'');
  // Chromium blocks module workers from an opaque file origin. Use a self-contained classic worker.
  const worker = [engine,text('policy.js'),text('score.js'),src].join('\\n');
  window.studioWorkerURL = module(worker.replaceAll('import.meta.url','self.location.href').replace(/^export /gm,''));
  window.studioBinary = key => Object.fromEntries(['mujoco.wasm',key+'.mjb',key+'.state',key+'.rbf'].map(name=>[name,binary(name).buffer]));
  if(assets['bridge.js']){
    // Classic workers opened from file: cannot import a blob URL made by their parent.
    const dataUrl=base64=>'data:text/javascript;base64,'+base64;
    const toBase64=js=>btoa(unescape(encodeURIComponent(js)));
    const offCore=dataUrl(assets['three.core.min.js']);
    const offThree=dataUrl(toBase64(text('three.module.min.js').replaceAll('./three.core.min.js',offCore)));
    const modules={'view.js':dataUrl(toBase64(text('view.js').replace('./three.module.min.js',offThree)))};
    for(const name of ['mujoco.js','score.js','scene.js'])modules[name]=dataUrl(assets[name]);
    const bridge=text('bridge.js')
      .replace("importScripts('./pyodide.js')","")
      .replace("new URL('./',location.href).href","offlineRoot")
      .replace("engine.default()","engine.default({wasmBinary:self.resources['mujoco.wasm'],locateFile:s=>s})")
      .replaceAll(/import\\((?:root\\+)?'(.+?\\.js)'\\)/g,(_,name)=>"import('"+modules[name.split('/').pop()]+"')")
      .replace("await boot(msg).catch(fail)","self.resources=Object.assign(self.resources||{},msg.embedded);await boot(msg).catch(fail)");
    window.visionWorkerURL=module([text('pyodide.js'),text('pyodide.asm.js'),text('portable.js'),bridge].join('\\n'));
    const shared=Object.keys(assets).filter(n=>n.endsWith('.whl')||n.endsWith('.zip')||n.endsWith('.wasm')||n==='pyodide-lock.json');
    window.visionBinary=(key,warm)=>{
      const base=(key==='DUON'||window.studioCases[key]?.spec.mode.startsWith('two-boxes'))?'DUO':'CORNER';
      return Object.fromEntries([...(warm?[]:shared),key+'.bin',base+'.mjb'].map(n=>[n,binary(n).buffer]));
    };
  }
  window.studioImages = IMAGES;
  window.studioNotices = Object.keys(assets).filter(n=>/LICENSE|NOTICES/.test(n)).map(text).join('\\n');
})();
""".replace("FILES", json.dumps(files)).replace("IMAGES", json.dumps(images))
    html = (site / "index.html").read_text(encoding="utf-8")
    for name in ("layout_constraints.js", "source_spacing.js", "preview.js"):
        src = (site / name).read_text(encoding="utf-8")
        if name == "preview.js":
            src = code + src
        tag = f'<script src="./{name}"></script>'
        assert html.count(tag) == 1
        html = html.replace(tag, "<script>" + src.replace("</script", r"<\/script") + "</script>")
    (site / ("A3-Studio.html" if vision else "A3-Studio-Lite.html")).write_text(html, encoding="utf-8")
