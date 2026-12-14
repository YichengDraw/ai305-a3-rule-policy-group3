"""Bundle all executable modules, weights and model assets into one portable HTML."""
import base64
import json


def bundle(site):
    runtime = site/"runtime"
    files = {p.name:base64.b64encode(p.read_bytes()).decode("ascii")
             for p in sorted(runtime.iterdir()) if p.is_file()}
    images = {"views/"+p.name:"data:image/jpeg;base64,"+base64.b64encode(p.read_bytes()).decode("ascii")
              for p in sorted((site/"views").glob("*.jpg"))}
    code = """
(() => {
  const assets = FILES;
  const binary = name=>Uint8Array.from(atob(assets[name]), c=>c.charCodeAt(0));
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
  window.studioImages = IMAGES;
  window.studioNotices = Object.keys(assets).filter(n=>/LICENSE|NOTICES/.test(n)).map(text).join('\\n');
})();
""".replace("FILES",json.dumps(files)).replace("IMAGES",json.dumps(images))
    html = (site/"index.html").read_text(encoding="utf-8")
    for name in ("layout_constraints.js","source_spacing.js","preview.js"):
        src = (site/name).read_text(encoding="utf-8")
        if name == "preview.js":
            src = code+src
        tag = f'<script src="./{name}"></script>'
        assert html.count(tag)==1
        html = html.replace(tag,"<script>"+src.replace("</script",r"<\/script")+"</script>")
    (site/"A3-Studio.html").write_text(html,encoding="utf-8")
