// Pages uses the original scene editor. The simulation stays in the Python process.
window.studioPreview = (() => {
  const id = key => document.getElementById(key);
  const cases = window.studioCases;
  let preset = "CORNER";
  function updateCounts() {
    id("scoreBig").textContent = effectivePrefillCount()+" / "+targetCapacity();
    id("scoreBar").style.width = (100*effectivePrefillCount()/targetCapacity())+"%";
    id("scoreSub").textContent = "Pre-placed";
    id("phaseName").textContent = "Design";
  }
  function load(key) {
    cancelPendingScene();
    preset = key;
    spec = structuredClone(cases[key].spec);
    baseSpec = structuredClone(spec);
    localActivatedSlots.clear();
    localClearedPhysTilts.clear();
    appState = {status:"design", policy_mode:"freedrag", hw_speed:cases[key].hw_speed,
      speed_mode:appState?.speed_mode || "realtime", fast_view:true, spec:baseSpec};
    id("demoExample").value = key;
    for (const [node,name] of [["hdViewport","hd"],["frontPip","front"],["leftPip","left"]]) {
      id(node).src = "views/"+key+"-"+name+".jpg";
      id(node).alt = key+" · initial view";
    }
    id("vpFpsChip").textContent = key+" · Initial view";
    syncDesignerControlsFromSpec();
    renderOptions(appState);
    updateCounts();
    editorStatus();
  }
  function save() {
    const layout = {format:"a3-layout-v1",spec,arm:appState.hw_speed,speed:appState.speed_mode};
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([JSON.stringify(layout,null,2)],{type:"application/json"}));
    a.download = "A3-layout.json";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href),10000);
    showToast("Drag A3-layout.json into local Studio, then press Start.");
  }
  function edited(snapshot) {
    baseSpec = snapshot;
    appState.spec = snapshot;
    id("vpFpsChip").textContent = "Edited · original "+preset+" view";
    updateCounts();
    editorStatus();
  }
  function command(msg) {
    switch (msg.type) {
      case "load_example": return load(msg.key);
      case "reset": return load(preset);
      case "start": return save();
      case "set_speed": appState.speed_mode = msg.speed; break;
      case "set_options": appState.hw_speed = msg.hw_speed ?? appState.hw_speed; break;
      case "camera": return;
      default: return showToast("Open local Studio for live simulation.");
    }
    renderOptions(appState);
  }
  function init() {
    loadPresetsList({studio_revision:window.studioRevisionName,official_presets:[],examples:window.studioLabels});
    document.title = "A3 Live Studio · Layout editor";
    document.querySelector(".brand-sub").textContent = "Layout editor · Run in local Studio";
    id("statusPill").textContent = "Preview";
    id("connDot").title = "Offline layout editor";
    id("vpLoading").style.display = "none";
    document.querySelector(".vp-overlay-tr").style.cssText = "top:10px;bottom:auto";
    document.querySelector(".vp-overlay-tl").style.display = "none";
    document.querySelector('button[title^="Advance one"]').disabled = true;
    id("startBtn").querySelector("span").textContent = "Save layout";
    id("startBtn").title = "Save this layout, then drag the JSON into local Studio";
    id("presetSelect").closest("details").hidden = true;
    const run = document.querySelector('a[href="/api/run.json"]');
    run.removeAttribute("href"); run.removeAttribute("download");
    run.textContent = "Save layout"; run.title = id("startBtn").title; run.onclick = save;
    for (const b of document.querySelectorAll('#polFrozen,#strictCamChk,#fastViewChk,#recBtn,#nudgeBtn,#reviewBtn,[onclick*="perturb"],[onclick*="autofit"],[onclick*="step"]')) {
      b.disabled = true;
      b.title = "Available in local Studio";
    }
    const toolbar = document.querySelector(".hdr-group");
    const link = (text,href,primary=false) => {
      const a = document.createElement("a");
      a.className = primary ? "btn primary" : "btn";
      a.textContent = text; a.href = href; a.style.textDecoration = "none"; toolbar.append(a);
    };
    link("Run traces","replay.html");
    if (window.studioInstallers) {
      link("Windows x64 ↓",window.studioInstallers["Windows-x64"],true);
      link("Mac M-series ↓",window.studioInstallers["Mac-Apple-Silicon"],true);
    } else {
      link("Local Studio ↓",window.studioRepo+"/archive/refs/heads/main.zip",true);
    }
    const tip = document.querySelector(".vp-overlay-bl");
    tip.replaceChildren("Save layout → drag JSON into local Studio → Start · ");
    const help = document.createElement("a");
    help.href = window.studioRepo+"#readme"; help.textContent = "Setup"; help.style.color="inherit"; tip.append(help);
    tip.style.cssText = "opacity:1;display:block;pointer-events:auto";
    id("vpTurboBadge").style.display = "none";
    id("hdViewport").style.cursor = "default";
    load(preset);
  }
  return {init,edited,command};
})();
