window.studioPreview = (() => {
  const id = key => document.getElementById(key);
  const cases = window.studioCases;
  const live = ["DUO","CORNER"];
  const tip = () => document.querySelector(".vp-overlay-bl");
  const stepButton = () => document.querySelector('button[title^="Advance one"]');
  let preset = "DUO", worker, view, modified, loading, lastFrame, nextRender;
  const hasVision = !window.studioWorkerURL || !!window.visionWorkerURL;
  let vision = hasVision, pausing = false;
  function modelForScene(){
    const matches = key=>cases[key].spec.mode===spec.mode && cases[key].spec.source_layout===spec.source_layout;
    const fallback={"2x10:wide":"WIDE20","2x5-sparse:narrow":"SPARSEN","two-boxes:narrow":"DUON"};
    return matches(preset)?preset:Object.keys(cases).find(matches)||fallback[spec.mode+":"+spec.source_layout];
  }
  const supported = () => vision ? !!modelForScene() : live.includes(preset) && !modified && appState.hw_speed === 3;
  function controls(status) {
    appState.status = status;
    renderRunButton(status);
    const btn = id("startBtn");
    const ready = supported();
    if (!ready || status==="design") btn.querySelector("span").textContent = ready?"Start":"Save layout";
    btn.title = ready?"Space · Run in this browser":"Drag the saved JSON into local Studio to run";
    btn.disabled = !!loading;
    stepButton().disabled = !ready || !!loading || status==="running" || status==="success";
    id("statusPill").className = "pill status-"+status;
    id("statusPill").textContent = loading?"Loading…":!ready?"Editor":status==="design"?(vision?"Vision · "+appState.hw_speed+"×":"Quick · 3×"):status;
    document.querySelector("main .col").inert = !!worker;
    id("hwSpeedSeg").inert = !!worker;
    id("browserEngine").disabled=!!worker;
    id("browserEngine").value=vision?"vision":"quick";
    document.querySelector('[onclick="randomizeCustomChallenge()"]').disabled=!!worker;
    document.querySelector(".vp-overlay-tl").style.display = view?"flex":"none";
    tip().textContent = view?"Drag to orbit · Scroll to zoom · Shift+drag to pan":
      ready&&vision?"Start · Camera-based control · Runs locally in this browser":
      ready?"Press Start · Live physics in this browser · Fixed 3× layout":
      vision?"Save for local Studio · This tray type and width need a different model":
      "Save layout for local Studio · Select DUO or CORNER at 3× to run here";
    tip().style.opacity = view?"":"1";
    for(const b of document.querySelectorAll("#nudgeBtn,#webRemove")){
      b.disabled=!(vision&&worker&&!loading&&["paused","running"].includes(status));
      b.title=b.id==="nudgeBtn"?"Move the target up to 6 mm on each axis":"Remove one free cookie in the source tray";
    }
  }
  function dispose() {
    cancelAnimationFrame(nextRender);
    nextRender=0;
    pausing=false;
    worker?.terminate();
    view?.close();
    view = worker = lastFrame = null;
    loading = false;
    id("vpLoading").style.display = "none";
    id("victoryBanner").classList.remove("show");
  }
  function paint() {
    nextRender=0;
    if(view && lastFrame) view.update(lastFrame,appState.speed_mode==="sprint" && appState.status==="running");
  }
  function frame(x) {
    lastFrame=x;
    if(!nextRender) nextRender=requestAnimationFrame(paint);
    const total=x.counts.reduce((a,b)=>a+b,0);
    const status=x.finished?(x.hold>=5?"success":"timeout"):x.running?"running":"paused";
    if(appState.status!==status) controls(status);
    id("scoreBig").textContent=total+" / "+x.capacity;
    id("scoreBar").style.width=(total*100/x.capacity)+"%";
    id("scoreSub").textContent="Stable "+x.hold+" / 5";
    id("transferSub").textContent=(x.counts.length===2?"Boxes  ":"Columns  ")+(x.counts.length===2?x.counts:x.cols).join(" + ");
    id("stepClockLabel").textContent="Step "+x.step+" · "+(x.step*.05).toFixed(2)+" s";
    id("phaseName").textContent=x.finished?status:status==="running"?"Packing":"Paused";
    id("vpFpsChip").textContent="MuJoCo · "+x.step;
    id("polBig").textContent=x.elapsed<.1?"< 0.1 ms":x.elapsed.toFixed(2)+" ms";
    id("polSub").textContent=(vision?"Vision · ":"Joint feedback · ")+preset;
    if(vision)id("visSub").textContent=x.visionSteps+" image updates";
    id("forceBig").textContent=x.force.toFixed(2)+" N";
    id("forceBar").style.width=Math.min(100,x.force*10)+"%";
    id("wristGap").textContent=" · "+x.gap.toFixed(1)+" mm";
    if(status==="success"){
      id("victoryTitle").textContent="✓ "+total+" cookies packed";
      id("victorySub").textContent=x.step+" steps · Stable for 5 steps";
      id("victoryBanner").classList.add("show");
    }
  }
  function run(type) {
    flushPendingScene(true);
    if(loading)return;
    if(!supported())return type==="start"?save():showToast("Choose DUO or CORNER at 3×");
    if(lastFrame?.finished){dispose();controls("design")}
    if(worker) return worker.postMessage({type});
    let task;
    try {
      task=vision ? new Worker(window.visionWorkerURL || "./vision/bridge.js") : window.studioWorkerURL ? new Worker(window.studioWorkerURL) : new Worker("./runtime/worker.js",{type:"module"});
    } catch(error) {
      return showToast(error.message);
    }
    worker=task;
    loading=true;
    controls("design");
    id("vpLoading").lastChild.textContent = vision?"Starting visual policy and physics…":"Loading browser physics…";
    id("vpLoading").classList.remove("gone");
    id("vpLoading").style.display="flex";
    const fail=message=>{
      if(worker!==task)return;
      dispose();controls("design");
      id("vpFpsChip").textContent="Simulation stopped";
      showToast(message || "Check WebGL 2 support or use local Studio.");
    };
    task.onerror=e=>fail(e.message);
    task.onmessage=({data:x})=>{
      if(task!==worker)return;
      if(x.type==="notice")return showToast(x.text);
      if(x.type==="model"){
        try {view=new StudioView(x.geometry)}catch(err){fail(err.message)}
      }else if(x.type==="frame"){
        if(x.step===0) {
          loading=false;
          id("vpLoading").style.display="none";
          task.postMessage({type});
        }
        frame(x);
        if(x.running && x.credit!=null && !pausing)task.postMessage({type:"next",credit:x.credit});
      }else if(x.type==="paused"){pausing=false;controls("paused");if(!nextRender)nextRender=requestAnimationFrame(paint);id("phaseName").textContent="Paused"}
      else if(x.type==="error")fail(x.message);
    };
    let StudioView;
    import(window.studioViewURL || "./runtime/view.js").then(module=>{
      StudioView=module.StudioView;
      if(task!==worker)return;
      const key=vision?modelForScene():preset;
      const embedded=vision?window.visionBinary?.(key):window.studioBinary?.(key);
      task.postMessage({type:"init",key,interactive:true,speed:appState.speed_mode,arm:appState.hw_speed,
          layout:vision&&modified?structuredClone(spec):null,embedded},Object.values(embedded||{}));
    }).catch(e=>fail(e.message));
  }
  function updateCounts() {
    id("scoreBig").textContent = effectivePrefillCount()+" / "+targetCapacity();
    id("scoreBar").style.width = (100*effectivePrefillCount()/targetCapacity())+"%";
    id("scoreSub").textContent = "Pre-placed";
    id("phaseName").textContent = "Design";
    id("polBig").textContent = "—";
    id("polSub").textContent = supported()?(vision?"Vision · ":"Joint feedback · ")+preset:"Local Studio";
    id("visBig").textContent = supported()?(vision?"Local RGB":"Preset policy"):"Editor";
    id("visSub").textContent = supported()?(vision?"mac390 port":"3×"):"Save to run";
    id("wristGap").textContent = id("transferSub").textContent = "";
    id("forceBig").textContent = "0.00 N";
    id("forceBar").style.width = "0%";
    id("stepClockLabel").textContent = "Step 0";
  }
  function load(key) {
    cancelPendingScene();
    dispose();
    modified=false;
    preset = key;
    if(hasVision&&!live.includes(key))vision=true;
    spec = structuredClone(cases[key].spec);
    baseSpec = structuredClone(spec);
    localActivatedSlots.clear();
    localClearedPhysTilts.clear();
    appState = {status:"design", policy_mode:"freedrag", hw_speed:cases[key].hw_speed,
      speed_mode:appState?.speed_mode || "realtime", source_spacing:true, fast_view:true, spec:baseSpec};
    id("demoExample").value = key;
    for (const [node,name] of [["hdViewport","hd"],["frontPip","front"],["leftPip","left"]]) {
      const path = "views/"+key+"-"+name+".jpg";
      id(node).src = window.studioImages?.[path] || path;
      id(node).alt = key+" · initial view";
    }
    id("vpFpsChip").textContent = key+" · Initial view";
    syncDesignerControlsFromSpec();
    renderOptions(appState);
    updateCounts();
    editorStatus();
    controls("design");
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
    dispose();
    modified=true;
    if(hasVision)vision=true;
    baseSpec = snapshot;
    appState.spec = snapshot;
    id("vpFpsChip").textContent = "Edited · original "+preset+" view";
    updateCounts();
    editorStatus();
    controls("design");
  }
  function command(msg) {
    switch (msg.type) {
      case "load_example": return load(msg.key);
      case "reset": return load(preset);
      case "start": case "step": return run(msg.type);
      case "pause":
        if(!worker || pausing || lastFrame?.finished)return;
        pausing=true;
        id("startBtn").disabled=true;
        id("startBtn").querySelector("span").textContent="Pausing…";
        return worker.postMessage(msg);
      case "perturb": if(vision&&worker)return worker.postMessage(msg);return;
      case "set_speed": appState.speed_mode = msg.speed; worker?.postMessage({...msg,type:"speed"}); break;
      case "set_options":
        appState.hw_speed = msg.hw_speed ?? appState.hw_speed;
        if(hasVision && appState.hw_speed!==3)vision=true;
        break;
      case "camera": case "camera_preset": return view?.adjust(msg);
      default: return showToast("Open local Studio for live simulation.");
    }
    renderOptions(appState);
    if(!worker){updateCounts();controls("design")}
  }
  function init() {
    if(location.protocol==="file:" && !window.studioWorkerURL){
      location.replace("./A3-Studio.html");return;
    }
    const examples={DUO:"Two boxes · 3×", CORNER:"Corner · 3×"};
    for(const [key,label] of Object.entries(window.studioLabels)){
      if(!live.includes(key))examples[key]=label;
    }
    loadPresetsList({studio_revision:window.studioRevisionName,official_presets:[],examples});
    document.title = "A3 Live Studio · Browser";
    document.querySelector(".brand-sub").textContent = hasVision?"Browser · Local inference":"Browser · DUO & CORNER live";
    const choice=document.createElement("select");
    choice.id="browserEngine";
    choice.title="Vision runs the camera-based Python policy. Quick uses a controller fitted to DUO or CORNER at 3×.";
    choice.setAttribute("aria-label","Browser policy");
    if(hasVision)choice.add(new Option("Vision β","vision"));
    choice.add(new Option("Quick · 3×","quick"));
    choice.onchange=()=>{
      vision=choice.value==="vision";
      if(!vision&&(!live.includes(preset)||modified||appState.hw_speed!==3)){
        choice.value="vision";vision=true;
        return showToast("Quick needs an unchanged DUO or CORNER at 3×. Your edits are preserved.");
      }
      controls("design");updateCounts();
    };
    id("examplesRow").after(choice);
    id("studioRevision").textContent = "Web";
    id("connDot").title = "Local browser simulation";
    id("vpLoading").style.display = "none";
    document.querySelector(".vp-overlay-tr").style.cssText = "top:10px;bottom:auto";
    document.querySelector(".vp-overlay-tl").style.display = "none";
    document.querySelector('button[title^="Advance one"]').disabled = true;
    id("startBtn").querySelector("span").textContent = "Save layout";
    id("startBtn").title = "Save this layout, then drag the JSON into local Studio";
    id("presetSelect").closest("details").hidden = true;
    const run = document.querySelector('a[href="/api/run.json"]');
    run.id="saveBrowserLayout";run.removeAttribute("href"); run.removeAttribute("download");
    run.textContent = "Save layout"; run.title = id("startBtn").title; run.onclick = save;
    for (const b of document.querySelectorAll('#polFrozen,#strictCamChk,#fastViewChk,#recBtn,#nudgeBtn,#reviewBtn,[onclick*="perturb"],[onclick*="autofit"]')) {
      b.disabled = true;
      b.title = "Available in local Studio";
    }
    const toolbar = document.querySelector(".hdr-group");
    const link = (text,href,primary=false) => {
      const a = document.createElement("a");
      a.className = primary ? "btn primary" : "btn";
      a.textContent = text; a.href = href; a.style.textDecoration = "none"; toolbar.append(a);
    };
    if (!window.studioWorkerURL) {
      link("Run traces","replay.html");
      link("Offline HTML ↓","A3-Studio.html");
      toolbar.lastChild.download="A3-Studio.html";
    }
    if (!window.studioWorkerURL && window.studioInstallers) {
      link("Windows x64 ↓",window.studioInstallers["Windows-x64"],true);
      link("Mac M-series ↓",window.studioInstallers["Mac-Apple-Silicon"],true);
    } else {
      link("Local Studio ↓",window.studioRepo+"/archive/refs/heads/main.zip",true);
    }
    if(window.studioNotices){
      link("Licenses",URL.createObjectURL(new Blob([window.studioNotices],{type:"text/plain"})));
      toolbar.lastChild.target="_blank";
    }
    const remove=document.querySelector('[onclick*="remove_cookie"]');
    remove.removeAttribute("onclick");
    remove.id="webRemove";
    remove.onclick=()=>command({type:"perturb",kind:"remove_cookie"});
    document.querySelector("#speedSeg").title="Requested simulation rate. Both Max and Sprint run uncapped in the browser.";
    id("vpLoading").lastChild.textContent = "Loading browser physics…";
    id("polFreedrag").textContent="Browser";
    id("polFreedrag").title=choice.title;
    id("polFreedrag").disabled=true;
    id("cpuPill").textContent="Browser worker";
    id("vpTurboBadge").style.display = "none";
    load(preset);
  }
  return {init,edited,command};
})();
