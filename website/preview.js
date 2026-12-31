window.studioPreview = (() => {
  const id = key => document.getElementById(key);
  const cases = window.studioCases;
  const course = Object.fromEntries((window.studioCourse||[]).map(({spec,group},i)=>
    ['course-'+i,{spec,group,label:spec.preset_task+(group==='Standard'?' · '+spec.profile:'')}]));
  const live = ["DUO","CORNER"];
  const tip = () => document.querySelector(".vp-overlay-bl");
  const stepButton = () => document.querySelector('button[title^="Advance one"]');
  let preset = "DUO", worker, view, modified, loading, lastFrame, nextRender;
  const hasVision = !window.studioWorkerURL || !!window.visionWorkerURL;
  let media,reserve,serial=0,runId=0,previous,arrival=0,duration=0,lastPaint=0,visible=true,panelVisible=true;
  const switches='#modeSeg button,#layoutSeg button,button[onclick*="clearPrefill"],button[onclick*="applyCookiePattern"]';
  function warm(){
    if(!hasVision||window.studioWorkerURL||worker||reserve||!vision||document.hidden)return;
    const w=reserve=new Worker("./vision/bridge.js");
    w.onmessage=({data:x})=>{
      if(x.type==="error"){w.terminate();reserve=null}
      if(x.type==="progress"&&x.text==="Ready"&&!worker)id("cpuPill").textContent="Vision ready";
    };
    w.onerror=()=>{w.terminate();reserve=null};
    w.postMessage({type:"warm"});
  }
  let vision = hasVision, pausing = false;
  function modelForScene(){
    const matches = key=>cases[key].spec.mode===spec.mode && cases[key].spec.source_layout===spec.source_layout;
    const fallback={"2x10:wide":"WIDE20","2x5-sparse:narrow":"SPARSEN","two-boxes:narrow":"DUON"};
    return cases[preset]&&matches(preset)?preset:Object.keys(cases).find(matches)||fallback[spec.mode+":"+spec.source_layout];
  }
  const supported = () => vision ? !!modelForScene() : live.includes(preset) && !modified && appState.hw_speed === 3;
  function controls(status) {
    media?.controls(status);
    const canFit=vision&&status==='design'&&!loading&&!!modelForScene()
    id('webFit').disabled=!canFit;
    const invalid=canFit&&!LayoutConstraints.valid(spec);
    id('reachBanner').classList.toggle('show',invalid);
    if(invalid)id('reachText').textContent='Check tray spacing and arm reach.';
    id('reachBanner').querySelector('button').disabled=!canFit;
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
    appState.live_edit=appState.live_palette=vision&&!loading;
    editorStatus();
    document.querySelector("main .col").inert = false;
    document.querySelectorAll(switches).forEach(b=>b.disabled=false);
    id('polFrozen').disabled=id('polFreedrag').disabled=true;
    id("hwSpeedSeg").inert = !!loading||(!vision&&!!worker);
    id('hwSpeedSeg').title=vision?'Arm motion only · switch during a run':'Quick replay uses 3×';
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
  function dispose(reuse=true) {
    cancelAnimationFrame(nextRender);
    nextRender=0;
    pausing=false;
    media?.clear();
    if(reuse&&worker&&vision){
      reserve=worker;reserve.onmessage=null;reserve.onerror=()=>{reserve?.terminate();reserve=null};
      reserve.postMessage({type:"clear"});
    }else worker?.terminate();
    previous=null;arrival=duration=0;
    if(appState){appState.last_edit=null;appState.edit_pending=false;appState.edit_next_run=false;appState.live_poses=null}
    view?.close();
    view = worker = lastFrame = null;
    loading = false;
    id("vpLoading").style.display = "none";
    id("victoryBanner").classList.remove("show");
  }
  function paint(now) {
    nextRender=0;
    if(!view||!lastFrame||(!visible&&!appState.recording)||review.open)return;
    const alpha=duration&&appState.status==='running'?Math.max(0,Math.min(1,(now-arrival)/duration)):1;
    if(alpha<1)nextRender=requestAnimationFrame(paint);
    // Cap intermediate display frames independently of the physics and RGB worker.
    // Keep ~30 Hz on fast touch devices. Leave more CPU time for slower simulations.
    const interval=view.mobile?(duration<120?30:49):43;
    if(alpha<1&&now-lastPaint<interval)return;
    lastPaint=now;
    view.update(lastFrame,appState.status==="running",previous,alpha);
    window.studioPaints=(window.studioPaints||0)+1;
  }
  let startedAt=0,spent=0;
  function frame(x) {
    if(x.running && !startedAt)startedAt=performance.now();
    const seconds=(spent+(startedAt?performance.now()-startedAt:0))/1000;
    if(x.finished){spent=seconds*1000;startedAt=0}

    const now=performance.now();
    previous=lastFrame;
    duration=previous&&x.running&&x.step===previous.step+1&&x.step>1&&view&&!view.software?
      Math.min(view.mobile?260:125,(now-arrival)*.90):0;
    arrival=now;
    lastFrame=x;
    if(!nextRender) nextRender=requestAnimationFrame(paint);
    const total=x.counts.reduce((a,b)=>a+b,0);
    const status=x.finished?(x.hold>=5?"success":"timeout"):x.running?"running":"paused";
    if(appState.status!==status) controls(status);
    appState.score=total;
    if(x.editor&&!dirtyEditor()&&!appState.edit_pending){
      Object.assign(appState,x.editor,{spec_version:lastSpecVersion,step:x.step,held_in_transit:x.editor.held_slots.length});
      if(applyServerSlots(x.editor)){reserveSlots();refreshCookieEditorUI()}
      if(!view?.mobile||!x.running||panelVisible)drawTabletop2D();
    }
    id("scoreBig").textContent=total+" / "+x.capacity;
    id("scoreBar").style.width=(total*100/x.capacity)+"%";
    id("scoreSub").textContent="Stable "+x.hold+" / 5";
    id("transferSub").textContent=(x.counts.length===2?"Boxes  ":"Columns  ")+(x.counts.length===2?x.counts:x.cols).join(" + ");
    id("stepClockLabel").textContent="Step "+x.step+(x.limit?" / "+x.limit:"")+" · "+(x.step*.05).toFixed(2)+" s";
    const phase=x.finished?status:x.phase===-1?"Checking trays":(PHASE_NAMES[x.phase]||"Packing").replace("_"," ");
    id("phaseName").textContent=phase;
    const index=x.finished?14:x.phase===-1?12:x.phase;
    if(index!==previous?.phase||x.finished||!x.step) {
      for(const el of id("phaseStrip").children)el.className="ph-pill";
      const mark=id("ph_"+index);
      if(mark)mark.classList.add(x.finished?(status==="success"?"done":"stopped"):index===13?"recover":"active");
    }
    if(x.tcp&&previous?.tcp&&appState.hw_speed>1){
      const v=Math.hypot(...x.tcp.map((a,i)=>a-previous.tcp[i]))/.05;
      id('vpTurboBadge').textContent="Arm "+appState.hw_speed+"× · "+v.toFixed(2)+" m/s";
    }
    media.update(x,status,phase);
    id("vpFpsChip").textContent=seconds>0.1?(x.step/20/seconds).toFixed(2)+"× real time":"MuJoCo · "+x.step;
    id("polBig").textContent=x.elapsed<.1?"< 0.1 ms":x.elapsed.toFixed(2)+" ms";
    id("polSub").textContent=x.timing?"Avg "+x.timing[3].toFixed(1)+" · Physics + IK "+x.timing[2].toFixed(1)+" ms":preset;
    if(x.timing){
      window.studioTiming=x.timing;
      id("polBig").textContent=x.timing[1].toFixed(2)+" ms";
      id("polBig").title="Decision only · last step. Camera and physics are averages.";
    }
    if(vision)id("visSub").textContent=x.visionSteps+" image updates"+(x.timing?" · "+x.timing[0].toFixed(1)+" ms/step":"");
    id("forceBig").textContent=x.force.toFixed(2)+" N";
    id("forceBar").style.width=Math.min(100,x.force*10)+"%";
    id("wristGap").textContent=" · "+x.gap.toFixed(1)+" mm";
    if(x.finished&&appState.edit_pending){
      appState.edit_pending=false;appState.edit_next_run=true;editorStatus();
    }
    if(status==="success"){
      id("victoryTitle").textContent="✓ "+total+" cookies packed";
      id("victorySub").textContent=x.step+" steps · "+seconds.toFixed(1)+" s · Stable 5/5";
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
      task=vision ? (reserve||new Worker(window.visionWorkerURL || "./vision/bridge.js")) : window.studioWorkerURL ? new Worker(window.studioWorkerURL) : new Worker("./runtime/worker.js",{type:"module"});
    } catch(error) {
      return showToast(error.message);
    }
    const reused=task===reserve;
    if(vision)reserve=null;
    const run=appState.run_id=++runId;
    worker=task;spent=0;startedAt=0;
    loading=true;
    controls("design");
    id("vpLoading").lastChild.textContent = type==="fit"?"Checking arm reach…":vision?"Starting visual policy and physics…":"Loading browser physics…";
    id("vpLoading").classList.remove("gone");
    id("vpLoading").style.display="flex";
    const fail=message=>{
      if(worker!==task||run!==runId)return;
      dispose(false);controls("design");
      id("vpFpsChip").textContent="Simulation stopped";
      showToast(message || "Check WebGL 2 support or use local Studio.");
    };
    task.onerror=e=>fail(e.message);
    task.onmessage=({data:x})=>{
      if(task!==worker||run!==runId||(x.run&&x.run!==run))return;
      if(x.type==="progress"){
        if(loading)id("vpLoading").lastChild.textContent=x.text;
        return;
      }
      if(x.type==="fit"){
        dispose();
        if(!x.layout||!x.mm&&LayoutConstraints.valid(spec)){
          controls("design");showToast(x.text||"Both columns are reachable.");return;
        }
        spec=x.layout;syncDesignerControlsFromSpec();edited(structuredClone(spec));
        drawTabletop2D();showToast("Adjusted target position · "+x.mm+" mm total");return;
      }
      if(x.type==="materials"){media.material(x.rgba);view?.updateCookies(x.rgba);return}
      if(x.type==="waiting"){
        if(x.serial!=null&&x.serial!==serial)return;
        appState.edit_pending=true;appState.live_poses=x.poses;editorStatus();drawTabletop2D();
        showToast(appState.status==="paused"?"Queued · Resume to clear the gripper":"Queued · Waiting for gripper clearance");return;
      }
      if(x.type==="edited"||x.type==="rejected"||x.type==="removed"){

        if(x.serial!=null&&x.serial!==serial)return;
        if(x.layout){

          spec=x.layout;baseSpec=appState.spec=structuredClone(spec);
          syncDesignerControlsFromSpec();
        }
        appState.edit_pending=false;
        if(x.type==='rejected')showToast(x.text);
        else appState.last_edit={step:x.step};
        editorStatus();refreshCookieEditorUI();drawTabletop2D();return;
      }
      if(x.type==="notice")return showToast(x.text);
      if(x.type==="model"){
        try {
          view=new StudioView(x.geometry);view.fast=appState.fast_view;media.material(x.geometry.geom_rgba);
          if(x.initial){
            view.update(x.initial,true);
            document.querySelector(".vp-overlay-tl").style.display="flex";
            id('vpFpsChip').textContent="Scene ready";
          }
        }catch(err){fail(err.message)}
      }else if(x.type==="frame"){
        if(x.step===0&&loading) {
          loading=false;
          id("vpLoading").style.display="none";
          task.postMessage({type});
        }
        frame(x);
      }else if(x.type==="paused"){if(startedAt)spent+=performance.now()-startedAt;startedAt=0;pausing=false;controls("paused");media.pause();if(!nextRender)nextRender=requestAnimationFrame(paint);id("phaseName").textContent="Paused"}
      else if(x.type==="error")fail(x.message);
    };
    let StudioView;
    import(window.studioViewURL || "./runtime/view.js").then(module=>{
      StudioView=module.StudioView;
      if(task!==worker||run!==runId)return;
      const key=vision?modelForScene():preset;
      const embedded=vision?window.visionBinary?.(key,reused):window.studioBinary?.(key);
      task.postMessage({type:"init",run,key,fit:type==="fit"?structuredClone(spec):null,interactive:true,speed:appState.speed_mode,arm:appState.hw_speed,
          layout:vision&&modified?structuredClone(spec):null,fromCourse:!!course[preset],embedded},Object.values(embedded||{}));
    }).catch(e=>fail(e.message));
  }
  function updateCounts() {
    id("scoreBig").textContent = effectivePrefillCount()+" / "+targetCapacity();
    id("scoreBar").style.width = (100*effectivePrefillCount()/targetCapacity())+"%";
    id("scoreSub").textContent = "Pre-placed";
    id("phaseName").textContent = "Design";for(const el of id("phaseStrip").children)el.className="ph-pill";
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
    clearDesignSlotOverlays();
    const sample=course[key];
    modified=!!sample;
    preset = key;
    window.studioTiming=null;
    if(hasVision&&!live.includes(key))vision=true;
    spec = structuredClone((sample||cases[key]).spec);
    baseSpec = structuredClone(spec);
    localActivatedSlots.clear();
    localClearedPhysTilts.clear();
    appState = {status:"design", policy_mode:"freedrag", hw_speed:sample?3:cases[key].hw_speed,
      speed_mode:appState?.speed_mode || "realtime", source_spacing:true, fast_view:appState?.fast_view??true, spec:baseSpec};
    id("demoExample").value = key;
    const previewKey=sample?(Object.keys(cases).find(k=>cases[k].spec.mode===spec.mode)||'CORNER'):key;
    for (const [node,name] of [["hdViewport","hd"],["frontPip","front"],["leftPip","left"]]) {
      const path = "views/"+previewKey+"-"+name+".jpg";
      id(node).src = window.studioImages?.[path] || path;
      id(node).alt = sample?"Example camera view":key+" · initial view";
    }
    id("vpFpsChip").textContent = sample?"Example view · Start to see layout":key+" · Initial view";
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
    if(inEpisode()&&worker&&vision&&!loading){
      modified=true;baseSpec=appState.spec=snapshot;appState.edit_pending=true;
      worker.postMessage({type:"edit",layout:snapshot,serial:++serial});
      editorStatus();return;
    }
    dispose();
    clearDesignSlotOverlays();
    modified=true;
    if(hasVision)vision=true;
    baseSpec = snapshot;
    appState.spec = snapshot;
    id("vpFpsChip").textContent = "Layout edited · Press Start";
    updateCounts();
    editorStatus();
    controls("design");
  }
  function command(msg) {
    switch (msg.type) {
      case "autofit_reachable":
        if(!vision||loading||worker||appState.status!=="design")return;
        return run("fit");
      case "load_example": return load(msg.key);
      case "reset": {
        abortGestures();flushPendingScene(true);
        const layout=structuredClone(spec),hw=appState.hw_speed,fast=appState.fast_view,custom=modified;
        load(preset);
        if(custom){modified=true;spec=layout;baseSpec=appState.spec=structuredClone(spec);syncDesignerControlsFromSpec()}
        appState.hw_speed=hw;appState.fast_view=fast;
        renderOptions(appState);updateCounts();controls("design");
        if(custom)id('vpFpsChip').textContent='Edited layout · Press Start';
        return;
      }
      case "start": case "step": return run(msg.type);
      case "pause":
        if(!worker || pausing || lastFrame?.finished)return;
        pausing=true;
        id("startBtn").disabled=true;
        id("startBtn").querySelector("span").textContent="Pausing…";
        return worker.postMessage(msg);
      case "set_cookie_color": return edited(structuredClone(spec));
      case "perturb":
        if(!vision||!worker||loading||!inEpisode())return;
        if(msg.kind==='nudge_target'){
          const dest=structuredClone(spec);
          dest.target_x+=(Math.random()-.5)*.012;dest.target_y+=(Math.random()-.5)*.012;
          spec=LayoutConstraints.project(spec,dest,'target_pos');
          syncDesignerControlsFromSpec();
          baseSpec=appState.spec=structuredClone(spec);
          modified=appState.edit_pending=true;
          worker.postMessage({type:'edit',layout:spec,serial:++serial,nudge:true});
          return editorStatus();
        }
        return worker.postMessage(msg);
      case "set_speed": appState.speed_mode = msg.speed; worker?.postMessage({...msg,type:"speed"}); break;
      case "set_options":
        if(typeof msg.fast_view==="boolean"){
          appState.fast_view=msg.fast_view;
          if(view)view.fast=msg.fast_view;
        }
        if(msg.hw_speed!=null&&worker&&!loading&&vision&&!lastFrame?.finished){
          worker.postMessage({type:"arm",arm:msg.hw_speed});
        }
        appState.hw_speed = msg.hw_speed ?? appState.hw_speed;
        if(hasVision && appState.hw_speed!==3)vision=true;
        break;
      case "camera": case "camera_preset": return view?.adjust(msg);
      default: return showToast("Open local Studio for live simulation.");
    }
    renderOptions(appState);
    if(!worker){updateCounts();controls("design")}
  }
  // One finger orbits. Two fingers translate the camera and pinch to zoom.
  function bindTouchOrbit(){
    const box=id("hdViewport"),pts=new Map();
    box.style.touchAction="none";
    const pinch=()=>{
      const [a,b]=[...pts.values()];
      return [(a[0]+b[0])/2,(a[1]+b[1])/2,Math.max(4,Math.hypot(a[0]-b[0],a[1]-b[1]))];
    };
    box.addEventListener("pointerdown",e=>{
      if(!view||e.pointerType!=="touch")return;
      e.stopImmediatePropagation();box.setPointerCapture(e.pointerId);
      pts.set(e.pointerId,[e.clientX,e.clientY]);
    },true);
    box.addEventListener("pointermove",e=>{
      const p=pts.get(e.pointerId);if(!p||!view)return;
      e.stopImmediatePropagation();
      const a=pts.size===2?pinch():null,dx=e.clientX-p[0],dy=e.clientY-p[1];
      pts.set(e.pointerId,[e.clientX,e.clientY]);
      if(a){
        const b=pinch();
        view.adjust({pan_dx:b[0]-a[0],pan_dy:b[1]-a[1],d_dist:a[2]/b[2]-1});
      }else if(pts.size===1)view.adjust({d_az:-dx*.45,d_el:-dy*.35});
    },true);
    for(const k of ["pointerup","pointercancel","lostpointercapture"])box.addEventListener(k,e=>pts.delete(e.pointerId));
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
    if(hasVision){
      for(const group of ['Standard','Expanded','Bonus']){
        const opt=document.createElement('optgroup');
        opt.label='Course layouts · '+group+' · seed 100001';
        for(const [key,item] of Object.entries(course))if(item.group===group)
          opt.append(new Option(item.label,key));
        id('demoExample').append(opt);
      }
    }
    document.title = "A3 Live Studio · Browser";
    const subtitle = document.querySelector(".brand-sub");
    const repoLink = document.createElement("a");
    repoLink.href = window.studioRepo;
    repoLink.target = "_blank";
    repoLink.rel = "noopener noreferrer";
    repoLink.textContent = "GitHub ↗";
    repoLink.title = "View or clone the Studio repository";
    repoLink.style.cssText = "color:var(--accent,#90d9fe);white-space:nowrap;text-underline-offset:2px;padding:5px 0";
    subtitle.replaceChildren(hasVision ? "Local inference · " : "DUO & CORNER · ", repoLink);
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
    for (const b of document.querySelectorAll('#polFrozen,#strictCamChk,#nudgeBtn,[onclick*="perturb"],[onclick*="autofit"]')) {
      b.disabled = true;
      b.title = "Available in local Studio";
    }
    const fit=id("reachBanner").querySelector("button").cloneNode(true);
    fit.id="webFit";fit.disabled=false;
    fit.title="Check both columns and move targets into reach, keeping the angles";
    id("reachBanner").querySelector("button").title=fit.title;
    const resetLayout=document.querySelector('[onclick="resetBoxPoses()"]');
    resetLayout.before(fit);
    if(!hasVision)fit.hidden=true;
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
    const cap=id("speedSeg");
    cap.title="Simulation steps per second. Max runs as fast as this device allows.";
    cap.parentElement.querySelector(".lbl").textContent="Simulation rate cap";
    id("vpLoading").lastChild.textContent = "Loading browser physics…";
    id("polFreedrag").textContent="Browser";
    id("polFreedrag").title=choice.title;
    id("polFreedrag").disabled=true;
    id("cpuPill").textContent="Browser worker";
    bindTouchOrbit();
    media=studioMedia(()=>view,()=>lastFrame);
    id("fastViewChk").parentElement.querySelector("small").textContent="Reduce preview cost while running. Policy cameras stay unchanged." ;
    document.addEventListener("click",e=>{
      const b=e.target.closest(switches);
      if(!b||!inEpisode())return;
      if(b.classList.contains('active')||!confirm('This layout starts a new scene. End the current run?')){
        e.stopImmediatePropagation();e.preventDefault();return;
      }
      dispose();controls("design");clearDesignSlotOverlays();delete appState.prefill_ids;delete appState.tray_markers;delete appState.eef_left;
    },true);
    const jump=(target,label,fn)=>{
      const b=document.createElement('button'); b.className="btn sm web-jump";b.textContent=label;
      b.onclick=fn;target.append(b);
    };
    const panel=id('modeSeg').closest('.card');
    if(window.IntersectionObserver)new IntersectionObserver(([entry])=>{
      panelVisible=entry.isIntersecting;
      if(panelVisible&&appState)drawTabletop2D();
    }).observe(id("tableCanvas"));
    jump(id("nudgeBtn").parentElement,'Scene ↓',()=>panel.scrollIntoView({block:'start'}));
    jump(panel.querySelector('.card-hdr'),'Live ↑',()=>id('hdViewport').scrollIntoView({block:'start'}));
    if(window.IntersectionObserver)new IntersectionObserver(entries=>{
      visible=entries[0].isIntersecting;
      if(visible&&!nextRender)nextRender=requestAnimationFrame(paint);
    },{rootMargin:'120px'}).observe(id('hdViewport').parentElement);
    load(preset);
    if(!navigator.connection?.saveData)setTimeout(warm,200);
  }
  return {init,edited,command};
})();
