// One dedicated worker owns the Python policy, both arm controllers and MuJoCo.
let mj,m,d,work,py,buf3,buf4,meta,speed,ik,score,renderer,steps=0,hold=0
let running=false,finished=false,timer,rate='realtime',visionSteps=0
const bytes=async url=>{
  const r=await fetch(url)
  if(!r.ok)throw new Error(url+' HTTP '+r.status)
  return new Uint8Array(await r.arrayBuffer())
}
const clip=(v,a,b)=>Math.max(a,Math.min(v,b))
function quat(data,id){
  mj.mju_mat2Quat(buf4,Array.from(data.site_xmat.subarray(id*9,id*9+9)))
  return Array.from(buf4.GetView())
}
function armValues(v,velocity=false){
  return [0,9].flatMap(i=>[...v.subarray(i,i+7),(velocity?0:1)-(v[i+7]+v[i+8])/.085])
}
self.bridge={
  observation(){
    const s=d.sensordata,a=d.actuator_force
    const pose=[1,6].flatMap(i=>[...d.site_xpos.subarray(i*3,i*3+3),...quat(d,i)])
    return new Float64Array([...armValues(d.qpos),...armValues(d.qvel,true),...pose,
      ...s.subarray(0,6),...s.subarray(8,14),s[6],s[7],s[14],s[15],a[14]+a[15],a[16]+a[17],d.time])
  },
  residual(...q){
    const {site,adr,pos,orientation,weight,initial}=ik
    work.qpos.set(q,adr)
    mj.mj_kinematics(m,work)
    mj.mju_subQuat(buf3,orientation,quat(work,site))
    const offset=site*3
    return new Float64Array([...pos.map((v,i)=>work.site_xpos[offset+i]-v),
      ...Array.from(buf3.GetView(),v=>weight*v),...q.map((v,i)=>.001*(v-initial[i]))])
  }
}
function arrayResult(result){
  try{return new Float64Array(result.toJs())}finally{result.destroy()}
}
function controls(u){
  if(u.length!==14||!u.every(x=>Math.abs(x)<=1))throw Error('Invalid Cartesian command')
  const ctrl=d.ctrl.slice(),out=ctrl.slice()
  work.qpos.set(d.qpos)
  work.qvel.set(d.qvel)
  work.qpos.set(ctrl.subarray(0,7),0)
  work.qpos.set(ctrl.subarray(7,14),9)
  mj.mj_kinematics(m,work)
  for(let arm=0;arm<2;arm++){
    const i=arm*7,adr=arm*9,site=arm?6:1
    const a=u.subarray(i,i+7)
    if(a.subarray(0,6).some(x=>x!==0)){
      const initial=ctrl.slice(i,i+7)
      const pos=Array.from(work.site_xpos.subarray(3*site,3*site+3),(v,k)=>v+a[k]*(.025*speed))
      let orientation=quat(work,site)
      const rotate=a.subarray(3,6).some(x=>Math.abs(x)>1e-4)
      if(rotate){
        buf4.GetView().set(orientation)
        mj.mju_quatIntegrate(buf4,Array.from(a.subarray(3,6)),.1*speed)
        orientation=Array.from(buf4.GetView())
      }
      ik={site,adr,pos,orientation,weight:rotate?.12:.03,initial}
      const bounds=m.jnt_range.slice(adr*2,adr*2+14)
      out.set(arrayResult(solve(initial,bounds)),i)
    }
    const travel=.0425, j=14+2*arm
    const open=1-ctrl[j]/travel, step=Math.min(.18,.08*(1+.35*(speed-1)))
    out[j]=out[j+1]=(1-clip((a[6]+1)/2,open-step,open+step))*travel
  }
  // Studio constructs the custom environment with joint_position limits even for 14-D deltas.
  for(let i=0;i<14;i++)out[i]=clip(out[i],ctrl[i]-.05*speed,ctrl[i]+.05*speed)
  if(!out.every(Number.isFinite))throw Error('Invalid joint target')
  return out
}
let solve,act,wants,setArm,editLive,policyReady,engineReady
// Reset can arrive while the modules are still loading. Serialize scene changes
// and tag replies so the next run never consumes a late model or start frame.
let lifecycle=Promise.resolve(), activeRun=0, latestRun=0
function sendUI(data,transfer=[]){postMessage({...data,run:activeRun},transfer)}
const progress=text=>sendUI({type:'progress',text})
function warm(){
  if(!policyReady){
    const root='../runtime/'
    progress('Loading vision and physics…')
    engineReady=import(root+'mujoco.js').then(engine=>engine.default())
    policyReady=loadPolicy()
  }
  return Promise.all([engineReady,policyReady])
}
async function loadPolicy(){
  importScripts('./pyodide.js')
  const archive=bytes('mac390-port.zip')
  const packages=['numpy','opencv-python','scipy']
  py=await loadPyodide({indexURL:new URL('./',location.href).href,packages})
  progress('Preparing the controller…')
  await py.loadPackage(packages)
  py.unpackArchive(await archive,'zip')
  py.runPython('from runner import start,act,solve,wants_images,edit_phase,observe_edit,set_arm,space_inventory,check_pose,scene_settings,source_offsets')
  spaceInventory=py.globals.get('space_inventory')
  solve=py.globals.get('solve')
  setArm=py.globals.get('set_arm')
  act=py.globals.get('act')
  wants=py.globals.get('wants_images')
  editPhase=py.globals.get('edit_phase')
  observeEdit=py.globals.get('observe_edit')
}
async function loadModel(key,root){
  const scene=await import('./scene.js')
  editLive=scene.editLive
  const data=await scene.loadScene(key,root,bytes)
  mj=await engineReady
  const vfs=new mj.MjVFS()
  meta=data.meta
  // Interactive custom Studio sessions have a longer budget than the frozen test cases.
  if(interactive)meta.limit=['2x10','2x10-sparse'].includes(meta.mode)?12000:6000
  vfs.addBuffer('scene.mjb',data.binary)
  m=mj.MjModel.from_binary_path('scene.mjb',vfs)
  vfs.delete()
  d=new mj.MjData(m)
  work=new mj.MjData(m)
  buf3=new mj.DoubleBuffer(3)
  buf4=new mj.DoubleBuffer(4)
  for(const field of ['qpos','qvel','ctrl','mocap_pos','mocap_quat','qacc_warmstart']){
    if(meta[field].length)d[field].set(meta[field].flat())
  }
  mj.mj_forward(m,d)
  score=(await import(root+'score.js')).score
}
function advance(command){
  d.ctrl.set(controls(command))
  for(let i=0;i<50;i++){
    mj.mj_step(m,d)
    const q=d.qpos,v=d.qvel
    for(let j=0;j<q.length;j++)if(!Number.isFinite(q[j]))throw Error('Non-finite position')
    for(let j=0;j<v.length;j++)if(!(Math.abs(v[j])<=1000))throw Error('Simulation stopped at velocity limit')
    for(const j of meta._robot_dof_ids)if(Math.abs(v[j])>40)throw Error('Robot velocity limit')
  }
  mj.mj_forward(m,d)
  steps++
}
function geometry(){
  const g={color_geoms:meta.color_geoms,light:meta.light}
  for(const name of ['geom_type','geom_group','geom_size','geom_dataid','geom_rgba','geom_matid','geom_bodyid','mat_rgba','mesh_face','mesh_vert','mesh_vertadr','mesh_vertnum','mesh_faceadr','mesh_facenum','cam_fovy'])g[name]=m[name].slice()
  return g
}
// Display data only, never forwarded to the Python policy.
function editorView(){
  const occupied=[],held=[],empty=[],tilts={},markers={target:[],spare:[]}
  const xyz=d.xpos,mat=d.xmat,s=meta.spec
  const half=s.source_layout==='narrow'?.101:.11
  for(const [i,b] of meta._cookie_bodies.entries()){
    if(!meta._active[i]){empty.push(i);continue}
    const x=xyz[3*b],y=xyz[3*b+1],z=xyz[3*b+2]
    if(Math.abs(x-s.source_x)<half&&Math.abs(y-s.source_y)<.097&&Math.abs(z-meta.reset_z)<.015){
      const up=Math.abs(mat[9*b+8])
      if(up<.94)tilts[Math.floor(i/20)+','+i%20]=up<.45?'fallen':'mild'
      continue
    }
    let packed=false
    for(const [id,k] of [[meta._target_bin_body,'target'],[meta._spare_body,'spare']]){
      if(id==null||Math.abs(z-xyz[3*id+2]-.02)>.025)continue
      const u=x-xyz[3*id],v=y-xyz[3*id+1],c=mat[9*id],t=mat[9*id+3]
      const a=c*u+t*v,h=c*v-t*u
      if(Math.abs(a)<meta.TARGET_INNER_HALF_SIZE[0]+.003&&Math.abs(h)<meta.TARGET_INNER_HALF_SIZE[1]+.003){
        markers[k].push([a,h,meta.prefilled.includes(i)]);packed=true;break
      }
    }
    if(!packed&&z>meta.reset_z+.014)held.push(i)
    else occupied.push(i)
  }
  return {locked_slots:occupied,held_slots:held,inactive_slots:empty,physical_tilts:tilts,
    prefill_ids:meta.prefilled,tray_markers:markers,eef_left:[d.site_xpos[3],d.site_xpos[4]]}
}
let cameraMs=0,physicsMs=0,policyMs=0,decision=0
function emit(elapsed=0,advanced=true){
  const state=score(meta,m,d)
  if(steps&&advanced)hold=state.ok?hold+1:0
  finished=hold>=5||steps>=meta.limit
  if(finished)running=false
  const tcp=d.site_xpos.slice(3,6)
  const phase=steps&&editPhase?editPhase():0
  const timing=steps?[cameraMs/steps,decision,physicsMs/steps,policyMs/steps]:null
  const frame={phase,tcp,timing,type:'frame',limit:meta.limit,arm:speed,step:steps,elapsed,hold,finished,running,...state,visionSteps,advanced,editor:interactive?editorView():null,
    gap:(.0904-d.qpos[7]-d.qpos[8])*1000,force:Math.max(d.sensordata[6],d.sensordata[7]),
    position:d.geom_xpos.slice(),rotation:d.geom_xmat.slice(),eyes:d.cam_xpos.slice(),orient:d.cam_xmat.slice()}
  sendUI(frame,[frame.position.buffer,frame.rotation.buffer,frame.eyes.buffer,frame.orient.buffer])
}
function fail(e){
  running=false
  clearTimeout(timer)
  sendUI({type:'error',message:String(e.message||e).slice(-350)})
}
// Yield to input without nested timers or waiting for a display frame.
const stepQueue=new MessageChannel()
let generation=0,interactive=false
stepQueue.port1.onmessage=e=>{if(running&&e.data===generation)tick()}
// One pending layout: a later drag replaces the requested pose, not the running scene.
// Check both the current and proposed footprint. A paused run keeps its pending edit.
let spaceInventory,queued=null,editPhase,observeEdit
function blocked(msg){
  const a=meta.spec,b=msg.layout||a
  const phase=editPhase()
  if(phase===-1)return true
  const changed=k=>JSON.stringify(a[k])!==JSON.stringify(b[k])
  const source=msg.kind==='remove_cookie'||['source_x','source_y','source_mask','lean_cols','tilted_slots'].some(changed)
  const targets=['target','spare'].filter(k=>(k==='target'||meta._spare_body!=null)&&['_x','_y','_yaw_deg'].some(t=>changed(k+t)))
  if(!source&&!targets.length)return false
  const [, , ,x,y,z]=d.site_xpos
  if(source&&((phase>=3&&phase<=7)||(phase===13&&y>.18)||(z<.825&&(y>.185||phase===1||phase===2))))return true
  if(targets.length&&phase>=8&&phase<=13&&z<.825)return true
  const near=(u,v,s)=>{
    if(source&&Math.abs(u-s.source_x)<.15&&Math.abs(v-s.source_y)<.13)return true
    return targets.some(k=>{
      const angle=s[k+'_yaw_deg']*Math.PI/180,c=Math.cos(angle),t=Math.sin(angle)
      const dx=u-s[k+'_x'],dy=v-s[k+'_y']
      return Math.abs(c*dx+t*dy)<meta.TARGET_INNER_HALF_SIZE[0]+.036&&
             Math.abs(c*dy-t*dx)<meta.TARGET_INNER_HALF_SIZE[1]+.036
    })
  }
  for(const j of [3,18]){
    const xyz=d.site_xpos
    if(xyz[j+2]<.825&&(near(xyz[j],xyz[j+1],a)||near(xyz[j],xyz[j+1],b)))return true
  }
  for(const g of meta.fingers){
    const j=g*3,xyz=d.geom_xpos,R=d.geom_xmat,S=m.geom_size
    const low=xyz[j+2]-Math.abs(R[g*9+6])*S[j]-Math.abs(R[g*9+7])*S[j+1]-Math.abs(R[g*9+8])*S[j+2]
    if(low<.795&&(near(xyz[j],xyz[j+1],a)||near(xyz[j],xyz[j+1],b)))return true
  }
  return false
}
function commitQueued(){
  if(!queued||finished||blocked(queued))return
  const msg=queued
  queued=null
  const before=renderer.capture(d,true)[0].slice()
  if(msg.kind){
    const removed=disturb(msg.kind,msg.serial)
    if(removed===null)return
    if(!removed){
      sendUI({type:'rejected',serial:msg.serial,layout:meta.spec,text:'No free cookie in the source tray.'});return
    }
  }else{
    let changed
    try{changed=editLive(mj,m,d,meta,msg.layout,spaceInventory,score)}
    catch(err){sendUI({type:'rejected',serial:msg.serial,layout:meta.spec,text:err.message});return}
    if(changed)renderer.updateCookies(m.geom_rgba)
    if(changed)sendUI({type:'materials',rgba:m.geom_rgba.slice()})
  }
  hold=0
  observeEdit(before,renderer.capture(d,true)[0])
  visionSteps+=2
  if(msg.nudge)sendUI({type:'notice',text:'Target moved'})
  sendUI({type:'edited',serial:msg.serial,step:steps})
  emit(0,false)
}
function tick(){
  if(finished)return
  try{
    if(queued)commitQueued()
    const t=performance.now()
    const rgb=wants()?renderer.capture(d):[undefined,undefined]
    if(rgb[0])visionSteps++
    const beginDecision=performance.now()
    const u=arrayResult(act(...rgb))
    const elapsed=performance.now()-t
    const beginPhysics=performance.now()
    cameraMs+=beginDecision-t
    decision=beginPhysics-beginDecision
    policyMs+=decision
    advance(u)
    physicsMs+=performance.now()-beginPhysics
    emit(elapsed)
    if(running){
      const delay=({eco:200,smooth:100,realtime:50}[rate]||0)-(performance.now()-t)
      if(delay>0)timer=setTimeout(tick,delay)
      else stepQueue.port2.postMessage(generation)
    }
  }catch(e){fail(e)}
}
// Compact models contain the base cameras. Restore the sampled sensor rig
// from the episode seed. Keep the display camera independent of these offsets.
function configureSensors(s){
  const sample=py.globals.get('scene_settings')
  let params
  try{params=JSON.parse(sample(s.profile,s.seed))}finally{sample.destroy()}
  const [cams,light,color]=params
  meta.light=light
  cams.forEach(([offset,delta,fov],i)=>{
    for(let k=0;k<3;k++)m.cam_pos[i*3+k]+=offset[k]
    m.cam_fovy[i]+=fov
    if(!delta)return
    let nominal=m.cam_quat.slice(4*i,4*i+4)
    if(m.cam_mode[i]!==0){
      const b=9*m.cam_bodyid[i],local=new Array(9).fill(0)
      for(let a=0;a<3;a++)for(let j=0;j<3;j++)for(let k=0;k<3;k++)
        local[a*3+j]+=d.xmat[b+3*k+a]*d.cam_xmat[i*9+3*k+j]
      mj.mju_mat2Quat(buf4,local)
      nominal=buf4.GetView().slice()
      m.cam_mode[i]=0
    }
    const [w,x,y,z]=nominal,[a,b,c,e]=delta
    m.cam_quat.set([w*a-x*b-y*c-z*e,w*b+x*a+y*e-z*c,
      w*c+y*a+z*b-x*e,w*e+z*a+x*c-y*b],i*4)
  })
  if(s.profile!==meta.spec.profile||s.seed!==meta.spec.seed){
    meta.auto=meta.color_geoms.map((g,i)=>color?meta.colors[color]:
      i%4!==3?[0,0,0,0]:i%8===3?[1,.78,.2,1]:[.88,.5,.04,1])
    if(s.cookie_color==='auto')meta.color_geoms.forEach((g,i)=>m.geom_rgba.set(meta.auto[i].slice(0,3),4*g))
  }
  mj.mj_forward(m,d)
}
async function boot({key,speed:display,arm,layout,fit,fromCourse}){
  const root='../runtime/'
  cameraMs=physicsMs=policyMs=decision=0
  speed=arm
  rate=display
  if(![1,2,3].includes(arm))throw Error('Unsupported scene or speed')
  const ready=warm()
  ready.catch(()=>{})
  await Promise.all([loadModel(key,root),import(root+'view.js')])
  if(fit){
    await ready
    if(activeRun===latestRun)await fitTrays(fit)
    return
  }
  const spec=layout||meta.spec
  if(spec.profile!=='basic'||spec.profile!==meta.spec.profile){
    await ready
    if(activeRun!==latestRun)return
    configureSensors(spec)
  }
  if(layout){
    await ready
    if(activeRun!==latestRun)return
    let offsets
    if(fromCourse||layout.seed!==meta.spec.seed||layout.cookie_jitter!==meta.spec.cookie_jitter){
      const sample=py.globals.get('source_offsets')
      try{offsets=JSON.parse(sample(JSON.stringify([layout.seed,layout.cookie_jitter,
        layout.source_layout,meta.nominal,meta.COOKIE_HALF_SIZE])))}finally{sample.destroy()}
    }
    ;(await import('./scene.js')).editScene(mj,m,d,meta,layout,spaceInventory,offsets)
  }
  if(layout)meta.spec=layout
  const {StudioView}=await import(root+'view.js')
  const g=geometry()
  renderer=new StudioView(g,true)
  sendUI({type:'model',geometry:g,initial:{step:0,position:d.geom_xpos.slice(),rotation:d.geom_xmat.slice(),eyes:d.cam_xpos.slice(),orient:d.cam_xmat.slice()}})
  progress('Scene ready · Loading vision…')
  await ready
  if(activeRun!==latestRun)return
  progress('Starting the first move…')
  const start=py.globals.get('start')
  try{start(speed,meta.mode==='two-boxes-20')}finally{start.destroy()}
  emit()
}
self.onmessage=({data:msg})=>{
  if(msg.type==='warm'){warm().then(()=>progress('Ready')).catch(fail);return}
  if(msg.type==='clear'){
    latestRun=-1
    clearTimeout(timer);queued=null;running=false;generation++
    lifecycle=lifecycle.then(()=>{
      finished=false;steps=hold=visionSteps=0
      renderer?.close()
      for(const obj of [buf3,buf4,work,d,m])obj?.delete()
      renderer=work=d=m=buf3=buf4=ik=meta=null
    })
    return
  }
  if(msg.type==='edit'||msg.type==='perturb'){
    if(!renderer||finished)return
    if(queued&&msg.kind){
      sendUI({type:'notice',text:'Waiting for gripper clearance. Finish the queued edit first.'})
      return
    }
    queued=msg
    try{
      commitQueued()
      if(queued)sendUI({type:'waiting',serial:msg.serial,poses:meta.spec})
    }catch(e){fail(e)}
    return
  }
  if(msg.type==='init'){
    latestRun=msg.run||0
    lifecycle=lifecycle.then(async()=>{
      activeRun=msg.run||0
      interactive=!!msg.interactive
      if(activeRun!==latestRun)return
      await boot(msg).catch(fail)
    })
    return
  }
  if(msg.type==='arm'&&renderer&&!finished&&[1,2,3].includes(msg.arm)){
    try{setArm(msg.arm);speed=msg.arm}
    catch(error){fail(error)}
    return
  }
  if(msg.type==='speed'){rate=msg.speed;return}
  if(msg.type==='pause'){generation++;running=false;clearTimeout(timer);sendUI({type:'paused'});return}
  if(running||finished||!renderer)return
  if(msg.type==='start'||msg.type==='step'){running=msg.type==='start';tick()}
}

function disturb(kind,serial){
  if(!renderer||finished)return
  if(kind==='remove_cookie'){
    const source=m.body_pos.subarray(3*meta._source_bin_body,3*meta._source_bin_body+2)
    const candidates=[]
    const held=new Set()
    const contacts=d.contact
    try{
      for(let i=0;i<d.ncon;i++){
        const pair=contacts.get(i)
        if(meta.fingers.includes(pair.geom1))held.add(m.geom_bodyid[pair.geom2])
        if(meta.fingers.includes(pair.geom2))held.add(m.geom_bodyid[pair.geom1])
        pair.delete()
      }
    }finally{contacts.delete()}
    const halfWidth=Math.max(...meta.nominal.map(([x])=>Math.abs(x-meta.source_center[0])))+.025
    for(const [i,b] of meta._cookie_bodies.entries()){
      if(!meta._active[i]||meta.prefilled.includes(i)||held.has(b))continue
      const pos=d.xpos.subarray(3*b,3*b+3)
      if(Math.abs(pos[0]-source[0])<halfWidth && Math.abs(pos[1]-source[1])<.095 && Math.abs(pos[2]-meta.reset_z)<.014)candidates.push(i)
    }
    const tally=score(meta,m,d)
    const carrying=meta._cookie_bodies.filter((b,i)=>meta._active[i]&&held.has(b)&&!meta.prefilled.includes(i)).length
    if(candidates.length+carrying+tally.counts.reduce((a,b)=>a+b,0)<=tally.capacity){
      sendUI({type:'rejected',serial,layout:meta.spec,text:'All remaining cookies are needed.'})
      return null
    }
    if(!candidates.length)return false
    const i=candidates[Math.floor(Math.random()*candidates.length)],body=meta._cookie_bodies[i]
    meta._active[i]=false
    meta.columns.forEach((col,c)=>{const r=col.indexOf(i);if(r>=0){meta.spec.source_mask[c][r]=0;delete meta.spec.tilted_slots[c+","+r]}})
    sendUI({type:'removed',layout:meta.spec,step:steps})
    for(let g=m.body_geomadr[body];g<m.body_geomadr[body]+m.body_geomnum[body];g++){
      m.geom_contype[g]=0;m.geom_conaffinity[g]=0
    }
    m.body_gravcomp[body]=1
    d.qpos.set([10+i*.08,10,1,1,0,0,0],m.jnt_qposadr[m.body_jntadr[body]])
    d.qvel.fill(0,meta.joints[i],meta.joints[i]+6)
  }else return
  mj.mj_forward(m,d)
  hold=0
  sendUI({type:'notice',text:'Removed one source cookie'})
  return true
}

// Match NumPy float32 bilinear interpolation, including the exact order of the
// four multiply/adds. Work directly on the contiguous Pyodide buffers.
self.bridge.sampleGrid=function(a,g,y,channels,height,width,pixels){
 const views=[],f=Math.fround
 try{
   for(const proxy of [a,g,y]) views.push(proxy.getBuffer('f32'))
   const [{data:input},{data:grid},{data:out}]=views
   const plane=height*width
   for(let p=0;p<pixels;p++){
     const x=f(f(grid[2*p]+1)*(width-1))*.5
     const y0=f(f(grid[2*p+1]+1)*(height-1))*.5
     if(!Number.isFinite(x+y0)||Math.abs(x)>1e6||Math.abs(y0)>1e6)return false
     const l=Math.floor(x),t=Math.floor(y0),dx=f(x-l),dy=f(y0-t)
     const a0=f(f(1-dx)*f(1-dy)),a1=f(dx*f(1-dy)),a2=f(f(1-dx)*dy),a3=f(dx*dy)
     for(let c=0;c<channels;c++){
       const j=c*plane+t*width+l,k=c*pixels+p
       if(l>=0&&l+1<width&&t>=0&&t+1<height){
         out[k]=f(f(input[j]*a0)+f(input[j+1]*a1))+f(f(input[j+width]*a2)+f(input[j+width+1]*a3))
       }else{
         const tl=(l>=0&&l<width&&t>=0&&t<height)?input[j]:0
         const tr=(l>=-1&&l+1<width&&t>=0&&t<height)?input[j+1]:0
         const bl=(l>=0&&l<width&&t>=-1&&t+1<height)?input[j+width]:0
         const br=(l>=-1&&l+1<width&&t>=-1&&t+1<height)?input[j+width+1]:0
         out[k]=f(f(tl*a0)+f(tr*a1))+f(f(bl*a2)+f(br*a3))
       }
     }
   }
   return true
 }finally{for(const v of views)v.release()}
}
