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
let solve,act,wants
async function loadPolicy(){
  importScripts('./pyodide.js')
  py=await loadPyodide({indexURL:new URL('./',location.href).href})
  await py.loadPackage(['numpy','opencv-python','scipy'])
  py.unpackArchive(await bytes('mac390-port.zip'),'zip')
  py.runPython('from runner import start,act,solve,wants_images')
  solve=py.globals.get('solve')
  act=py.globals.get('act')
  wants=py.globals.get('wants_images')
}
async function loadModel(key,root){
  const engine=await import(root+'mujoco.js')
  mj=await engine.default()
  const vfs=new mj.MjVFS()
  const scene=await import('./scene.js')
  const data=await scene.loadScene(key,root,bytes)
  meta=data.meta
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
  const g={}
  for(const name of ['geom_type','geom_group','geom_size','geom_dataid','geom_rgba','geom_matid','geom_bodyid','mat_rgba','mesh_face','mesh_vert','mesh_vertadr','mesh_vertnum','mesh_faceadr','mesh_facenum','cam_fovy'])g[name]=m[name].slice()
  return g
}
function emit(elapsed=0,advanced=true,credit=null){
  const state=score(meta,m,d)
  if(steps&&advanced)hold=state.ok?hold+1:0
  finished=hold>=5||steps>=meta.limit
  if(finished)running=false
  const frame={type:'frame',step:steps,elapsed,hold,finished,running,...state,visionSteps,credit,
    gap:(.0904-d.qpos[7]-d.qpos[8])*1000,force:Math.max(d.sensordata[6],d.sensordata[7]),
    position:d.geom_xpos.slice(),rotation:d.geom_xmat.slice(),eyes:d.cam_xpos.slice(),orient:d.cam_xmat.slice()}
  postMessage(frame,[frame.position.buffer,frame.rotation.buffer,frame.eyes.buffer,frame.orient.buffer])
}
function fail(e){
  running=false
  clearTimeout(timer)
  postMessage({type:'error',message:String(e.message||e).slice(-350)})
}
// Interactive playback issues at most one outstanding step. The UI returns
// the credit on the same channel as pause, so an old frame cannot restart a run.
let interactive=false, ticket=0, pending=null, stepStart=0
function schedule(){
  const delay=({eco:200,smooth:100,realtime:50}[rate]||0)-(performance.now()-stepStart)
  if(delay>0)timer=setTimeout(tick,delay)
  else if(interactive)tick()
  else timer=setTimeout(tick,0)
}
function tick(){
  if(finished)return
  try{
    const t=stepStart=performance.now()
    const rgb=wants()?renderer.capture(d):[undefined,undefined]
    if(rgb[0])visionSteps++
    const u=arrayResult(act(...rgb))
    const elapsed=performance.now()-t
    advance(u)
    pending=running&&interactive?++ticket:null
    emit(elapsed,true,pending)
    if(running&&!interactive)schedule()
  }catch(e){fail(e)}
}
async function boot({key,speed:display,arm,layout}){
  const root='../runtime/'
  speed=arm
  rate=display
  if(![1,2,3].includes(arm))throw Error('Unsupported scene or speed')
  await Promise.all([loadPolicy(),loadModel(key,root)])
  if(layout)(await import('./scene.js')).editScene(mj,m,d,meta,layout)
  const {StudioView}=await import(root+'view.js')
  const g=geometry()
  renderer=new StudioView(g,true)
  py.globals.get('start')(speed,meta.mode==='two-boxes-20')
  postMessage({type:'model',geometry:g})
  emit()
}
self.onmessage=({data:msg})=>{
  if(msg.type==='init'){interactive=!!msg.interactive;boot(msg).catch(fail);return}
  if(msg.type==='next'){
    if(running&&interactive&&pending!==null&&msg.credit===pending){
      pending=null
      schedule()
    }
    return
  }
  if(msg.type==='perturb'){try{disturb(msg.kind)}catch(e){fail(e)}return}
  if(msg.type==='speed'){rate=msg.speed;return}
  if(msg.type==='pause'){pending=null;running=false;clearTimeout(timer);postMessage({type:'paused'});return}
  if(running||finished||!renderer)return
  if(msg.type==='start'||msg.type==='step'){running=msg.type==='start';tick()}
}

function disturb(kind){
  if(!renderer||finished)return
  if(kind==='nudge_target'){
    const p=m.jnt_qposadr[m.body_jntadr[meta._target_bin_body]]
    for(let j=0;j<2;j++)d.qpos[p+j]+=(Math.random()-.5)*.012
  }else if(kind==='remove_cookie'){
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
    if(!candidates.length)return postMessage({type:'notice',text:'No free cookie in the source tray.'})
    const i=candidates[Math.floor(Math.random()*candidates.length)],body=meta._cookie_bodies[i]
    meta._active[i]=false
    for(let g=m.body_geomadr[body];g<m.body_geomadr[body]+m.body_geomnum[body];g++){
      m.geom_contype[g]=0;m.geom_conaffinity[g]=0
    }
    m.body_gravcomp[body]=1
    d.qpos.set([10+i*.08,10,1,1,0,0,0],m.jnt_qposadr[m.body_jntadr[body]])
    d.qvel.fill(0,meta.joints[i],meta.joints[i]+6)
  }else return
  mj.mj_forward(m,d)
  hold=0
  postMessage({type:'notice',text:kind==='nudge_target'?'Target moved':'Removed one source cookie'})
  emit(0,false)
}
