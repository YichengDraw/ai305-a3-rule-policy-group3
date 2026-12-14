import init from './mujoco.js'
import {BrowserPolicy} from './policy.js'
import {score} from './score.js'

let embedded,mj,m,d,meta,pi,steps=0,hold=0,running=false,finished=false,timer,speed="realtime"
const fetchBytes = async name => {
  if(embedded)return embedded[name]
  const r=await fetch(new URL(name,import.meta.url))
  if(!r.ok)throw Error(name+' HTTP '+r.status)
  return r.arrayBuffer()
}
function emit(elapsed=0) {
  const state=score(meta,m,d)
  if(steps)hold=state.ok?hold+1:0
  finished=hold>=5 || steps>=520
  if(finished)running=false
  const sensor=d.sensordata
  postMessage({type:'frame',step:steps,elapsed,hold,finished,running,...state,
    gap:(.0904-d.qpos[7]-d.qpos[8])*1000,force:Math.max(sensor[6],sensor[7]),
    position:d.geom_xpos.slice(),rotation:d.geom_xmat.slice(),
    eyes:d.cam_xpos.slice(),orient:d.cam_xmat.slice(),distance:pi.distance||0})
}
async function start(key) {
  if(!['DUO','CORNER'].includes(key))throw Error('Unsupported layout')
  const [mod,binary,state,weights]=await Promise.all([embedded?init({wasmBinary:embedded["mujoco.wasm"],locateFile:s=>s}):init(),fetchBytes(key+'.mjb'),fetchBytes(key+'.state'),fetchBytes(key+'.rbf')])
  mj=mod
  const vfs=new mj.MjVFS()
  vfs.addBuffer('studio.mjb',new Uint8Array(binary))
  m=mj.MjModel.from_binary_path('studio.mjb',vfs)
  vfs.delete()
  d=new mj.MjData(m)
  meta=JSON.parse(new TextDecoder().decode(state))
  if(m.nq!==meta.qpos.length||m.opt.timestep!==.001)throw Error('Mismatched Studio model')
  for(const name of ['qpos','qvel','ctrl','mocap_pos','mocap_quat','qacc_warmstart']){
    if(meta[name].length)d[name].set(meta[name].flat())
  }
  mj.mj_forward(m,d)
  pi=new BrowserPolicy(weights)
  const geometry={}
  for(const name of ['geom_type','geom_group','geom_size','geom_dataid','geom_rgba','geom_matid','geom_bodyid','mat_rgba','mesh_face','mesh_vert','mesh_vertadr','mesh_vertnum','mesh_faceadr','mesh_facenum','cam_fovy'])geometry[name]=m[name].slice()
  postMessage({type:'model',geometry})
  emit()
}
function fail(error){
  running=false
  clearTimeout(timer)
  postMessage({type:'error',message:error.message||String(error)})
}
function tick(){
  if(finished||!pi)return
  try {
    const t=performance.now()
    // Public arm sensors and previous command only. The right arm holds its pose.
    const u=pi.act(d.qpos.slice(0,9),d.ctrl.slice())
    const elapsed=performance.now()-t
    if(!u.every(Number.isFinite)||pi.distance>.30)throw Error('Outside the learned range. Reset the layout.')
    d.ctrl.set(u.subarray(0,7))
    d.ctrl[14]=d.ctrl[15]=u[7]
    for(let k=0;k<50;k++){
      mj.mj_step(m,d)
      const q=d.qpos, v=d.qvel
      if(!q.every(Number.isFinite)||!v.every(x=>Math.abs(x)<=1000)||meta._robot_dof_ids.some(i=>Math.abs(v[i])>40))throw Error('Simulation stopped at velocity limit.')
    }
    mj.mj_forward(m,d)
    steps++
    emit(elapsed)
    if(running)timer=setTimeout(tick,Math.max(0,({eco:200,smooth:100,realtime:50}[speed]||0)-(performance.now()-t)))
  }catch(error){fail(error)}
}
self.onmessage=({data:x})=>{
  if(x.type==='init'){speed=x.speed;embedded=x.embedded;start(x.key).catch(fail);return}
  if(x.type==='speed'){speed=x.speed;return}
  if(x.type==='pause'){running=false;clearTimeout(timer);postMessage({type:'paused'});return}
  if(!pi||running||finished)return
  if(x.type==='step'||x.type==='start'){running=x.type==='start';tick()}
}
