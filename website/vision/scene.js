// Physics setup and editing live outside the policy. Pose/slot metadata never enters act().
export async function loadScene(key,root,bytes){
  if(!/^[A-Z0-9]+$/.test(key))throw Error('Unknown scene')
  const response=await fetch('./scenes/'+key+'.bin')
  if(!response.ok)throw Error('Missing scene '+key)
  const payload=await new Response(response.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer()
  const n=new DataView(payload).getUint32(0,true)
  const meta=JSON.parse(new TextDecoder().decode(new Uint8Array(payload,4,n)))
  const base=await bytes(root+meta.base+'.mjb')
  const binary=new Uint8Array(payload,4+n)
  for(let i=0;i<Math.min(base.length,binary.length);i++)binary[i]^=base[i]
  return {meta,binary}
}

export function editScene(mj,m,d,meta,s){
  const old=meta.spec
  if(s.mode!==old.mode||s.source_layout!==old.source_layout)throw Error('Incompatible scene model')
  const addr=body=>m.jnt_qposadr[m.body_jntadr[body]]
  function pose(body,x,y,z,angle,roll=0){
    const i=addr(body),j=m.jnt_dofadr[m.body_jntadr[body]]
    const u=Math.cos(angle/2),v=Math.sin(angle/2),a=Math.cos(roll/2),b=Math.sin(roll/2)
    d.qpos.set([x,y,z,u*a,u*b,v*b,v*a],i)
    d.qvel.fill(0,j,j+6)
  }
  function box(body,prefix){
    pose(body,s[prefix+'_x'],s[prefix+'_y'],d.qpos[addr(body)+2],s[prefix+'_yaw_deg']*Math.PI/180)
  }
  if(s.cookie_color!==old.cookie_color){
    meta.color_geoms.forEach((g,i)=>{
      const rgba=meta.colors[s.cookie_color]||meta.auto[i]
      m.geom_rgba.set(rgba.slice(0,3),4*g)
    })
  }
  const changed=k=>JSON.stringify(s[k])!==JSON.stringify(old[k])
  const inventory=['source_mask','lean_cols','tilted_slots','target_prefill'].some(changed)
  const moving=['target_x','target_y','target_yaw_deg','spare_x','spare_y','spare_yaw_deg','source_x','source_y'].some(changed)
  if(!inventory&&!moving)return
  const target=meta._target_bin_body, spare=meta._spare_body
  box(target,'target')
  if(spare!=null)box(spare,'spare')
  const yaw=s.target_yaw_deg*Math.PI/180, cs=Math.cos(yaw),sn=Math.sin(yaw)
  const dx=s.source_x-old.source_x,dy=s.source_y-old.source_y
  const source=meta._source_bin_body
  m.body_pos[3*source]=s.source_x
  m.body_pos[3*source+1]=s.source_y
  const active=[],inactive=[]
  meta.columns.forEach((col,c)=>col.forEach((idx,r)=>(s.source_mask[c][r]?active:inactive).push(idx)))
  const fills=spare==null?s.target_prefill.filter(x=>x>=0&&x<meta.slots.length).slice(0,meta.slots.length-1):[]
  const pool=[...inactive]
  while(pool.length<fills.length&&active.length)pool.push(active.pop())
  const placed=new Map(fills.map((slot,k)=>[pool[k],slot]))
  const pitch=Math.min(.0085,meta.slots[2][1]-meta.slots[0][1]+.45*meta.slot_tol)
  const prior=new Set(meta.prefilled)
  const ids=meta._cookie_bodies
  for(const [c,col] of meta.columns.entries())for(const [r,i] of col.entries()){
    const body=ids[i], p=addr(body)
    const on=active.includes(i)||placed.has(i)
    if(on!==meta._active[i]){
      for(let g=m.body_geomadr[body];g<m.body_geomadr[body]+m.body_geomnum[body];g++){
        m.geom_contype[g]=on?meta.original_contype[g]:0
        m.geom_conaffinity[g]=on?meta.original_affinity[g]:0
        m.geom_rgba[4*g+3]=on?meta.original_alpha[g]:0
      }
      m.body_gravcomp[body]=on?0:1
    }
    if(!on)pose(body,10+i*.08,10,1,0)
    else if(placed.has(i)){
      const slot=placed.get(i),x=meta.slots[slot][0],y=(Math.floor(slot/2)-(meta.slots.length/2-1)/2)*pitch
      pose(body,s.target_x+cs*x-sn*y,s.target_y+sn*x+cs*y,d.qpos[addr(target)+2]+meta.slot_z,yaw)
    }else if(meta._active[i]&&!prior.has(i)&&old.lean_cols[c]===s.lean_cols[c]&&old.tilted_slots[c+','+r]===s.tilted_slots[c+','+r]){
      d.qpos[p]+=dx
      d.qpos[p+1]+=dy
    }else{
      const t=s.tilted_slots[c+','+r],roll=(t==='fallen'?90:t?26:s.lean_cols[c]*10)*Math.PI/180
      const h=meta.COOKIE_HALF_SIZE
      const z=meta.reset_z-h[2]+Math.abs(Math.cos(roll))*h[2]+Math.abs(Math.sin(roll))*h[1]
      const [x,y]=meta.nominal[i]
      pose(body,x+s.source_x-meta.source_center[0],y+s.source_y-meta.source_center[1],z,0,roll)
    }
    meta._active[i]=on
  }
  d.qacc_warmstart.fill(0)
  mj.mj_forward(m,d)
  for(let i=0;i<160;i++)mj.mj_step(m,d)
  d.time=0
  mj.mj_forward(m,d)
  if(!d.qpos.every(Number.isFinite)||!d.qvel.every(x=>Math.abs(x)<1000))throw Error('Layout unstable. Move the boxes apart.')
}
