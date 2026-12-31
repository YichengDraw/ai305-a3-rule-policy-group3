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

// Reconcile the actual poses before committing an inventory edit. Neither the
// scene geometry nor the resolver's output is part of a policy observation.
function spacing(meta,s,poses,source,focus,held,resolve){
  const check=[...new Set(focus.map(([c])=>c))]
  if(!check.length)return []
  const hints={lean_cols:s.lean_cols,tilted_slots:s.tilted_slots}
  const [bad,writes]=JSON.parse(resolve(JSON.stringify({columns:meta.columns,
    poses,source,focus,held,check,hints,y:s.source_y,half:meta.COOKIE_HALF_SIZE})))
  if(bad.length)throw Error('Not enough space in '+bad.map(i=>'C'+(i+1)).join(', ')+'. Clear a nearby slot first.')
  return writes
}

export function editScene(mj,m,d,meta,s,resolve,offsets){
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
  if(!inventory&&!moving&&!offsets)return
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
    }else if(!offsets&&meta._active[i]&&!prior.has(i)&&old.lean_cols[c]===s.lean_cols[c]&&old.tilted_slots[c+','+r]===s.tilted_slots[c+','+r]){
      d.qpos[p]+=dx
      d.qpos[p+1]+=dy
    }else{
      const t=s.tilted_slots[c+','+r],roll=(t==='fallen'?90:t?26:s.lean_cols[c]*10)*Math.PI/180
      const h=meta.COOKIE_HALF_SIZE
      const z=roll ? .756+(t ? .0002:0)+Math.abs(Math.cos(roll))*h[2]+Math.abs(Math.sin(roll))*h[1]:meta.reset_z
      const [x,y]=meta.nominal[i]
      const [jx,jy,angle]=offsets?.[i]||[0,0,0]
      pose(body,x+s.source_x-meta.source_center[0]+jx,y+s.source_y-meta.source_center[1]+jy,z,s.lean_cols[c]?0:angle,roll)
    }
    meta._active[i]=on
  }
  meta.prefilled=[...placed.keys()]
  if(inventory||offsets){
    const focus=[]
    meta.columns.forEach((col,c)=>col.forEach((i,r)=>{
      const k=c+','+r
      if(s.source_mask[c][r]&&(offsets||s.source_mask[c][r]!==old.source_mask[c][r]||
         s.lean_cols[c]!==old.lean_cols[c]||s.tilted_slots[k]!==old.tilted_slots[k]))focus.push([c,r])
    }))
    const poses=ids.map(b=>Array.from(d.qpos.subarray(addr(b),addr(b)+7)))
    for(const [i,q] of spacing(meta,s,poses,ids.map((_,i)=>active.includes(i)),focus,[],resolve)){
      d.qpos.set(q,addr(ids[i]));d.qvel.fill(0,meta.joints[i],meta.joints[i]+6)
    }
  }
  d.qacc_warmstart.fill(0)
  mj.mj_forward(m,d)
  for(let i=0;i<160;i++)mj.mj_step(m,d)
  d.time=0
  mj.mj_forward(m,d)
  if(!d.qpos.every(Number.isFinite)||!d.qvel.every(x=>Math.abs(x)<1000))throw Error('Layout unstable. Move the boxes apart.')
}

// Apply a gesture between control steps. Leave the clock, robot and policy intact.
export function editLive(mj,m,d,meta,s,resolve,score){
  const old=meta.spec, ids=meta._cookie_bodies
  if(s.mode!==old.mode||s.source_layout!==old.source_layout)throw Error('Change tray type before starting.')
  const addr=b=>m.jnt_qposadr[m.body_jntadr[b]]
  const stop=b=>{const j=m.jnt_dofadr[m.body_jntadr[b]];d.qvel.fill(0,j,j+6)}
  const held=new Set(), contacts=d.contact
  try{
    for(let i=0;i<d.ncon;i++){
      const pair=contacts.get(i)
      if(meta.fingers.includes(pair.geom1))held.add(m.geom_bodyid[pair.geom2])
      if(meta.fingers.includes(pair.geom2))held.add(m.geom_bodyid[pair.geom1])
      pair.delete()
    }
  }finally{contacts.delete()}
  const bins=[]
  for(const [b,k] of [[meta._target_bin_body,'target'],[meta._spare_body,'spare']]){
    if(b==null)continue
    const p=addr(b),a=Math.atan2(d.xmat[9*b+3],d.xmat[9*b])
    bins.push({b,k,p,a,x:d.qpos[p],y:d.qpos[p+1],z:d.qpos[p+2]})
  }
  const half=Math.max(...meta.nominal.map(([x])=>Math.abs(x-meta.source_center[0])))+.025
  const [wx,wy]=meta.TARGET_INNER_HALF_SIZE
  const owners=ids.map((b,i)=>{
    if(!meta._active[i]||held.has(b))return null
    const p=addr(b),x=d.qpos[p],y=d.qpos[p+1],z=d.qpos[p+2]
    for(const bin of bins){
      const c=Math.cos(bin.a),t=Math.sin(bin.a),u=x-bin.x,v=y-bin.y
      if(Math.abs(c*u+t*v)<wx+.003&&Math.abs(c*v-t*u)<wy+.003&&z>bin.z-.01&&z<bin.z+.05)return bin
    }
    return Math.abs(x-old.source_x)<half&&Math.abs(y-old.source_y)<.097&&Math.abs(z-meta.reset_z)<.015?'source':null
  })
  const changes=[]
  for(const [c,col] of meta.columns.entries())for(const [r,i] of col.entries()){
    const key=c+','+r
    if(s.source_mask[c][r]===old.source_mask[c][r]&&(!s.source_mask[c][r]||
       (old.lean_cols[c]===s.lean_cols[c]&&old.tilted_slots[key]===s.tilted_slots[key])))continue
    if(meta._active[i]&&owners[i]!=='source')throw Error('Cookie already moved or held. Choose a free slot.')
    changes.push([c,r,i,key])
  }
  // Stage the proposed positions first. A rejected edit leaves all bodies untouched.
  const prepared=new Map(),focus=[],pinned=[]
  const dx=s.source_x-old.source_x,dy=s.source_y-old.source_y
  if(changes.length){
    const change=changes.reduce((n,[c,r,i])=>n+Number(!!s.source_mask[c][r])-Number(!!meta._active[i]),0)
    if(change<0){
      const tally=score(meta,m,d)
      const available=owners.filter((o,i)=>o==='source'||(meta._active[i]&&held.has(ids[i]))).length
      if(available+change+tally.counts.reduce((a,b)=>a+b,0)<tally.capacity)
        throw Error('Keep enough cookies for the remaining slots.')
    }
    const source=owners.map(o=>o==='source')
    const poses=ids.map((b,i)=>{
      const q=Array.from(d.qpos.subarray(addr(b),addr(b)+7))
      if(source[i]){q[0]+=dx;q[1]+=dy}
      if(held.has(b)&&Math.abs(q[0]-s.source_x)<half&&Math.abs(q[1]-s.source_y)<.097){
        source[i]=true;pinned.push(i)
      }
      return q
    })
    for(const [c,r,i,key] of changes){
      source[i]=!!s.source_mask[c][r]
      if(!source[i])continue
      focus.push([c,r])
      const t=s.tilted_slots[key],a=(t==='fallen'?90:t?26:s.lean_cols[c]*10)*Math.PI/180
      const h=meta.COOKIE_HALF_SIZE,[x,y]=meta.nominal[i]
      const z=.7561+Math.abs(Math.cos(a))*h[2]+Math.abs(Math.sin(a))*h[1]
      const xy=owners[i]==='source'?poses[i].slice(0,2):
        [x+s.source_x-meta.source_center[0],y+s.source_y-meta.source_center[1]]
      poses[i]=[...xy,z,Math.cos(a/2),Math.sin(a/2),0,0]
      prepared.set(i,poses[i])
    }
    for(const [i,q] of spacing(meta,s,poses,source,focus,pinned,resolve))prepared.set(i,q)
  }
  for(const bin of bins){
    const {b,k,p,a,x,y}=bin
    if(['_x','_y','_yaw_deg'].every(t=>old[k+t]===s[k+t]))continue
    const X=s[k+'_x'],Y=s[k+'_y'],A=s[k+'_yaw_deg']*Math.PI/180
    const c=Math.cos(A-a),v=Math.sin(A-a),C=Math.cos((A-a)/2),S=Math.sin((A-a)/2)
    owners.forEach((o,i)=>{
      if(o!==bin)return
      const j=addr(ids[i]),[u,w,z,q,r,t,l]=d.qpos.subarray(j,j+7)
      d.qpos.set([X+c*(u-x)-v*(w-y),Y+v*(u-x)+c*(w-y),z,C*q-S*l,C*r-S*t,C*t+S*r,C*l+S*q],j)
      stop(ids[i])
    })
    d.qpos.set([X,Y,bin.z,Math.cos(A/2),0,0,Math.sin(A/2)],p)
    stop(b)
  }
  if(dx||dy){
    m.body_pos.set([s.source_x,s.source_y],meta._source_bin_body*3)
    owners.forEach((o,i)=>{
      if(o!=='source')return
      const j=addr(ids[i]);d.qpos[j]+=dx;d.qpos[j+1]+=dy;stop(ids[i])
    })
  }
  for(const [c,r,i,key] of changes){
    const b=ids[i],on=!!s.source_mask[c][r],p=addr(b)
    if(on!==!!meta._active[i]){
      for(let g=m.body_geomadr[b];g<m.body_geomadr[b]+m.body_geomnum[b];g++){
        m.geom_contype[g]=on?meta.original_contype[g]:0
        m.geom_conaffinity[g]=on?meta.original_affinity[g]:0
        m.geom_rgba[4*g+3]=on?meta.original_alpha[g]:0
      }
      m.body_gravcomp[b]=on?0:1
      meta._active[i]=on
    }
    if(!on)d.qpos.set([10+i*.08,10,1,1,0,0,0],p)
    stop(b)
  }
  for(const [i,q] of prepared){
    d.qpos.set(q,addr(ids[i]));stop(ids[i])
    d.qacc_warmstart.fill(0,meta.joints[i],meta.joints[i]+6)
  }
  if(s.cookie_color!==old.cookie_color)meta.color_geoms.forEach((g,i)=>{
    m.geom_rgba.set((meta.colors[s.cookie_color]||meta.auto[i]).slice(0,3),4*g)
  })
  meta.spec=s
  mj.mj_forward(m,d)
  return changes.length>0||s.cookie_color!==old.cookie_color
}
