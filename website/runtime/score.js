// This observer only drives the display and the five-step finish signal.
// The policy has no access to object poses, contacts, counts or the clock.
function dotColumn(matrix,base,column,v) {
  return matrix[base+column]*v[0]+matrix[base+column+3]*v[1]+matrix[base+column+6]*v[2]
}
function inside(meta,d,b,i) {
  const id=meta._cookie_bodies[i], R=d.xmat, B=9*b, C=9*id
  const r=[0,1,2].map(k=>d.xpos[3*id+k]-d.xpos[3*b+k])
  if(Math.hypot(...r)>.10)return null
  const p=[0,1,2].map(j=>dotColumn(R,B,j,r))
  const extent=[0,0,0]
  let upright
  for(let j=0;j<3;j++) {
    const axis=[R[C+j],R[C+j+3],R[C+j+6]]
    for(let k=0;k<3;k++) {
      const entry=Math.abs(dotColumn(R,B,k,axis))
      extent[k]+=entry*meta.COOKIE_HALF_SIZE[j]
      if(j===2&&k===2)upright=entry
    }
  }
  for(let j=0;j<2;j++) if(Math.abs(p[j])+extent[j]>meta.TARGET_INNER_HALF_SIZE[j]+meta.CONTACT_CONTAINMENT_TOLERANCE_M)return null
  const bottom=p[2]-extent[2]
  // Both exported layouts have a 3 mm floor offset and 6 mm wall thickness.
  if(bottom<.003||bottom>.010||Math.max(upright,Math.abs(R[C+8]))<Math.cos(Math.PI/12))return null
  const q=meta.joints[i], v=d.qvel, w=d.cvel, a=b*6
  const dv=[0,1,2].map(k=>v[q+k]-w[a+3+k]-w[a+(k+1)%3]*r[(k+2)%3]+w[a+(k+2)%3]*r[(k+1)%3])
  if(Math.hypot(...dv)>.09||Math.hypot(v[q+3]-w[a],v[q+4]-w[a+1],v[q+5]-w[a+2])>.30)return null
  return p[0]
}
export function score(meta,m,d) {
  const bins=[meta._target_bin_body]
  if(meta._spare_body!=null)bins.push(meta._spare_body)
  const counts=bins.map(()=>0),cols=[0,0],candidates=[]
  for(const [i,active] of meta._active.entries())if(active) {
    for(const [j,body] of bins.entries()){
      const x=inside(meta,d,body,i)
      if(x!=null)candidates.push([meta._cookie_bodies[i],j,x])
    }
  }
  const held=new Set()
  if(candidates.length){
    const contacts=d.contact
    try {
      for(let i=0;i<d.ncon;i++){
        const c=contacts.get(i)
        const g1=c.geom1,g2=c.geom2
        if(meta.fingers.includes(g1))held.add(m.geom_bodyid[g2])
        if(meta.fingers.includes(g2))held.add(m.geom_bodyid[g1])
        c.delete()
      }
    } finally {contacts.delete()}
  }
  for(const [id,j,x] of candidates) if(!held.has(id)) {
    counts[j]++
    cols[x>0?1:0]++
  }
  const quota=meta.mode==='two-boxes-20'||meta.slots?.length===20?10:5
  return {counts,cols,capacity:quota*2,ok:(bins.length===1?cols:counts).every(c=>c===quota)}
}
