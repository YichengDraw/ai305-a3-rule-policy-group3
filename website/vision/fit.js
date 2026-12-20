// Editor task only. Work on a fresh MuJoCo data object, never move the live arm.
async function fitTrays(spec){
  const dual=spec.mode.startsWith('two-boxes')
  const s={...spec}
  const home=meta.ctrl.slice(0,7),bounds=m.jnt_range.slice(0,14)
  work.qpos.set(d.qpos)
  const seen=new Map()
  const checkPose=py.globals.get('check_pose')
  function reachable(x,y,yaw){
    const key=[x,y,yaw].join(',')
    if(seen.has(key))return seen.get(key)
    const a=yaw*Math.PI/180,c=Math.cos(a/2),v=Math.sin(a/2)
    const orientation=[(c+v)/2,-(c+v)/2,(c-v)/2,(v-c)/2]
    for(const dx of [-.028,.028])for(const z of [.848,.766]){
      const pos=[x+dx*Math.cos(a),y+dx*Math.sin(a),z]
      ik={site:1,adr:0,pos,orientation,weight:.12,initial:home}
      if(!checkPose(home,bounds)){seen.set(key,false);return false}
    }
    seen.set(key,true);return true
  }
  function candidates(name){
    const X=s[name+'_x'],Y=s[name+'_y'],yaw=s[name+'_yaw_deg']
    const single={...s,mode:dual?'2x5':s.mode,target_yaw_deg:yaw}
    const points=[]
    function add(x,y){
      single.target_x=x;single.target_y=y
      if(LayoutConstraints.valid(single))points.push({x,y,yaw,cost:Math.hypot(x-X,y-Y)})
    }
    add(X,Y)
    for(let x=-40;x<=124;x+=8)for(let y=36;y<172;y+=8)add(x/1000,y/1000)
    return points.sort((a,b)=>a.cost-b.cost)
  }
  try{
    progress('Checking both columns and gripper clearance…')
    const first=candidates('target'),second=dual?candidates('spare'):[{cost:0}]
    // Minimise total travel of both boxes. Test the cheapest geometric pair
    // first, and exclude a failed pose from all subsequent pairs.
    const failed=new Set()
    while(activeRun===latestRun){
      let best=Infinity,pair
      for(const p of first){
        if(failed.has(p)||p.cost>=best)continue
        s.target_x=p.x;s.target_y=p.y
        for(const q of second){
          if(p.cost+q.cost>=best)break
          if(failed.has(q))continue
          if(dual){s.spare_x=q.x;s.spare_y=q.y}
          if(!LayoutConstraints.valid(s))continue
          best=p.cost+q.cost;pair=[p,q];break
        }
      }
      if(!pair)break
      const [p,q]=pair
      if(!reachable(p.x,p.y,p.yaw))failed.add(p)
      else if(dual&&!reachable(q.x,q.y,q.yaw))failed.add(q)
      else{
        s.target_x=p.x;s.target_y=p.y
        if(dual){s.spare_x=q.x;s.spare_y=q.y}
        return sendUI({type:'fit',layout:s,mm:Math.round(best*1000)})
      }
      await new Promise(ok=>setTimeout(ok,0))
    }
    sendUI({type:'fit',text:'No fit at this angle. Rotate the box and try again.'})
  }finally{checkPose.destroy()}
}
