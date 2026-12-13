// Dependency-free geometry for the scene editor. Keep the analytic checks and
// serialization precision aligned with demo/layout_constraints.py.
(() => {
  "use strict";
  const {abs, min, max, sin, cos, hypot, sqrt, acos, atan2} = Math;
  const defaultPose = {
    source_x:.155, source_y:.315, target_x:.095, target_y:.1, target_yaw_deg:0,
    spare_x:.07, spare_y:.045, spare_yaw_deg:0
  };
  const dual = s => s.mode === "two-boxes" || s.mode === "two-boxes-20";
  const names = s => dual(s) ? ["source", "target", "spare"] : ["source", "target"];
  const rad = a => a * (Math.PI / 180);
  const snap = v => Math.round(v * 10000) / 10000 + 0;
  const snapAngle = a => Math.round(a * 10) / 10 + 0;
  const bound = (k, v) => {
    if (!Number.isFinite(v)) v = defaultPose[k];
    if (k.endsWith("_deg")) return snapAngle(max(-85, min(85, v)));
    const src = k.startsWith("source");
    return k.endsWith("_x") ? snap(max(src ? .105 : -.045, min(src ? .220 : .155, v)))
                            : snap(max(src ? .270 : .005, min(src ? .360 : .185, v)));
  };
  function normalize(s) {
    for (const k in defaultPose) s[k] = bound(k, s[k]);
    return s;
  }

  // MuJoCo box geoms include the 6 mm half-thickness beyond the floor.
  function halfSize(s, k) {
    if (k === "source") return [.1246, .10708333333333334];
    const hy = {"2x5-sparse": .046, "2x10": .05683333333333333, "2x10-sparse": .076};
    return [.069, (k === "target" && hy[s.mode]) || .041];
  }
  const norm2 = (a, b) => sqrt(a * a + b * b);
  function sincosDeg(deg) {
    if (deg === 0) return [0, 1];
    const neg = deg < 0;
    let a = neg ? -deg : deg;
    const swap = a > 45;
    if (swap) a = 90 - a;
    const x = rad(a), x2 = x * x;
    let s = x * (1 + x2 * (-1/6 + x2 * (1/120 + x2 * (-1/5040 + x2 * (1/362880 +
      x2 * (-1/39916800 + x2 * (1/6227020800 + x2 * (-1/1307674368000 + x2/355687428096000))))))));
    let c = 1 + x2 * (-0.5 + x2 * (1/24 + x2 * (-1/720 + x2 * (1/40320 +
      x2 * (-1/3628800 + x2 * (1/479001600 + x2 * (-1/87178291200 + x2/20922789888000)))))));
    if (swap) { const t = s; s = c; c = t; }
    if (neg) s = -s;
    return [s, c];
  }
  function box(s, k) {
    const [t, c] = sincosDeg(k === "source" ? 0 : s[k + "_yaw_deg"]);
    const [hx,hy] = halfSize(s,k);
    return {x:s[k+"_x"], y:s[k+"_y"], hx,hy, axes:[[c,t],[-t,c]]};
  }
  function extent(b, u, v) {
    const [c,t] = b.axes[0];
    return b.hx * abs(c*u+t*v) + b.hy * abs(c*v-t*u);
  }
  function separated(a,b) {
    return [...a.axes, ...b.axes].some(([u,v]) =>
      abs((b.x-a.x)*u+(b.y-a.y)*v) >= extent(a,u,v)+extent(b,u,v)+.002-1e-12);
  }

  // Wrist centre relative to the left shoulder. The upper arm and forearm
  // have fixed lengths. Possible forearm directions form a circle around
  // (X,Y,Z). Each joint limit clips an arc on that circle.
  const wristPitch = sin(.698), rollLo = sin(1.57), rollHi = sin(1.30);
  const cosLo = cos(1.57), cosHi = cos(1.30);
  const upper = .270, fore = .2505;
  const folded = sqrt(upper*upper+fore*fore+2*upper*fore*cos(1.919));
  function reachablePoint(X,Y,Z,c,s) {
    const r = hypot(X,Y,Z), m = hypot(X,Y);
    // Effective wrist-centre slack calibrated against the legacy multi-start
    // IK residuals. The backend checks the actual 2.5 mm / 3 degree cutoffs.
    if (r > upper+fore+.0095 || r < folded-.0097 ||
        hypot(hypot(X,Z)-upper,max(0,-Y)) > fore+.009) return false;
    const along = min(1,max(-1,(r*r+fore*fore-(upper+.009)**2)/(2*fore*r)));
    const side = sqrt(1-along*along);
    const cuts = [];
    // A direction is along*d̂ + side*(cos(t)*e1 + sin(t)*e2).
    // Each row is a plane n·direction <= h, in world coordinates.
    for (const [i,j,k,h] of [[0,1,0,Y/fore], [s,-c,0,wristPitch], [-s,c,0,wristPitch],
                             [-cosHi*c,-cosHi*s,rollHi,0], [cosLo*c,cosLo*s,rollLo,0]]) {
      const f = h - along*(i*X+j*Y+k*Z)/r + .0085/.25;
      const g = side*(-i*Y+j*X)/m;
      const p = side*(-(i*X+j*Y)*Z/m+k*m)/r;
      const scale = hypot(g,p);
      if (f >= scale) continue;
      if (f < -scale) return false;
      const center = atan2(p,g), width = acos(min(1,max(-1,f/scale)));
      cuts.push([g,p,f,center+width,center-width]);
    }
    if (!cuts.length) return true;
    // Any non-empty intersection of closed arcs contains an arc endpoint.
    for (const row of cuts) for (let i=3; i<=4; ++i) {
      const u=cos(row[i]), v=sin(row[i]);
      if (cuts.every(([g,p,f]) => g*u+p*v <= f+1e-9)) return true;
    }
    return false;
  }
  function reachable(x,y,yaw) {
    const a=rad(yaw), c=cos(a), s=sin(a);
    for (const t of [-.028,.028]) {
      const X=x+t*c+.35, Y=y+t*s-.191;
      for (const z of [.848,.766]) if (!reachablePoint(X,Y,z+.2265-1.1,c,s)) return false;
    }
    return true;
  }
  function legal(s,k,others) {
    const b=box(s,k);
    return others.every(o => separated(b,o)) &&
      (k === "source" || reachable(b.x,b.y,s[k+"_yaw_deg"]));
  }
  function separatedAll(s) {
    const checked=[];
    for (const k of names(s)) {
      for (const suffix of k==="source" ? ["_x","_y"] : ["_x","_y","_yaw_deg"]) {
        const f=k+suffix;
        if (!Number.isFinite(s[f]) || abs(bound(f,s[f])-s[f]) > 1e-10) return false;
      }
      const b=box(s,k);
      if (!checked.every(o => separated(b,o))) return false;
      checked.push(b);
    }
    return true;
  }
  function valid(s) {
    const checked=[];
    for (const k of names(s)) {
      for (const suffix of k==="source" ? ["_x","_y"] : ["_x","_y","_yaw_deg"]) {
        const f=k+suffix;
        if (!Number.isFinite(s[f]) || abs(bound(f,s[f])-s[f]) > 1e-10) return false;
      }
      if (!legal(s,k,checked)) return false;
      checked.push(box(s,k));
    }
    return true;
  }

  const fanDeg=[8,16,24,32,40,48,56,64,72,80,86];
  const rotRadiiCoarse=[.0003,.0008,.0018,.0036,.0070,.0120,.0200];
  const rotRadiiFine=[.0002,.0006,.0014,.0024];
  const recoverRadii=[.0004,.0012,.0030,.0070,.0150];
  const tanC=0.9807852804032304, tanS=0.19509032201612825;
  const ringD4=sqrt(.5), ringC8=sqrt(.5+.5*ringD4), ringS8=sqrt(.5-.5*ringD4);
  const ringDirs=[
    [ringC8,ringS8],[ringD4,ringD4],[ringS8,ringC8],
    [-ringS8,ringC8],[-ringD4,ringD4],[-ringC8,ringS8],
    [-ringC8,-ringS8],[-ringD4,-ringD4],[-ringS8,-ringC8],
    [ringS8,-ringC8],[ringD4,-ringD4],[ringC8,-ringS8]
  ];
  function mtv(b,o) {
    const dx=b.x-o.x, dy=b.y-o.y;
    let bestNeed=1e9, bestU=0, bestV=0;
    for (const [u,v] of [...b.axes,...o.axes]) {
      const proj=dx*u+dy*v;
      const lim=extent(b,u,v)+extent(o,u,v)+.002;
      if (abs(proj) >= lim-1e-12) return null;
      const need=lim-abs(proj);
      if (need < bestNeed-1e-12) {
        bestNeed=need;
        if (proj < 0) { bestU=-u; bestV=-v; }
        else { bestU=u; bestV=v; }
      }
    }
    return [bestU,bestV,bestNeed];
  }
  function grazingNormal(b,o) {
    const dx=b.x-o.x, dy=b.y-o.y;
    let bestGap=-1e9, bestU=0, bestV=0;
    for (const [u,v] of [...b.axes,...o.axes]) {
      const proj=dx*u+dy*v;
      const gap=abs(proj)-(extent(b,u,v)+extent(o,u,v)+.002);
      if (gap > bestGap+1e-12) {
        bestGap=gap;
        if (proj < 0) { bestU=-u; bestV=-v; }
        else { bestU=u; bestV=v; }
      }
    }
    if (bestGap >= -1e-12 && bestGap < .0001 && bestU !== 0 && bestV !== 0)
      return [bestU,bestV];
    return null;
  }
  function pushOffObstacles(s,k,others,ox,oy,maxRad) {
    const x=k+"_x", y=k+"_y";
    s[x]=ox; s[y]=oy;
    let cx=ox, cy=oy;
    const normals=[];
    for (let iter=0;iter<3;++iter) {
      const b=box(s,k);
      let worstM=null, worstO=null;
      for (const o of others) {
        const m=mtv(b,o);
        if (m && (!worstM || m[2] > worstM[2]+1e-12)) { worstM=m; worstO=o; }
      }
      if (!worstM) return [cx,cy,normals];
      const [nu,nv,need]=worstM;
      if (norm2(cx+need*nu-ox,cy+need*nv-oy) > maxRad+.0002) {
        s[x]=ox; s[y]=oy;
        return null;
      }
      let pushed=false;
      for (const extra of [0,.0001,.0002]) {
        const d=need+extra;
        const nx=bound(x,cx+d*nu), ny=bound(y,cy+d*nv);
        if (nx===cx && ny===cy) continue;
        s[x]=nx; s[y]=ny;
        if (separated(box(s,k),worstO)) {
          cx=nx; cy=ny;
          if (normals.every(([du,dv]) => nu*du+nv*dv < .999)) normals.push([nu,nv]);
          pushed=true;
          break;
        }
      }
      if (!pushed) { s[x]=ox; s[y]=oy; return null; }
    }
    const b=box(s,k);
    if (others.every(o => separated(b,o))) return [cx,cy,normals];
    s[x]=ox; s[y]=oy;
    return null;
  }
  function yieldForRot(s,k,others,ox,oy,radii,budget=null) {
    const x=k+"_x", y=k+"_y";
    const maxRad=radii[radii.length-1];
    function inBudget(cx,cy) {
      if (!budget) return true;
      const ix=Math.round((cx-budget[0])*10000);
      const iy=Math.round((cy-budget[1])*10000);
      return ix*ix+iy*iy <= budget[2];
    }
    let found=false, bestD=1e9, bestX=ox, bestY=oy;
    const wallRays=[];
    let px=ox, py=oy;
    const pushed=others.length ? pushOffObstacles(s,k,others,ox,oy,maxRad) : [ox,oy,[]];
    if (pushed) {
      px=pushed[0]; py=pushed[1];
      const normals=pushed[2];
      if (normals.length) {
        const pushD=norm2(px-ox,py-oy);
        s[x]=px; s[y]=py;
        if (pushD <= maxRad+1e-9 && inBudget(px,py) && legal(s,k,others)) {
          if (normals.length===1 && (normals[0][0]===0 || normals[0][1]===0)) return true;
          found=true; bestD=pushD; bestX=px; bestY=py;
        }
      } else {
        const b0=box(s,k);
        for (const o of others) {
          const gn=grazingNormal(b0,o);
          if (gn && normals.every(([du,dv]) => gn[0]*du+gn[1]*dv < .999)) normals.push(gn);
        }
      }
      for (const [nu,nv] of normals) {
        const diag=nu!==0 && nv!==0;
        const oxN=diag ? .0001*nu : 0, oyN=diag ? .0001*nv : 0;
        wallRays.push([-nv,nu,oxN,oyN]);
        wallRays.push([nv,-nu,oxN,oyN]);
        wallRays.push([tanC*(-nv)+tanS*nu,tanC*nu+tanS*nv,0,0]);
        wallRays.push([tanC*nv+tanS*nu,tanC*(-nu)+tanS*nv,0,0]);
      }
    }
    s[x]=ox; s[y]=oy;
    const dirs=[[0,-1],[0,1],[-1,0],[1,0]];
    for (const b of [box(s,k),...others]) {
      if (b.axes[0][1] !== 0) {
        for (const [u,v] of b.axes) {
          if (dirs.every(([du,dv]) => u*du+v*dv < .999)) dirs.push([u,v]);
          if (dirs.every(([du,dv]) => -u*du-v*dv < .999)) dirs.push([-u,-v]);
        }
      }
    }
    for (const [u,v] of ringDirs) {
      if (dirs.every(([du,dv]) => u*du+v*dv < .999)) dirs.push([u,v]);
    }
    function tryRay(sx,sy,u,v,offX,offY,probe,checkMid) {
      const nx=bound(x,sx+probe*u+offX), ny=bound(y,sy+probe*v+offY);
      if ((nx===ox && ny===oy) || (offX===0 && offY===0 && nx===sx && ny===sy)) return;
      if (checkMid && probe > .005 && others.length) {
        const half=.5*probe;
        s[x]=bound(x,sx+half*u+offX); s[y]=bound(y,sy+half*v+offY);
        const mb=box(s,k);
        if (!others.every(o => separated(mb,o))) return;
      }
      s[x]=nx; s[y]=ny;
      if (!legal(s,k,others)) return;
      const useB=inBudget(nx,ny);
      let lo=0, hi=probe, bx=nx, by=ny;
      for (let i=0;i<8;++i) {
        if (hi-lo <= .0001) break;
        const mid=(lo+hi)/2;
        const tx=bound(x,sx+mid*u+offX), ty=bound(y,sy+mid*v+offY);
        s[x]=tx; s[y]=ty;
        if (legal(s,k,others) && (!useB || inBudget(tx,ty))) { bx=tx; by=ty; hi=mid; }
        else lo=mid;
      }
      if (!useB && !inBudget(bx,by)) return;
      const d=norm2(bx-ox,by-oy);
      if (d <= maxRad+1e-9 && (!found || d < bestD-1e-10)) {
        found=true; bestD=d; bestX=bx; bestY=by;
      }
    }
    for (const rad of radii) {
      for (const [u,v,offX,offY] of wallRays) {
        const probe=found ? min(rad,bestD+.0001) : rad;
        tryRay(px,py,u,v,offX,offY,probe,true);
        if (found && bestD <= .000101) break;
      }
      if (!(found && bestD <= .000101)) {
        for (const [u,v] of dirs) {
          let probe=found ? min(rad,bestD+.0001) : rad;
          if (budget && ox===budget[0] && oy===budget[1] && probe > budget[3]) probe=budget[3];
          tryRay(ox,oy,u,v,0,0,probe,false);
          if (found && bestD <= .000101) break;
        }
      }
      if (found && bestD <= rad+1e-9) break;
    }
    if (found) { s[x]=bestX; s[y]=bestY; return true; }
    s[x]=ox; s[y]=oy;
    return false;
  }

  // Walk towards the pointer. Small steps stop the moving box passing
  // through another box on sparse pointer events. At contact, try motion
  // along the faces and a tangent fan, then reduce down to 0.1 mm precision.
  function move(s,want,k,rotate) {
    const others=names(s).filter(o=>o!==k).map(o=>box(s,o));
    if (rotate) {
      const a=k+"_yaw_deg", x=k+"_x", y=k+"_y";
      const startX=s[x], startY=s[y], startA=s[a];
      let step=1, fine=0;
      while (s[a] !== want[a]) {
        const prevA=s[a], ox=s[x], oy=s[y];
        s[a]=bound(a,prevA+max(-step,min(step,want[a]-prevA)));
        if (!legal(s,k,others)) {
          const limU=12*Math.round(abs(s[a]-startA)*10)+49;
          const budget=[startX,startY,limU*limU,limU/10000];
          if (!yieldForRot(s,k,others,ox,oy,step>=1 ? rotRadiiCoarse : rotRadiiFine,budget)) {
            s[a]=prevA; s[x]=ox; s[y]=oy;
            if (step < 1) break;
            step=.1; fine=0;
            continue;
          }
        }
        if (step < 1 && ++fine >= 10) { step=1; fine=0; }
      }
      return;
    }
    const x=k+"_x", y=k+"_y";
    const dirs=[[1,0],[0,1]];
    for (const b of [box(s,k),...others]) {
      if (b.axes[0][1] !== 0) dirs.push(...b.axes);
    }
    let step=.005, maxFailed=0;
    while (s[x] !== want[x] || s[y] !== want[y]) {
      const ox=s[x], oy=s[y], dx=want[x]-ox, dy=want[y]-oy;
      const distance=norm2(dx,dy), eff=min(step,distance);
      let bx=ox, by=oy, best=distance;
      function tryPoint(tx,ty) {
        s[x]=tx; s[y]=ty;
        const d=norm2(want[x]-tx,want[y]-ty);
        if (d < best-1e-10 && legal(s,k,others)) {
          best=d; bx=tx; by=ty; return true;
        }
        return false;
      }
      function tryRot(deg,sign,lim) {
        const [s0,cTh]=sincosDeg(deg), sTh=sign<0 ? -s0 : s0;
        const ux=(dx*cTh-dy*sTh)/distance, uy=(dy*cTh+dx*sTh)/distance;
        const proj=distance*cTh;
        if (proj <= 0) return false;
        const len=min(proj,lim);
        const tx=bound(x,ox+len*ux), ty=bound(y,oy+len*uy);
        const d=norm2(want[x]-tx,want[y]-ty);
        if (d >= distance-1e-10) return false;
        s[x]=tx; s[y]=ty;
        if (!legal(s,k,others)) return false;
        if (d < best-1e-10) { best=d; bx=tx; by=ty; }
        return true;
      }
      function sweepFan(lim) {
        for (const sign of [-1,1]) {
          let prevDeg=0;
          for (const deg of fanDeg) {
            if (tryRot(deg,sign,lim)) {
              let loD=prevDeg, hiD=deg;
              for (let i=0;i<3;++i) {
                const mid=(loD+hiD)/2;
                if (tryRot(mid,sign,lim)) hiD=mid;
                else loD=mid;
              }
              break;
            }
            prevDeg=deg;
          }
        }
      }
      const scale=min(1,step/(distance||1));
      if (!tryPoint(bound(x,ox+scale*dx),bound(y,oy+scale*dy))) {
        for (const [u,v] of dirs) {
          const dot=u*dx+v*dy;
          const st=max(-step,min(step,dot));
          if (st !== 0) tryPoint(bound(x,ox+st*u),bound(y,oy+st*v));
        }
        if (best > distance-eff*.4 && distance > .00015) {
          sweepFan(eff);
          if (best >= distance) maxFailed=max(maxFailed,eff);
        }
        if (best >= distance && step <= .0001 && distance > .00015) {
          for (const lim of [.0005,.0015]) {
            const cap=min(lim,distance);
            if (cap > maxFailed) {
              sweepFan(lim);
              maxFailed=max(maxFailed,cap);
              if (best < distance) break;
            }
          }
        }
      }
      s[x]=bx; s[y]=by;
      if (best >= distance) {
        if (eff <= .0001) break;
        step=max(.0001,eff/2);
      } else {
        maxFailed=0;
        step=min(.005,max(step*2,norm2(bx-ox,by-oy)));
      }
    }
  }

  function anchors(spec) {
    const s={...spec};
    if (dual(s)) {
      if (s.target_y < s.spare_y) {
        s.target_x=.04; s.target_y=.03; s.target_yaw_deg=0;
        s.spare_x=.05; s.spare_y=.115; s.spare_yaw_deg=0;
      } else {
        s.target_x=.05; s.target_y=.115; s.target_yaw_deg=0;
        s.spare_x=.04; s.spare_y=.03; s.spare_yaw_deg=0;
      }
    } else {
      s.target_x=.05; s.target_y=.080; s.target_yaw_deg=0;
    }
    return s;
  }
  function resume(previous,want) {
    if (!previous || previous.mode!==want.mode || !valid(previous)) return null;
    const s={...want};
    for (const k in defaultPose) s[k]=bound(k,previous[k]);
    return valid(s) ? s : null;
  }
  function recoverBorderline(previous,want,key) {
    if (!previous || previous.mode!==want.mode || !separatedAll(previous)) return null;
    const s={...want};
    for (const k in defaultPose) s[k]=bound(k,previous[k]);
    const active=names(s), text=String(key), cut=text.indexOf("_");
    const name=cut>=0 ? text.slice(0,cut) : text;
    const order=active.filter(k=>k!=="source");
    const idx=order.indexOf(name);
    if (idx > 0) { order.splice(idx,1); order.unshift(name); }
    for (const k of order) {
      const others=active.filter(o=>o!==k).map(o=>box(s,o));
      if (!legal(s,k,others) && !yieldForRot(s,k,others,s[k+"_x"],s[k+"_y"],recoverRadii))
        return null;
    }
    return valid(s) ? s : null;
  }

  function project(previous,desired,key="all") {
    const want=normalize({...previous,...desired});
    if (key==="all" && valid(want)) return want;
    let s=resume(previous,want) || recoverBorderline(previous,want,key);
    if (!s) {
      // These anchors fit even at the lowest allowed source position.
      s=anchors(want);
      key="all";
    }
    if (key === "all") {
      const active=names(s);
      for (let pass=0; pass<2; ++pass) {
        let changed=false, pending=false;
        for (const k of active) {
          const ox=s[k+"_x"], oy=s[k+"_y"];
          move(s,want,k,false);
          if (k!=="source") {
            const oa=s[k+"_yaw_deg"];
            move(s,want,k,true);
            if (s[k+"_yaw_deg"] !== oa && (s[k+"_x"] !== want[k+"_x"] || s[k+"_y"] !== want[k+"_y"]))
              move(s,want,k,false);
            if (s[k+"_yaw_deg"] !== oa) changed=true;
            if (s[k+"_yaw_deg"] !== want[k+"_yaw_deg"]) pending=true;
          }
          if (s[k+"_x"] !== ox || s[k+"_y"] !== oy) changed=true;
          if (s[k+"_x"] !== want[k+"_x"] || s[k+"_y"] !== want[k+"_y"]) pending=true;
        }
        if (!changed || !pending) break;
      }
    } else {
      const text=String(key), cut=text.indexOf("_");
      const name=cut>=0 ? text.slice(0,cut) : text;
      const kind=cut>=0 ? text.slice(cut+1) : "";
      if (names(s).includes(name) && (kind==="pos" || (kind==="rot" && name!=="source")))
        move(s,want,name,kind==="rot");
    }
    return s;
  }
  globalThis.LayoutConstraints=Object.freeze({project,valid,halfSize,reachable});
})();
