"""Recover a remaining source candidate using the nested wrist approach views."""
import math
import numpy as np
from native_nn.v27_fast_actor import _qmul_np, _qerr_local_np
from .scan_features import camera_grid, sample, predict
from .target_stocktake import _quota_mask
from .stand import Q0

PITCH=19./3.+2.5

class Survey:
    def __init__(self):
        self.sites={}
        self.attempts=set()
        self.visited=set()
        self.view=None
        self.cooldown=0
        self.picks=0
        self.note=""
        self.checked=0
        self.last=None
        self.focus=None
        self.observed=None
        self.misses=[]
        self.pending=self.requested=None
        self.dry=[]
        self.orig_slots=()
        self.avoid_until={}
        self.no_gain=0
        self.last_probe=-1
        self.looks={}
        self.stopped=0

        self.pair_hits=0


    def refresh(self):
        self.__init__()

    def inspect(self,c,mid,peaks):
        self.observed=(c,mid)
        self.remember(c,mid,peaks)

    def visits(self,delta,phi,n):
        # Associate by the measured cross-section, not the grid row requested
        # by the front camera. Neighbouring requests often resolve to the same
        # leaning piece. A newly tilted or displaced piece gets a fresh attempt.
        if self.observed is None:return 0
        col,mid=self.observed
        y=mid+delta
        return sum(1 for c,pos,beta,k in self.misses
                   if c==col and k==n and abs(pos-y)<3.7 and abs(phi-beta)<11.)

    def aim(self,policy,delta,phi,n):
        if self.observed is None:return
        c,mid=self.observed
        y=mid+delta
        self.focus=(c,y,float(phi),n)
        # Only carry the source slot that the wrist actually chose. A large
        # correction used to consume the original slot even when it stayed full.
        if n==1:
            s=policy.state
            index=20*c+int(np.clip(round(9.5+y/PITCH),0,19))
            old=int(s['selected_source'][0].argmax())
            if old//20==c and index!=old and s['source_used'][0,index]<.5:
                sel=s['selected_source'].clone()
                if int((sel>.5).sum())==1:
                    sel.zero_()
                    sel[0,index]=1.
                    s['selected_source']=sel
                    self.attempts.discard(old)
                    self.attempts.add(index)
                    self.sites.pop(index,None)
                    policy._active_recheck_slot=None


    def trial(self,policy):
        """Link unproductive descents to the observed pad position, not to a grid index."""
        mc=policy._motion_cache
        if mc.count>4.5 or policy._rolling is not None or policy._bracing is not None:return
        # The lateral pinch uses different geometry and its own per-angle history.
        if policy._test_grip is not None:return
        from native_nn.v27_fast_actor import _qrot_np
        tgt=mc.pick+_qrot_np(mc.pick_q,mc.group_local)
        x,y=tgt[:2]*1e3
        angle=policy._grasp_reading
        yaw=float(angle[0]) if angle and isinstance(angle[0],(int,float)) else 0.
        k=int(round(mc.count))
        if angle and angle[0]=='skip':return
        # Each failed empty pinch suppresses that same trajectory immediately.
        # A wider packet, a tilt or a different approach direction remains available.
        same=[r for r in self.dry if abs(r[0]-x)<15. and abs(r[1]-y)<6.4
              and abs(r[2]-yaw)<11 and r[3]==k]
        if same:
            policy._align_single=None
            self.focus=None
            policy._grasp_reading=('change',round(float(x),1),round(float(y),1))
            from .prop import abort
            abort(policy)
            self.deflect(policy)
            self.note='changing approach'
            return
        self.pending=self.requested=(float(x),float(y),yaw,k)

    def contact(self,policy,obs):
        if self.pending is None:return
        eef=obs["observation.eef_pose"]
        if float(eef[2])>.790:return
        mc=policy._motion_cache
        from native_nn.v27_fast_actor import _qrot_np
        xy=(eef[:3]+_qrot_np(eef[3:7],mc.group_local))[:2]*1000
        if abs(float(xy[1])-self.pending[1])<11.:
            self.pending=(float(xy[0]),float(xy[1]),*self.pending[2:])

    def avoid(self,p,used,rejected):
        # For one or two selections prefer a different patch. A later close
        # view may revive the slot if the shape has changed.
        if not self.dry or self.picks-self.dry[-1][4]>2:return None
        import torch
        xyz=p['source_xyz'].reshape(1,80,3)
        bad=torch.zeros_like(used,dtype=torch.bool)
        for x,y,a,k,age in self.dry[-4:]:
            if self.picks-age>2:continue
            bad|=(abs(xyz[:,:,0]-x*.001)<.019)&(abs(xyz[:,:,1]-y*.001)<.0064)
        occ=p["source_occupancy"].reshape(1,80)>.5
        if bool((occ&~bad&(used<.5)&(rejected<.5)).any()):return bad


    def carried(self):
        self.no_gain=0
        self.pending=self.requested=None
        self.focus=None
        self.avoid_until.clear()
        self.looks.clear()
        self.stopped=0

    def deflect(self,policy):
        # A close view can move the aim by a row. Cool down both the
        # original request and the destination if the plan was abandoned.
        self.stopped+=1
        slots=np.flatnonzero(policy.state['selected_source'][0].detach().cpu().numpy()>.5)
        for i in set((*self.orig_slots,*slots)):
            prev=self.looks.get(int(i))
            self.looks[int(i)]=self.picks
            # A glimpse may have changed after a neighbouring grasp. A repeat
            # with nothing lifted or an already missed pinch calls for a detour.
            if (prev is None or self.picks-prev>8) and policy._grasp_reading[0]!='change':
                continue
            self.avoid_until[int(i)]=self.picks+min(12,4+self.stopped)
            self.sites.pop(int(i),None)

    def retired(self,used):
        leave=[k for k,t in self.avoid_until.items() if t>=self.picks]
        if not leave:return None
        mask=used.new_zeros(used.shape)
        mask[0,leave]=1.
        return mask>.5

    def search_now(self):
        stale=self.no_gain>=4 or (self.avoid_until and self.no_gain>=3)
        return bool(stale and self.last_probe!=self.picks and len(self.visited)<8)

    def ledges(self,policy,obs,center,peaks):
        from .prop import pairs
        if not peaks or self.observed is None:return
        col,mid=self.observed
        rgb=obs.get('observation.images.left_wrist')
        for dist,x,y,edge,side,gap in pairs(rgb,obs['observation.eef_pose'],policy.state,center,peaks):
            if any(abs(xx-x)<8. and abs(yy-y)<6. for xx,yy in policy._braced_at):continue
            dy=mid+y-1000.*center[1]
            if abs(dy)>79.:continue
            idx=int(np.clip(round(9.5+dy/PITCH),0,19))+col*20
            if idx in self.sites or self.avoid_until.get(idx,-1)>=self.picks:continue
            self.sites[idx]=(dy,1.+min(8.,max(0.,gap))*.085,2,self.picks)

    def failed(self):
        self.no_gain+=1
        if self.pending is not None:
            # Motion under contact can shift the fingers a full row. Both
            # the requested approach and the actual empty pinch failed.
            if self.requested is not None and (
                abs(self.requested[1]-self.pending[1])>1. or
                abs(self.requested[0]-self.pending[0])>2.
            ):
                self.dry.append((*self.requested,self.picks))
            self.dry.append((*self.pending,self.picks))
            del self.dry[:-32]
            self.pending=self.requested=None
        if self.focus is not None:
            self.misses.append(self.focus)
            del self.misses[:-64]
            self.focus=None

    def skip(self,policy,values,n):
        if self.observed is None:return
        local=[v for v in values if abs(v[0])<10.5+4.42*(n-1) and v[3]>.32]
        if not local:
            if not (policy._source_memory.has_failures and any(p[3]>.58 for p in values)):return
            # If only a gap is centered and both neighbours lie low, avoid
            # closing on the seam. No visible support for the current pinch.
            near=[p for p in values if abs(p[0])<26 and p[3]>.50]
            if not near or not all(abs(p[1])>70 or p[4][4]>.72 for p in near):return
            local=near
        v=min(local,key=lambda p:abs(p[0]))
        repeated=self.visits(v[0],v[1],n)>=2
        flat=(any(p[3]>.50 for p in local) and all((p[4][4]>.64 or abs(p[1])>=74.)
              and p[2]<765.9 for p in local))
        if flat or repeated:
            # No ledge or angled alternative was feasible in this view.
            # Retire the stale approach before touching the surrounding row.
            from .prop import abort
            policy._grasp_reading=('skip',round(float(v[0]),2),round(float(v[1]),1))
            self.deflect(policy)
            abort(policy)
        else:self.aim(policy,v[0],v[1],n)

    def remember(self,c,mid,v):
        # All distances relative to the source tray center in millimetres.
        # A new observation of the same patch replaces its older estimates.
        for idx,site in list(self.sites.items()):
            if idx//20==c and abs(site[0]-mid)<34.:del self.sites[idx]
        for i,p in enumerate(v):
            dy,phi,z,score,cat,dx=p
            y=mid+dy
            if abs(dy)>40. or abs(y)>90. or score<.62 or abs(dx)>3.7 or cat[4]>.21:continue
            upright=cat[0]>.60 and abs(phi)<13 and z>765.5
            if not upright and not (14<abs(phi)<71 and cat[1:4].sum()>.80 and z>763.):continue
            gap=min([abs(q[0]-dy) for j,q in enumerate(v) if j!=i and q[3]>.36 and q[4][4]<.63]+[90.])
            if gap<(8.0 if upright else 12.4):continue
            row=int(np.clip(round(9.5+y/PITCH),0,19))
            ix=20*c+row
            if ix not in self.attempts or (upright and gap>10. and score>.82 and self.visits(dy,phi,1)<2):
                value=float(2.5*score+.05*min(22,gap)-abs(phi)*.008)
                if ix not in self.sites or self.sites[ix][1]<value:
                    self.sites[ix]=(y,value,0 if upright else 1,self.picks)
        # An ordinary wrist pass already covers much of a half-column.
        if abs(abs(mid)-43.)<8.:
            self.visited.add((c,1 if mid>0. else -1))

    def take(self,slots):
        self.avoid_until={i:t for i,t in self.avoid_until.items() if t>self.picks}
        self.orig_slots=tuple(slots)
        self.pending=self.requested=None
        self.focus=None
        self.observed=None
        if not slots:return
        self.picks+=1
        self.pair_hits=0
        self.cooldown=0
        self.last=slots[0]//20
        for s in slots:
            self.attempts.add(int(s))
            self.sites.pop(int(s),None)
        # The pick may have tipped immediate neighbours. Others are checked
        # again on approach regardless of their earlier confidence.
        for s in list(self.sites):
            if self.picks-self.sites[s][3]>7 or (s//20==self.last and min(abs(s-j) for j in slots)<=1):
                del self.sites[s]

    def offer(self,policy,candidates,used,rejected,avoid):
        if self.avoid_until:
            candidates=[p for p in candidates if self.avoid_until.get(int(p['slot']),-1)<self.picks]
        if not self.sites:return candidates
        st=policy.state
        if not bool(st['phase'][0,0]>.5):return candidates
        blocked=float(st['blocked_age'][0,0])
        if blocked<3 and policy._source_memory.total_failures<2:return candidates
        out=[]
        for s,(y,val,kind,age) in self.sites.items():
            if self.avoid_until.get(s,-1)>=self.picks:continue
            if (s in self.attempts and kind==1) or used[0,s]>.5:continue
            if sum(1 for c,pos,_,k in self.misses if c==s//20 and k==1 and abs(pos-y)<4.)>=2:continue
            if rejected[0,s]>.5 and (blocked<4 or policy._source_memory.wrist_reconfirmed_empty[s]) and not(kind==2 and self.no_gain>=3):continue
            out.append(dict(slot=s,col=s//20,tier=(-1 if kind==0 else (1 if kind==2 else 2)),score=val-.08*(self.picks-age),
                            needs_unreject=bool(rejected[0,s]>.5),needs_relax_avoid=True,dy=y))
        if not out:return candidates
        active={p['slot']for p in out}
        out.extend(p for p in candidates if p['slot'] not in active)
        return sorted(out,key=lambda d:(d['tier'],-d['score'],d['slot']))

    def remaining(self,policy):
        s=policy.state
        q=_quota_mask(policy).reshape(-1)
        ledger=np.maximum.reduce([s[k][0].detach().cpu().numpy() for k in
                                   ('initial_target_mask','target_committed','target_reserved')])
        return float(q@(1.-ledger))>.5

    def next_view(self,policy,obs):
        st=policy.state
        if not (st['phase'][0,0]>.5 and st['calibration_locked'][0,0]>.5
                and st['source_geometry_known'][0,0]>.5 and st['initial_target_known'][0,0]>.5
                and st['halt_request'][0,0]<.5 and self.remaining(policy)):return
        blocked=int(st['blocked_age'][0,0])
        if blocked<self.cooldown and not self.search_now():return
        self.last_probe=self.picks
        sy=st['source_xy'][0].detach().cpu().numpy().copy()
        eef=np.asarray(obs['observation.eef_pose'][:7])
        avail=(1.-st['source_used'][0]).detach().cpu().numpy().reshape(4,20)
        initial=st['source_initial_inventory'][0].detach().cpu().numpy().reshape(4,20)
        todo=[]
        for c in range(4):
            for side in (-1,1):
                if (c,side) in self.visited:continue
                rows=slice(0,10) if side<0 else slice(10,20)
                if not np.any(avail[c,rows]>.5):continue
                xy=sy+np.array([(c-1.5)*(.0504 if st['source_layout'][0,0]>.5 else .0544),side*.043])
                amt=float(initial[c,rows]@avail[c,rows])
                cost=np.linalg.norm(xy-eef[:2])+c*.020-min(6.,amt)*.025
                todo.append((cost,c,side,xy))
        if not todo:
            self.note="survey complete"
            return
        _,c,side,xy=min(todo,key=lambda x:x[0])
        alpha=math.radians(0 if xy[0]<.110 else -15. if xy[0]<.175 else -26.)
        quat=_qmul_np(np.array([math.cos(alpha*.5),0.,math.sin(alpha*.5),0.]),Q0)
        self.view=dict(c=c,side=side,xy=xy,q=quat,capture=False,hi=None,n=0,stage=0)
        self.visited.add((c,side))
        self.note=f"looking at C{c+1}"
        return self.view

    def step(self,policy,obs):
        v=self.view or self.next_view(policy,obs)
        if not v:return None
        policy.forward_count+=1
        cmd=np.zeros(14,dtype=float);cmd[6]=1.;cmd[13]=1.
        ee=np.asarray(obs['observation.eef_pose'][:7],float)
        if v['stage']==3:
            v['n']+=1
            if ee[2]>.849 or v['n']>30:
                self.view=None
                return cmd
            cmd[2]=min(.58,(.862-ee[2])*.57/(.025*max(1.,policy._hw_speed)))
            return cmd
        if v['capture']:
            v['capture']=False
            rgb=obs.get('observation.images.left_wrist')
            g=camera_grid(obs,policy.state,v['xy'])
            if g is None or rgb is None or rgb.shape!=(256,256,3):
                self.view=None
                return cmd
            frame=sample(rgb,g),g[1]
            if v['hi'] is None:
                v['hi']=frame
                v['stage']=2
                return cmd
            v['stage']=3
            v['n']=0
            self.checked+=1
            self.cooldown=int(policy.state['blocked_age'][0,0])+6
            if v['hi'][1][2]-frame[1][2]<25.:return cmd
            values=predict([frame[0],v['hi'][0]],[frame[1],v['hi'][1]])
            self.inspect(v['c'],43.*v['side'],values)
            if self.avoid_until or self.no_gain>=4:self.ledges(policy,obs,v['xy'],values)
            self.note=f"C{v['c']+1} checked"
            return cmd
        v['n']+=1
        # Reach the high station first so the open pads clear all stock.
        delta=np.r_[v['xy']+[.005,0.],(.850 if v['stage']<2 else .794)]-ee[:3]
        omega=_qerr_local_np(ee[3:7],v['q'])
        dist=np.linalg.norm(delta)
        angle=np.linalg.norm(omega)
        if v['n']>66:
            self.view=None
            return cmd
        if v['stage']==0 and ee[2]<.845 and (np.linalg.norm(delta[:2])>.012 or angle>.1):
            delta=np.array([0.,0.,.870-ee[2]])
            omega[:]=0.
        elif dist<.004 and angle<.044:
            v['capture']=True
            return cmd
        else:v['stage']=max(v['stage'],1)
        speed=max(1.,policy._hw_speed)
        if v["stage"]==2:
            cmd[:3]=delta*min(.5, .006/max(.0001,dist))/(.025*speed)
        else:
            cmd[:3]=delta*min(.62, .018*speed/max(.0001,np.linalg.norm(delta)))/(.025*speed)
        cmd[3:6]=omega*min(.7,.064*speed/max(.0001,angle))/(.10*speed)
        return cmd
