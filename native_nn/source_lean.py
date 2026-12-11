"""Fixed wrist-RGB templates for upright / signed source-cookie lean.

Only public RGB, public EEF, an RGB source frame and RGB column centers are
accepted. The analytical templates rotate the public beveled-cookie sidewall
around world X. A shared column Y shift is a nuisance variable; angle evidence
therefore comes from the edge slope over height rather than source-Y bias.

Nominal wrist calibration is assumed. Unknown is a required output. Angle
classes are image evidence, not a safety certificate: the development audit
found false upright classifications. Control should consume the monotonic
hazard-only output and must never clear a hazard using upright evidence.
"""
from __future__ import annotations
import math
import torch
from torch import nn
from torch.nn import functional as F
from .vision import FixedColorFeatures
from .wrist_refine import _camera_basis, _rotation


class SourceLeanDetector(nn.Module):
    """Return per-row and per-column upright / lean / unknown evidence.

    Inputs: rgb[B,3,H,W] in 0..255; eef[B,7] XYZ,WXYZ;
    source_xy[B,2]; column_x[B,4]. All geometry is estimated from public RGB.

    Column mode describes the supported rows' shared orientation, not the
    absence of isolated differently tilted cookies. Class masks are disjoint
    and exhaustive but remain heuristic. Use column_hazard_evidence with a
    repeated-view latch and an inventory feasibility guard. Never interpret
    row_upright as permission to clear previously observed lean evidence.
    """

    def __init__(self):
        super().__init__()
        self.features=FixedColorFeatures()
        self.register_buffer('camera_eef',torch.tensor([0.,-.100,.085]))
        self.register_buffer('camera_basis',_camera_basis(dtype=torch.float32))
        self.register_buffer('angles_deg',torch.linspace(-15.,15.,13))
        self.register_buffer('shifts',torch.linspace(-.003,.003,13))
        # Dense vertical samples preserve evidence when an adjacent column
        # hides the lower endpoint. These remain below the 2.5mm upper bevel.
        self.register_buffer('heights',torch.linspace(-.009,.009,13))
        self.register_buffer('sides',torch.tensor([-1.,1.]))
        self.register_buffer('probe_delta',torch.tensor([-.00125,.00125]))
        self.register_buffer('rows',torch.arange(20)*(.0088333333333333)-.0839166666666667)
        self.register_buffer('source_half',torch.tensor([.1186,.101083333333]))
        self.focal=128./math.tan(math.radians(35.))

    @staticmethod
    def _sample(image,pixel):
        grid=(2*pixel/255.-1).reshape(image.shape[0],-1,1,2)
        values=F.grid_sample(image,grid,mode='bilinear',padding_mode='zeros',align_corners=True)
        return values[:,0,:,0].reshape(pixel.shape[:-1])

    def forward(self,rgb,eef,source_xy,column_x):
        rgb=F.interpolate(rgb.to(self.camera_eef.dtype),(256,256),mode='bilinear',align_corners=False)
        eef=eef.to(rgb);source_xy=source_xy.to(rgb);column_x=column_x.to(rgb)
        neutral,cookie=self.features(rgb)
        rotation=_rotation(eef[:,3:7]);origin=eef[:,:3]+torch.einsum('bij,j->bi',rotation,self.camera_eef)
        basis=rotation@self.camera_basis
        near_sign=torch.where(origin[:,:1]>=column_x,torch.ones_like(column_x),-torch.ones_like(column_x))
        endpoint_x=column_x+.025*near_sign
        # B, column, row, angle, shared Y shift, local height, Y side, probe.
        angle=self.angles_deg[None,None,None,:,None,None,None,None]*(math.pi/180.)
        cosine,sine=angle.cos(),angle.sin()
        yy=self.sides[None,None,None,None,None,None,:,None]*(.019/6+self.probe_delta[None,None,None,None,None,None,None,:])
        zz=self.heights[None,None,None,None,None,:,None,None]
        # The settled cookie rests on its 1mm bottom bevel, not the bounding
        # cuboid corner. For this +/-15deg bank the bottom-inner vertex is
        # lowest (configs/cookie_{batch,2x10}.yaml, object_builder.py).
        center_z=.756+(.019/6-.001)*sine.abs()+.0125*cosine
        x=endpoint_x[:,:,None,None,None,None,None,None]
        y=(source_xy[:,1:2,None,None,None,None,None,None]+self.rows[None,None,:,None,None,None,None,None]
           +self.shifts[None,None,None,None,:,None,None,None]+cosine*yy-sine*zz)
        z=center_z+sine*yy+cosine*zz
        x,y,z=torch.broadcast_tensors(x,y,z);points=torch.stack((x,y,z),-1)
        camera=origin[:,None,None,None,None,None,None,None]
        local=torch.einsum('b...i,bij->b...j',points-camera,basis)
        depth=-local[...,2]
        pixel=torch.stack((local[...,0],-local[...,1]),-1)*(self.focal/depth.clamp_min(.01))[...,None]+127.5
        visible=(pixel[...,0]>2)&(pixel[...,0]<253)&(pixel[...,1]>2)&(pixel[...,1]<253)&(depth>.025)
        frame=source_xy[:,None,None,None,None,None,None,None]
        for axis,side in ((0,-1.),(0,1.),(1,-1.),(1,1.)):
            denominator=camera[...,axis]-points[...,axis]
            denominator=torch.where(denominator.abs()<1e-6,torch.ones_like(denominator)*1e-6,denominator)
            t=(frame[...,axis]+side*(self.source_half[axis]-.006)-points[...,axis])/denominator
            hit=points+t[...,None]*(camera-points)
            blocked=(t>0)&(t<1)&(hit[...,2]<.7765)&((hit[...,1-axis]-frame[...,1-axis]).abs()<self.source_half[1-axis]+.006)
            visible=visible&(~blocked)
        # Conservative visibility against every other column's bounding slab.
        # Empty columns may hide useful evidence under this test; they cannot
        # manufacture a positive upright assertion.
        for other in range(4):
            slab_face=column_x[:,other:other+1]-.025*near_sign
            denominator=camera[...,0]-points[...,0]
            denominator=torch.where(denominator.abs()<1e-6,torch.ones_like(denominator)*1e-6,denominator)
            t=(slab_face[:,:,None,None,None,None,None,None]-points[...,0])/denominator
            hit=points+t[...,None]*(camera-points)
            different=(torch.arange(4,device=rgb.device)!=other)[None,:,None,None,None,None,None,None]
            # The exact published octagonal section, supported on the floor,
            # peaks below .7813 m for |lean|<=15deg; add a 0.3mm raster band.
            blocked=(t>1e-4)&(t<1)&different&(hit[...,2]<.7816)&(hit[...,2]>.756)
            blocked=blocked&((hit[...,1]-frame[...,1]).abs()<.089)
            visible=visible&(~blocked)
        pair_visible=visible.all(-1)
        # Use the same support for every angle and shift, avoiding a score
        # advantage from a hypothesis that simply projects difficult points out.
        common=pair_visible.all(3).all(3)
        valid_height=common.all(-1)
        height_count=valid_height.sum(-1)
        height_min=torch.where(valid_height,self.heights,torch.ones_like(valid_height,dtype=rgb.dtype)).amin(-1)
        height_max=torch.where(valid_height,self.heights,-torch.ones_like(valid_height,dtype=rgb.dtype)).amax(-1)
        height_span=(height_max-height_min).clamp_min(0)
        weights=valid_height.to(rgb.dtype)[:,:,:,None,None,:,None]
        color=self._sample(cookie,pixel);gray=self._sample(neutral,pixel)
        contrast=color[...,0]*(1-color[...,1])*gray[...,1]
        score=(contrast*weights).sum((-1,-2))/(2*height_count[:,:, :,None,None]).clamp_min(1)
        # The vertical endpoint must have enough projected extent to reveal a
        # slope. Side-on ray geometry and common visibility bound this support.
        # The near X end face is visible only from its exterior half-space.
        # An absolute distance also accepts a camera inside the cookie's
        # X span, where this projected end face is hidden by the cookie itself.
        horizontal=near_sign*(origin[:,:1]-endpoint_x)
        camera_height=origin[:,2:3]-.7685
        view=(horizontal>.015)&(horizontal/camera_height.clamp_min(.01)>.08)&(camera_height>.05)&(camera_height<.40)
        row_strength=score.amax((-1,-2))
        row_support=(height_count>=3)&(height_span>=.006)&(row_strength>.25)&view[:,:,None]
        column_count=row_support.sum(-1)
        column_scores=(score*row_support[:,:, :,None,None].to(rgb.dtype)).sum(2)/column_count[:,:,None,None].clamp_min(1)
        flat_scores=column_scores.flatten(-2)
        best_score,best_index=flat_scores.max(-1)
        angle_index=best_index//self.shifts.numel();shift_index=best_index%self.shifts.numel()
        column_angle=self.angles_deg[angle_index]
        column_shift=self.shifts[shift_index]
        # Every competing angle receives its own best nuisance translation.
        # Comparing angles only at the winning column shift gives false high
        # confidence when a different angle explains the same edge elsewhere.
        # The column still reports a shared phase, while row safety evidence
        # conservatively profiles out all allowed source-Y uncertainty.
        row_scores=score.amax(-1)
        row_best,row_angle_index=row_scores.max(-1)
        row_angle=self.angles_deg[row_angle_index]
        upright_angles=(self.angles_deg.abs()<=2.5)
        negative_angles=(self.angles_deg<=-7.5);positive_angles=(self.angles_deg>=7.5)
        def group_score(values,mask):
            return torch.where(mask,values,torch.full_like(values,-1.)).amax(-1)
        col_angle_scores=column_scores.amax(-1)
        col_groups=torch.stack((group_score(col_angle_scores,negative_angles),group_score(col_angle_scores,upright_angles),group_score(col_angle_scores,positive_angles)),-1)
        row_groups=torch.stack((group_score(row_scores,negative_angles),group_score(row_scores,upright_angles),group_score(row_scores,positive_angles)),-1)
        col_second=col_groups.topk(2,dim=-1).values
        row_second=row_groups.topk(2,dim=-1).values
        col_margin=col_second[...,0]-col_second[...,1]
        row_margin=row_second[...,0]-row_second[...,1]
        col_mode=col_groups.argmax(-1);row_mode=row_groups.argmax(-1)
        col_valid=(column_count>=4)&(best_score>.40)&(col_margin>.04)&view
        row_valid=row_support&(row_best>.40)&(row_margin>.08)
        col_extreme=(column_angle.abs()>=14.9)
        row_extreme=(row_angle.abs()>=14.9)
        # An angle at the edge of the bank could be a larger unmodeled tilt.
        col_valid=col_valid&(~col_extreme);row_valid=row_valid&(~row_extreme)
        col_upright=col_valid&(col_mode==1)&(column_angle.abs()<=2.5)
        col_lean=col_valid&(col_mode!=1)&(column_angle.abs()>=7.5)
        row_upright=row_valid&(row_mode==1)&(row_angle.abs()<=2.5)
        row_lean=row_valid&(row_mode!=1)&(row_angle.abs()>=7.5)
        return dict(column_angle_deg=column_angle,column_y_shift=column_shift,
          column_hazard_evidence=row_lean.any(-1).to(rgb.dtype),
          column_upright=col_upright.to(rgb.dtype),column_lean=col_lean.to(rgb.dtype),
          column_unknown=(~(col_upright|col_lean)).to(rgb.dtype),
          column_support=column_count.to(rgb.dtype),column_score=best_score,column_margin=col_margin,
          column_template_scores=col_angle_scores,column_group_scores=col_groups,
          row_angle_deg=row_angle,row_upright=row_upright.to(rgb.dtype),row_lean=row_lean.to(rgb.dtype),
          row_unknown=(~(row_upright|row_lean)).to(rgb.dtype),row_support=row_support.to(rgb.dtype),
          row_score=row_best,row_margin=row_margin,row_height_support=height_count.to(rgb.dtype),
          row_height_span=height_span,
          row_template_scores=row_scores,camera_origin=origin,
          metric_certified=torch.zeros_like(column_angle))


class LeanHazardLatch(nn.Module):
    """A supported positive lean view latches until episode reset.

    This state update does not decide which source to select. The controller
    should only mask a complete column when visible alternative inventory can
    still satisfy the remaining target quota. Sparse exact-inventory scenes
    require a closer re-observation instead of irrevocably discarding stock.

    The reader already requires visible vertical support, contrast above .40,
    and a per-row angle-group margin above .08. A later unknown or missed
    view must not erase that hazard: submillimetre alignment changes can
    remove a supported sidewall from the rasterized view. The planner may
    avoid this column only when independent remaining inventory suffices.

    state[B,8] = positive-view counts[4], latched hazard[4].
    The controller supplies eligible[B,4], nonzero only for the current
    selected column during approach / align. Unknown frames retain its count.
    Leaving the interval or selecting another column clears the old count;
    neither operation clears a latched hazard. Counts saturate at two.
    """

    def forward(self,evidence,state,eligible):
        eligible=(eligible>.5).to(state.dtype)
        evidence=(evidence>.5).to(state.dtype)*eligible
        count=(state[:,:4]+evidence).clamp(0,2)*eligible
        latched=(state[:,4:8]>.5)|(count>.5)
        next_state=torch.cat((count,latched.to(state.dtype)),-1)
        return {'hazard':latched.to(state.dtype),'state':next_state}


class SourceTopPhaseReader(nn.Module):
    """Diagnostic top-strip Y phase at the public negative-X endpoint.

    A phase is not an angle certificate: source-Y / camera calibration errors
    produce the same translation. This reader therefore returns observations
    and visibility, and deliberately makes no upright / lean assertion.
    """

    def __init__(self):
        super().__init__()
        self.features=FixedColorFeatures()
        self.register_buffer('camera_eef',torch.tensor([0.,-.100,.085]))
        self.register_buffer('camera_basis',_camera_basis(dtype=torch.float32))
        self.register_buffer('x_shifts',torch.linspace(-.003,.003,25))
        self.register_buffer('y_shifts',torch.linspace(-.004,.004,33))
        self.register_buffer('probes',torch.tensor([-.00125,.00125]))
        self.register_buffer('rows',torch.arange(20)*(.0088333333333333)-.0839166666666667)
        self.focal=128./math.tan(math.radians(35.))

    @staticmethod
    def _median(values,valid,fallback):
        n=valid.sum(-1,keepdim=True)
        ordered=torch.where(valid,values,torch.full_like(values,float('inf'))).sort(-1).values
        lo=((n-1).clamp_min(0)//2).long();hi=(n//2).long()
        med=(ordered.gather(-1,lo)+ordered.gather(-1,hi))/2
        return torch.where(n>0,med,fallback)

    def forward(self,rgb,eef,source_xy,column_x):
        rgb=F.interpolate(rgb.to(self.camera_eef.dtype),(256,256),mode='bilinear',align_corners=False)
        eef=eef.to(rgb);source_xy=source_xy.to(rgb);column_x=column_x.to(rgb)
        neutral,cookie=self.features(rgb)
        rotation=_rotation(eef[:,3:7]);origin=eef[:,:3]+torch.einsum('bij,j->bi',rotation,self.camera_eef)
        basis=rotation@self.camera_basis
        xx=(column_x[:,:,None,None,None,None]-.025+self.x_shifts[None,None,None,:,None,None]
            +self.probes[None,None,None,None,None,:])
        yy=(source_xy[:,1:2,None,None,None,None]+self.rows[None,None,:,None,None,None]
            +self.y_shifts[None,None,None,None,:,None])
        xx,yy=torch.broadcast_tensors(xx,yy)
        points=torch.stack((xx,yy,torch.full_like(xx,.781)),-1)
        local=torch.einsum('b...i,bij->b...j',points-origin[:,None,None,None,None,None],basis)
        depth=-local[...,2]
        pixel=torch.stack((local[...,0],-local[...,1]),-1)*(self.focal/depth.clamp_min(.01))[...,None]+127.5
        valid_pixel=(pixel[...,0]>2)&(pixel[...,0]<253)&(pixel[...,1]>2)&(pixel[...,1]<253)&(depth>.025)
        color=SourceLeanDetector._sample(cookie,pixel);gray=SourceLeanDetector._sample(neutral,pixel)
        contrast=color[...,1]*gray[...,0]*(1-color[...,0])*valid_pixel.all(-1).to(rgb.dtype)
        row_strength,x_index=contrast.amax(-1).max(-1)
        phase_profile=contrast.gather(-2,x_index[...,None,None].expand(-1,-1,-1,1,self.y_shifts.numel())).squeeze(-2)
        plateau=phase_profile>(row_strength[...,None]*.5)
        lower=torch.where(plateau,self.y_shifts,torch.full_like(phase_profile,1.)).amin(-1)
        upper=torch.where(plateau,self.y_shifts,torch.full_like(phase_profile,-1.)).amax(-1)
        phase=(lower+upper)/2;width=(upper-lower).clamp_min(0)
        row_x=column_x[:,:,None]+self.x_shifts[x_index]
        height=origin[:,2:3]-.781
        view=(height>.04)&(height<.40)&((origin[:,:1]-(column_x-.025))>.015)
        row_valid=(row_strength>.45)&(self.x_shifts[x_index].abs()<.00275)&(lower>-.00375)&(upper<.00375)&view[:,:,None]
        column_phase=self._median(phase,row_valid,torch.zeros_like(column_x[:,:,None])).squeeze(-1)
        n=row_valid.sum(-1)
        rms=torch.sqrt(((phase-column_phase[:,:,None]).square()*row_valid.to(rgb.dtype)).sum(-1)/n.clamp_min(1))
        ymin=torch.where(row_valid,self.rows,torch.full_like(phase,1.)).amin(-1)
        ymax=torch.where(row_valid,self.rows,torch.full_like(phase,-1.)).amax(-1)
        span=(ymax-ymin).clamp_min(0)
        column_valid=(n>=4)&(span>.025)&(rms<.001)
        return dict(column_phase=column_phase,column_valid=column_valid.to(rgb.dtype),column_support=n.to(rgb.dtype),
                    column_rms=rms,column_span=span,row_phase=phase,row_width=width,row_strength=row_strength,
                    row_valid=row_valid.to(rgb.dtype),row_x=row_x,phase_profile=phase_profile,
                    column_upright=torch.zeros_like(column_x),column_lean=torch.zeros_like(column_x),
                    column_unknown=torch.ones_like(column_x),metric_certified=torch.zeros_like(column_x))
