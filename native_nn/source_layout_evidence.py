"""Independent public-geometry evidence for the two source lattice pitches.

This does not change a controller or its state. It preserves the existing
two-visible-column rule and adds an explicit, conservative outer-column cue.
Only already measured public RGB geometry is accepted, never a scene ID.

The outer columns differ by 6 mm between the two published layouts, while
inner columns differ by only 2 mm. A single inner column is therefore never
used to identify layout. A 1.5 mm residual tolerance reuses the existing
WristColumnGeometry pitch-fit tolerance; a >3 mm competing-layout margin is
twice this tolerance. These are engineering evidence gates, not a certified
camera/pose error bound. The caller must inspect before contact and preserve
uncertainty if neither public cue is supported.
"""
from typing import Dict
import torch
from torch import Tensor, nn


class SourceLayoutEvidence(nn.Module):
    """All inputs/outputs are fixed-shaped Torch tensors.

    source_xy: [B,2] public RGB rim/frame estimate.
    source_axis_valid: [B,2] independent rim reader validity (X is required).
    column_x/column_valid/column_support: [B,4] WristColumnGeometry outputs.
    paired_layout: [B,2] and paired_layout_valid: [B,1] its existing outputs.

    layout/valid: strong evidence, not a mandatory replacement for unknown.
    lattice_origin_x is an optional cookie-lattice anchor derived from the
    same measured columns; it is not a replacement for the physical tray pose.
    Outputs observed_column_mask and predicted_column_x retain that distinction.
    """

    def __init__(self):
        super().__init__()
        self.register_buffer('layout_offsets',torch.tensor([
            [-.0756,-.0252,.0252,.0756],[-.0816,-.0272,.0272,.0816]]))
        self.register_buffer('outer_mask',torch.tensor([1.,0.,0.,1.]))
        self.tolerance_m=.0015
        self.margin_m=.003

    def forward(self,source_xy:Tensor,source_axis_valid:Tensor,
                column_x:Tensor,column_valid:Tensor,column_support:Tensor,
                paired_layout:Tensor,paired_layout_valid:Tensor)->Dict[str,Tensor]:
        dtype=source_xy.dtype
        strong_column=(column_valid>.5)&(column_support>=8.)
        # Keep exactly the caller's previous strong paired-cue requirement.
        any_weak=((column_valid>.5)&(column_support<8.)).any(-1,keepdim=True)
        pair_valid=(paired_layout_valid>.5)&(~any_weak)
        outer_valid=strong_column&(self.outer_mask[None]>.5)&(source_axis_valid[:,:1]>.5)
        delta=column_x-source_xy[:,:1]
        residual=(delta[:,None,:]-self.layout_offsets[None]).abs()
        narrow_good=(residual[:,0,:]<self.tolerance_m)&((residual[:,1,:]-residual[:,0,:])>self.margin_m)
        wide_good=(residual[:,1,:]<self.tolerance_m)&((residual[:,0,:]-residual[:,1,:])>self.margin_m)
        narrow_votes=(outer_valid&narrow_good).to(dtype)
        wide_votes=(outer_valid&wide_good).to(dtype)
        narrow=narrow_votes.any(-1,keepdim=True)
        wide=wide_votes.any(-1,keepdim=True)
        conflict=narrow&wide
        outer_layout=torch.cat(((narrow&~wide).to(dtype),(wide&~narrow).to(dtype)),-1)
        outer_layout_valid=(outer_layout.sum(-1,keepdim=True)>.5)
        layout=torch.where(pair_valid,paired_layout.to(dtype),outer_layout)
        valid=pair_valid|outer_layout_valid
        selected_offsets=layout@self.layout_offsets
        outer_support=narrow_votes*outer_layout[:,:1]+wide_votes*outer_layout[:,1:2]
        anchor_support=torch.where(pair_valid,strong_column.to(dtype),outer_support)
        anchor_count=anchor_support.sum(-1,keepdim=True)
        origin=((column_x-selected_offsets)*anchor_support).sum(-1,keepdim=True)/anchor_count.clamp_min(1.)
        origin=torch.where(valid,origin,source_xy[:,:1])
        predicted_x=origin+selected_offsets
        predicted_x=torch.where(valid,predicted_x,column_x)
        disagreement=pair_valid&outer_layout_valid&((paired_layout*outer_layout).sum(-1,keepdim=True)<.5)
        return {'layout':layout,'valid':valid.to(dtype),
                'paired_valid':pair_valid.to(dtype),'outer_valid':outer_layout_valid.to(dtype),
                'outer_layout':outer_layout,'outer_conflict':conflict.to(dtype),
                'pair_outer_disagreement':disagreement.to(dtype),
                'outer_residual_m':residual,'outer_column_evidence':torch.stack((narrow_votes,wide_votes),1),
                'lattice_origin_x':origin,'lattice_origin_valid':valid.to(dtype),
                'predicted_column_x':predicted_x,'observed_column_mask':strong_column.to(dtype),
                'metric_certified':torch.zeros_like(valid)}
