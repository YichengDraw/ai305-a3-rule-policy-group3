"""Initial target inventory from public RGB volume-profile evidence.

The published course initializes prefilled columns as a contiguous prefix at
8.5-mm pitch. The far endpoint remains visible when the near tray wall hides
the beginning. This small threshold network encodes that public construction
prior. It is used only before the first transfer, never to recount packed
groups placed by the actor. Arbitrary non-prefix prefills require another
reader and are not certified by this module.
"""
from __future__ import annotations

import torch
from torch import nn


class InitialPrefillReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('next_count',torch.arange(1,10,dtype=torch.float32))
        self.register_buffer('row',torch.arange(10,dtype=torch.float32))

    def forward(self,p):
        rows=p['target_rows'][:,:,None]
        # The chamfered visible upright material ends about 0.667 mm above
        # its center in local Y. Half a pitch is the midpoint between counts.
        first_center=-(rows-1)*.0085/2
        thresholds=first_center[...,None]+.000667+(self.next_count-.5)*.0085
        endpoint=p['target_column_occupied_y_bounds'][...,1]
        nonempty=(p['target_column_material_count']>.40).to(endpoint.dtype)
        profile_count=nonempty*(1+(endpoint[...,None]>thresholds).to(endpoint.dtype).sum(-1))
        nominal_count=p['target_occupancy'].sum(-1)
        count=torch.minimum(torch.maximum(profile_count,nominal_count),rows)
        count=count*p['target_valid'][:,:,None]
        mask=(self.row<count[...,None]).to(endpoint.dtype)
        valid=p['target_column_count_valid']
        return dict(count=count,mask=mask,valid=valid,
                    profile_count=profile_count,nominal_count=nominal_count)
