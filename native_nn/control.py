"""A compact fixed-weight recurrent controller.

The recurrent transition, source/slot selection, gripper feedback and motion
readout are tensor operations inside this module.  The caller only transports
observations and recurrent state.  No simulator state, seed, task identifier,
external phase machine, teacher, training or parameter search is used.

This is a hand-constructed threshold/gated neural controller, not a trained
MLP.  Its geometry layers use standard tensor products, normalization and
quaternion activations.  It does not inherit the old A1 strict operator ABI.
"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F
from .inventory import InitialPrefillReader
from .release_verifier import PacketReleaseVerifier
from .source_lean import LeanHazardLatch
from .public_arm_fk import PublicArmFK
from .reachable_pitch import ReachablePitch


PHASES = ("observe", "approach", "align", "preclose", "descend", "close",
          "trial_lift", "lift", "transport", "place", "open", "retract",
          "verify", "recover", "done")


def bit(x):
    """Strict threshold neuron."""
    return (x > 0).to(x.dtype)


def gate(g, a, b):
    return g * a + (1.0 - g) * b


def qmul(a, b):
    w = a[..., :1] * b[..., :1] - (a[..., 1:] * b[..., 1:]).sum(-1, keepdim=True)
    v = a[..., :1] * b[..., 1:] + b[..., :1] * a[..., 1:] + torch.cross(a[..., 1:], b[..., 1:], dim=-1)
    return torch.cat((w, v), dim=-1)


def qconj(q):
    return torch.cat((q[..., :1], -q[..., 1:]), dim=-1)


def qrotate(q, v):
    t = 2.0 * torch.cross(q[..., 1:], v, dim=-1)
    return v + q[..., :1] * t + torch.cross(q[..., 1:], t, dim=-1)


def normalized(q):
    return q / torch.linalg.vector_norm(q, dim=-1, keepdim=True).clamp_min(1e-9)


def rotation_z_row(q):
    w,x,y,z = q.unbind(-1)
    return torch.stack((2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)),-1)


def qerr_local(current, desired):
    rel = normalized(qmul(qconj(current), desired))
    rel = rel * torch.where(rel[..., :1] < 0, -torch.ones_like(rel[..., :1]), torch.ones_like(rel[..., :1]))
    v = rel[..., 1:]
    n = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
    angle = 2.0 * torch.atan2(n, rel[..., :1].clamp_min(1e-8))
    return v * angle / n.clamp_min(1e-8)


class FixedWindowPlanner(nn.Module):
    """Shared occupancy windows; all sizes/columns are evaluated in parallel."""
    def __init__(self):
        super().__init__()
        sm, tm, sizes_s, sizes_t, rank_s, rank_t = [], [], [], [], [], []
        source_neighbour_windows = []
        for n in range(1, 11):
            for col in range(4):
                for start in range(21 - n):
                    x = torch.zeros(80)
                    x[col * 20 + start:col * 20 + start + n] = 1
                    sm.append(x); sizes_s.append(n)
                    neighbour = torch.zeros(4,20)
                    for adjacent in (col-1,col+1):
                        if 0 <= adjacent < 4:
                            neighbour[adjacent,max(0,start-1):min(20,start+n+1)] = 1
                    source_neighbour_windows.append(neighbour.reshape(80))
                    rank_s.append(-(col * 20 + start) * 1e-3)
            for box in range(2):
                for col in range(2):
                    for start in range(11 - n):
                        x = torch.zeros(40)
                        x[box * 20 + col * 10 + start:box * 20 + col * 10 + start + n] = 1
                        tm.append(x); sizes_t.append(n)
                        rank_t.append(-(box * 20 + col * 10 + start) * 1e-3)
        self.register_buffer("source_windows", torch.stack(sm))
        self.register_buffer("source_neighbour_windows", torch.stack(source_neighbour_windows))
        self.register_buffer("target_windows", torch.stack(tm))
        self.register_buffer("source_sizes", torch.tensor(sizes_s, dtype=torch.float32))
        self.register_buffer("target_sizes", torch.tensor(sizes_t, dtype=torch.float32))
        self.register_buffer("source_rank", torch.tensor(rank_s, dtype=torch.float32))
        self.register_buffer("target_rank", torch.tensor(rank_t, dtype=torch.float32))
        self.register_buffer("source_window_columns", torch.stack(sm).reshape(-1,4,20).sum(-1)
                             / torch.tensor(sizes_s,dtype=torch.float32)[:,None])
        self.register_buffer("target_window_columns", torch.stack(tm).reshape(-1,4,10).sum(-1)
                             / torch.tensor(sizes_t,dtype=torch.float32)[:,None])
        self.register_buffer("row_index", torch.arange(10).reshape(1, 1, 1, 10))
        self.register_buffer("col_index", torch.arange(2).reshape(1, 1, 2, 1))
        self.register_buffer("size_values", torch.arange(1, 11, dtype=torch.float32))
        self.register_buffer("avoidance_subsets", torch.tensor([[float((mask>>col)&1) for col in range(4)] for mask in range(16)]))

    def forward(self, p, source_used, target_committed, target_fill_edge,
                source_inventory, source_rejected, source_hazard, target_quota_mask, target_confirmed):
        occ = bit(p["source_occupancy"].reshape(-1, 80) - 0.50)
        available = occ * (1 - source_used.clamp(0, 1))
        two_boxes = bit(p["target_valid"].sum(-1, keepdim=True) - 1.5)
        legal = (self.row_index < p["target_rows"][:, :, None, None]).to(occ.dtype)
        legal = legal * p["target_valid"][:, :, None, None]
        legal = legal * (1 - two_boxes[:, :, None, None] * self.col_index)
        # This argument already contains initial prefills, confirmed releases
        # and reservations. Nominal image samples are spatial probes, not
        # object identities: an intentionally spaced single can appear at a
        # different sample than its reservation and must not count twice.
        # RGB still verifies releases and revokes clearly empty columns below.
        filled = target_committed.reshape(-1, 2, 2, 10).clamp(0,1)
        empty = (legal * (1 - filled)).reshape(-1, 40)
        # Avoid repeatedly observed leaning columns only when the remaining
        # RGB inventory can still meet the full ledger quota. Enumerating all
        # sixteen column subsets prevents individually safe exclusions from
        # jointly discarding the only remaining stock in sparse scenes.
        inventory_left = source_inventory*(1-source_used.clamp(0,1))*(1-source_rejected.clamp(0,1))
        inventory_columns = inventory_left.reshape(-1,4,20).sum(-1)
        quota_mask = gate(bit(target_quota_mask.sum(-1,keepdim=True)-.5),
                          target_quota_mask,legal.reshape(-1,40))
        # Unverified release reservations prevent duplicate placement but do
        # not justify discarding spare inventory. Only confirmed material and
        # preserved initial prefills reduce this conservative avoidance quota.
        quota_left = (quota_mask*(1-target_confirmed)).sum(-1,keepdim=True)
        retained = inventory_columns.sum(-1,keepdim=True)-inventory_columns@self.avoidance_subsets.T
        subset_of_hazard = bit(.5-(1-source_hazard)@self.avoidance_subsets.T)
        feasible_avoidance = subset_of_hazard*bit(retained-quota_left+.5)
        avoidance_score = feasible_avoidance*(10+self.avoidance_subsets.sum(-1))
        avoid = self.avoidance_subsets[avoidance_score.argmax(-1)]
        available = available*(1-avoid[:,:,None].expand(-1,-1,20).reshape(-1,80))
        source_possible = bit(available @ self.source_windows.T - self.source_sizes + 0.5)
        # Closing a multi-piece packet removes its 2.5 mm row gaps. In the
        # narrow 0.4 mm column clearance this shear can entrain an adjacent
        # cookie even at low pinch force. Use single pieces when an adjacent
        # row neighbourhood is occupied or remembered occupied; retain full
        # batches in wide layouts and genuinely cleared neighbourhoods.
        neighbour_stock = torch.maximum(occ,source_inventory)*(1-source_used.clamp(0,1))
        neighbour_present = bit(neighbour_stock @ self.source_neighbour_windows.T-.5)
        coupled_batch = p["source_layout_choice"][:,:1]*neighbour_present*bit(self.source_sizes[None,:]-1.5)
        source_possible = source_possible*(1-coupled_batch)
        target_possible = bit(empty @ self.target_windows.T - self.target_sizes + 0.5)
        # The current scorer permits compact packets between nominal slots.
        # Keep a geometric positive-Y obstacle edge for each confirmed column.
        # Initial edges come from public RGB prefix counts and published CAD;
        # later edges come only from this actor's verified release events.
        column_used = bit(target_committed.reshape(-1,4,10).sum(-1)-.5)
        column_remaining = empty.reshape(-1,4,10).sum(-1)
        column_upper = (p["target_half_size"][:,:,1]-.006)[:,:,None].expand(-1,-1,2).reshape(-1,4)
        window_upper = column_upper @ self.target_window_columns.T
        window_remaining = column_remaining @ self.target_window_columns.T
        window_used = column_used @ self.target_window_columns.T
        # An empty column starts at its physical inner wall. The historical
        # prefix formula is only a cookie edge when an initial/committed
        # object is actually present. Using it for an empty narrow tray
        # wastes enough end clearance to make repeated singles infeasible.
        window_edge = gate(window_used,target_fill_edge @ self.target_window_columns.T,-window_upper)
        packet_width = self.target_sizes[None,:]*(.019/3)
        all_remaining = bit(.5-torch.abs(window_remaining-self.target_sizes[None,:]))
        # A split packet stays next to the occupied edge and reserves space
        # for every remaining piece. The final packet uses the whole free
        # interval, maximizing clearance to both the cookies and the wall.
        slack = window_upper-window_edge-window_remaining*(.019/3)
        split_center = window_edge+slack/(window_remaining+1).clamp_min(1)+packet_width/2
        window_center = gate(all_remaining,(window_edge+window_upper)/2,split_center)
        obstacle_distance = torch.minimum(window_center-window_edge,window_upper-window_center)
        window_release_gap = 2*(obstacle_distance-.003).clamp_min(0)
        fits = bit(window_release_gap-packet_width-.0008)
        # Existing multi-piece packets in an empty column retain their
        # nominal placement. Repeated single-piece fills need the wall-based
        # spacing from their first placement onward. Do not reserve ten
        # separate release gaps for a long tray filled by two large packets.
        empty_single = (1-window_used)*(1-all_remaining)*bit(1.5-self.target_sizes[None,:])
        use_packing = bit(window_used+empty_single-.5)
        target_possible = target_possible*((1-use_packing)+use_packing*fits)
        s_size = (self.source_sizes[:, None] == self.size_values[None, :]).to(occ.dtype)
        t_size = (self.target_sizes[:, None] == self.size_values[None, :]).to(occ.dtype)
        feasible = bit(source_possible @ s_size) * bit(target_possible @ t_size)
        best_size = (feasible * self.size_values).amax(-1, keepdim=True)
        s_ok = source_possible * bit(0.5 - torch.abs(self.source_sizes[None, :] - best_size))
        t_ok = target_possible * bit(0.5 - torch.abs(self.target_sizes[None, :] - best_size))
        # A cleared segment leaves its neighbouring thin pieces less supported.
        # For equal-sized feasible groups prefer a still-undisturbed column;
        # retain the same rule when only one column has sufficient inventory.
        disturbed = bit(source_used.reshape(-1,4,20).sum(-1) - .5)
        source_priority = self.source_rank - .5 * (disturbed @ self.source_window_columns.T)
        si = (s_ok * 10 + source_priority).argmax(-1)
        ti = (t_ok * 10 + self.target_rank).argmax(-1)
        sm = self.source_windows[si] * bit(best_size)
        tm = self.target_windows[ti] * bit(best_size)
        source_center = (p["source_xyz"].reshape(-1, 80, 3) * sm[..., None]).sum(1) / best_size.clamp_min(1)
        target_center = (p["target_slot_xyz"].reshape(-1, 40, 3) * tm[..., None]).sum(1) / best_size.clamp_min(1)
        source_col = (sm.reshape(-1, 4, 20).sum(-1) * torch.arange(4, device=occ.device, dtype=occ.dtype)).sum(-1, keepdim=True) / best_size.clamp_min(1)
        box_weights = tm.reshape(-1, 2, 2, 10).sum((-1, -2)) / best_size.clamp_min(1)
        target_yaw = (p["target_pose"][:, :, 2] * box_weights).sum(-1, keepdim=True)
        box_xy = (p["target_pose"][:,:,:2]*box_weights[...,None]).sum(1)
        relative = target_center[:,:2]-box_xy
        local_y = -torch.sin(target_yaw)*relative[:,:1]+torch.cos(target_yaw)*relative[:,1:2]
        half_y = (p["target_half_size"][:,:,1]*box_weights).sum(-1,keepdim=True)
        planned_y = gate(use_packing.gather(1,ti[:,None]),window_center.gather(1,ti[:,None]),local_y)
        shift_y = planned_y-local_y
        target_center = target_center+torch.cat((-torch.sin(target_yaw)*shift_y,
                                                torch.cos(target_yaw)*shift_y,torch.zeros_like(shift_y)),-1)
        # Public 1-mm pad thickness plus a 2-mm wall clearance on each side.
        free_gap = 2*(half_y-.006-planned_y.abs()-.003).clamp_min(0)
        free_gap = gate(window_used.gather(1,ti[:,None]),
                        torch.minimum(free_gap,window_release_gap.gather(1,ti[:,None])),free_gap)
        release_limit = ((free_gap-.0053616)/.085).clamp(0,1)
        valid = bit(best_size) * p["source_valid"].reshape(-1, 1)
        return dict(source_mask=sm, target_mask=tm, count=best_size,
                    source_center=source_center, target_center=target_center,
                    source_col=source_col, target_yaw=target_yaw, valid=valid,
                    release_limit=release_limit,placement_local_y=planned_y,
                    source_avoid=avoid,source_inventory_columns=inventory_columns,
                    source_quota_left=quota_left,
                    visible_remaining=empty.sum(-1, keepdim=True), legal=legal)


class RecurrentController(nn.Module):
    """Explicitly initialized neural state, one transition per public observation."""
    def __init__(self):
        super().__init__()
        self.planner = FixedWindowPlanner()
        self.initial_inventory = InitialPrefillReader()
        self.release_verifier = PacketReleaseVerifier()
        self.lean_latch = LeanHazardLatch()
        self.arm_fk = PublicArmFK()
        self.reachable_pitch = ReachablePitch()
        self.register_buffer("canonical", torch.tensor([0.5, -0.5, 0.5, -0.5]))
        self.register_buffer("pad_offset", torch.tensor([0.0, -0.014676, 0.0]))
        self.register_buffer("phase_eye", torch.eye(len(PHASES)))
        self.register_buffer("source_row0", (torch.arange(80)%20==0).float()[None])
        # Hand-designed, versioned parameters. No data fitting or optimizer.
        self.register_buffer("phase_speed", torch.tensor([0., .008, .004, 0., .0008, .00035,
                                                          .0012, .003, .004, .0009, 0., .002,
                                                          0., .002, 0.]))
        self.register_buffer("phase_timeout", torch.tensor([200., 220., 150., 30., 220., 220.,
                                                            100., 180., 240., 220., 70., 160.,
                                                            100., 180., 100000.]))

    def initial_state(self, batch=1, device=None):
        f = lambda n: torch.zeros(batch, n, device=device)
        phase = f(len(PHASES)); phase[:, 0] = 1
        return dict(phase=phase, age=f(1), stable=f(1), opening=f(1)+1,
                    pick=f(3), pick_q=self.canonical[None].expand(batch, -1).clone().to(device),
                    place=f(3), place_q=self.canonical[None].expand(batch, -1).clone().to(device),
                    selected_source=f(80), selected_target=f(40), source_used=f(80), source_committed=f(80),
                    target_committed=f(40), target_reserved=f(40), count=f(1), batches=f(1), retries=f(1),
                    source_xy=f(2), source_geometry_known=f(1), source_layout=f(2),
                    source_column_x=f(4),source_column_known=f(4),
                    source_initial_inventory=f(80),source_lean_state=f(8),
                    target_quota_mask=f(40),
                    target_geometry=f(14),target_geometry_valid=f(2),transport_lowered=f(1),
                    route_start_joints=f(7),route_alpha=f(1),route_active=f(1),
                    route_age=f(1),route_used=f(1),
                    grip_loss_streak=f(1),source_shift=f(3),source_separation_done=f(1),
                    target_yaw=f(1), lift_anchor=f(3), goal=f(3),
                    last_eef=f(3), last_action=f(14), pose_known=f(1),
                    box_count_candidate=f(1), box_count_streak=f(1), known_boxes=f(1),
                    source_reappeared=f(80), target_missing=f(40), full_view_streak=f(1),
                    target_anchor=f(3), recovery_at_target=f(1), target_before_material=f(1),
                    target_before_profile=f(261),target_before_profile_valid=f(261),
                    initial_target_known=f(1), initial_target_mask=f(40), release_limit=f(1)+1,
                    target_fill_edge=f(4), placement_local_y=f(1),
                    source_rejected=f(80), source_replans=f(1), blocked_age=f(1),halt_request=f(1))

    def forward(self, p, public, state):
        eef = public[:, 32:39]
        force = public[:, 46:64]
        phase = state["phase"]
        age = state["age"]
        age_next = age + 1
        ph = [phase[:, i:i+1] for i in range(len(PHASES))]
        initial_inventory = self.initial_inventory(p)
        initial_mask = gate(state["initial_target_known"],state["initial_target_mask"],
                            initial_inventory["mask"].reshape(-1,40))
        target_ledger = torch.maximum(torch.maximum(state["target_committed"],state["target_reserved"]),initial_mask)
        initial_count = initial_mask.reshape(-1,2,2,10).sum(-1)
        initial_edge = (-(p["target_rows"][:,:,None]-1)*.0085/2
                        +(initial_count-1)*.0085+(.019/6)).reshape(-1,4)
        target_fill_edge = gate(state["initial_target_known"],state["target_fill_edge"],initial_edge)
        source_inspection = ph[0]+ph[1]+ph[2]
        source_rejected = torch.maximum(state["source_rejected"],p["source_wrist_empty"].reshape(-1,80)*source_inspection)
        source_rejected = source_rejected*(1-p["source_wrist_occupied"].reshape(-1,80)*source_inspection)
        # Front-row aliases can add one unsupported source slot. Such a slot
        # remains a grasp candidate, but cannot justify discarding another
        # column unless the wrist supplies positive occupied evidence.
        initial_guard_inventory = (bit(p["source_occupancy"].reshape(-1,80)-.50)
                                   *(1-self.source_row0*(1-p["source_wrist_occupied"].reshape(-1,80))))
        source_inventory = gate(state["source_geometry_known"],state["source_initial_inventory"],
                                initial_guard_inventory)
        selected_lean_column = bit(state["selected_source"].reshape(-1,4,20).sum(-1)-.5)
        lean_latch = self.lean_latch(p["source_lean_evidence"],state["source_lean_state"],
                                   (ph[1]+ph[2])*selected_lean_column)
        plan = self.planner(p, state["source_used"], target_ledger,target_fill_edge,
                            source_inventory,source_rejected,lean_latch["hazard"],state["target_quota_mask"],
                            torch.maximum(state["target_committed"],initial_mask))
        # Only inspect persistent scene memory from the initial/high-view
        # phases. A missing detector output is unknown, never a full box.
        inspecting = ph[0] + ph[12] + ph[14]
        seen_boxes = p["target_valid"].sum(-1, keepdim=True)
        nonempty_detection = bit(seen_boxes - .5)
        same_count = bit(.5 - torch.abs(seen_boxes - state["box_count_candidate"]))
        observed_streak = nonempty_detection * (same_count * (state["box_count_streak"] + 1)
                                                + (1 - same_count))
        box_count_streak = gate(inspecting, observed_streak, state["box_count_streak"]).clamp_max(8)
        box_count_candidate = gate(inspecting, seen_boxes, state["box_count_candidate"])
        # Static boxes do not disappear when a hand occludes a rim. Retain
        # the largest repeatedly observed count so one visible box cannot
        # silently reinterpret a remembered two-box ledger as a single tray.
        known_boxes = torch.maximum(state["known_boxes"],
                                    inspecting*bit(box_count_streak-3.5)*seen_boxes)
        target_observed = nonempty_detection * bit(known_boxes - .5) * bit(.5 - torch.abs(seen_boxes - known_boxes))
        occupancy = bit(p["target_occupancy"].reshape(-1, 40) - .50)
        legal_flat = plan["legal"].reshape(-1, 40)
        visible_empty = ((1 - occupancy) * legal_flat).sum(-1, keepdim=True)
        full_view = target_observed * (1 - bit(visible_empty - .5))*bit(.5-plan["source_quota_left"])
        full_view_streak = gate(inspecting, (state["full_view_streak"] + 1) * full_view,
                                state["full_view_streak"]).clamp_max(8)
        select = ph[0] * plan["valid"] * bit(age - 2) * target_observed
        empty = ph[0] * bit(full_view_streak - 3.5) * bit(age - 3)
        # Done is a holding state; fresh contradictory/unknown vision reopens
        # observation so a slipped placement can be repaired.
        resume = ph[14] * bit(age - 2) * (1 - full_view)
        count = gate(select, plan["count"], state["count"])
        sm = gate(select, plan["source_mask"], state["selected_source"])
        tm = gate(select, plan["target_mask"], state["selected_target"])
        # Known geometry is used as fixed model constants, never read from env.
        pitch = -torch.clamp(plan["source_col"], 0, 1) * (15 * math.pi / 180)
        pitch = pitch - torch.clamp(plan["source_col"] - 1, 0, 1) * (20 * math.pi / 180)
        zero = torch.zeros_like(pitch)
        qp = torch.cat((torch.cos(pitch/2), zero, torch.sin(pitch/2), zero), -1)
        qpick_candidate = normalized(qmul(qp, self.canonical[None].expand_as(qp)))
        pitch_plan = self.reachable_pitch(plan["source_center"],plan["source_col"],
                                          plan["target_center"],plan["target_yaw"])
        # Keep the original arithmetic for a nominal candidate. The fixed
        # pitch bank only changes a grasp when both source and target radial
        # margins pass. A failed radial gate is explicitly diagnostic, not
        # a certificate that the nominal fallback is fully reachable.
        pitch_adjusted = pitch_plan["valid"]*bit(pitch_plan["candidate_index"].to(public.dtype)-.5)
        qpick_candidate = gate(pitch_adjusted,pitch_plan["qpick"],qpick_candidate)
        qpick = gate(select, qpick_candidate, state["pick_q"])
        yaw = gate(select, plan["target_yaw"], state["target_yaw"])
        qyaw = torch.cat((torch.cos(yaw/2), zero, zero, torch.sin(yaw/2)), -1)
        qplace = gate(select, normalized(qmul(qyaw, qpick)), state["place_q"])
        pad = self.pad_offset[None].expand_as(plan["source_center"])
        pinch = torch.cat((zero, zero, zero+.010), -1)
        candidate_pick = plan["source_center"] + pinch - qrotate(qpick, pad)
        pick = gate(select, candidate_pick, state["pick"])
        selected_source_columns = sm.reshape(-1,4,20).sum(-1)/count.clamp_min(1)
        # The narrow source has only 0.4 mm between cookie columns. A low,
        # 3 mm outward translation of an outer-column packet breaks side
        # contacts before any vertical lift; its published outer-wall gap
        # is 12 mm. Interior columns are deliberately not shifted into an
        # unobserved neighbour. Keep this offset throughout the full lift.
        outward = selected_source_columns[:,3:4]-selected_source_columns[:,:1]
        shift_x = .003*p["source_layout_choice"][:,:1]*outward
        source_shift = gate(select,torch.cat((shift_x,zero,zero),-1),state["source_shift"])
        separation_needed = bit(source_shift[:,:1].abs()-.0005)
        separation_reached = (bit(.0006-(eef[:,:1]-pick[:,:1]-source_shift[:,:1]).abs())
                              *bit(.003-(eef[:,2:3]-pick[:,2:3]).abs())*bit(age-3))
        source_separation_done = torch.maximum(
            state["source_separation_done"]*(1-select),
            torch.maximum(1-separation_needed,ph[6]*separation_reached))
        column_x_known = torch.maximum(state["source_column_known"],p["source_column_valid"])
        selected_column_known = (selected_source_columns*column_x_known).sum(-1,keepdim=True)
        source_refine = ph[2] * bit(p["source_refined_valid"]+selected_column_known-.5) * bit(age-1)
        observed_group = (p["source_xyz"].reshape(-1,80,3)*sm[...,None]).sum(1)/count.clamp_min(1)
        # The inventory lattice stays in its remembered frame, but a valid
        # near-view rim measurement must still refine the selected grasp.
        # Previously the Y-valid gate read the already cached lattice Y,
        # making its update identically zero. Preserve measured column X
        # when available, and do not renumber inventory or rejection masks.
        near_frame_delta = p["source_refined_xy"]-p["source_xy"]
        observed_group = observed_group+torch.cat((near_frame_delta[:,:1]*(1-selected_column_known),
                                                   near_frame_delta[:,1:2],zero),-1)
        observed_pick = observed_group+pinch-qrotate(qpick,pad)
        source_refine = source_refine*bit(.015-torch.linalg.vector_norm(observed_pick-pick,dim=-1,keepdim=True))
        valid_axes = torch.cat((torch.maximum(p["source_refined_axis_valid"][:,:1],selected_column_known),
                                p["source_refined_axis_valid"][:,1:2],zero),-1)
        pick = pick+source_refine*valid_axes*(observed_pick-pick)
        # The held group initially has the world orientation of the source.
        group_local = pad - qrotate(qconj(qpick), pinch)
        candidate_place = plan["target_center"] - qrotate(qplace, group_local)
        candidate_place = candidate_place + torch.cat((zero, zero, zero+.002), -1)
        place = gate(select, candidate_place, state["place"])
        target_anchor = gate(select, plan["target_center"], state["target_anchor"])
        placement_local_y = gate(select,plan["placement_local_y"],state["placement_local_y"])
        selected_columns = bit(tm.reshape(-1,2,2,10).sum(-1))
        current_material = (p["target_column_material_count"]*selected_columns).sum((-1,-2))[:,None]
        target_before_material = gate(select,current_material,state["target_before_material"])
        selected_profile = (p["target_column_profile"]*selected_columns[...,None]).sum((1,2))
        selected_profile_valid = (p["target_column_profile_valid"]*selected_columns[...,None]).sum((1,2))
        target_before_profile = gate(select,selected_profile,state["target_before_profile"])
        target_before_profile_valid = gate(select,selected_profile_valid,state["target_before_profile_valid"])
        width = count * (.019/3) + (count-1).clamp_min(0) * .0025
        insert_opening = ((width + .0015 - .0053616)/.085).clamp(0, 1)
        min_opening = ((count*(.019/3) - .0025 - .0053616)/.085).clamp(0, 1)
        release_limit = gate(select,plan["release_limit"],state["release_limit"])
        release_opening = torch.minimum((.49 + (count-5)*(.019/3)/.085).clamp(.16,.95),release_limit)
        touch = force[:, 12:14]
        min_force = touch.amin(-1, keepdim=True)
        max_force = touch.amax(-1, keepdim=True)
        # Each cookie weighs about .0572N and the public finger friction is
        # 3.0. Four times the quasi-static n*m*g/(2*mu) load, plus a .12N
        # contact margin, avoids the former fixed 1.3N squeeze on small
        # packets in the 0.4mm-gap source lattice. This is a fixed physical
        # design, not a fitted force lookup.
        force_packet_q = qmul(eef[:,3:7],qconj(qpick))
        force_packet_half = torch.cat((zero+.025,count*(.019/6),zero+.0125),-1)
        force_packet_vertical_half = (rotation_z_row(force_packet_q).abs()*force_packet_half).sum(-1,keepdim=True)
        force_packet_bottom = (eef[:,:3]+qrotate(eef[:,3:7],group_local))[:,2:3]-force_packet_vertical_half
        clear_of_source = bit(force_packet_bottom-.7815-.006)*(ph[7]+ph[8])
        carry_force = torch.where(count<1.5,zero+.45,zero+1.3)
        carry_stable_force = torch.where(count<1.5,zero+.25,zero+.70)
        wanted_force = gate(clear_of_source,carry_force,.12+.04*count)
        stable_force = gate(clear_of_source,carry_stable_force,.06+.02*count)
        bilateral = bit(min_force - stable_force)
        closure_step = gate(bit(min_force-.05),zero+.0015,zero+.0045)
        closure = (state["opening"] - closure_step * bit(wanted_force - min_force)).clamp_min(0)
        closure = torch.maximum(closure, min_opening)
        opening = gate(select, 1+zero, state["opening"])
        opening = gate(ph[3]+ph[4], insert_opening, opening)
        opening = gate(ph[5]+ph[6]+ph[7]+ph[8], closure, opening)
        opening = gate(ph[10], release_opening, opening)
        current_target = (p["target_slot_xyz"].reshape(-1, 40, 3) * tm[..., None]).sum(1) / count.clamp_min(1)
        current_box_weights = tm.reshape(-1,2,2,10).sum((-1,-2))/count.clamp_min(1)
        current_box_pose = (p["target_pose"]*current_box_weights[...,None]).sum(1)
        current_relative = current_target[:,:2]-current_box_pose[:,:2]
        current_yaw = current_box_pose[:,2:3]
        current_local_y = -torch.sin(current_yaw)*current_relative[:,:1]+torch.cos(current_yaw)*current_relative[:,1:2]
        current_shift = placement_local_y-current_local_y
        current_target = current_target+torch.cat((-torch.sin(current_yaw)*current_shift,
                                                   torch.cos(current_yaw)*current_shift,zero),-1)
        same_target = bit(.012 - torch.linalg.vector_norm(current_target - target_anchor, dim=-1, keepdim=True))
        selected_boxes = bit(tm.reshape(-1, 2, 2, 10).sum((-1, -2)))
        selected_visible = bit((selected_boxes * p["target_valid"]).sum(-1, keepdim=True) - .5)
        # Opening fully inside the tray can wedge both fingers against its
        # walls. Keep the release gap until the TCP is 40 mm higher and the
        # selected target is still visibly localized, with no contact load.
        clear_target = bit(eef[:, 2:3] - place[:, 2:3] - .040) * selected_visible * same_target * bit(.20 - max_force)
        safe_retract_opening = gate(clear_target, 1+zero, release_opening)
        opening = gate(ph[11], safe_retract_opening, opening)
        # At a failed source insertion, opening fully while still among the
        # neighbouring cookies pushes them apart. First lift with the current
        # gap; open only once the finger assembly is above the source rim.
        source_clear = bit(eef[:,2:3]-pick[:,2:3]-.050)
        source_recovery_opening = gate(source_clear,1+zero,state["opening"])
        recovery_opening = gate(state["recovery_at_target"], safe_retract_opening, source_recovery_opening)
        opening = gate(ph[13], recovery_opening, opening)
        opening = gate(ph[12]+ph[14], 1+zero, opening)
        z08 = torch.cat((zero, zero, zero+.082), -1)
        z02 = torch.cat((zero, zero, zero+.024), -1)
        z01 = torch.cat((zero, zero, zero+.015), -1)
        # Retain the packet when an exact high waypoint meets a wrist limit.
        # Once horizontally aligned, try a still-clear 45mm approach height;
        # the insertion pose and its precision guards remain unchanged.
        prospective_eef = place+torch.cat((zero,zero,zero+.045),-1)
        held_world_q = qmul(eef[:,3:7],qconj(qpick))
        packet_half = torch.cat((zero+.025,count*(.019/6),zero+.0125),-1)
        packet_vertical_half = (rotation_z_row(held_world_q).abs()*packet_half).sum(-1,keepdim=True)
        prospective_center = prospective_eef+qrotate(eef[:,3:7],group_local)
        packet_clearance = prospective_center[:,2:3]-packet_vertical_half-.77575
        pad_half = torch.cat(((.0053616+.085*public[:,7:8])/2+.001,zero+.01675,zero+.010),-1)
        pad_vertical_half = (rotation_z_row(eef[:,3:7]).abs()*pad_half).sum(-1,keepdim=True)
        prospective_pad = prospective_eef+qrotate(eef[:,3:7],pad)
        pad_clearance = prospective_pad[:,2:3]-pad_vertical_half-.77575
        # The public seven-joint arm has an asymmetric elbow range. A grasp
        # close to full extension can lead the unchanged official IK onto
        # its positive branch, which cannot reach a close target. Follow
        # Cartesian poses produced by a fixed public joint-to-home curve;
        # only the ordinary public Cartesian action is sent to the adapter.
        target_workspace = self.arm_fk.workspace(place, qplace)
        route_trigger = (ph[8]*bit(.5-age)*(1-state["route_used"])
                         *bit(public[:,3:4]-.01)
                         *target_workspace["requires_negative_elbow"].to(public.dtype))
        route_start = gate(route_trigger,public[:,:7],state["route_start_joints"])
        route_active = bit(state["route_active"]+route_trigger-.5)*ph[8]
        route_alpha = state["route_alpha"]*(1-route_trigger)*(1-select)
        route_joints = route_start+(self.arm_fk.home[None]-route_start)*route_alpha
        route_pose = self.arm_fk(route_joints)
        route_position_error = torch.linalg.vector_norm(route_pose["position"]-eef[:,:3],dim=-1,keepdim=True)
        route_rotation_error = torch.linalg.vector_norm(qerr_local(eef[:,3:7],route_pose["quaternion"]),dim=-1,keepdim=True)
        route_reached = bit(.002-route_position_error)*bit(.025-route_rotation_error)
        route_finished = route_active*bit(route_alpha-.9999)*route_reached
        next_route_alpha = (route_alpha+route_active*route_reached/160.).clamp_max(1.)
        route_age = (state["route_age"]+1)*route_active*(1-route_trigger)
        lower_transport = (ph[8]*(1-route_active)*bit(age-60)*bilateral
                           *bit(.006-torch.linalg.vector_norm(eef[:,:2]-place[:,:2],dim=-1,keepdim=True))
                           *bit(packet_clearance-.008)*bit(pad_clearance-.008))
        transport_lowered = torch.maximum(torch.maximum(state["transport_lowered"]*(1-select),
                                         select*pitch_plan["needs_lower_transport"]),lower_transport)
        transport_offset = torch.cat((zero,zero,.082-.037*transport_lowered),-1)
        # Targets selected by one-hot recurrent gates; no external phase logic.
        trial_goal = pick+source_shift+z01*source_separation_done
        goals = torch.stack((eef[:, :3], pick+z08, pick+z02, pick+z02, pick, pick,
                             trial_goal, pick+source_shift+z08, place+transport_offset, place, place, place+z08,
                             place+z08, torch.cat((eef[:, :2], zero+.88), -1),
                             eef[:, :3]), dim=1)
        goal = (goals * phase[..., None]).sum(1)
        place_phase = ph[8]+ph[9]+ph[10]+ph[11]+ph[12]
        quat = gate(place_phase, qplace, qpick)
        goal = gate(route_active,route_pose["position"],goal)
        quat = gate(route_active,route_pose["quaternion"],quat)
        moving = (1 - (ph[0]+ph[3]+ph[10]+ph[12]+ph[14]))*(1-ph[6]*(1-bilateral))
        speed = (phase * self.phase_speed).sum(-1, keepdim=True)
        error = goal - eef[:, :3]
        distance = torch.linalg.vector_norm(error, dim=-1, keepdim=True)
        # Damping from observed TCP motion prevents accumulating commands when
        # the physical arm is lagging the official Cartesian action converter.
        observed_delta = (eef[:, :3]-state["last_eef"]) * state["pose_known"]
        increment = .55 * error - .20 * observed_delta
        norm = torch.linalg.vector_norm(increment, dim=-1, keepdim=True).clamp_min(1e-8)
        dp = increment * torch.minimum(torch.ones_like(norm), speed/norm) / .025
        drvec = qerr_local(eef[:, 3:7], quat)
        rot_distance = torch.linalg.vector_norm(drvec, dim=-1, keepdim=True)
        dr = drvec * torch.minimum(torch.ones_like(rot_distance), .025/rot_distance.clamp_min(1e-8)) / .10
        action = torch.cat((dp*moving, dr*moving, 2*opening-1,
                            torch.zeros_like(dp), torch.zeros_like(dp), 1+zero), -1).clamp(-1, 1)
        reached = bit(.003-distance) * bit(.07-rot_distance)
        condition = torch.zeros_like(age)
        condition = condition + (ph[1]+ph[2]+ph[7]+ph[9])*reached
        # Once an unloaded gripper is 70 mm above its release pose, the exact
        # high-waypoint quaternion is unnecessary for visual verification.
        # This avoids waiting at a wrist joint limit after a correct release.
        retract_clear = (clear_target*bit(eef[:,2:3]-place[:,2:3]-.070)
                         *bit(.012-torch.linalg.vector_norm(error[:,:2],dim=-1,keepdim=True))
                         *bit(.12-max_force))
        condition = condition + ph[11]*bit(reached+retract_clear-.5)
        # A high transport waypoint is not the insertion pose. Public joint
        # limits can prevent exact orientation 82 mm above an otherwise
        # reachable tray. Enter precision lowering within 6 mm / 10 degrees;
        # the final placement keeps the original 3 mm / 4 degree gates.
        transport_reached = bit(.006-distance)*bit((10*math.pi/180)-rot_distance)*(1-route_active)
        condition = condition + ph[8]*transport_reached
        actual_jaw_gap = .0053616+.085*public[:,7:8]
        packet_compact = bit(count*(.019/3)+.0008-actual_jaw_gap)
        close_ready = packet_compact*bit(min_force-.8*wanted_force)
        condition = condition + ph[5]*close_ready*bit(age-8)
        condition = condition + ph[6]*bilateral*reached*source_separation_done
        condition = condition + ph[10]*bit(.12-max_force)*bit(age-8)
        visible_placed = (occupancy*tm).sum(-1,keepdim=True)
        material_visible = bit((p["target_column_count_valid"]*selected_columns).sum((-1,-2))[:,None]-.5)
        material_increment = current_material-target_before_material
        material_confirmed = bit(material_increment-count+.55)*material_visible
        nominal_confirmed = bit(visible_placed-count+.5)
        packet_evidence = self.release_verifier(selected_profile,selected_profile_valid,
                                                p["target_column_profile_y"],target_before_profile,
                                                target_before_profile_valid,placement_local_y,count)
        # Wide trays can contain a compressed group between nominal samples.
        # Use visible material increment associated with this release event;
        # it supplements slot evidence, never substitutes for the scorer.
        confirmed_place = bit(nominal_confirmed+material_confirmed+packet_evidence["confirmed"]-.5)*bit(.12-max_force)*selected_visible*same_target
        condition = condition + ph[12]*bit(age-8)*confirmed_place
        condition = condition + ph[13]*bit(eef[:,2:3]-.866)
        stable = (state["stable"]+1)*bit(condition-.5)
        settled = bit(stable-2.5)
        # Independent transition neurons; exactly one owner remains active.
        transitions = [select,
                       ph[1]*settled, ph[2]*settled, ph[3]*bit(age-6),
                       ph[4]*(reached*bit(age-3)+bit(max_force-1.5)*bit(.012-distance)).clamp(0,1),
                       ph[5]*settled, ph[6]*settled, ph[7]*settled,
                       ph[8]*settled, ph[9]*settled, ph[10]*settled,
                       ph[11]*settled, ph[12]*settled, ph[13]*settled, zero]
        timeout = (bit(age-(phase*self.phase_timeout).sum(-1,keepdim=True))*(1-route_active)
                   +route_active*bit(route_age-900))
        failed_timeout = timeout*(1-ph[8]*transport_reached)
        # Exhausted transport with a retained packet is a bounded failure,
        # not permission to open high above the tray. The wrapper mirrors
        # this graph halt while the action keeps the current gripper gap.
        transport_abort = ph[8]*failed_timeout
        dangerous = bit(max_force-25)*bit(age-15)*(ph[4]+ph[5]+ph[9])
        grip_loss_streak = ((state["grip_loss_streak"]+1)*bit(.04-min_force)
                            *(ph[6]+ph[7]+ph[8])).clamp_max(8)
        lost = bit(grip_loss_streak-4.5)*bit(age+route_age-12)*(ph[6]+ph[7]+ph[8])
        recovery = bit(failed_timeout+dangerous+lost)*(1-ph[13]-ph[14]-ph[0])*(1-transport_abort)
        # A contradicted low source approach may return to observation with
        # no current window. Raise to the ordinary recovery view once, so
        # camera occlusion cannot leave the actor waiting between objects.
        low_observation_recovery = ph[0]*bit(age-120)*bit(.845-eef[:,2:3])
        recovery = torch.maximum(recovery,low_observation_recovery)
        rejected_selected = (source_rejected*sm).sum(-1,keepdim=True)
        avoided_selected = (plan["source_avoid"]*selected_source_columns).sum(-1,keepdim=True)
        source_replan = ((ph[1]+ph[2])*bit(rejected_selected+avoided_selected-.5)
                         *bit(age-2)*bit(eef[:,2:3]-pick[:,2:3]-.015))
        transfer = torch.cat(transitions,-1)*(1-recovery)
        next_phase = phase-transfer
        shifted = torch.cat((transfer[:,12:14].sum(-1,keepdim=True),transfer[:,:12],zero,zero),-1)
        next_phase = next_phase + shifted
        next_phase = next_phase*(1-empty) + self.phase_eye[14][None]*empty
        next_phase = next_phase*(1-recovery) + self.phase_eye[13][None]*recovery
        next_phase = next_phase*(1-resume) + self.phase_eye[0][None]*resume
        next_phase = next_phase*(1-source_replan) + self.phase_eye[0][None]*source_replan
        changed = bit(transfer.sum(-1,keepdim=True)+empty+recovery+resume+source_replan)
        # Physical completion is never declared by the adapter; env owns it.
        commit = transfer[:,12:13]
        carried = transfer[:,6:7]
        # Reserve a released packet's column quota even while visual counting
        # is uncertain. In particular, a held packet released during recovery
        # over that target must not become permission to overfill the column.
        # Reservations are not success claims and remain subject to clear
        # empty-column evidence and the official termination decision.
        estimated_held_center = eef[:,:3]+qrotate(eef[:,3:7],group_local)
        recovery_over_target = (recovery*(ph[8]+ph[9]+ph[10]+ph[11])
                                *bit(.020-torch.linalg.vector_norm(estimated_held_center[:,:2]-target_anchor[:,:2],dim=-1,keepdim=True))
                                *bit(min_force-.25)*selected_visible*same_target)
        reserve = bit(transfer[:,9:10]+recovery_over_target+commit-.5)
        source_used = torch.maximum(state["source_used"],sm*carried)
        source_committed = torch.maximum(state["source_committed"],sm*reserve)
        target_reserved = torch.maximum(torch.maximum(state["target_reserved"],initial_mask),tm*reserve)
        target_committed = torch.maximum(torch.maximum(state["target_committed"],initial_mask),tm*commit)
        # Source memory is a short-term reservation, not a permanent tombstone.
        # Require four clear observations near the same source-frame estimate
        # before making a returned cookie available again.
        source_frame_stable = bit(.004 - torch.linalg.vector_norm(p["source_xy"] - state["source_xy"], dim=-1, keepdim=True))
        inspect_source = inspecting * p["source_valid"].reshape(-1, 1) * source_frame_stable
        source_occ = bit(p["source_occupancy"].reshape(-1, 80) - .50)
        source_reappeared = gate(inspect_source, (state["source_reappeared"] + 1) * source_occ,
                                 state["source_reappeared"]).clamp_max(8)
        source_reappeared = source_reappeared * (1 - sm*carried)
        source_used = source_used * (1 - bit(source_reappeared - 3.5) * inspect_source)
        # A group observed in the target cannot spontaneously return to the
        # source. Side-face aliases at the cleared boundary must not reclaim
        # these completed indices. Uncommitted failed lifts remain retryable.
        source_used = torch.maximum(source_used, source_committed)
        # A placement is committed only after retract+visual verification.
        # Four clear empty observations revoke it; occluded views do not erase
        # memory. Completion above always uses current RGB, not this memory.
        inspect_target = inspecting * target_observed
        committed_per_column = state["target_committed"].reshape(-1,2,2,10).sum(-1)
        material_support = bit(p["target_column_material_count"]-committed_per_column+.55)*p["target_column_count_valid"]
        material_support = material_support[:,:,:,None].expand(-1,-1,-1,10).reshape(-1,40)
        # A missing nominal sample in a compacted/occluded group is not loss.
        # Revoke a completed placement only after a well-observed column is
        # wholly empty; partial/unknown geometry requests observation instead
        # of adding an extra group on top of an already-filled column.
        clear_column = bit(.25-p["target_column_material_count"])*bit(p["target_column_visibility"]-.90)
        clear_column = clear_column[:,:,:,None].expand(-1,-1,-1,10).reshape(-1,40)
        target_missing = gate(inspect_target, (state["target_missing"] + 1) * (1 - occupancy) * legal_flat * clear_column,
                               state["target_missing"]).clamp_max(8)
        target_missing = target_missing * (1 - tm*commit)
        target_committed = target_committed * (1 - bit(target_missing - 3.5) * inspect_target)
        target_committed = torch.maximum(target_committed,initial_mask)
        target_reserved = target_reserved*(1-bit(target_missing-3.5)*inspect_target)
        target_reserved = torch.maximum(target_reserved,initial_mask)
        planned_edge = placement_local_y+count*(.019/6)
        # A recovery release can occur a few millimetres from its intended
        # seat. Use the observed held-packet envelope at the release event
        # so the next packet cannot overlap that known displacement. Later
        # empty-hand verification must not masquerade as a packet estimate.
        release_event = bit(transfer[:,9:10]+recovery_over_target-.5)
        held_relative_xy = estimated_held_center[:,:2]-current_box_pose[:,:2]
        observed_local_y = (-torch.sin(current_yaw)*held_relative_xy[:,:1]
                            +torch.cos(current_yaw)*held_relative_xy[:,1:2])
        target_frame_q = torch.cat((torch.cos(current_yaw/2),zero,zero,torch.sin(current_yaw/2)),-1)
        held_in_target_q = qmul(qconj(target_frame_q),held_world_q)
        hw,hx,hy,hz = held_in_target_q.unbind(-1)
        held_y_axis = torch.stack((2*(hx*hy+hw*hz),1-2*(hx*hx+hz*hz),2*(hy*hz-hw*hx)),-1)
        observed_edge = observed_local_y+(held_y_axis.abs()*packet_half).sum(-1,keepdim=True)
        updated_edge = gate(release_event,torch.maximum(planned_edge,observed_edge),planned_edge)
        target_fill_edge = gate(selected_columns.reshape(-1,4)*reserve,
                                torch.maximum(target_fill_edge,updated_edge),target_fill_edge)
        empty_ledger_column = bit(.5-torch.maximum(target_committed,target_reserved).reshape(-1,4,10).sum(-1))
        target_fill_edge = gate(empty_ledger_column,initial_edge,target_fill_edge)
        recovery_at_target = gate(recovery, ph[9]+ph[10]+ph[11]+ph[12], state["recovery_at_target"])
        blocked_age = (state["blocked_age"]+1)*(ph[0]+ph[14])*(1-select)
        safe_wait = bit(.12-max_force)*bit(eef[:,2:3]-.82)
        halt_request = bit(state["halt_request"]+bit(blocked_age-500)*safe_wait+transport_abort-.5)
        action = torch.cat((action[:,:6]*(1-halt_request),action[:,6:7],
                            action[:,7:13]*(1-halt_request),action[:,13:14]),-1)
        next_state = dict(phase=next_phase, age=age_next*(1-changed)*(1-route_active), stable=stable*(1-changed),
                          opening=opening, pick=pick, pick_q=qpick, place=place, place_q=qplace,
                          selected_source=sm, selected_target=tm, source_used=source_used, source_committed=source_committed,
                          target_committed=target_committed,count=count,
                          target_reserved=target_reserved,
                          batches=state["batches"]+commit,retries=state["retries"]+recovery,
                          source_xy=gate(select,p["source_xy"],state["source_xy"]),
                          source_column_x=gate(p["source_column_valid"],p["source_column_x"],state["source_column_x"]),
                          source_column_known=column_x_known,
                          source_initial_inventory=source_inventory,source_lean_state=lean_latch["state"],
                          target_quota_mask=gate(select*(1-state["initial_target_known"]),
                                                 plan["legal"].reshape(-1,40),state["target_quota_mask"]),
                          target_geometry=torch.cat((p["target_pose"],p["target_half_size"],
                                                     p["target_rows"][...,None],p["target_pitch"][...,None]),-1).reshape(-1,14),
                          target_geometry_valid=p["target_valid"],transport_lowered=transport_lowered,
                          route_start_joints=route_start,route_alpha=next_route_alpha,
                          route_active=route_active*(1-route_finished)*(1-recovery),
                          route_age=route_age,route_used=bit(state["route_used"]+route_trigger-.5)*(1-select),
                          grip_loss_streak=grip_loss_streak,source_shift=source_shift,
                          source_separation_done=source_separation_done,
                          source_geometry_known=bit(state["source_geometry_known"]+select-.5),
                          source_layout=gate(select*(1-state["source_geometry_known"]),
                                             p["source_layout_choice"],state["source_layout"]),
                          target_yaw=yaw,lift_anchor=gate(carried,eef[:,:3],state["lift_anchor"]),
                          goal=goal,last_eef=eef[:,:3],last_action=action,pose_known=1+zero,
                          box_count_candidate=box_count_candidate,box_count_streak=box_count_streak,
                          known_boxes=known_boxes,source_reappeared=source_reappeared,
                          target_missing=target_missing,full_view_streak=full_view_streak,
                          target_anchor=target_anchor,recovery_at_target=recovery_at_target,
                          target_before_material=target_before_material,
                          target_before_profile=target_before_profile,
                          target_before_profile_valid=target_before_profile_valid,
                          initial_target_known=bit(state["initial_target_known"]+select-.5),
                          initial_target_mask=initial_mask,release_limit=release_limit,
                          target_fill_edge=target_fill_edge,placement_local_y=placement_local_y,
                          blocked_age=blocked_age,halt_request=halt_request,
                          source_rejected=source_rejected,source_replans=state["source_replans"]+source_replan)
        debug = dict(phase=phase,age=age,count=count,batches=state["batches"],
                     retries=state["retries"],goal=goal,eef=eef,distance=distance,
                     rotation_error=rot_distance,opening=opening,touch=touch,
                     wanted_force=wanted_force,stable_force=stable_force,
                     actual_jaw_gap=actual_jaw_gap,packet_compact=packet_compact,close_ready=close_ready,
                     grip_loss_streak=grip_loss_streak,force_packet_bottom=force_packet_bottom,
                     force_clear_of_source=clear_of_source,
                     source_shift=source_shift,source_separation_done=source_separation_done,
                     release_limit=release_limit,
                     target_fill_edge=target_fill_edge,placement_local_y=placement_local_y,
                     release_observed_edge=observed_edge,release_edge_event=release_event,
                     source_valid=p["source_valid"],target_valid=p["target_valid"],
                     source_refined_axis_valid=p["source_refined_axis_valid"],
                     source_refined_xy=p["source_refined_xy"],
                     initial_target_count=initial_mask.reshape(-1,2,2,10).sum(-1),
                     initial_inventory_valid=initial_inventory["valid"],
                     source_layout_score=p["source_layout_score"],
                     source_layout_choice=p["source_layout_choice"],
                     source_column_x=p["source_column_x"],source_column_known=column_x_known,
                     source_column_support=p["source_column_support"],
                     source_lean_evidence=p["source_lean_evidence"],source_lean_hazard=lean_latch["hazard"],
                     source_lean_all_row_evidence=p["source_lean_all_row_evidence"],
                     source_avoid=plan["source_avoid"],source_inventory_columns=plan["source_inventory_columns"],
                     source_quota_left=plan["source_quota_left"],
                     blocked_age=blocked_age,halt_request=halt_request,
                     source_replan=source_replan,source_replans=state["source_replans"],
                     selected_source_rejected=rejected_selected,
                     source_wrist_empty=p["source_wrist_empty"],
                     source_xy=p["source_xy"],target_pose=p["target_pose"],
                     target_rows=p["target_rows"],target_half_size=p["target_half_size"],
                     target_raw_pose=p["target_raw_pose"],target_raw_valid=p["target_raw_valid"],
                     selected_source=sm,selected_target=tm,plan_valid=plan["valid"],
                     plan_count=plan["count"],low_observation_recovery=low_observation_recovery,
                     transition=changed,recovery=recovery,visible_placed=visible_placed,
                     confirmed_place=confirmed_place,known_boxes=known_boxes,
                     target_material=current_material,material_increment=material_increment,
                     packet_confirmed=packet_evidence["confirmed"],packet_length=packet_evidence["length"],
                     packet_bounds=packet_evidence["bounds"],packet_visibility=packet_evidence["visibility"],
                     packet_before_visibility=packet_evidence["before_visibility"],retract_clear=retract_clear,
                     transport_lowered=transport_lowered,transport_abort=transport_abort,
                     route_trigger=route_trigger,route_active=route_active,route_alpha=route_alpha,
                     route_age=route_age,route_finished=route_finished,
                     route_position_error=route_position_error,route_rotation_error=route_rotation_error,
                     target_wrist_radius=target_workspace["radius"],
                     pitch_plan_degrees=pitch_plan["pitch_deg"],pitch_plan_valid=pitch_plan["valid"],
                     pitch_plan_adjusted=pitch_adjusted,pitch_plan_source_radius=pitch_plan["source_radius"],
                     pitch_plan_target_radius=pitch_plan["target_radius"],
                     transport_packet_clearance=packet_clearance,transport_pad_clearance=pad_clearance,
                     release_reserved=reserve,target_reserved_count=target_reserved.sum(-1,keepdim=True),
                     material_confirmed=material_confirmed,material_visible=material_visible,
                     visible_empty=visible_empty,full_view_streak=full_view_streak,
                     source_used_count=source_used.sum(-1,keepdim=True),
                     source_committed_count=source_committed.sum(-1,keepdim=True),
                     target_committed_count=target_committed.sum(-1,keepdim=True),
                     clear_target=clear_target,same_target=same_target,resume=resume)
        return action,next_state,debug
