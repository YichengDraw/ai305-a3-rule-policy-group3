"""Thin public-observation adapter. The saved actor owns all action decisions."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .control import RecurrentController
from .vision import FixedRGBVision
from .wrist_refine import WristRefiner
from .wrist_inventory import WristSourceInventory
from .wrist_column_geometry import WristColumnGeometry
from .source_lean import SourceLeanDetector
from .vision_calibration_adapter import VisionCalibrationAdapter
from .source_layout_evidence import SourceLayoutEvidence


class CompactActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision = FixedRGBVision()
        self.wrist_source = WristRefiner(kind="source")
        self.wrist_inventory = WristSourceInventory()
        self.wrist_columns = WristColumnGeometry()
        self.source_lean = SourceLeanDetector()
        self.calibration = VisionCalibrationAdapter()
        self.layout_evidence = SourceLayoutEvidence()
        self.control = RecurrentController()
        self.register_buffer("source_half",torch.tensor([.1186,.101083333333]))

    def initial_state(self, batch=1, device=None):
        state = self.control.initial_state(batch, device)
        state.update(self.calibration.initial_state(batch,device))
        return state

    def prepare_export(self, front, left_wrist, right_wrist, public, state):
        """Compile the one-time estimator gate into the graph at export."""
        from .fast_calibration_adapter import compile_fast_calibration_adapter
        coarse = self.vision._source_pose(self.vision.features(front)[0])[0]
        sample = (front,left_wrist,public[:,32:39],public[:,7:8],coarse,
                  torch.ones_like(public[:,7:8]),state)
        self.calibration = compile_fast_calibration_adapter(self.calibration,sample)
        return {"calibration":"scripted graph-internal conditional with traced estimator and cached renderer",
                "runtime_python_decisions":False}

    def forward(self, front, left_wrist, right_wrist, public, state):
        raw_neutral,_ = self.vision.features(front)
        coarse_source = self.vision._source_pose(raw_neutral)[0]
        unloaded = (public[:,58:60].amax(-1,keepdim=True)<.12).to(public.dtype)
        allow_calibration = (state["phase"][:,:1]*(1-state["source_geometry_known"])
                             *(public[:,7:8]>.60).to(public.dtype)*unloaded
                             *(state["retries"]<.5).to(public.dtype))
        calibrated,calibration_state = self.calibration(front,left_wrist,public[:,32:39],
                                                       public[:,7:8],coarse_source,allow_calibration,state)
        vision_front,vision_wrist = calibrated["front_rgb"],calibrated["left_rgb"]
        camera_eef = calibrated["left_camera_eef"]
        calibration_active = calibrated["source_override_valid"].to(public.dtype)
        perception = self.vision(vision_front, vision_wrist, public[:,32:46],
                                 state["target_geometry"],state["target_geometry_valid"],state["initial_target_known"])
        known = state["source_geometry_known"]
        initial_source = calibration_active*calibrated["source_xy_override"]+(1-calibration_active)*perception["source_xy"]
        coarse = known*state["source_xy"]+(1-known)*initial_source
        source_fine = self.wrist_source(vision_wrist, camera_eef, coarse,
                                        self.source_half[None].expand(public.shape[0],-1),
                                        public[:,:1]*0+.776, public[:,:1]*0)
        # Refine the box frame before testing the two candidate lattices.
        # Invalid/unseen axes retain their front-image estimate inside reader.
        # The source tray and its lattice are fixed during a course episode.
        # Retain the initial validated frame through manipulator occlusion.
        initial_source = calibration_active*calibrated["source_xy_override"]+(1-calibration_active)*source_fine["xy"]
        source_xy = known*state["source_xy"]+(1-known)*initial_source
        wrist_columns = self.wrist_columns(vision_wrist,camera_eef,source_xy)
        # A second, independently visible pair of source-column endpoints can
        # resolve the front-image lattice ambiguity. Unknown wrist geometry
        # leaves the front evidence unchanged; there is no task-id routing.
        layout_evidence = self.layout_evidence(source_xy,source_fine["axis_valid"],
                            wrist_columns["column_x"],wrist_columns["column_valid"],
                            wrist_columns["column_support"],wrist_columns["layout"],wrist_columns["layout_valid"])
        strong_layout = layout_evidence["layout"]
        layout_hint = known*state["source_layout"]+(1-known)*strong_layout
        source_xyz, source_occ, source_evidence, source_layout = self.vision._source_slots(
            perception["cookie_mask"],source_xy,layout_hint)
        hint_valid = (layout_hint.sum(-1,keepdim=True)>.5).to(public.dtype)
        layout_choice = hint_valid*layout_hint+(1-hint_valid)*F.one_hot(source_layout.argmax(-1),num_classes=2).to(public.dtype)
        inspect_columns = state["phase"][:,:3].sum(-1,keepdim=True)
        nominal_column_x = source_xyz[:,:,:,0].mean(-1)
        column_valid = (wrist_columns["column_valid"]
                        *(wrist_columns["column_support"]>=8).to(public.dtype)
                        *((wrist_columns["column_x"]-nominal_column_x).abs()<.006).to(public.dtype)
                        *inspect_columns)
        remembered_x = state["source_column_known"]*state["source_column_x"]+(1-state["source_column_known"])*nominal_column_x
        observed_column_x = column_valid*wrist_columns["column_x"]+(1-column_valid)*remembered_x
        source_xyz = torch.cat((observed_column_x[:,:,None,None].expand(-1,-1,20,1),source_xyz[:,:,:,1:]),-1)
        wrist_inventory = self.wrist_inventory(vision_wrist,camera_eef,source_xy,source_xyz)
        lean = self.source_lean(vision_wrist,camera_eef,source_xy,observed_column_x)
        selected_lean_rows = state["selected_source"].reshape(-1,4,20)
        selected_lean_evidence = ((lean["row_lean"]*selected_lean_rows).sum(-1)>.5).to(public.dtype)
        source_occ = source_occ*(1-wrist_inventory["empty"])*(1-state["source_rejected"].reshape(-1,4,20))
        perception.update(source_xy=source_xy,source_xyz=source_xyz,
                          source_valid=torch.maximum(torch.maximum(perception["source_valid"],known.reshape(-1)),calibration_active.reshape(-1)),
                          source_occupancy=source_occ,source_evidence=source_evidence,
                          source_layout_score=source_layout,
                          source_layout_choice=layout_choice,
                          source_column_x=observed_column_x,
                          source_column_valid=column_valid,
                          source_column_support=wrist_columns["column_support"],
                          source_lean_evidence=selected_lean_evidence,
                          source_lean_all_row_evidence=lean["column_hazard_evidence"],
                          source_wrist_empty=wrist_inventory["empty"],
                          source_wrist_occupied=wrist_inventory["occupied"],
                          source_wrist_unknown=wrist_inventory["unknown"],
                          source_refined_xy=source_fine["xy"],
                          source_refined_valid=source_fine["valid"].to(public.dtype),
                          source_refined_axis_valid=source_fine["axis_valid"].to(public.dtype))
        action,next_state,debug = self.control(perception, public, state)
        next_state.update(calibration_state)
        debug.update(calibration_active=calibrated["active"].to(public.dtype),
                     calibration_wrist_active=calibrated["wrist_active"].to(public.dtype),
                     calibration_known=calibrated["known"].to(public.dtype),
                     calibration_source_xy=calibration_state["calibration_source_xy"],
                     calibration_accepted=calibrated["accepted_this_step"].to(public.dtype),
                     source_layout_geometry_valid=layout_evidence["valid"],
                     source_layout_outer_valid=layout_evidence["outer_valid"],
                     source_layout_geometry=layout_evidence["layout"],
                     source_layout_outer_residual=layout_evidence["outer_residual_m"])
        return action,next_state,debug


class NeuralPolicy:
    action_mode = "cartesian_delta"
    requires_cameras = True
    name = "course_native_nn_manual_v22"
    finished = False

    def __init__(self, device=None):
        self.device = torch.device(device or os.environ.get("A3_NN_DEVICE", "cpu"))
        torch.set_num_threads(int(os.environ.get("A3_NN_THREADS", "1")))
        graph = os.environ.get("A3_NN_GRAPH")
        artifact = os.environ.get("A3_NN_ARTIFACT")
        if graph:
            if artifact:
                raise ValueError("Choose a complete graph or a weights artifact, not both")
            self.actor = torch.jit.load(graph,map_location=self.device).eval()
            initial = os.environ.get("A3_NN_INITIAL_STATE",str(Path(graph).with_suffix('.initial_state.pt')))
            self.initial_state_template = torch.load(initial,map_location=self.device,weights_only=True)
            self.execution_backend = "reloaded_torchscript"
        else:
            self.actor = CompactActor().eval().to(self.device)
            if artifact:
                weights = torch.load(artifact, map_location=self.device, weights_only=True)
                self.actor.load_state_dict(weights)
            self.initial_state_template = self.actor.initial_state(device=self.device)
            self.execution_backend = "eager_torch"
        self.state = {key:value.clone() for key,value in self.initial_state_template.items()}
        self.debug = {}
        self.forward_seconds = 0.
        self.forward_count = 0
        self.last_network_seconds = 0.
        self.finished = False

    def reset(self, context=None):
        # context.seed and context.task are deliberately ignored.
        self.state = {key:value.clone() for key,value in self.initial_state_template.items()}
        self.debug = {}
        self.forward_seconds = 0.
        self.forward_count = 0
        self.last_network_seconds = 0.
        self.finished = False

    @torch.inference_mode()
    def act(self, observation, task=""):
        started = time.perf_counter()
        image_keys = ("observation.images.front", "observation.images.left_wrist", "observation.images.right_wrist")
        images = [torch.as_tensor(np.asarray(observation[k]).copy(),device=self.device).permute(2,0,1)[None].float() for k in image_keys]
        public_array = np.concatenate((np.asarray(observation["observation.state"]),
                                       np.asarray(observation["observation.velocity"]),
                                       np.asarray(observation["observation.eef_pose"]),
                                       np.asarray(observation["observation.force"]),
                                       [float(observation["time"]),float(observation["safety_stop"])]))
        public = torch.as_tensor(public_array,dtype=torch.float32,device=self.device)[None]
        # Keep the validated graph arithmetic and avoid runtime fusion's long
        # first-use compilation and small unverified threshold-score changes.
        with torch.jit.optimized_execution(False):
            action,self.state,debug = self.actor(*images,public,self.state)
        output = action[0].detach().cpu().numpy().astype(np.float64)
        # Mechanical transport of the graph's bounded failure request. The
        # graph never halts on perceived success; the official scorer owns it.
        self.finished = bool(debug["halt_request"].detach().cpu().reshape(-1)[0])
        self.debug = {k:v.detach().cpu().tolist() for k,v in debug.items()}
        self.last_network_seconds = time.perf_counter()-started
        self.forward_seconds += self.last_network_seconds
        self.forward_count += 1
        return output

    def close(self) -> None:
        return None


def make_policy():
    return NeuralPolicy()


def save_artifact(path):
    actor = CompactActor().eval()
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    torch.save(actor.state_dict(),path)
    manifest = dict(name=NeuralPolicy.name, construction="fixed analytical weights; image-conditioned geometric calibration; no weight training, optimizer search, teacher actions or seed input",
                    action_mode=NeuralPolicy.action_mode, official_action_converter="unmodified course-v1 Cartesian IK",
                    scope="development; no success claim",bytes=path.stat().st_size,
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    trainable_parameters=sum(p.numel() for p in actor.parameters() if p.requires_grad),
                    buffer_scalars=sum(p.numel() for p in actor.buffers()))
    path.with_suffix('.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest
