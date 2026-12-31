"""The current custom run, held in memory for optional JSON export."""
from __future__ import annotations
from copy import deepcopy
from dataclasses import asdict
from threading import Lock
import platform
import mujoco

class SceneJournal:
    """Only the simulation thread records. HTTP readers get a stable snapshot."""
    def __init__(self):
        self.lock = Lock()
        self.initial = None
        self.attempts = []
        self.grips = []
        self.events = []
        self.end = None
        self.last_edit = None

    def begin(self,s):
        initial = None
        if s.spec.kind == "custom":
            initial = dict(spec=asdict(s.spec), arm_speed=float(s.hw_speed),
                           spacing=bool(s.source_spacing), controller=s.policy_mode,
                           mujoco=mujoco.__version__, platform=platform.system(),
                           engine=type(s.env).__name__)
        with self.lock:
            self.initial = initial
            self.events = []
            self.attempts = []
            self.last_phase = -1
            self.last_grip = None
            self.grips = []
            self.end = None
            self.last_edit = None

    def record(self,s,kind,**data):
        if self.initial is not None:
            ev=dict(step=int(s.step_count),kind=kind,**deepcopy(data))
            with self.lock:
                self.events.append(ev)

    def update(self,s,payload):
        if self.initial is None:
            return
        result = dict(step=int(s.step_count), status=s.status, stable_steps=payload.get("stable_steps"),
                      counts=payload.get("target_counts"), pending=s.pending_edit is not None,
                      next_run=s.next_scene is not None)
        # A small, optional diagnostic trail. Never sent to the policy.
        pol=payload.get("policy") or {}
        phase=pol.get("phase_idx",-1)
        with self.lock:
            coding = (pol.get("agent") or {}).get("coding")
            if coding:
                # Export the same timing as Studio, including runs with zero coding calls.
                if "rua" in coding:
                    result["rua"] = coding["rua"]
                    result["monitor"] = {k: v for k, v in coding.get("monitor", {}).items()
                                         if k in ("mode", "samples", "checks", "model_checks", "seconds")}
                if result["step"] == 1 and coding.get("request"):
                    self.initial["requirement"] = coding["request"]
                if coding.get("version"):
                    result["plugins"] = coding["pipeline"]
                    result["version"] = coding["version"]
            method = pol.get("grip_action") or ""
            grip = (phase, method)
            if grip != self.last_grip and (phase in (3,4,5,6) or method):
                self.grips.append(dict(step=result["step"], phase=pol.get("phase_name"),
                                       action=method, gap_mm=payload.get("grippers",{}).get("left_mm")))
            self.last_grip = grip
            if phase != self.last_phase and phase in (1,3,4,6,8,10,12,13):
                plan = {}
                state = getattr(s.policy, "state", None)
                if phase in (1, 8) and isinstance(state, dict):
                    for key in ("initial_target_mask", "selected_target", "selected_source"):
                        values = state.get(key)
                        if values is not None and hasattr(values, "detach"):
                            plan[key] = (values.detach().flatten() > .5).nonzero().flatten().tolist()
                pos=payload.get("eef_left") or []
                self.attempts.append(dict(step=result["step"],phase=pol.get("phase_name"),
                    eef=pos[:3],opening=payload.get("grippers",{}).get("left"),counts=result["counts"],
                    align=getattr(s.policy,"_grasp_reading",None),held=payload.get("held_slots"),**plan))
            self.last_phase=phase
            if s.last_edit is not None and self.last_edit != s.last_edit:
                self.last_edit = deepcopy(s.last_edit)
                self.events.append(dict(kind="applied",step=int(self.last_edit.get("step",s.step_count)),
                                        action=self.last_edit))
            self.end = result

    def snapshot(self):
        with self.lock:
            if self.initial is None:
                return None
            return dict(format="studio-custom-run-v1", initial=self.initial,events=list(self.events), attempts=list(self.attempts), grips=list(self.grips), end=self.end)
