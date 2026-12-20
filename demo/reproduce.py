"""Replay a downloaded custom run using the currently installed controller.

Run from the studio checkout with python -m demo.reproduce /path/to/run.json
Set --finish to continue past the original observation point.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

def play(record, *, finish=False):
    from .scene_session import InteractiveCookieSession, CustomSceneSpec
    from .scene_journal import SceneJournal
    if record.get("format")!="studio-custom-run-v1":
        raise ValueError("Choose a custom run saved in this studio.")
    initial=record["initial"]
    if initial["controller"]!="freedrag" or initial["spec"].get("kind")!="custom":
        raise ValueError("Run replay supports Adaptive custom scenes.")
    events=[e for e in record["events"] if e["kind"]!="applied"]
    goal=record.get("end") or {}
    s=InteractiveCookieSession(0,0,own_hd_renderer=False,defer_design_cameras=True,
                               source_spacing=bool(initial["spacing"]))
    try:
        s.journal=SceneJournal()
        s.set_hw_speed(initial["arm_speed"])
        state=s.apply_scene(CustomSceneSpec(**initial["spec"]))
        if initial.get("requirement") and hasattr(s.policy, "agent"):
            s.policy.agent.code.set_requirement(initial["requirement"])
        s.status="running"
        when=iter(events)
        ev=next(when,None)
        cutoff=s.max_steps if finish else min(int(goal.get("step",0)),s.max_steps)
        for i in range(cutoff+1):
            while ev and ev["step"]==i:
                if ev["kind"]=="speed":
                    s.set_hw_speed(ev["value"])
                elif ev["kind"]=="spacing":
                    s.set_source_spacing(ev["value"])
                elif ev["kind"]=="color":
                    state=s.set_cookie_color(ev["value"])
                elif ev["kind"]=="edit":
                    state=s.edit_live(CustomSceneSpec(**ev["spec"]),changes=ev["changes"])
                else:raise ValueError("Unknown edit type")
                ev=next(when,None)
            if state.get("status") in ("success","failed") or i==cutoff:
                break
            state=s.step_once(render_ui=False)
        snap=s.journal.snapshot()
        def applied(records):
            return [[e["step"],e["action"].get("phase"),e["action"].get("source"),
                     e["action"].get("targets"),e["action"].get("stock")]
                    for e in records if e["kind"]=="applied"]
        end=snap["end"] or {}
        checks=("step","counts","stable_steps","pending","next_run")
        return dict(observed=end, original=goal, replay=snap["initial"]["engine"],
                    original_engine=initial["engine"],applied=applied(snap["events"]),
                    unplayed=0 if ev is None else 1+sum(1 for _ in when),
                    same_edit_steps=applied(snap["events"])==applied(record["events"]),
                    same_outcome=all(end.get(k)==goal.get(k) for k in checks)
                      and (goal.get("status") not in ("success","failed") or end.get("status")==goal["status"]))
    finally:
        s.close()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file",type=Path)
    parser.add_argument("--finish",action="store_true")
    args=parser.parse_args()
    for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","A3_NN_THREADS"):
        os.environ[name]="1"
    if sys.platform=="darwin":
        os.environ.setdefault("A3_MAC_LOCAL","1")
    from contextlib import redirect_stdout
    with redirect_stdout(sys.stderr):
        answer=play(json.loads(args.file.read_text()),finish=args.finish)
    print(json.dumps(answer,indent=2))
if __name__=="__main__":
    main()
