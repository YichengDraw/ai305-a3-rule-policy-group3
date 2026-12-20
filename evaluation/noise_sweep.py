"""Paired sensor, contact and command experiments for the A3 cookie task.

Run from repository root with python -m evaluation.noise_sweep --help.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

from .noise import Channel, FAMILIES, LEVELS, STATE, preset
from .noise_guards import PacedControl, bilateral, left_fk


class LastScore:
    """Keep the last completed environment step in case a policy crashes."""

    def __init__(self):
        self.count = 0
        self.steps = 0

    def add_frame(self, observation, action, info, **kwargs):
        self.count = int(info["cookies_in_target"])
        self.steps += 1


class Trial:
    """Evaluation adapter. The expert sees only public observations and the prompt."""

    def __init__(self, expert, channel, render, fk=False, gap=0, gain=1.0, image_filter=None):
        self.expert = expert
        self.channel = channel
        self.render = render
        self.fk = fk
        self.control = PacedControl(gap, gain)
        self.image_filter = image_filter
        self.steps = 0
        self.phases = Counter()
        self.entries = Counter()
        self.phase_name = ""

    @property
    def finished(self):
        return self.expert.finished

    def reset(self, context=None):
        self.expert.reset()

    def act(self, observation, task=""):
        from native_nn.control import PHASES

        p = self.expert
        mc = p._motion_cache
        phase = PHASES[mc.phase_idx if mc.valid else int(p.state["phase"][0].argmax())]
        self.phases[phase] += 1
        if phase != self.phase_name:
            self.entries[phase] += 1
            self.phase_name = phase
        frame = self.channel.observe(observation, self.steps, self.render, self.image_filter)
        self.steps += 1
        if self.steps % 500 == 0:
            print(f"noise seed {self.channel.seed}, step {self.steps}, phase {phase}", flush=True)
        if self.fk:
            frame = left_fk(frame)
        cmd = self.control.act(p, frame, task)
        return self.channel.transmit(cmd, observation[STATE])


def run(job):
    from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark
    from demo import source_reader
    from demo.demo_policy import make_demo_policy

    spec = preset(job["family"], job["level"])
    b = make_cookie_benchmark(job["task"], protocol="course-v1", profile=job["profile"])
    if job["budget"]:
        b.max_steps = min(b.max_steps, job["budget"])
    expert = make_demo_policy(mode="frozen" if job["policy"] == "v27" else "freedrag")
    env = b.create_env(render_cameras=job["eager"])

    # These policies read the mapping synchronously in act(). No physics step
    # intervenes between observing a pose and rendering its matching pixels.
    def render(name):
        env.render_cameras = True
        try:
            return env._render_camera(name)
        finally:
            env.render_cameras = False

    try:
        # Fresh model per trial. Scale both sides of contacts before reset.
        if spec.friction_loss:
            env.model.geom_friction[:, 0] *= 1 - spec.friction_loss
        channel = Channel(spec, job["noise_seed"], env.config.cartesian_translation_scale_m)
        trial = Trial(
            expert,
            channel,
            None if job["eager"] else render,
            job["fk"],
            job["gap"],
            job["gain"],
            bilateral if job["bilateral"] else None,
        )
        score = LastScore()
        started = time.monotonic()
        try:
            r = b.run_episode(trial, job["seed"], env=env, diagnostic=score)
        except RuntimeError as exc:
            # Report a reproducible fault in the unpatched expert separately
            # from timeouts. Rendering/driver errors must still fail the run.
            site = traceback.extract_tb(exc.__traceback__)[-1]
            if (
                Path(site.filename).name != "stock_survey.py"
                or site.name != "update_front"
                or "shape '[4, 20]' is invalid for input of size 1" not in str(exc)
            ):
                raise
            trial.phases[trial.phase_name] -= 1  # no action executed for this call
            outcome = dict(
                success=False,
                steps=score.steps,
                count=score.count,
                goal=b.required_cookies,
                wall_s=round(time.monotonic() - started, 2),
                failure="policy_error",
                error=f"stock_survey.py:{site.lineno} {exc}",
            )
        else:
            outcome = dict(
                success=bool(r.success),
                steps=r.steps,
                count=r.cookies_in_target,
                goal=r.max_score,
                wall_s=r.wall_seconds,
                failure=r.failure_reason,
            )
        reader_hash = hashlib.sha256(Path(source_reader.__file__).read_bytes()).hexdigest()
        return dict(
            job,
            spec=asdict(spec),
            control_hz=env.config.control_hz,
            reader_sha256=reader_hash,
            max_steps=b.max_steps,
            **outcome,
            last_phase=trial.phase_name,
            phase_steps=dict(trial.phases),
            entries=dict(trial.entries),
        )
    finally:
        env.close()
        expert.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True, help="new JSONL file")
    ap.add_argument("--policy", choices=["mac390", "v27"], default="mac390")
    ap.add_argument("--task", choices=["2x5", "2x10"], default="2x5")
    ap.add_argument("--profile", choices=["basic", "medium", "advanced"], default="basic")
    ap.add_argument("--seeds", type=int, nargs="+", default=[283190])
    ap.add_argument("--offset", type=int, default=1000000, help="noise seed = scene seed + offset")
    ap.add_argument("--families", nargs="+", choices=("clean", *FAMILIES), default=["clean", *FAMILIES])
    ap.add_argument("--levels", nargs="+", choices=LEVELS, default=LEVELS)
    ap.add_argument("--budget", type=int, default=0, help="0 uses the full course horizon")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--eager", action="store_true", help="render all three cameras on every step")
    ap.add_argument("--fk", action="store_true", help="use left-arm forward kinematics")
    ap.add_argument("--bilateral", action="store_true", help="filter noisy RGB before inference")
    ap.add_argument("--gap", type=int, default=0, help="hold ticks between expert decisions")
    ap.add_argument("--gain", type=float, default=1.0, help="scale both arms' Cartesian deltas only")
    args = ap.parse_args()
    if not 0 < args.gain <= 1:
        ap.error("--gain must be in (0, 1]")
    if args.workers < 1 or args.budget < 0 or args.gap < 0 or min(args.seeds) + min(0, args.offset) < 0:
        ap.error("invalid worker count, budget, gap or seed")
    for group in (args.seeds, args.families, args.levels):
        if len(set(group)) != len(group):
            ap.error("repeated seeds, families or levels would double-count trials")
    for key in ("A3_NN_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ["A3_NN_DEVICE"] = "cpu"
    jobs = [
        dict(
            policy=args.policy,
            task=args.task,
            profile=args.profile,
            seed=seed,
            noise_seed=seed + args.offset,
            family=family,
            level=level,
            budget=args.budget,
            eager=args.eager,
            fk=args.fk,
            gap=args.gap,
            gain=args.gain,
            bilateral=args.bilateral,
        )
        for family in args.families
        for level in (["none"] if family == "clean" else args.levels)
        for seed in args.seeds
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    errors = []
    with args.output.open("x", encoding="utf8") as out, ProcessPoolExecutor(args.workers) as pool:
        futures = {pool.submit(run, job): job for job in jobs}
        for i, future in enumerate(as_completed(futures), 1):
            try:
                r = future.result()
            except Exception as exc:
                print(f"Trial error: {futures[future]} {exc!r}", flush=True)
                errors.append(exc)
                continue
            print(json.dumps(r), file=out, flush=True)
            print(
                f"{i}/{len(jobs)} {r['seed']} {r['family']} {r['level']} "
                f"{r['count']}/{r['goal']} {r['steps']} steps {r['failure'] or 'OK'} "
                f"{r['wall_s']}s",
                flush=True,
            )
    if errors:
        raise ExceptionGroup("Incomplete sweep. Valid episodes were saved.", errors)


if __name__ == "__main__":
    main()
