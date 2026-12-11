"""Run one isolated native-NN episode through the unmodified course benchmark.

The adapter deliberately has no ``bind_env`` method. Policy input is exactly
the public observation plus the official EpisodeContext/task text. Scorer info
is available only in the final raw result, never as policy input.

Example:
    PYTHONPATH=. python -m native_nn.evaluate --task partial-gaps --profile basic \
        --seed 0 --output-dir runs/gaps_seed0 --max-steps 500 --image-every 40

An explicit --max-steps is a development override, even if its value equals the
published limit. A single episode is never labelled a completed 140-case suite.
The published schedule is a regression contract; a later teacher screenshot is
reported to use all-basic tasks, with its counts/weights still unconfirmed.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from datetime import datetime
import hashlib
import importlib
import inspect
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback
from zoneinfo import ZoneInfo

import numpy as np


PUBLIC_VECTOR_KEYS = (
    "observation.state", "observation.velocity", "observation.eef_pose", "observation.force",
)
PUBLIC_IMAGE_KEYS = (
    "observation.images.front", "observation.images.left_wrist", "observation.images.right_wrist",
)


def _now() -> str:
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")


def _write_json(path: Path, value) -> None:
    """Atomically update this run's own status, never a shared benchmark file."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _json_value(value, *, max_items: int = 256, depth: int = 0):
    """Bound policy debug output and discard object representations/references."""
    if depth > 5:
        return {"omitted": "maximum debug depth"}
    if value is None or isinstance(value, (str, bool, int)):
        return value if not isinstance(value, str) else value[:1000]
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(float(value)) else str(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    # PyTorch is optional to this runner; the policy owns its runtime.
    if hasattr(value, "detach") and hasattr(value, "numel"):
        if int(value.numel()) > max_items:
            return {"omitted": "large tensor", "shape": list(value.shape)}
        return _json_value(value.detach().cpu().tolist(), max_items=max_items, depth=depth + 1)
    if isinstance(value, np.ndarray):
        if value.size > max_items:
            return {"omitted": "large array", "shape": list(value.shape)}
        return _json_value(value.tolist(), max_items=max_items, depth=depth + 1)
    if isinstance(value, Mapping):
        items = list(value.items())[:max_items]
        return {str(k): _json_value(v, max_items=max_items, depth=depth + 1) for k, v in items}
    if isinstance(value, (tuple, list)):
        return [_json_value(v, max_items=max_items, depth=depth + 1) for v in value[:max_items]]
    return {"omitted": "non-numeric debug object", "type": type(value).__name__}


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _policy_files(module, extra_artifacts: list[Path]) -> dict[str, str]:
    filename = getattr(module, "__file__", None)
    if filename is None:
        raise ValueError("policy module must have an inspectable source file")
    module_file = Path(filename).resolve()
    root = module_file.parent
    # Hash the package code so helper changes cannot silently mix this run.
    paths = list(root.glob("*.py")) if module.__package__ else [module_file]
    paths.extend(extra_artifacts)
    return {str(path.resolve()): _file_hash(path) for path in sorted(set(paths))}


class PublicTracePolicy:
    """Transparent observation-only policy wrapper, with no env binding hook."""

    requires_cameras = True
    @property
    def finished(self):
        return bool(getattr(self.policy,"finished",False))

    def __init__(self, policy, output: Path, image_every: int = 0):
        self.policy = policy
        self.action_mode = getattr(policy, "action_mode", "joint_position")
        self.name = getattr(policy, "name", type(policy).__name__)
        self.output = output
        self.image_every = image_every
        self.calls = 0
        self.inference_seconds: list[float] = []
        self.network_seconds: list[float] = []
        self._stream = (output / "public_trace.ndjson").open("x", encoding="utf-8")
        self._closed = False
        self.reset_context = None

    def reset(self, context=None):
        self.calls = 0
        self.inference_seconds.clear()
        self.network_seconds.clear()
        self.reset_context = None if context is None else {
            "seed": int(context.seed), "task": context.task, "action_mode": context.action_mode,
        }
        if hasattr(self.policy, "reset"):
            self.policy.reset(context)

    def _images(self, observation, step: int) -> dict[str, str]:
        if not self.image_every or (step != 0 and step % self.image_every):
            return {}
        from PIL import Image

        directory = self.output / "images"
        directory.mkdir(exist_ok=True)
        saved = {}
        for key in PUBLIC_IMAGE_KEYS:
            image = np.asarray(observation[key])
            if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
                raise ValueError(f"invalid public RGB image: {key} {image.shape} {image.dtype}")
            filename = f"step_{step:05d}_{key.rsplit('.', 1)[-1]}.png"
            Image.fromarray(image).save(directory / filename)
            saved[key] = f"images/{filename}"
        return saved

    def act(self, observation, task=""):
        # Capture public input before the policy can reuse a mutable tensor.
        public = {key: np.asarray(observation[key]).tolist() for key in PUBLIC_VECTOR_KEYS}
        public["time"] = float(observation["time"])
        public["safety_stop"] = bool(observation["safety_stop"])
        images = self._images(observation, self.calls)
        started = time.perf_counter()
        try:
            action = self.policy.act(observation, task)
        except TypeError as exc:
            # The official runner has a one-argument TypeError fallback. Do not
            # let an internal TypeError invoke a stateful NN twice in one step.
            raise RuntimeError("policy.act raised TypeError; original exception chained") from exc
        elapsed = time.perf_counter() - started
        self.inference_seconds.append(elapsed)
        debug = getattr(self.policy, "last_debug", None)
        if debug is None:
            debug = getattr(self.policy, "debug", None)
        if callable(debug):
            debug = None
        phase = getattr(self.policy, "phase_name", None)
        if not isinstance(phase, (str, int, float, type(None))):
            phase = _json_value(phase)
        network_seconds = getattr(self.policy, "last_network_seconds", None)
        if isinstance(network_seconds, (float, int)) and math.isfinite(network_seconds) and network_seconds >= 0:
            self.network_seconds.append(float(network_seconds))
        else:
            network_seconds = None
        record = {
            "step_zero_based": self.calls,
            "observation_before_action": public,
            "task": task,
            "requested_action": np.asarray(action).tolist(),
            "policy_call_wall_seconds": elapsed,
            "network_seconds_reported_by_policy": network_seconds,
            "phase_reported_by_policy": phase,
            "debug_reported_by_policy": _json_value(debug),
            "images": images,
        }
        self._stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        self._stream.flush()
        self.calls += 1
        return action

    def timing_summary(self) -> dict:
        seconds = np.asarray(self.inference_seconds, dtype=np.float64)
        network = np.asarray(self.network_seconds, dtype=np.float64)
        return {
            "act_calls": self.calls,
            "policy_call_wall_seconds_total": float(seconds.sum()),
            "policy_call_wall_seconds_mean": float(seconds.mean()) if seconds.size else None,
            "policy_call_wall_seconds_p95": float(np.quantile(seconds, .95)) if seconds.size else None,
            "policy_call_wall_seconds_max": float(seconds.max()) if seconds.size else None,
            "network_reported_samples": int(network.size),
            "network_reported_seconds_total": float(network.sum()) if network.size else None,
            "timing_scope": "policy.act call; excludes logging, image saving, environment and reset",
            "cuda_timing_note": "wall time includes synchronization only if the policy performs it; network-only timing is optional policy metadata",
        }

    def close(self):
        if not self._closed:
            self._stream.close()
            self._closed = True
            if hasattr(self.policy, "close"):
                self.policy.close()


def _load_matrix() -> dict:
    return json.loads(Path(__file__).with_name("matrix.json").read_text())


def _default_course_root() -> Path:
    if os.environ.get("A3_COURSE_ROOT"):
        return Path(os.environ["A3_COURSE_ROOT"])
    parent = Path(__file__).resolve().parents[1]
    return parent / ("course_source" if (parent / "course_source").is_dir() else "source")


def _classify(episode: dict, development: bool) -> str:
    if episode.get("success"):
        return "development_success" if development else "success"
    return "development_no_success" if development else "failure"


def main(argv=None) -> int:
    matrix = _load_matrix()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=sorted({case["task"] for case in matrix["cases"]}))
    parser.add_argument("--profile", choices=("basic", "medium", "advanced"), default="basic")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--policy", default="native_nn.policy:make_policy")
    parser.add_argument("--course-root", type=Path, default=_default_course_root())
    parser.add_argument("--max-steps", type=int, help="development override; never counted as a formal failure")
    parser.add_argument("--image-every", type=int, default=0, help="save all three public RGB cameras every N steps; 0 disables")
    parser.add_argument("--artifact", action="append", type=Path, default=[], help="hash an extra checkpoint/config for provenance")
    parser.add_argument("--label", default=None)
    parser.add_argument("--private-diagnostics", action="store_true",
                        help="official evaluator-only pose/contact diagnostics, never policy inputs")
    args = parser.parse_args(argv)
    graph_path = os.environ.get("A3_NN_GRAPH")
    if graph_path:
        graph_file = Path(graph_path).resolve()
        initial_file = Path(os.environ.get("A3_NN_INITIAL_STATE",str(graph_file.with_suffix('.initial_state.pt')))).resolve()
        args.artifact.extend((graph_file,initial_file))
    cases = [case for case in matrix["cases"] if case["task"] == args.task and case["profile"] == args.profile]
    if not cases:
        parser.error("expanded and bonus tasks support only basic in the official matrix")
    if args.seed < 0 or args.image_every < 0 or (args.max_steps is not None and args.max_steps < 1):
        parser.error("seed/image-every must be nonnegative and max-steps must be positive")
    if ":" not in args.policy:
        parser.error("policy must use module:factory")
    case = cases[0]
    course_root = args.course_root.resolve()
    source_root = course_root / "src"
    if not (source_root / "a3_dual_arm_sim").is_dir():
        parser.error(f"course source package not found: {source_root}")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    development = args.max_steps is not None
    max_steps = args.max_steps if development else case["max_steps"]
    manifest = {
        "status": "starting", "started_at": _now(), "label": args.label,
        "protocol": matrix["protocol"], "assessment_plan": matrix["assessment_plan"],
        "scope": "single_episode", "is_formal_suite": False,
        "mode": "development" if development else "published_budget_single_episode",
        "schedule_status": matrix["schedule_status"],
        "latest_teacher_report": matrix["latest_teacher_report"],
        "formal_field_scope": "formal_success/formal_failure refer only to the frozen published course-v1 scoring/budget, not to an unconfirmed latest teacher schedule",
        "official_matrix_case": case["id"], "task": args.task, "profile": args.profile,
        "seed": args.seed, "seed_in_published_example_set": case["seed_start"] <= args.seed < case["seed_start"] + case["episodes"],
        "max_steps": max_steps, "official_max_steps": case["max_steps"],
        "max_steps_override": args.max_steps, "course_root": str(course_root),
        "policy": args.policy, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "policy_receives": "official public observation and EpisodeContext/task only; no bind_env/info/config passthrough",
        "trace_contract": "public inputs/actions plus policy-internal debug; private scorer metadata appears only in final episode_raw.json",
        "images_every_steps": args.image_every,
    }
    _write_json(output / "run.json", manifest)
    traced = None
    try:
        sys.path.insert(0, str(source_root))
        import a3_dual_arm_sim
        from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark
        from a3_dual_arm_sim.workflows.course_benchmark_cli import _source_hashes

        actual_package = Path(inspect.getfile(a3_dual_arm_sim)).resolve()
        if not actual_package.is_relative_to(source_root):
            raise RuntimeError(f"wrong a3 package imported: {actual_package}")
        module_name, factory_name = args.policy.rsplit(":", 1)
        module = importlib.import_module(module_name)
        factory = getattr(module, factory_name)
        manifest["official_package_file"] = str(actual_package)
        manifest["protocol_source_sha256"] = _source_hashes()
        manifest["policy_artifact_sha256"] = _policy_files(module, args.artifact)
        manifest["runner_sha256"] = _file_hash(Path(__file__))
        policy = factory()
        manifest["execution_backend"] = getattr(policy,"execution_backend","unspecified")
        manifest["complete_graph_path"] = graph_path
        traced = PublicTracePolicy(policy, output, args.image_every)
        benchmark = make_cookie_benchmark(
            args.task, protocol="course-v1", profile=args.profile, max_steps=max_steps,
        )
        if args.private_diagnostics:
            benchmark.diagnostic_dir = output / "private_diagnostics"
            manifest["private_diagnostics"] = "official evaluator only; isolated from actor public observations"
        manifest["status"] = "running"
        _write_json(output / "run.json", manifest)
        result = benchmark.evaluate(
            traced, num_episodes=1, seed_start=args.seed, workers=1,
            policy_name=traced.name, verbose=False,
        )
        if len(result.episodes) != 1:
            raise RuntimeError(f"one episode requested, got {len(result.episodes)}")
        episode = result.episodes[0].to_dict()
        _write_json(output / "episode_raw.json", episode)
        _write_json(output / "benchmark_raw.json", result.to_dict())
        changed = (
            _source_hashes() != manifest["protocol_source_sha256"]
            or _policy_files(module, args.artifact) != manifest["policy_artifact_sha256"]
        )
        summary = {
            "status": "invalid_source_changed" if changed else "completed",
            "outcome": "invalid" if changed else _classify(episode, development),
            "formal_failure": bool(not changed and not development and not episode["success"]),
            "formal_success": bool(not changed and not development and episode["success"]),
            "success": bool(episode["success"]), "score": episode["score"],
            "max_score": episode["max_score"], "steps": episode["steps"],
            "failure_reason": episode.get("failure_reason"),
            "development_capped_without_success": bool(development and not episode["success"] and episode["steps"] >= max_steps),
            "raw_result": "episode_raw.json", "public_trace": "public_trace.ndjson",
            "timing": traced.timing_summary(),
            "note": ("This is a development run; missing success is not a formal benchmark failure."
                     if development else "One fixed-model episode at the published course-v1 budget; this is not a complete 140-episode regression and does not establish compliance with the unconfirmed latest teacher schedule."),
        }
        _write_json(output / "summary.json", summary)
        manifest.update(status=summary["status"], finished_at=_now(), summary=summary,
                        reset_context=traced.reset_context)
        _write_json(output / "run.json", manifest)
        print(json.dumps({"output": str(output), **summary}, ensure_ascii=False), flush=True)
        return 2 if changed else 0
    except BaseException as exc:
        error = {
            "status": "interrupted" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "error",
            "error_type": type(exc).__name__, "message": str(exc),
            "traceback": traceback.format_exc(), "finished_at": _now(),
            "act_calls": traced.calls if traced else 0,
            "formal_failure": False, "formal_success": False,
            "note": "No completed episode result is inferred from an exception or interruption.",
        }
        if traced is not None:
            error["timing"] = traced.timing_summary()
        _write_json(output / "error.json", error)
        manifest.update(status=error["status"], finished_at=error["finished_at"], error=error)
        _write_json(output / "run.json", manifest)
        print(json.dumps({"output": str(output), **error}, ensure_ascii=False), file=sys.stderr, flush=True)
        return 130 if isinstance(exc, KeyboardInterrupt) else 1
    finally:
        if traced is not None:
            try:
                traced.close()
            except Exception as exc:
                _write_json(output / "cleanup_error.json", {"type": type(exc).__name__, "message": str(exc)})


if __name__ == "__main__":
    raise SystemExit(main())
