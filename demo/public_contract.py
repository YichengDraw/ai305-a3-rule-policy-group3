"""Interpreter-independent contract for the Studio controller and its generated code."""
from __future__ import annotations

import ast
import os
from pathlib import Path
import re
import sys

CAMERAS = ("front", "left_wrist", "right_wrist")
IMAGES = tuple("observation.images." + name for name in CAMERAS)
SENSORS = ("observation.state", "observation.velocity", "observation.eef_pose",
           "observation.force", "time", "safety_stop")
PUBLIC = IMAGES + SENSORS

# This is the published source bundle, not a list of allowed algorithms. Additional
# helper modules can be supplied by a candidate. New simulator files are private by default.
CONTROL_MODULES = {
    "demo": """angled_source bundle cpu_edges demo_policy execution_feedback inspect_tray lean_assist
        lean_grip live_source live_tracking packet_alignment pair_rims plugin_hooks plugin_spec
        prop reselect roll_pinch scan_features slot_reader source_edge source_reader stand
        stock_survey target_stocktake transport_geometry tray_reader wrist_slots""".split(),
    "native_nn": """control fast_calibration_adapter fast_forward front_camera_calibration
        front_planar_calibration held_packet_guard inventory neural_primitives policy public_arm_fk
        reachable_pitch release_verifier source_layout_evidence source_lean v23_policy v24_policy
        v25_policy v26_policy v27_fast_actor v27_policy vision vision_calibration_adapter
        wrist_column_geometry wrist_inventory wrist_refine wrist_relative_calibration""".split(),
}
PRIVATE_MODULES = frozenset({
    "a3_dual_arm_sim", "mujoco", "mujoco_py", "scene_session", "live_scene", "scene_journal",
    "fast_local", "source_spacing", "layout_constraints", "reproduce", "evaluation",
    "cookie_scenarios", "cake_challenge", "agent_recovery",
})
PRIVATE_FIELDS = frozenset({
    "env", "qpos", "qvel", "xpos", "xquat", "xmat", "geom_xpos", "geom_xmat",
    "site_xpos", "site_xmat", "cookie_positions", "source_bin_pos", "target_bin_pos",
    "_source_bin_body", "_target_bin_body", "_cookie_bodies", "_spare_body",
    "bind_env", "scenario_metrics", "_scenario_metrics", "randomization_metadata",
    "randomization_profile", "cookies_in_target", "target_column_counts", "target_counts",
    "prefilled_remaining", "target_prefill",
})
PRIVATE_INPUTS = PRIVATE_FIELDS | {"info", "seed", "simulator", "scene", "task_id", "ground_truth"}
_PRIVATE_COMMAND = re.compile(
    r"(?<![\w-])(?:a3_dual_arm_sim|mujoco|(?:fast_local|source_spacing|scene_session|live_scene|"
    r"scene_journal|cake_challenge|agent_recovery)\.py|"
    r"run\.json|steps\.jsonl|evidence\.json|timeline\.json|summary\.json|cases\.json)(?![\w-])"
    r"|(?:^|[\s/'\"])(?:evaluation|recordings|journals|rua-evaluations)/"
    r"|\bobserved_steps\.jsonl\b"
    r"|\b(?:https?|wss?)://(?:localhost|127\.0\.0\.1|\[::1\])(?:[:/]|$)", re.I)


def private_command(command):
    return bool(_PRIVATE_COMMAND.search(str(command).replace("\\", "/")))


def _private_module(name):
    parts = name.split(".")
    return bool(PRIVATE_MODULES.intersection(parts)) or name in ("server", "demo.server")


def public_context(context):
    """Describe a controller incident, never serialize a caller's general context."""
    keys = ("kind", "reason", "phase", "speed", "batches", "occupied", "targets", "requirement",
            "failure_phase", "verify_steps", "recent_motion", "workload", "release", "analysis_notes",
            "phase_changes", "observed", "history", "previous_review", "control_step", "monitor",
            "rule_attempts", "expected_targets", "trigger", "inventory_fields", "retain_stages",
            "diagnosis", "goal_progress", "stage_effects", "failed_candidate")

    def clean(value):
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items() if k not in PRIVATE_INPUTS}
        if isinstance(value, (list, tuple)):
            return [clean(v) for v in value]
        return value
    return {key: clean(context[key]) for key in keys if key in context}


def check_source(source, name):
    """Reject simulator dependencies, including those in lazy branches and helper files."""
    try:
        tree = source if isinstance(source, ast.AST) else ast.parse(source, filename=str(name))
    except SyntaxError as exc:
        raise ValueError(f"{name}:{exc.lineno}: {exc.msg}") from exc
    for node in ast.walk(tree):
        modules = []
        field = None
        if isinstance(node, ast.Import):
            modules = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules = [node.module or ""]
            if not node.module or node.module == "demo":
                modules.extend(a.name for a in node.names)
        elif isinstance(node, ast.Attribute):
            field = node.attr
        elif isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
            field = node.slice.value
        elif isinstance(node, ast.Call) and node.args:
            func = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
            if func in ("__import__", "import_module") and isinstance(node.args[0], ast.Constant):
                modules = [str(node.args[0].value)]
            i = 1 if func in ("getattr", "hasattr", "setattr") else 0 if func == "get" else None
            if i is not None and len(node.args) > i and isinstance(node.args[i], ast.Constant):
                field = node.args[i].value
        problem = next((m for m in modules if _private_module(m)), None)
        if problem or field in PRIVATE_FIELDS:
            raise ValueError(f"{name}:{node.lineno}: simulator state is not a control input ({problem or field})")
    return tree


def check_candidate(package):
    package = Path(package)
    root = package.resolve()
    if not package.is_dir() or package.is_symlink() or root.parent != package.parent.resolve():
        raise ValueError("candidate must be a local directory")
    for path in package.rglob("*"):
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ValueError("candidate may not link to external files")
        if path.suffix == ".py" and path.is_file():
            check_source(path.read_text(encoding="utf-8-sig"), path.relative_to(root))


def worker_env():
    """Keep device and editor settings. Never forward scene variables or import paths."""
    allowed = {"A3_NN_DEVICE", "A3_NN_THREADS", "A3_CODING_AGENT", "A3_AGENT_MODEL",
               "A3_AGENT_PORT", "A3_AGENT_BUDGET_S", "A3_RUA_MONITOR", "A3_RUA_SAMPLE_S",
               "A3_RUA_REVIEW_S", "A3_TRIAL_ID"}
    return {k: v for k, v in os.environ.items() if
            (not k.upper().startswith(("A3_", "MUJOCO_", "PYTHON", "SIMULATOR_")) or k in allowed)
            and k.lower() not in PRIVATE_INPUTS}


class _NoSimulator:
    def find_spec(self, fullname, path=None, target=None):
        if _private_module(fullname):
            raise ImportError(f"simulation module unavailable in policy process: {fullname}")


def install_boundary(root, *, local_model=False):
    """Install only in a fresh child interpreter. No change to the Studio interpreter.

    Guard against accidental back channels in Python, in addition to keeping the live
    simulator in another process. These hooks are not an OS sandbox for hostile code.
    """
    if any(key.split(".")[0] in {"mujoco", "a3_dual_arm_sim"} for key in sys.modules):
        raise RuntimeError("a policy worker must start without a simulator")
    sys.meta_path.insert(0, _NoSimulator())
    root = Path(root).resolve()
    project = os.path.normcase(str(root)) + os.sep
    forbidden = {f"{m}.py" for m in PRIVATE_MODULES} | {"server.py", "cases.json", "run.json",
                 "steps.jsonl", "observed_steps.jsonl", "summary.json", "timeline.json", "evidence.json", "audit.json"}
    allowed_port = (int(os.getenv("A3_AGENT_PORT", "1234"))
                    if local_model and os.getenv("A3_AGENT_MODEL") else None)

    def audit(event, args):
        if event in {"os.system", "subprocess.Popen", "os.exec", "os.posix_spawn"}:
            # The last argument to codex is data (the user's task and the handbook).
            # Its tool commands are checked separately before accepting its reply.
            if event == "subprocess.Popen" and args[0] and Path(os.fsdecode(args[0])).stem.lower() == "codex":
                return
            command = args[0] if event == "os.system" else args[1]
            if private_command(command):
                raise PermissionError("cannot query simulation data from a policy command")
        elif event == "socket.connect":
            address = args[1]
            if allowed_port is None or address != ("127.0.0.1", allowed_port):
                raise PermissionError("a policy cannot query the simulator over a socket")
        elif event == "open" and isinstance(args[0], (str, bytes)):
            name = os.path.normcase(os.path.abspath(os.fsdecode(args[0])))
            parts = name.split(os.sep)
            rel = name[len(project):].split(os.sep) if name.startswith(project) else []
            if (parts[-1] in forbidden or "a3_dual_arm_sim" in parts or "mujoco" in parts
                    or (parts[-1] == "result.json" and "trials" in rel)
                    or {"recordings", "journals"}.intersection(rel)
                    or (rel and rel[0] in {"evaluation", "results", "history", "cases"})
                    or (rel[:1] == ["outputs"] and rel[1:2] != ["coding-agent"])):
                raise PermissionError("simulator files and evaluation records are not policy inputs")
    sys.addaudithook(audit)
