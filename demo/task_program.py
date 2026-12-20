"""Compose one episode's policy modules. Never edit the installed or frozen source."""
from __future__ import annotations

import ast
import builtins
import importlib
import importlib.abc
import importlib.util
from dataclasses import dataclass
from pathlib import Path
import sys
from uuid import uuid4

from .plugin_spec import NATIVE
from .public_contract import CONTROL_MODULES, check_source

ROOT = Path(__file__).resolve().parents[1]
INSTALLERS = dict(NATIVE)
DEFAULT_ORDER = tuple(INSTALLERS)

def sources():
    for folder, modules in CONTROL_MODULES.items():
        for module in modules:
            yield ROOT / folder / (module + ".py")


def manifest():
    return dict(
        order=DEFAULT_ORDER, entry="demo.demo_policy.DemoFreeDragV27Policy.act",
        modules={
            "perception": ["native_nn.vision", "native_nn.v27_fast_actor", "demo.pair_rims"],
            "layout": ["demo.source_reader", "demo.slot_reader", "native_nn.inventory"],
            "planning": ["native_nn.control", "native_nn.v27_policy", "demo.demo_policy"],
            "contact": ["demo.transport_geometry", "demo.packet_alignment", "demo.demo_policy"],
            "execution": ["native_nn.v27_fast_actor", "native_nn.v27_policy", "demo.demo_policy"],
            "release": ["native_nn.release_verifier", "native_nn.v27_policy"],
        },
        constants={"native_nn.vision": ["SOURCE_HALF", "SOURCE_RIM_Z", "COOKIE_CENTER_Z",
                   "COOKIE_TOP_Z", "TARGET_BODY_Z", "TARGET_RIM_Z", "SOURCE_PITCH",
                   "TARGET_PITCH", "WALL_HALF"]},
        assumptions={
            "outline_and_projection": "native_nn.vision, native_nn.v27_fast_actor, demo.pair_rims",
            "stock_and_capacity": "native_nn.inventory, demo.source_reader, demo.target_stocktake",
            "batch_and_quota": "demo.demo_policy._install_universal_prefill_and_planner, native_nn.control",
            "grip_and_path": "demo.lean_grip, demo.transport_geometry, demo.packet_alignment",
            "phases_and_retry": "demo.demo_policy.act, native_nn.v27_policy, native_nn.control",
            "placement_evidence": "native_nn.release_verifier, demo.demo_policy"},
        contracts=["observation.images.front", "observation.images.left_wrist", "14 finite actions",
                   "safety_stop", "no environment state or score"])


def program_files(directory):
    """Every source replacement is part of the same candidate and version digest."""
    root = Path(directory) / "candidate" / "core"
    return {p.relative_to(root).as_posix(): p for p in root.rglob("*.py")}


def program_spec(spec):
    return spec.get("program") or {}


def _set_bindings(source, bindings, name):
    """Bind explicit module constants before dependent arrays and classes are built."""
    if not bindings:
        return source
    tree = ast.parse(source, name)
    found = set()
    for node in tree.body:
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        if len(targets) != 1 or not isinstance(targets[0], ast.Name):
            continue
        key = targets[0].id
        if key in bindings:
            value = bindings[key]
            if isinstance(value, list):
                value = tuple(value)
            node.value = ast.copy_location(ast.parse(repr(value), mode="eval").body, node.value)
            found.add(key)
    if missing := set(bindings) - found:
        raise ValueError(f"unknown bindings in {name}: {sorted(missing)}")
    return ast.fix_missing_locations(tree)


class TaskProgram(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """A private import namespace, including lazy imports made during a later step.

    Only a core edit needs this loader. The unmodified policy still imports normally.
    A program can change signs, dimensions, classes and phase logic together without
    monkey-patching modules shared by another Studio session.
    """
    def __init__(self, packages):
        self.prefix = "_a3_task_" + uuid4().hex
        self.files = {p.relative_to(ROOT).as_posix(): p for p in sources()}
        self.bindings = {}
        self.order = DEFAULT_ORDER
        self.replacements = {}
        self.overrides = []
        for directory, spec in packages:
            recipe = program_spec(spec)
            if not recipe:
                continue
            unknown = set(recipe) - {"order", "bindings", "edits", "entry", "modules"}
            if unknown:
                raise ValueError(f"unknown program fields: {sorted(unknown)}")
            if "order" in recipe:
                order = tuple(recipe["order"])
                if len(order) != len(set(order)) or not set(order) <= INSTALLERS.keys():
                    raise ValueError(f"invalid native installation order {order}")
                self.order = order
            for module, values in recipe.get("bindings", {}).items():
                path = module.replace(".", "/") + ".py"
                if path not in self.files:
                    raise ValueError(f"unknown policy module {module}")
                self.bindings.setdefault(path, {}).update(values)
            files = program_files(directory)
            for name in recipe.get("modules", ()):
                if name.replace(".", "/") + ".py" not in files:
                    raise ValueError(f"missing candidate/core source for {name}")
            for name, source in files.items():
                if name.startswith(("demo/", "native_nn/")):
                    if name not in self.files and not Path(name).stem.startswith("plugin_"):
                        raise ValueError(f"unknown core path {name}")
                    self.files[name] = source
                    self.replacements.pop(name, None)
            for edit in recipe.get("edits", []):
                name = edit["module"].replace(".", "/") + ".py"
                if name not in self.files:
                    raise ValueError(f"unknown edit module {name}")
                source = self.replacements.get(name) or self.files[name].read_text(encoding="utf-8-sig")
                old = edit["old"]
                if not old or source.count(old) != int(edit.get("count", 1)):
                    raise ValueError(f"source for {name} has changed, refresh the edit context")
                self.replacements[name] = source.replace(old, edit["new"])
            if "entry" in recipe:
                entry = Path(directory) / "candidate" / "core" / "flow.py"
                if recipe["entry"] != "flow" or not entry.is_file():
                    raise ValueError("entry must point to candidate/core/flow.py")
                self.overrides.append(entry)

    def find_spec(self, fullname, path=None, target=None):
        if fullname == self.prefix or fullname in (self.prefix + ".demo", self.prefix + ".native_nn"):
            return importlib.util.spec_from_loader(fullname, self, is_package=True)
        if fullname.startswith(self.prefix + "."):
            key = fullname[len(self.prefix)+1:].replace(".", "/") + ".py"
            if key in self.files:
                return importlib.util.spec_from_loader(fullname, self, is_package=False)
        return None

    def create_module(self, spec):
        return None

    def _import(self, name, globals=None, locals=None, fromlist=(), level=0):
        # Handle both "from native_nn..." and "import demo.x as y", including lazy
        # imports. Never replace process-wide builtins or rewrite strings in source.
        top = name.partition(".")[0]
        if level == 0 and top in ("demo", "native_nn"):
            resolved = builtins.__import__(f"{self.prefix}.{name}", globals, locals,
                                           fromlist or ("__name__",), 0)
            return resolved if fromlist else sys.modules[f"{self.prefix}.{top}"]
        return builtins.__import__(name, globals, locals, fromlist, level)

    def exec_module(self, module):
        name = module.__name__[len(self.prefix)+1:].replace(".", "/") + ".py"
        if name not in self.files:
            return
        path = self.files[name]
        module.__file__ = str(path)
        code = self.replacements.get(name)
        if code is None:
            code = path.read_text(encoding="utf-8-sig")
        module.__builtins__ = dict(vars(builtins), __import__=self._import)
        code = _set_bindings(code, self.bindings.get(name), str(path))
        if name in self.replacements or name in self.bindings or path != ROOT / name:
            code = check_source(code, str(path))
        exec(compile(code, str(path), "exec", dont_inherit=True), module.__dict__)
        if name == "demo/plugin_spec.py":
            module.NATIVE = tuple((k, INSTALLERS[k]) for k in self.order)

    def load(self):
        if "mujoco" in sys.modules or "a3_dual_arm_sim" in sys.modules:
            raise RuntimeError("a generated task must run in a controller without the simulator")
        sys.meta_path.insert(0, self)
        try:
            module = importlib.import_module(self.prefix + ".demo.demo_policy")
            cls = module.DemoFreeDragV27Policy
            for i, path in enumerate(self.overrides):
                key = f"demo/plugin_flow_{i}.py"
                self.files[key] = path
                flow = importlib.import_module(f"{self.prefix}.demo.plugin_flow_{i}")
                cls = flow.compose(cls)
            return cls
        except BaseException:
            self.close()
            raise

    def close(self):
        if self in sys.meta_path:
            sys.meta_path.remove(self)
        for key in tuple(sys.modules):
            if key == self.prefix or key.startswith(self.prefix + "."):
                sys.modules.pop(key, None)


@dataclass
class Revision:
    """A compiled set of native functions, not another running policy."""
    namespace: TaskProgram
    policy_type: type
    key: tuple

    @classmethod
    def prepare(cls, packages):
        packages = [(path, spec) for path, spec in packages if program_spec(spec)]
        if not packages:
            return None
        namespace = TaskProgram(packages)
        return cls(namespace, namespace.load(), tuple(path for path, _ in packages))

    def close(self):
        self.namespace.close()

    def hooks(self):
        return importlib.import_module(self.namespace.prefix + ".demo.plugin_hooks")


def migrate(previous, current):
    """Transfer the live ledger once at a batch boundary. Never re-run a trajectory."""
    import torch
    custom = getattr(current, "migrate_task_state", None)
    if custom is not None:
        custom(previous)
        return
    with torch.inference_mode():
        for key, value in previous.state.items():
            if key not in current.state or value.shape != current.state[key].shape:
                raise ValueError(f"state {key} changed shape; implement migrate_task_state(previous)")
            current.state[key] = value.clone()
        for key, value in previous._fail_tracker.items():
            current._fail_tracker[key].copy_(value)
    # Preserve placement history and calibration. Rebuild only derived caches.
    for key in ("_source_memory", "_survey"):
        # Keep the new methods and their private imports. Transfer only observations.
        if hasattr(previous, key) and hasattr(current, key):
            vars(getattr(current, key)).update(vars(getattr(previous, key)))
    for key in ("_initial_prefill_clusters", "_placed_intervals",
                "_last_committed_count", "_scattered_cols", "_multigap_cols", "_pending_placement",
                "_target_moved_boxes", "_cal_seek_steps", "_clear_view_steps", "_recover_from_verify",
                "forward_count", "forward_seconds", "last_network_seconds"):
        if hasattr(previous, key):
            setattr(current, key, getattr(previous, key))
    if previous._motion_cache.valid:
        for key in previous._motion_cache.__slots__:
            if hasattr(previous._motion_cache, key):
                setattr(current._motion_cache, key, getattr(previous._motion_cache, key))
