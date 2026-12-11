"""Export a selected revision into a complete, independently reloadable actor.

Example (no environment import or rollout):
  python native_nn/export_actor.py --revision revisions/v5 \
    --public-trace smoke_basic0_v1/public_trace.ndjson --step 0 \
    --verify-steps 200,300 --verify-phases 0,5,9,11 \
    --output exports/v5/actor.pt

Outputs actor.pt, actor.initial_state.pt, actor.weights.pt and
actor.manifest.json. The standard-Torch graph is NOT a claim of restricted
affine/ReLU/GT lowering. Export and load on the same declared device; tracing
can specialize device and tensor shape even though all decisions stay tensors.
Reload verification disables the JIT profiling optimizer by default. CUDA
profiling optimization was observed to incur minutes of cold compilation and
alter rounding; deployment must use the same optimized_execution setting.
JIT freeze is also opt-in: a traced module already serializes all fixed weights,
and avoids numerical rewriting and shared-submodule serialization issues.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import importlib
import importlib.machinery
import json
import os
from pathlib import Path
import resource
import sys
import time
import types
import warnings

import numpy as np
from PIL import Image
import torch


IMAGE_KEYS = tuple("observation.images."+s for s in ("front", "left_wrist", "right_wrist"))
NUMERIC_KEYS = ("observation.state", "observation.velocity", "observation.eef_pose", "observation.force")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_class(revision: Path, module_name: str, class_name: str):
    # A unique package alias prevents an already-imported live native_nn from
    # silently overriding the requested frozen revision in a Python process.
    parts = module_name.split(".")
    package_dir = revision/parts[0]
    if len(parts) < 2 or not package_dir.is_dir():
        raise ValueError("--module must be a package.module under --revision")
    alias = "_a3_export_"+hashlib.sha256(str(revision).encode()).hexdigest()[:12]
    package = types.ModuleType(alias)
    package.__path__ = [str(package_dir)]
    package.__package__ = alias
    package.__spec__ = importlib.machinery.ModuleSpec(alias, loader=None, is_package=True)
    sys.modules[alias] = package
    module = importlib.import_module(alias+"."+".".join(parts[1:]))
    return getattr(module, class_name), package_dir


def _read_public(path: Path, step: int, image_root: Path | None, device):
    if path.suffix.lower() in (".ndjson", ".jsonl"):
        row = None
        with path.open() as stream:
            for line in stream:
                candidate = json.loads(line)
                if candidate.get("step_zero_based") == step:
                    row = candidate
                    break
        if row is None:
            raise ValueError(f"public trace has no step {step}")
    else:
        row = json.loads(path.read_text())
    obs = row.get("observation_before_action", row.get("observation", row))
    mapping = row.get("images", {})
    base = image_root or path.parent
    images, image_sources = [], {}
    for key in IMAGE_KEYS:
        value = mapping.get(key, obs.get(key))
        if isinstance(value, (list, tuple)):
            array = np.asarray(value, dtype=np.uint8)
            image_sources[key] = "embedded_public_json"
        else:
            camera = key.rsplit(".", 1)[-1]
            if value is None:
                value = camera+".png"
            image_path = Path(value)
            if not image_path.is_absolute():
                image_path = base/image_path
            if not image_path.exists() and camera == "left_wrist" and (base/"wrist.png").exists():
                image_path = base/"wrist.png"
            with Image.open(image_path) as image:
                array = np.asarray(image.convert("RGB")).copy()
            image_sources[key] = {"path":str(image_path), "sha256":sha256(image_path)}
        if array.shape != (256, 256, 3):
            raise ValueError(f"{key} must be 256x256x3, got {array.shape}")
        images.append(torch.as_tensor(array, device=device).permute(2,0,1)[None].float())
    numeric = np.concatenate([np.asarray(obs[k], dtype=np.float32) for k in NUMERIC_KEYS]
                             + [[float(obs["time"]), float(obs["safety_stop"])]]).astype(np.float32)
    if numeric.shape != (66,) or not np.isfinite(numeric).all():
        raise ValueError("public numeric observation must contain 66 finite values")
    public = torch.as_tensor(numeric, device=device)[None]
    return (*images, public), {"path":str(path), "step":step, "images":image_sources}


def _clone_state(state, device=None):
    return {key:value.detach().to(device=device or value.device).clone() for key,value in state.items()}


def _flatten(value, prefix=""):
    if isinstance(value, torch.Tensor):
        return {prefix:value}
    result = {}
    iterator = value.items() if isinstance(value, dict) else enumerate(value)
    for key, child in iterator:
        result.update(_flatten(child, prefix+"/"+str(key)))
    return result


def _compare(reference, actual, atol, diagnostic_atol=None):
    left, right = _flatten(reference), _flatten(actual)
    if left.keys() != right.keys():
        raise AssertionError("reloaded output structure differs")
    errors = {}
    finite = True
    for key in left:
        a, b = left[key], right[key]
        if a.shape != b.shape or a.dtype != b.dtype:
            raise AssertionError(f"reloaded leaf shape/dtype differs: {key}")
        finite = finite and bool(torch.isfinite(b).all())
        if not a.numel():
            errors[key] = 0.
        elif a.dtype == torch.bool:
            errors[key] = float((a != b).any())
        else:
            errors[key] = float((a-b).abs().max())
    diagnostic_atol = atol if diagnostic_atol is None else diagnostic_atol
    maximum_error = max(errors.values(), default=0.)
    outside = {k:v for k,v in errors.items()
               if v > (diagnostic_atol if k.startswith("/2/") else atol)}
    if not finite or outside:
        worst = sorted(errors.items(), key=lambda kv:kv[1], reverse=True)[:8]
        raise AssertionError(f"reload mismatch/invalid: finite={finite}, worst={worst}")
    return {"tensor_leaves":len(errors), "max_abs_error":maximum_error,
            "action_max_abs_error":errors.get("/0"),
            "hidden_max_abs_error":max((v for k,v in errors.items() if k.startswith("/1/")),default=0.),
            "diagnostic_max_abs_error":max((v for k,v in errors.items() if k.startswith("/2/")),default=0.),
            "nonzero_leaf_errors":{k:v for k,v in errors.items() if v}, "finite":finite}


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _save_torch(value, path):
    temporary = path.with_name(path.name+".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def export(args):
    revision = Path(args.revision).resolve()
    public_path = Path(args.public_trace or args.observation).resolve()
    output = Path(args.output).resolve()
    paths = {"graph":output, "initial_state":output.with_suffix(".initial_state.pt"),
             "weights":output.with_suffix(".weights.pt"), "manifest":output.with_suffix(".manifest.json")}
    if not args.overwrite and any(p.exists() for p in paths.values()):
        raise FileExistsError("output artifact already exists; choose a fresh path or --overwrite")
    output.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)
    actor_class, package_dir = _load_class(revision, args.module, args.actor_class)
    actor = actor_class().eval().to(device)
    if args.weights:
        actor.load_state_dict(torch.load(args.weights, map_location=device, weights_only=True))
    initial = actor.initial_state(batch=1, device=device)
    if not isinstance(initial, dict) or not all(isinstance(v,torch.Tensor) for v in initial.values()):
        raise TypeError("wrapper contract requires a dict of initial-state tensors")
    image_root = Path(args.image_root).resolve() if args.image_root else None
    inputs, input_receipt = _read_public(public_path, args.step, image_root, device)
    export_preparation = None
    if hasattr(actor,"prepare_export"):
        _sync(device); started = time.perf_counter()
        with torch.inference_mode(), torch.jit.optimized_execution(False):
            export_preparation = actor.prepare_export(*inputs,_clone_state(initial))
        _sync(device)
        export_preparation = dict(details=export_preparation,seconds=time.perf_counter()-started)
    manifest = {
        "status":"exporting", "scope":"standard_torch_handconstructed_recurrent_graph",
        "restricted_affine_relu_gt_lowering_complete":False,
        "revision":str(revision), "module":args.module, "actor_class":args.actor_class,
        "exporter_source":{"path":str(Path(__file__).resolve()),"sha256":sha256(Path(__file__))},
        "device":str(device), "dtype":"torch.float32 public inputs; fixed-buffer dtypes below",
        "torch_version":torch.__version__, "threads":args.threads,
        "source_sha256":{str(p.relative_to(revision)):sha256(p) for p in sorted(package_dir.rglob("*.py"))},
        "public_input":input_receipt, "public_file_sha256":sha256(public_path),
        "input_shapes":[list(x.shape) for x in inputs],
        "initial_state_shapes":{k:list(v.shape) for k,v in initial.items()},
        "fixed_buffer_shapes":{k:{"shape":list(v.shape),"dtype":str(v.dtype)} for k,v in actor.named_buffers()},
        "buffer_scalars":sum(v.numel() for v in actor.buffers()),
        "buffer_bytes":sum(v.numel()*v.element_size() for v in actor.buffers()),
        "parameter_scalars":sum(v.numel() for v in actor.parameters()),
        "trainable_parameters":sum(v.numel() for v in actor.parameters() if v.requires_grad),
        "verification_atol":args.atol,
        "diagnostic_verification_atol":args.diagnostic_atol,
        "jit_optimized_execution":args.jit_optimized,
        "jit_freeze":args.jit_freeze,
        "activation_peak_bytes":None,
        "export_preparation":export_preparation,
    }
    with torch.inference_mode(), torch.jit.optimized_execution(args.jit_optimized):
        _sync(device); started=time.perf_counter()
        actor(*inputs, _clone_state(initial)); _sync(device)
        manifest["eager_first_forward_s"] = time.perf_counter()-started
        started=time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            graph = torch.jit.trace(actor, (*inputs, _clone_state(initial)), strict=False, check_trace=False)
        if args.jit_freeze:
            graph = torch.jit.freeze(graph.eval(), optimize_numerics=False)
        _sync(device)
        manifest["trace_and_freeze_s"] = time.perf_counter()-started
        manifest["trace_warnings"] = sorted(set(str(w.message) for w in caught))
        manifest["trace_warning_locations"] = [
            {"message":str(w.message), "file":w.filename, "line":w.lineno}
            for w in caught]
        temporary = output.with_name(output.name+".tmp")
        graph.save(str(temporary)); os.replace(temporary, output)
        _save_torch(_clone_state(initial, torch.device("cpu")), paths["initial_state"])
        _save_torch({k:v.detach().cpu().clone() for k,v in actor.state_dict().items()}, paths["weights"])
        started=time.perf_counter()
        loaded = torch.jit.load(str(output), map_location=device).eval()
        saved_initial = torch.load(paths["initial_state"], map_location=device, weights_only=True)
        _sync(device); manifest["reload_graph_and_initial_s"] = time.perf_counter()-started
        counts = collections.Counter()
        def visit(block):
            for node in block.nodes():
                counts[node.kind()] += 1
                for child in node.blocks(): visit(child)
        # Disabling the executor optimizer also disables recursive graph
        # inlining at load time. Inspect a separate, never-executed CPU load
        # under the default graph compiler; runtime forwards remain under
        # the declared optimized_execution setting above.
        with torch.jit.optimized_execution(True):
            audit_loaded = torch.jit.load(str(output), map_location="cpu").eval()
            visit(audit_loaded.inlined_graph)
        del audit_loaded
        manifest["operator_audit_scope"] = "Fresh CPU graph inspection with compiler inlining enabled; no audit forward; inference uses declared jit_optimized_execution."
        manifest["operator_counts"] = dict(sorted(counts.items()))
        if export_preparation is not None:
            if counts.get("prim::PythonOp",0) or not counts.get("prim::If",0):
                raise AssertionError("Prepared actor must retain its graph-internal conditional without PythonOp")
        manifest["inlined_nodes_including_constants"] = sum(counts.values())
        manifest["inlined_aten_nodes"] = sum(v for k,v in counts.items() if k.startswith("aten::"))
        verification = []
        steps = list(dict.fromkeys([args.step]+[int(x) for x in args.verify_steps.split(",") if x]))
        phases = [None]+[int(x) for x in args.verify_phases.split(",") if x]
        for step in steps:
            case_inputs, _ = _read_public(public_path, step, image_root, device)
            for phase in phases:
                state = _clone_state(saved_initial)
                if phase is not None:
                    if not 0 <= phase < state["phase"].shape[-1]:
                        raise ValueError(f"invalid verification phase {phase}")
                    state["phase"].zero_(); state["phase"][:,phase]=1
                    for key,value in (("age",20.),("count",5.),("opening",.49)):
                        if key in state: state[key].fill_(value)
                    for key in ("pick","place"):
                        if key in state: state[key] = case_inputs[-1][:,32:35].clone()
                reference = actor(*case_inputs, _clone_state(state))
                _sync(device); started=time.perf_counter()
                actual = loaded(*case_inputs, _clone_state(state)); _sync(device)
                forward_seconds = time.perf_counter()-started
                check = _compare(reference, actual, args.atol, args.diagnostic_atol)
                check.update(public_step=step, synthetic_phase=phase,
                             reloaded_forward_s=forward_seconds)
                verification.append(check)
        manifest["reload_verification"] = verification
        if export_preparation is not None:
            reference_first = actor(*inputs,_clone_state(initial))
            cached_state = _clone_state(reference_first[1])
            reference_cached = actor(*inputs,_clone_state(cached_state))
            loaded_cached = loaded(*inputs,_clone_state(cached_state))
            cached_check = _compare(reference_cached,loaded_cached,args.atol,args.diagnostic_atol)
            samples=[]
            for _ in range(10):
                _sync(device); began=time.perf_counter()
                loaded(*inputs,_clone_state(cached_state)); _sync(device)
                samples.append(time.perf_counter()-began)
            manifest["cached_forward_verification"] = dict(
                comparison=cached_check,calibration_locked=cached_state["calibration_locked"].cpu().tolist(),
                calibration_active=cached_state["calibration_active"].cpu().tolist(),
                samples=10,mean_s=float(np.mean(samples)),p95_s=float(np.quantile(samples,.95)),
                scope="Reloaded complete graph, cached calibration state, cloned input state, CUDA synchronization when applicable; excludes RGB I/O, renderer, physics and logging")
        if device.type == "cuda":
            # Process-local PyTorch allocator measurement. This excludes EGL,
            # other processes and imported libraries; it is not total VRAM.
            torch.cuda.synchronize(device)
            allocation_baseline = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            measured_output = loaded(*case_inputs, _clone_state(saved_initial))
            torch.cuda.synchronize(device)
            manifest["cuda_forward_memory"] = {
                "baseline_allocated_bytes": allocation_baseline,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                "increment_above_baseline_bytes": torch.cuda.max_memory_allocated(device)-allocation_baseline,
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
                "scope": "One reloaded forward including cloned recurrent input and returned tensors, above existing process tensor allocation; excludes non-PyTorch CUDA/EGL memory and other processes.",
            }
            del measured_output
    manifest["status"] = "exported_and_reload_verified"
    manifest["artifacts"] = {key:{"path":str(path),"bytes":path.stat().st_size,"sha256":sha256(path)}
                             for key,path in paths.items() if key != "manifest"}
    manifest["process_maxrss_bytes_including_import_trace_allocator"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    paths["manifest"].write_text(json.dumps(manifest,indent=2)+"\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True, help="directory containing the selected package")
    parser.add_argument("--module", default="native_nn.policy")
    parser.add_argument("--actor-class", default="CompactActor")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--public-trace", help="saved public .ndjson/.jsonl, with per-step image paths")
    source.add_argument("--observation", help="public observation JSON; images beside it or --image-root")
    parser.add_argument("--image-root")
    parser.add_argument("--step", type=int, default=0)
    parser.add_argument("--verify-steps", default="")
    parser.add_argument("--verify-phases", default="", help="optional synthetic hidden phases; not environment episodes")
    parser.add_argument("--weights", help="optional existing fixed state_dict before export")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--atol", type=float, default=1e-6)
    parser.add_argument("--diagnostic-atol", type=float, default=1e-5,
                        help="separate tolerance for returned passive diagnostics; action/hidden keep --atol")
    parser.add_argument("--jit-optimized", action="store_true",
                        help="opt in to JIT profiling optimization; default off for matching CUDA deployment")
    parser.add_argument("--jit-freeze", action="store_true",
                        help="opt in to JIT freeze with optimize_numerics=False; default preserves traced modules")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    result = export(args)
    print(json.dumps({k:result[k] for k in ("status","revision","device","buffer_bytes",
          "inlined_nodes_including_constants","inlined_aten_nodes","artifacts","reload_verification")},indent=2))


if __name__ == "__main__":
    main()
