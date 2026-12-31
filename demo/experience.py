"""Stage-level references for the editor. Failure notes are never executable plugins."""
from __future__ import annotations

import json
import shutil
import time
from uuid import uuid4

from .plugin_spec import STAGES, load_spec


def axes(requirement):
    return set(requirement.get("explicit", [])) | set(requirement.get("inferred", []))


def remember_failure(job, reason, effects):
    """Keep a small, structured lesson without frames, code, model text or simulator data."""
    folder = job.library.parent / "outputs" / "coding-agent" / "lessons"
    folder.mkdir(parents=True, exist_ok=True)
    note = dict(requirement=job.requirement["id"], axes=sorted(axes(job.requirement)),
                fault=reason, stages=[p["stage"] for p in job.spec["plugins"]],
                effects=effects, prior_fault=job.context["reason"])
    path = folder / (str(time.time_ns()) + "-" + uuid4().hex)
    path.with_suffix(".tmp").write_text(json.dumps(note), encoding="utf8")
    path.with_suffix(".tmp").replace(path.with_suffix(".json"))


def lessons(library, requirement, fault):
    base = library.parent / "outputs" / "coding-agent" / "lessons"
    found = []
    for path in sorted(base.glob("*.json"), reverse=True)[:80]:
        try:
            note = json.loads(path.read_text(encoding="utf8"))
            if note["fault"] != fault:
                continue
            same = note["requirement"] == requirement["id"]
            overlap = axes(requirement).intersection(note["axes"])
            if same or overlap:
                found.append((same, len(overlap), note))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return [item[2] for item in sorted(found, key=lambda v: v[:2], reverse=True)[:3]]


def references(library, requirement, digest):
    """Pick independently usable stages from successful episodes for explicit composition."""
    needs = axes(requirement)
    choices = {}
    for path in sorted(library.glob("*-*/accepted.json"), reverse=True):
        folder = path.parent
        if folder.name.startswith("."):
            continue
        try:
            meta = json.loads(path.read_text(encoding="utf8"))
            proof = meta["evidence"]
            if proof.get("episode_success") is not True:
                continue
            recipe = json.loads((folder / "composition.json").read_text(encoding="utf8"))
            shared = needs & axes(recipe["requirement"])
            if not shared or recipe.get("program") or meta["sha256"] != digest(folder / "candidate"):
                continue
            spec = load_spec(folder, meta["kind"])
            if spec.get("program") or spec.get("lifetime", "batch") != "episode":
                continue
            stages = {p["stage"] for p in spec["plugins"]} & set(proof.get("applied", ()))
            rank = (meta.get("requirement_id") == requirement["id"], len(shared),
                    int(folder.name.rsplit("-", 1)[1]))
            for stage in stages & set(requirement["review"]):
                if stage not in choices or rank > choices[stage][0]:
                    choices[stage] = (rank, folder, meta["sha256"], spec)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
    return {k: choices[k][1:] for k in STAGES if k in choices}


def include(package, selected, references, digest):
    """Vendor each explicitly selected package once. Relative imports stay local."""
    modules = {}
    plugins = []
    for stage in selected:
        if stage not in references:
            raise ValueError(f"no verified reference for {stage}")
        folder, checksum, spec = references[stage]
        if folder not in modules:
            name = "prior_" + checksum[:16]
            origin = folder / "candidate"
            if checksum != digest(origin):
                raise ValueError("saved plugin changed after retrieval")
            target = package / name
            if not target.exists():
                for path in origin.rglob("*.py"):
                    out = target / path.relative_to(origin)
                    out.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(path, out)
            if digest(target, python_only=True) != digest(origin, python_only=True):
                raise ValueError("reference source mismatch")
            modules[folder] = name
        for item in spec["plugins"]:
            if item["stage"] == stage:
                name = modules[folder]
                plugins.append(dict(item, id=name + "." + item["id"], module=name + "." + item["module"]))
    return plugins
