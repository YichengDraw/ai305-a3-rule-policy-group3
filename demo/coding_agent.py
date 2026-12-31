"""Codex-backed coding loop for Studio. Each incident gets a separate source snapshot."""
from __future__ import annotations

import difflib
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import weakref
from uuid import UUID, uuid4

import cv2
import numpy as np

from .plugin_catalog import compose, describe, focused_plan, memory
from .agent_brief import image_summary, instructions
from . import experience
from .plugin_spec import STAGES, default_spec, lifetime, load_spec
from .task_program import sources
from .public_contract import PRIVATE_INPUTS, check_candidate, private_command, public_context, worker_env
from .rule_worker import IMAGES, PUBLIC
from .rua_audit import InterventionLog

ROOT = Path(__file__).resolve().parents[1]
CHECKER = Path(__file__).with_name("rule_worker.py")
TEMPLATE = Path(__file__).with_name("rule_template.py")
HERE_SPEC = Path(__file__).with_name("plugin_spec.py")
JOBS = ROOT / "outputs" / "coding-agent"
_run_id = os.getenv("A3_TRIAL_ID")
if _run_id:
    JOBS = JOBS / "trials" / UUID(_run_id).hex
LIBRARY = (JOBS if _run_id else ROOT) / "learned_rules"


def mode():
    return os.getenv("A3_CODING_AGENT", "reuse")


class ModelConnectionError(TimeoutError):
    """The CLI kept reconnecting without starting any work."""


def _reconnecting(log):
    errors = 0
    with log.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if not isinstance(event, dict):
                continue
            if str(event.get("type", "")).startswith("item."):
                return False
            if event.get("type") == "error" and "reconnect" in str(event.get("message")).lower():
                errors += 1
    return errors >= 2


def _run(argv, cwd, log, seconds, *, cancel=None):
    """One timeout for the process tree, including shells started by the coding CLI."""
    if seconds <= 0:
        raise TimeoutError("incident deadline reached")
    env = dict(worker_env(), PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", A3_CODING_AGENT="0")
    env.pop("PYTHONPATH", None)
    with log.open("wb") as out:
        proc = subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                                stdout=out, stderr=subprocess.STDOUT, start_new_session=os.name != "nt")
        disconnected = False
        try:
            # A repeated connection failure before any model activity should
            # leave time for a fresh call. Never interrupt productive work here.
            deadline = time.monotonic() + seconds
            probe = "--json" in argv
            while True:
                left = deadline - time.monotonic()
                if left <= 0 or (cancel and cancel.is_set()):
                    raise subprocess.TimeoutExpired(argv[0], seconds)
                try:
                    code = proc.wait(timeout=min(left, .25 if cancel else seconds / 2))
                    break
                except subprocess.TimeoutExpired:
                    if probe and deadline - time.monotonic() <= seconds / 2:
                        probe = False
                        try:
                            disconnected = _reconnecting(log)
                        except OSError:
                            pass
                        if disconnected:
                            raise
        except subprocess.TimeoutExpired:
            if os.name == "nt":
                subprocess.run(["taskkill", "/pid", str(proc.pid), "/t", "/f"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5)
            else:
                os.killpg(proc.pid, signal.SIGKILL)
            proc.kill()
            proc.wait(timeout=3)
            if cancel and cancel.is_set():
                raise InterruptedError("episode closed") from None
            if disconnected:
                raise ModelConnectionError("model connection stalled before any work") from None
            raise TimeoutError(f"{Path(argv[0]).name} exceeded {seconds:.1f}s") from None
    if code and "--json" in argv:
        raise RuntimeError(f"Codex exited with code {code}, see {log.name}")
    if code:
        raise RuntimeError(log.read_text(encoding="utf-8", errors="replace")[-1600:])


def signature(obs, context):
    """Appearance key for retrieving a candidate. It still has to pass live validation."""
    rgb = obs[IMAGES[0]]
    thumb = cv2.resize(rgb, (12, 12), interpolation=cv2.INTER_AREA)
    h = hashlib.sha256((context["kind"] + ":" + context["reason"]).encode())
    h.update((thumb // 32).tobytes())
    return h.hexdigest()[:16]


def palette(obs):
    """Use color proportions to retrieve a rule even after a rearrangement."""
    h, s, v = cv2.split(cv2.cvtColor(obs[IMAGES[0]], cv2.COLOR_RGB2HSV))
    counts = np.bincount(h[(s > 60) & (v > 35)] // 5, minlength=36)
    if counts.max() > .35 * h.size:
        counts[counts.argmax()] = 0
    return (counts / max(1, counts.sum())).round(5).tolist()


def _files(package):
    files = set(package.rglob("*.py"))
    if (package / "plugin.json").exists():
        files.add(package / "plugin.json")
    return sorted(files)


def _digest(package, *, python_only=False):
    digest = hashlib.sha256()
    for file in _files(package):
        if python_only and file.suffix != ".py":
            continue
        code = file.read_bytes().replace(b"\r\n", b"\n")
        digest.update(file.relative_to(package).as_posix().encode() + b"\0" + code)
    return digest.hexdigest()


def has_motion_rules(library=LIBRARY):
    """Avoid taking inventory samples on the default offline path with no rules."""
    for path in library.glob("*-*/accepted.json"):
        if path.parent.name.startswith("."):
            continue
        try:
            if json.loads(path.read_text(encoding="utf8"))["kind"] == "motion":
                return True
        except (OSError, ValueError, KeyError, TypeError):
            pass
    return False


def _matches_fault(path, meta, reason):
    if meta["reason"] == reason:
        return True
    proof = meta.get("evidence", {})
    if not reason or meta["kind"] != "motion" or proof.get("episode_success") is not True:
        return False
    if reason in proof.get("triggers", ()):
        return True
    # A second revision of a stage can supersede its first trigger. Recover
    # that trigger only for this exact task, an observed fault, and a related
    # stage that actually ran in the successful version.
    recipe = json.loads((path / "composition.json").read_text(encoding="utf8"))
    request = recipe["requirement"]
    if request["id"] != meta["requirement_id"] or reason not in request.get("signals", ()):
        return False
    implemented = {p["stage"] for p in recipe["plugins"]}
    return bool(implemented.intersection(proof.get("applied", ()), describe("", reason)["review"]))


def saved(key, library=LIBRARY, *, colors=None, reason=None, requirement=None, kind=None):
    matches = []
    for path in sorted(library.glob("*-*/accepted.json"), reverse=True):
        path = path.parent
        if path.name.startswith("."):
            continue
        try:
            meta = json.loads((path / "accepted.json").read_text(encoding="utf-8"))
            if kind and meta["kind"] != kind:
                continue
            req_id = meta.get("requirement_id")
            if requirement and req_id and req_id != requirement["id"]:
                continue
            if path.name.startswith(key + "-"):
                priority = 3.
            elif (requirement and requirement["explicit"] and req_id == requirement["id"]
                  and _matches_fault(path, meta, reason)):
                priority = 2.
            elif colors and meta["kind"] == "vision" and meta["reason"] == reason:
                overlap = float(np.minimum(colors, meta["palette"]).sum())
                if not .78 < overlap <= 1.01:
                    continue
                priority = overlap
            else:
                continue
            matches.append((priority, path.name.rsplit("-", 1)[1], path, meta["sha256"]))
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
    for _, _, path, digest in sorted(matches, reverse=True):
        try:
            if digest == _digest(path / "candidate"):
                yield path
        except OSError:
            continue


def reference_plugin(library, kind, requirement):
    """Find a starting point for editing. Related intent never authorizes automatic use."""
    needs = set(requirement["explicit"] or requirement["inferred"])
    if not needs:
        return None
    best = (0, 0)
    parent = None
    for file in library.glob("*-*/composition.json"):
        if file.parent.name.startswith("."):
            continue
        try:
            meta = json.loads((file.parent / "accepted.json").read_text(encoding="utf-8"))
            if meta["kind"] != kind:
                continue
            recipe = json.loads(file.read_text(encoding="utf-8"))
            prior = recipe["requirement"]
            axes = set(prior["explicit"] or prior["inferred"])
            stages = {p["stage"] for p in recipe["plugins"]}
            if (not recipe.get("program") and not stages.intersection(requirement["review"])) or not needs.intersection(axes):
                continue
            rank = (len(needs & axes) / len(needs | axes), int(file.parent.name.rsplit("-", 1)[1]))
            if rank > best and meta["sha256"] == _digest(file.parent / "candidate"):
                best, parent = rank, file.parent
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return parent


class CodexEpisode:
    """Single writer per episode. Never resume an unrelated desktop session."""
    def __init__(self):
        self.rua = InterventionLog()
        self.thread_id = None
        self.root = None
        self.cancel = threading.Event()
        self._work = None

    def workspace(self, directory):
        """Give the CLI a separate, reusable working tree containing only policy inputs."""
        if self._work is None:
            self._work = tempfile.TemporaryDirectory(prefix="a3-controller-", ignore_cleanup_errors=True)
            weakref.finalize(self, self._work.cleanup)
        root = Path(self._work.name)
        turn = root / directory.relative_to(self.root)
        if not turn.resolve().is_relative_to(root.resolve()):
            raise ValueError("invalid detached coding workspace")
        turn.mkdir(exist_ok=True, parents=True)
        for name in ("AGENTS.md", "plan.json", "incident.json", "frame.npz", "stages.npz",
                     "front.png", "left_wrist.png", "timeline.png", "plugin_spec.py"):
            src = directory / name
            if src.is_file():
                if (turn / name).is_symlink():
                    raise ValueError("unexpected link in coding workspace")
                shutil.copyfile(src, turn / name)
        for name in ("source", "active", "candidate"):
            src, dst = directory / name, turn / name
            if src.is_dir() and not dst.exists():
                shutil.copytree(src, dst)
        return root, turn

    def read_reply(self, log):
        reply = ""
        if not log.exists():
            return reply
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.startswith("{"):
                continue
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if event.get("type") == "thread.started":
                thread = str(UUID(event["thread_id"]))
                if self.thread_id and thread != self.thread_id:
                    raise RuntimeError("Codex returned a different episode thread")
                self.thread_id = thread
            if event.get("type") in ("item.started", "item.completed"):
                item = event.get("item", {})
                if item.get("type") == "command_execution" and private_command(item.get("command", "")):
                    self.cancel.set()
                    raise ValueError("editor referenced simulator data; discarding this session and candidate")
            if event.get("type") == "item.completed":
                item = event.get("item", {})
                if item.get("type") == "agent_message":
                    reply = item["text"]
        return reply


class CodingJob:
    def __init__(self, obs, context, *, action=None, jobs=JOBS, library=LIBRARY, budget=120.,
                 parent=None, samples=None, active=None, active_directory=None, retrieval_key=None,
                 session=None, preview=False, timeline=None):
        self.start = time.monotonic()
        self.deadline = self.start + budget
        self.session = session or CodexEpisode()
        self.preview = preview
        self.notes = ""
        self.key = retrieval_key or signature(obs, context)
        self.palette = palette(obs)
        self.library = library
        if self.session.root is not None:
            jobs = self.session.root / "updates"
        jobs.mkdir(exist_ok=True, parents=True)
        self.directory = Path(tempfile.mkdtemp(prefix=self.key + "-", dir=jobs))
        if self.session.root is None:
            self.session.root = self.directory
        context = self.context = public_context(context)
        self.requirement = context.get("requirement") or describe("", context["reason"])
        self.plan = focused_plan(self.requirement, context["kind"], samples or {})
        self.references = experience.references(library, self.requirement, _digest)
        failures = experience.lessons(library, self.requirement, context["reason"])
        if self.references or failures:
            self.plan["experience"] = dict(failures=failures, references={
                k: dict(version=p.name, analysis=str(spec.get("analysis", ""))[:180])
                for k, (p, _, spec) in self.references.items()})
        if parent is None:
            parent = reference_plugin(library, context["kind"], self.requirement)
        self.parent = parent
        self.active = active or []
        self.plan.update(active=self.active, parent=parent.name if parent else None,
                         recorded_stages=sorted(samples or {}))
        if active_directory:
            package = active_directory / "candidate"
            for file in _files(package):
                out = self.directory / "active" / file.relative_to(package)
                out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(file, out)
            self.plan["active_source"] = "active/"
        if parent and (parent / "composition.json").exists():
            previous = json.loads((parent / "composition.json").read_text(encoding="utf-8"))
            self.plan["parent_requirement"] = previous["requirement"]
            self.plan["parent_analysis"] = previous["analysis"]
        self.remembered = memory()
        if self.session.root == self.directory:
            (self.directory / "AGENTS.md").write_text(self.remembered, encoding="utf-8")
        (self.directory / "plan.json").write_text(
            json.dumps(self.plan, ensure_ascii=False, indent=2), encoding="utf-8")
        if samples:
            np.savez_compressed(self.directory / "stages.npz", **{
                stage + "." + k: v for stage, fields in samples.items() if stage in STAGES
                for k, v in fields.items() if k not in PRIVATE_INPUTS})
        self.turn = 0
        self.outcomes = []
        self.rgb_groups = {}
        data = {k: np.asarray(obs[k]) for k in PUBLIC if k in obs}
        if action is not None:
            data["action"] = np.asarray(action)
        np.savez_compressed(self.directory / "frame.npz", **data)
        for key in IMAGES:
            if key in data:
                self.rgb_groups[key.rsplit(".", 1)[-1]] = image_summary(data[key])
                cv2.imwrite(str(self.directory / (key.split(".")[-1] + ".png")), data[key][..., ::-1])
        (self.directory / "incident.json").write_text(json.dumps(context, indent=2), encoding="utf-8")
        if timeline:
            (self.directory / "timeline.png").write_bytes(timeline() if callable(timeline) else timeline)
        shutil.copyfile(CHECKER, self.directory / "check.py")
        shutil.copyfile(HERE_SPEC, self.directory / "plugin_spec.py")
        shutil.copyfile(HERE_SPEC.with_name("public_contract.py"), self.directory / "public_contract.py")
        package = self.directory / "candidate"
        package.mkdir()
        shutil.copyfile(TEMPLATE, package / "rule.py")
        (package / "__init__.py").touch()
        spec = default_spec(context["kind"])
        if parent:
            for file in _files(parent / "candidate"):
                out = package / file.relative_to(parent / "candidate")
                out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(file, out)
            spec = load_spec(parent, context["kind"])
            spec["analysis"] = ""
        (package / "plugin.json").write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
        self.initial_hash = _digest(package, python_only=True)
        # Include the current, uncommitted policy sources too. Do not clone credentials or runs.
        if self.session.root == self.directory:
            for src in sources():
                dest = self.directory / "source" / src.relative_to(ROOT)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dest)

    def remaining(self):
        return self.deadline - time.monotonic()

    def outcome(self, status, **evidence):
        """The editable job keeps the complete trial log, including rejected work."""
        self.outcomes.append(dict(status=status, turn=self.turn, elapsed_s=round(time.monotonic()-self.start, 3),
                                  **evidence))
        (self.directory / "execution.json").write_text(
            json.dumps(self.outcomes, ensure_ascii=False, indent=2), encoding="utf-8")

    def set_window(self, window):
        self.deadline = time.monotonic() + window["allowance_s"]
        self.plan["time"] = window
        (self.directory / "plan.json").write_text(
            json.dumps(self.plan, ensure_ascii=False, indent=2), encoding="utf-8")

    def _write_reply(self, reply, previous):
        """The CLI can edit files itself or return one complete self-contained module."""
        package = self.directory / "candidate"
        match = re.search(r"```(?:python|py)\s*\n(.*?)```", reply, re.I | re.S)
        if _digest(package) != previous:
            return
        metadata = reply[:match.start()] if match else reply
        start = metadata.find("{")
        if start < 0:
            raise ValueError("return a JSON header with stages followed by the Python block")
        meta, _ = json.JSONDecoder().raw_decode(metadata[start:])
        stages = meta.get("stages", [])
        reuse = meta.get("reuse_stages", [])
        program = meta.get("program", {})
        if not isinstance(program, dict) or not isinstance(stages, list) or any(k not in STAGES for k in stages):
            raise ValueError("missing or invalid plugin stages")
        if (not isinstance(reuse, list) or any(k not in STAGES for k in reuse)
                or len(set(reuse)) != len(reuse) or set(stages).intersection(reuse)):
            raise ValueError("reuse_stages must identify distinct, unmodified stages")
        if not stages and not program and not reuse:
            raise ValueError("specify the changed stages or a program")
        if (stages or program.get("entry")) and not match:
            raise ValueError("missing Python block for the requested stages or flow")
        spec = dict(schema=1, scope="pipeline", program=program, lifetime=lifetime(meta),
                    analysis=str(meta.get("analysis", "")),
                    review=meta.get("review", {}), plugins=[
                        dict(id=f"{k}.{self.directory.name[-8:]}", stage=k, module="rule", change="algorithm")
                        for k in STAGES if k in stages])
        if program.get("entry") == "flow":
            (package / "core").mkdir(exist_ok=True)
            (package / "core/flow.py").write_text(match.group(1).strip() + "\n", encoding="utf-8")
        module = "rule"
        retained = set(self.context.get("retain_stages", ())) - set(stages) - set(reuse)
        if retained and self.parent:
            base = load_spec(self.parent, self.context["kind"])
            keep = [p for p in base["plugins"] if p["stage"] in retained]
            module = "update_" + self.directory.name[-8:].replace("-", "_")
            for entry in spec["plugins"]:
                entry["module"] = module
            spec["plugins"] = sorted(keep + spec["plugins"], key=lambda p: STAGES.index(p["stage"]))
        if reuse:
            spec["plugins"].extend(experience.include(package, reuse, self.references, _digest))
            spec["plugins"].sort(key=lambda p: STAGES.index(p["stage"]))
            spec["reused"] = {k: self.references[k][0].name for k in reuse}
        if stages:
            (package / (module + ".py")).write_text(match.group(1).strip() + "\n", encoding="utf-8")
        (package / "plugin.json").write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")

    def generate(self, feedback=""):
        self.turn += 1
        cli = shutil.which("codex")
        if not cli:
            raise FileNotFoundError("codex CLI not found")
        session = self.session
        if session.cancel.is_set():
            raise InterruptedError("episode closed")
        cli_root, turn_dir = session.workspace(self.directory)
        prompt = instructions(self, feedback)
        args = [cli, "exec", "-s", "workspace-write", "--effort", "low",
                "--disable", "apps", "--disable", "plugins"]
        resumed = session.thread_id
        if resumed:
            args.append("resume")
        else:
            # The CLI persists this on creation and rejects it on resume.
            args.append("--no-subagents")
        args.extend(["--skip-git-repo-check", "--json"])
        if not self.preview or not resumed:
            for name in ("front.png", "left_wrist.png", "timeline.png"):
                if (turn_dir / name).exists():
                    args.extend(["--image", str(turn_dir / name)])
        args.append("--")
        if resumed:
            args.append(resumed)
        log = self.directory / f"codex-{self.turn}.jsonl"
        seconds = self.remaining()
        print(f"[Coding Agent] {'resume' if resumed else 'start'} · {self.directory}", flush=True)
        self.outcome("model", limit_s=round(seconds, 2), resumed=bool(resumed), preview=self.preview)
        previous = _digest(self.directory / "candidate")
        timeout = None
        try:
            with session.rua.turn(self):
                _run([*args, prompt], cli_root, log, seconds, cancel=session.cancel)
        except ModelConnectionError:
            self.outcome("connection failed")
            raise
        except TimeoutError as exc:
            self.outcome("model timeout")
            timeout = exc
        finally:
            reply = session.read_reply(log)
            if session.thread_id:
                self.outcome("session", thread_id=session.thread_id)
        if session.cancel.is_set():
            raise InterruptedError("episode closed")
        # Import only the submitted plugin. CLI changes to source, evidence or tools
        # never replace the running controller or the host's original observations.
        edited = turn_dir / "candidate"
        check_candidate(edited)
        if _digest(edited) != previous:
            for file in _files(edited):
                dest = self.directory / "candidate" / file.relative_to(edited)
                dest.parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(file, dest)
        if (self.preview and "```" not in reply and '"program"' not in reply
                and _digest(self.directory / "candidate") == previous):
            if timeout:
                raise timeout
            self.notes = reply[:900]
            self.outcome("analysis", notes=self.notes)
            return
        # A progress sentence is not a submission. Keep the original timeout
        # in the feedback instead of reporting a malformed plugin to the retry.
        if timeout and "{" not in reply and _digest(self.directory / "candidate") == previous:
            raise timeout
        self._write_reply(reply, previous)
        package = self.directory / "candidate"
        for file in _files(package):
            dest = edited / file.relative_to(package)
            dest.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(file, dest)
        if timeout and _digest(package) == previous:
            raise timeout
        self.spec = load_spec(self.directory, self.context["kind"])
        check_candidate(package)
        if _digest(package) == previous or (not self.spec.get("program")
                                             and _digest(package, python_only=True) == self.initial_hash):
            raise ValueError("No plugin change. Return a Python module or a program modification.")
        self.checked_hash = _digest(package)
        self.outcome("ready for live use", stages=[p["stage"] for p in self.spec["plugins"]],
                     lifetime=lifetime(self.spec),
                     program=bool(self.spec.get("program")))

    def check(self):
        self.spec = load_spec(self.directory, self.context["kind"])
        package = self.directory / "candidate"
        digest = _digest(package)
        _run([sys.executable, "-I", "-B", str(CHECKER)], self.directory,
             self.directory / f"check-{self.turn}.log", min(12, self.remaining()))
        if digest != _digest(package):
            raise ValueError("candidate changed while testing")
        self.checked_hash = digest
        self.outcome("replay passed")

    def retained(self, previous):
        """Credit a prior application only for the same stage and unchanged Python dependencies."""
        requested = set(self.context.get("retain_stages", ()))
        if not requested or self.parent != previous.directory or self.spec.get("program"):
            return set()
        try:
            parent = self.parent / "candidate"
            child = self.directory / "candidate"
            if any((child / p.relative_to(parent)).read_bytes() != p.read_bytes()
                   for p in parent.rglob("*.py")):
                return set()
            return {p["stage"] for p in self.spec["plugins"]
                    if p["stage"] in requested and p in previous.spec["plugins"]}
        except OSError:
            return set()

    def promote(self, evidence):
        """Publish exactly the applied Python package and a reviewable diff, not sensor files."""
        self.library.mkdir(parents=True, exist_ok=True)
        path = self.library / (self.key + "-" + str(time.time_ns()))
        staging = self.library / (".pending-" + uuid4().hex)
        staging.mkdir()
        try:
            src = self.directory / "candidate"
            diff = []
            for file in _files(src):
                rel = file.relative_to(src)
                out = staging / "candidate" / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(file, out)
                base = self.parent / "candidate" / rel if self.parent else TEMPLATE if rel.as_posix() == "rule.py" else None
                original = base.read_text(encoding="utf-8") if base and base.exists() else ""
                diff.extend(difflib.unified_diff(original.splitlines(True),
                            out.read_text(encoding="utf-8").splitlines(True),
                            fromfile="a/" + rel.as_posix(), tofile="b/" + rel.as_posix()))
            if self.checked_hash != _digest(staging / "candidate"):
                raise ValueError("candidate changed after loading")
            (staging / "change.diff").write_text("".join(diff), encoding="utf-8")
            record = dict(requirement=self.requirement, parent=self.plan["parent"],
                          reused=self.spec.get("reused", {}),
                          active=self.active, pipeline=compose(*self.active, self.spec),
                          review=self.spec.get("review", {}), impact=self.plan["impact"],
                          analysis=self.spec["analysis"], plugins=self.spec["plugins"],
                          program=self.spec.get("program", {}), lifetime=lifetime(self.spec))
            (staging / "composition.json").write_text(
                json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
            meta = dict(kind=self.context["kind"], reason=self.context["reason"], evidence=evidence,
                        requirement_id=self.requirement["id"],
                        palette=self.palette,
                        sha256=_digest(staging / "candidate"), turns=self.turn,
                        elapsed_s=round(time.monotonic() - self.start, 2))
            (staging / "accepted.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            staging.rename(path)
        finally:
            if staging.exists():
                shutil.rmtree(staging)
        return path
