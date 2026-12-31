"""Episode-local timing of coding CLI calls. Rule lookup and observation are separate."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import threading
import time


class InterventionLog:
    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.lock = threading.Lock()
        self.records = []
        self.started = None
        self.total = {"foreground": 0.0, "background": 0.0}
        self.write_error = False

    def _write(self, root):
        if root is None:
            return
        try:
            tmp = root / "rua.json.tmp"
            tmp.write_text(json.dumps(self.records, ensure_ascii=False, indent=2), encoding="utf8")
            tmp.replace(root / "rua.json")
        except OSError:
            self.write_error = True

    @contextmanager
    def turn(self, job):
        ctx = job.context
        lane = "foreground" if ctx["kind"] == "vision" else "background"
        record = dict(
            reason=ctx["reason"],
            kind=ctx["kind"],
            lane=lane,
            step=ctx.get("control_step"),
            phase=ctx.get("failure_phase", ctx.get("phase")),
            trigger=ctx.get("trigger", {}),
            rule_attempts=ctx.get("rule_attempts", []),
            job=job.directory.name,
            turn=job.turn,
            status="running",
            utc=datetime.now(timezone.utc).isoformat(),
        )
        with self.lock:
            self.records.append(record)
            self.started = self.clock()
        status = "returned"
        try:
            yield
        except Exception as error:
            status = type(error).__name__
            raise
        finally:
            with self.lock:
                duration = self.clock() - self.started
                self.total[lane] += duration
                self.started = None
                record.update(seconds=round(duration, 6), status=status)
            # Only the CLI thread writes, never hold the control-loop lock for I/O.
            self._write(job.session.root)

    def report(self):
        with self.lock:
            last = self.records[-1].copy() if self.records else None
            if last:
                last.pop("rule_attempts", None)
            totals = self.total.copy()
            active = self.started is not None
            if active:
                duration = self.clock() - self.started
                totals[last["lane"]] += duration
                last["seconds"] = round(duration, 3)
            return dict(
                calls=len(self.records),
                active=active,
                last=last,
                foreground_s=round(totals["foreground"], 3),
                background_s=round(totals["background"], 3),
                total_s=round(sum(totals.values()), 3),
                write_error=self.write_error,
            )
