"""A detached copy of a public observation. Only the control thread installs edits."""
from __future__ import annotations

from dataclasses import dataclass
import time


@dataclass
class Edit:
    context: dict
    inputs: dict
    options: dict
    started_step: int
    preview: bool
    retries: int = 0
    job: object = None
    seconds: float = 0.
    preload: object = None
    prepared: object = None

    def discard(self):
        if self.prepared is not None:
            self.prepared.close()
            self.prepared = None

    def run(self, factory, session, window, feedback):
        start = time.monotonic()
        try:
            if session.cancel.is_set():
                return
            if self.job is None:
                self.job = factory(self.inputs, self.context, session=session,
                                   preview=self.preview, **self.options)
            available = window["allowance_s"] - (time.monotonic() - start)
            if available <= 0 or session.cancel.is_set():
                return
            self.job.set_window(dict(window, allowance_s=available))
            self.job.outcome("background started", control_step=self.started_step)
            self.job.generate(feedback)
            if self.preload and hasattr(self.job, "spec") and not session.cancel.is_set():
                self.prepared = self.preload(self.job.directory, self.context)
                if session.cancel.is_set():
                    self.discard()
                else:
                    self.job.outcome("prepared for activation")
        except BaseException:
            self.discard()
            raise
        finally:
            self.seconds = time.monotonic() - start
