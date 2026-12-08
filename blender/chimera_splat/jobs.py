"""Long jobs without freezing Blender: the work runs in a worker thread (pipeline.Job, no bpy there), a modal
timer polls it, the status bar shows progress, Esc cancels. Without a window (blender -b, or wait=True) the
job runs in place and the operator returns when it is done."""
import time
import traceback

import bpy

from . import pipeline, splat_io
from . import splatgen as sg

_ACTIVE = {}          # bl_idname -> running pipeline.Job
STALE_AFTER = 10.0    # seconds: a finished job nobody collected (its modal operator was dropped) stops blocking


def _drop_stale():
    now = time.time()
    for k, j in list(_ACTIVE.items()):
        if j.done and j.finished and now - j.finished > STALE_AFTER:
            _ACTIVE.pop(k, None)


def running(bl_idname: str = ""):
    """The running job (of one operator, or any)."""
    _drop_stale()
    if bl_idname:
        return _ACTIVE.get(bl_idname)
    return next(iter(_ACTIVE.values()), None)


def any_running() -> bool:
    _drop_stale()
    return bool(_ACTIVE)


def cancel_all():
    """Stop every running job (the add-on is being disabled)."""
    for j in list(_ACTIVE.values()):
        j.cancel()
    _ACTIVE.clear()


def _redraw(context):
    wm = getattr(context, "window_manager", None)
    for win in getattr(wm, "windows", []) or []:
        for area in win.screen.areas:
            if area.type in ("VIEW_3D", "PREFERENCES"):
                area.tag_redraw()


def progress_text(label: str, job) -> str:
    pct = max(0, min(100, int(round(100 * job.fraction))))
    what = job.detail or job.stage
    return f"{label}: {what}, {job.elapsed():.0f} s ({pct}%). Esc cancels"


class JobOperator:
    """Mixin for operators that run a pipeline.Job. Subclasses set job_label and implement finish_job()."""
    job_label = "Chimera Splat"
    _job = None
    _timer = None

    def use_modal(self, context, wait: bool) -> bool:
        """Run in the background (modal) only when Blender has a window and the caller does not wait."""
        return not (wait or bpy.app.background or getattr(context, "window", None) is None)

    def start_job(self, context, job, wait: bool = False):
        if not self.use_modal(context, wait):
            job.run_here()
            return self.finish_job(context, job)
        self._job = job.start()
        _ACTIVE[self.bl_idname] = job
        wm = context.window_manager
        self._timer = wm.event_timer_add(0.2, window=context.window)
        wm.modal_handler_add(self)
        self._show(context)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        job = self._job
        if job is None:
            return {"CANCELLED"}
        if event.type == "ESC" and event.value == "PRESS":
            job.cancel()
            self._end(context)
            self.report({"WARNING"}, f"{self.job_label} cancelled")
            self.job_cancelled(context)
            return {"CANCELLED"}
        if event.type == "TIMER":
            if job.done:
                self._end(context)
                return self.finish_job(context, job)
            self._show(context)
        return {"PASS_THROUGH"}

    def cancel(self, context):                      # Blender stops the modal (file load, quit)
        if self._job is not None:
            self._job.cancel()
        self._end(context)
        self.job_cancelled(context)

    def _show(self, context):
        try:
            context.workspace.status_text_set(progress_text(self.job_label, self._job))
        except (AttributeError, ReferenceError, RuntimeError):
            pass
        _redraw(context)

    def _end(self, context):
        if self._timer is not None:
            try:
                context.window_manager.event_timer_remove(self._timer)
            except (AttributeError, ReferenceError, RuntimeError, ValueError):
                pass
            self._timer = None
        try:
            context.workspace.status_text_set(None)
        except (AttributeError, ReferenceError, RuntimeError):
            pass
        _ACTIVE.pop(self.bl_idname, None)
        _redraw(context)

    def job_cancelled(self, context):
        """Hook: tidy up after a cancel."""

    def job_failed(self, job):
        e = job.error
        if isinstance(e, pipeline.Cancelled):
            self.report({"WARNING"}, f"{self.job_label} cancelled")
            return {"CANCELLED"}
        if isinstance(e, (pipeline.PipelineError, sg.SplatgenError, splat_io.ReadError)):
            msg = str(e)
        else:
            traceback.print_exception(e)
            msg = f"{self.job_label} failed ({type(e).__name__}: {str(e)[:200]}). details are in the system console"
        self.report({"ERROR"}, msg)
        return {"CANCELLED"}

    def finish_job(self, context, job):  # pragma: no cover - implemented by the operators
        raise NotImplementedError
