"""Fetch Model: the only network use of the add-on (explicit, respects Allow Online Access)."""
import hashlib
import os

import bpy
from bpy.props import BoolProperty, EnumProperty

from . import jobs, pipeline, prefs
from . import splatgen as sg


def run_verify(job, key: str, folder: str) -> dict:
    """sha256 of an installed model's files, no network. -> {'key', 'dir', 'bad': [names]}"""
    spec = sg.models.MODELS[key]
    paths = sg.models.file_paths(key, folder)
    total = sum(f.size for f in spec.files)
    done = 0
    bad = []
    for f, p in zip(spec.files, paths):
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            while True:
                job.check()
                b = fh.read(1 << 22)
                if not b:
                    break
                h.update(b)
                done += len(b)
                job.fraction = done / float(max(total, 1))
                job.detail = f"checking {os.path.basename(p)}"
        if h.hexdigest() != f.sha256:
            bad.append(os.path.basename(p))
    return {"key": key, "dir": os.path.join(folder, key), "bad": bad, "verified": True}


class CHIMERA_SPLAT_OT_fetch_model(jobs.JobOperator, bpy.types.Operator):
    bl_idname = "chimera_splat.fetch_model"
    bl_label = "Fetch Model"
    bl_description = ("Download a depth model once into the models folder, checked by size and sha256 "
                      "(needs Allow Online Access). When it is already there, its files are checked")
    job_label = "Fetch model"

    model: EnumProperty(name="Model", items=prefs.FETCH_ITEMS, default="DA3")
    wait: BoolProperty(default=False, options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return jobs.running(cls.bl_idname) is None

    def execute(self, context):
        key = sg.models.resolve_key(self.model.lower())
        folder = prefs.models_dir()
        self._key, self._folder = key, folder
        if prefs.drive_missing(folder):                  # (writing there would fail, or fill /Volumes on this disk)
            self.report({"ERROR"}, prefs.no_model_message(folder))
            return {"CANCELLED"}
        if sg.models.installed(key, folder):
            fn, args = run_verify, (key, folder)
        else:
            if not bpy.app.online_access:
                spec = sg.models.MODELS[key]
                files = " + ".join(f.path for f in spec.files)
                self.report({"ERROR"}, f"online access is off, so nothing was downloaded. turn on Allow Online Access "
                                       f"(Preferences > System > Network) and press Fetch Model again, or copy {files} "
                                       f"into {os.path.join(folder, key)}")
                return {"CANCELLED"}
            fn, args = pipeline.run_fetch, (key, folder)
        return self.start_job(context, pipeline.Job(fn, *args, name="fetch"), self.wait)

    def finish_job(self, context, job):
        prefs.forget_model_rows()
        if job.error is not None:
            return self.job_failed(job)
        r = job.result
        short = sg.models.short_name(self._key).upper()
        if r.get("verified"):
            if r["bad"]:
                self.report({"ERROR"}, f"{short} is damaged ({', '.join(r['bad'])}: sha256 mismatch). delete "
                                       f"{r['dir']} and press Fetch Model again")
                return {"CANCELLED"}
            self.report({"INFO"}, f"{short} is installed and intact (sha256 ok) in {r['dir']}")
            return {"FINISHED"}
        if r["downloaded"]:
            self.report({"INFO"}, f"fetched {short}: {r['downloaded']} file(s), {r['bytes'] / 1e6:.1f} MB in "
                                  f"{r['seconds']:.0f} s, sha256 ok -> {r['dir']}")
        else:
            self.report({"INFO"}, f"{short} is already installed (sha256 ok) in {r['dir']}")
        return {"FINISHED"}


CLASSES = (CHIMERA_SPLAT_OT_fetch_model,)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
