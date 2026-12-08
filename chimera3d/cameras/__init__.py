"""Chimera3D camera moves (GPL-3.0-or-later: the motion is Mixxer's).

    beatloop.py        Mixxer's BPM-camera engine v1.3, verbatim (35 presets, every move on a beat)
    eduard.py          Eduard_ov's 14 moves and cut timing, verbatim (Mixxer's copy)
    mixxer_helpers.py  Mixxer's beats_for, key_times, view_quat, bpm_subject, make_grid, verbatim
    presets.py         the catalogue (62 moves, 41 in the main list), bake() -> CameraAnim, export_keys(), framing
    timing.py          beat clock from bpm + offset or a beat list; estimate_bpm() for WAV files
    blender_apply.py   Blender 5.2 script: keys a camera from camexport JSON (standalone, no Chimera3D import)

    from chimera3d.cameras import bake
    anim = bake(scene, "slingshot", target="rock", bpm=128, bars=8)     # a CameraAnim at scene.fps
"""
from .presets import (PRESETS, Preset, SubjectBox, bake, default_view, export_keys, find_preset, list_presets,
                      measure_subject, view_quats)
from .timing import BeatClock, beat_grid, estimate_bpm

__all__ = ["PRESETS", "Preset", "SubjectBox", "bake", "default_view", "export_keys", "find_preset", "list_presets",
           "measure_subject", "view_quats", "BeatClock", "beat_grid", "estimate_bpm"]
