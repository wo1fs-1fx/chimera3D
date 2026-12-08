"""Plugin loader.

A plugin is a folder with a ``c3d_plugin.py`` that registers commands with
``chimera3d.registry.command(..., plugin="name")`` when imported. Searched in:

  * <project>/plugins/*/c3d_plugin.py
  * every folder listed in env CHIMERA3D_PLUGINS (os.pathsep-separated), same layout
"""
from __future__ import annotations

import importlib.util
import os
import sys
from typing import List

from .config import PROJECT_DIR


def plugin_dirs() -> List[str]:
    roots = [os.path.join(PROJECT_DIR, "plugins")]
    extra = os.environ.get("CHIMERA3D_PLUGINS", "")
    roots += [p for p in extra.split(os.pathsep) if p]
    found = []
    for r in roots:
        if not os.path.isdir(r):
            continue
        if os.path.exists(os.path.join(r, "c3d_plugin.py")):
            found.append(r)
            continue
        for name in sorted(os.listdir(r)):
            d = os.path.join(r, name)
            if os.path.isdir(d) and os.path.exists(os.path.join(d, "c3d_plugin.py")):
                found.append(d)
    return found


def load_plugins() -> List[str]:
    errors: List[str] = []
    for d in plugin_dirs():
        name = os.path.basename(d.rstrip("/\\"))
        parent = os.path.dirname(d.rstrip("/\\"))
        if parent not in sys.path:
            sys.path.insert(0, parent)
        try:
            spec = importlib.util.spec_from_file_location(f"c3d_plugin_{name}", os.path.join(d, "c3d_plugin.py"))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)  # type: ignore[union-attr]
        except Exception as e:
            errors.append(f"plugin {name}: {type(e).__name__}: {e}")
    return errors
