"""Chimera3D: a small 3D workspace that local AI agents drive with short commands.

Python use::

    from chimera3d import run
    ok, results = run("import rock.glb; decimate rock 0.3; fit rock 2; export rock.glb", scene="job.c3d")
"""
__version__ = "0.1.0"


def run(script: str, scene: str = None):
    """Run one or more commands ('cmd1; cmd2') on a scene file. Returns (ok, results)."""
    from .cli import run_lines
    from .registry import split_script
    return run_lines(split_script(script), scene)
