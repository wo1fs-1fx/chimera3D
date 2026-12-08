"""Shared test setup: every test writes into its own temp data folder (never the SSD or the source tree).

Temp folders: a passed test's tmp_path is removed right after it, and a run where every test passed leaves no
pytest-of-<user>/pytest-N folder behind (pytest's 'failed' retention policy, set here): full runs used to leave
about 300 MB each on the system disk, three runs kept. A run with failures keeps its folders to look at; set
C3D_KEEP_TMP=1 to keep everything.
"""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


@pytest.hookimpl(trylast=True)          # (after pytest's own tmp_path setup has made its factory)
def pytest_configure(config):
    config.addinivalue_line("markers", "slow: a long test (Blender runs and the like)")
    factory = getattr(config, "_tmp_path_factory", None)
    if factory is not None and os.environ.get("C3D_KEEP_TMP") != "1" and hasattr(factory, "_retention_policy"):
        factory._retention_policy = "failed"


@pytest.fixture(autouse=True)
def _isolated_data(tmp_path, monkeypatch):
    data = tmp_path / "c3d_data"
    data.mkdir()
    monkeypatch.setenv("CHIMERA3D_DATA", str(data))
    monkeypatch.delenv("C3D_SCENE", raising=False)
    yield data


@pytest.fixture
def c3d(tmp_path):
    """c3d("add cube; fit cube 2") -> (ok, results) on a temp scene file; c3d.scene_path, c3d.load()."""
    from chimera3d import run
    from chimera3d.scene import Scene
    path = str(tmp_path / "scene.c3d")

    def _run(script):
        return run(script, scene=path)

    _run.scene_path = path
    _run.load = lambda: Scene.load(path)
    return _run
