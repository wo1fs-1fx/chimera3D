#!/usr/bin/env python3
"""Build the Chimera Splat extension for Blender 5.2 (one zip per platform).

    python blender/build_extension.py                    vendor + wheels + validate + build + check the zips
    python blender/build_extension.py --vendor-only      only refresh the vendored code (for running from source)
    options: --blender PATH  --out DIR  --wheels DIR  --json FILE

Steps:
1. Vendor (fresh every build; never hand-edit the copies): plugins/splatgen/splatgen ->
   blender/chimera_splat/splatgen/, chimera3d/cameras/blender_apply.py -> blender/chimera_splat/blender_apply.py,
   chimera3d/io/thin.py -> blender/chimera_splat/thin.py (the point thinning and tiny triangles of
   'export --target mixxer', so Export for Mixxer keeps exactly the same points). Every vendored file must compile
   (a half-edited source stops the build), and the single files may import only the standard library and numpy.
2. Wheels: the files listed in blender_manifest.toml are copied from the wheels folder (default: the Chimera3D
   SSD's wheels/) into blender/chimera_splat/wheels/ for the build only, and removed again afterwards.
3. blender --command extension validate, then extension build --split-platforms --output-dir <out>
   (default: <data>/dist/blender on the SSD), then validate each zip and report its size.
Blender always runs with BLENDER_USER_RESOURCES set to a temporary folder (under <data>/scratch), so the user's
own Blender setup is never read or written.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(HERE, "chimera_splat")
SPLATGEN_SRC = os.path.join(ROOT, "plugins", "splatgen", "splatgen")
APPLY_SRC = os.path.join(ROOT, "chimera3d", "cameras", "blender_apply.py")
THIN_SRC = os.path.join(ROOT, "chimera3d", "io", "thin.py")
SINGLE_FILES = {"blender_apply.py": APPLY_SRC, "thin.py": THIN_SRC}     # copied as blender/chimera_splat/<name>
SSD = "/Volumes/Extreme SSD/Chimera3D_SSD"
LOCK = os.path.join(HERE, ".build.lock")
EXT_ID = "chimera_splat"


def data_dir() -> str:
    """Chimera3D's data folder: $CHIMERA3D_DATA, chimera3d.json's data_dir, the SSD, else the temp folder."""
    env = os.environ.get("CHIMERA3D_DATA", "").strip()
    if env and os.path.isdir(env):
        return env
    try:
        with open(os.path.join(ROOT, "chimera3d.json"), "r", encoding="utf-8") as fh:
            d = json.load(fh).get("data_dir")
        if d and os.path.isdir(d):
            return d
    except (OSError, ValueError):
        pass
    return SSD if os.path.isdir(SSD) else tempfile.gettempdir()


def find_blender(given: str = "") -> str:
    cands = [given, os.environ.get("CHIMERA3D_BLENDER", ""), os.environ.get("BLENDER", "")]
    try:
        with open(os.path.join(ROOT, "chimera3d.json"), "r", encoding="utf-8") as fh:
            cands.append(json.load(fh).get("blender") or "")
    except (OSError, ValueError):
        pass
    cands += ["/Applications/Blender.app/Contents/MacOS/Blender", shutil.which("blender") or ""]
    for c in cands:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    return ""


def tidy_sidecars(folder: str, names=None) -> int:
    """Remove macOS '._name' AppleDouble files (exFAT) for the given names, or all of them in folder."""
    n = 0
    if not os.path.isdir(folder):
        return 0
    for f in os.listdir(folder):
        if f.startswith("._") and (names is None or f[2:] in names):
            try:
                os.remove(os.path.join(folder, f))
                n += 1
            except OSError:
                pass
    return n


def ensure_dir(path: str) -> str:
    """os.makedirs, then remove the '._' companions macOS leaves for every folder it creates on exFAT."""
    path = os.path.abspath(path)
    missing, p = [], path
    while not os.path.isdir(p):
        missing.append(p)
        parent = os.path.dirname(p)
        if parent == p:
            break
        p = parent
    os.makedirs(path, exist_ok=True)
    for d in missing:
        tidy_sidecars(os.path.dirname(d), {os.path.basename(d)})
    return path


@contextlib.contextmanager
def build_lock():
    """One build at a time (tests and people may start builds together)."""
    fh = open(LOCK, "w")
    try:
        try:
            import fcntl
            fcntl.flock(fh, fcntl.LOCK_EX)
        except ImportError:                      # Windows: no flock; builds there are run by hand
            pass
        yield
    finally:
        try:
            import fcntl
            fcntl.flock(fh, fcntl.LOCK_UN)
        except ImportError:
            pass
        fh.close()


def manifest() -> dict:
    import tomllib
    with open(os.path.join(SRC, "blender_manifest.toml"), "rb") as fh:
        return tomllib.load(fh)


def standalone_problem(src: str, path: str) -> str:
    """'' when a single vendored file imports only the standard library and numpy (it is copied on its own into
    the extension, where neither chimera3d nor a sibling module exists), else what it imports."""
    import ast
    try:
        tree = ast.parse(src, path)
    except SyntaxError as e:
        return f"does not compile ({e.msg}, line {e.lineno}); it may be mid-edit. build again when it is saved"
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level or (node.module or "").split(".")[0] == "chimera3d":
                return f"imports {'.' * node.level}{node.module or ''} (line {node.lineno}): it must stand alone"
        elif isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] == "chimera3d":
                    return f"imports {a.name} (line {node.lineno}): it must stand alone"
    return ""


def vendor() -> dict:
    """Copy splatgen, blender_apply.py and thin.py into the extension and check that every copied file compiles."""
    if not os.path.isfile(os.path.join(SPLATGEN_SRC, "__init__.py")):
        raise SystemExit(f"build: splatgen not found at {SPLATGEN_SRC}")
    for name, src in SINGLE_FILES.items():
        if not os.path.isfile(src):
            raise SystemExit(f"build: {name} not found at {src}")
    dst = os.path.join(SRC, "splatgen")
    stage = dst + ".new"
    shutil.rmtree(stage, ignore_errors=True)
    shutil.copytree(SPLATGEN_SRC, stage, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "._*", ".DS_Store"))
    files = sorted(f for f in os.listdir(stage) if f.endswith(".py"))
    for f in files:
        p = os.path.join(stage, f)
        with open(p, "r", encoding="utf-8") as fh:
            src = fh.read()
        try:
            compile(src, os.path.join(SPLATGEN_SRC, f), "exec")
        except SyntaxError as e:
            shutil.rmtree(stage, ignore_errors=True)
            raise SystemExit(f"build: {SPLATGEN_SRC}/{f} does not compile ({e.msg}, line {e.lineno}); "
                             "it may be mid-edit. build again when it is saved")
    with open(os.path.join(stage, "VENDORED.txt"), "w", encoding="utf-8") as fh:
        fh.write("Copied from plugins/splatgen/splatgen by blender/build_extension.py on "
                 f"{time.strftime('%Y-%m-%d %H:%M:%S')}.\nDo not edit here: edit the source and build again.\n")
    singles = {}
    for name, src in SINGLE_FILES.items():                   # checked before anything is replaced
        with open(src, "r", encoding="utf-8") as fh:
            singles[name] = fh.read()
        why = standalone_problem(singles[name], src)
        if why:
            shutil.rmtree(stage, ignore_errors=True)
            raise SystemExit(f"build: {src} {why}")
    shutil.rmtree(dst, ignore_errors=True)
    os.replace(stage, dst)
    for name, src in SINGLE_FILES.items():
        shutil.copy2(src, os.path.join(SRC, name))
    return {"splatgen_files": files, "blender_apply": APPLY_SRC, "thin": THIN_SRC}


def stage_wheels(wheels_dir: str) -> list:
    names = [w.split("/")[-1] for w in manifest().get("wheels", [])]
    missing = [n for n in names if not os.path.isfile(os.path.join(wheels_dir, n))]
    if missing:
        raise SystemExit(f"build: wheels missing in {wheels_dir}: {', '.join(missing)}. put them there (pip download "
                         "<package>==<version> --only-binary=:all: --python-version 3.13 --platform <tag>) or use "
                         "--wheels DIR")
    dst = os.path.join(SRC, "wheels")
    shutil.rmtree(dst, ignore_errors=True)
    os.makedirs(dst)
    for n in names:
        shutil.copy2(os.path.join(wheels_dir, n), os.path.join(dst, n))
    return names


def run_blender(blender: str, args: list, env: dict, timeout: float = 600.0) -> subprocess.CompletedProcess:
    return subprocess.run([blender, "--factory-startup", "--command", "extension"] + args, env=env,
                          capture_output=True, text=True, timeout=timeout)


def build(blender: str, out_dir: str, wheels_dir: str) -> dict:
    t0 = time.time()
    info = {"vendor": vendor()}
    scratch = ensure_dir(os.path.join(data_dir(), "scratch", "blender_ext"))
    user = tempfile.mkdtemp(prefix="build_user_", dir=scratch)
    env = dict(os.environ, BLENDER_USER_RESOURCES=user)
    ensure_dir(out_dir)
    try:
        info["wheels"] = stage_wheels(wheels_dir)
        p = run_blender(blender, ["validate", SRC], env)
        if p.returncode != 0:
            raise SystemExit("build: manifest validation failed:\n" + (p.stdout + p.stderr).strip())
        before = set(os.listdir(out_dir))
        p = run_blender(blender, ["build", "--split-platforms", "--source-dir", SRC, "--output-dir", out_dir], env)
        if p.returncode != 0:
            raise SystemExit("build: extension build failed:\n" + (p.stdout + p.stderr).strip())
        version = manifest()["version"]
        zips = sorted(f for f in os.listdir(out_dir)
                      if f.startswith(f"{EXT_ID}-{version}-") and f.endswith(".zip") and not f.startswith("._"))
        tidy_sidecars(out_dir, set(zips) | (set(os.listdir(out_dir)) - before))
        results = []
        for z in zips:
            path = os.path.join(out_dir, z)
            v = run_blender(blender, ["validate", path], env)
            results.append({"zip": path, "bytes": os.path.getsize(path), "valid": v.returncode == 0,
                            "platform": z[len(EXT_ID) + len(version) + 2:-4]})
        info.update(zips=results, out_dir=out_dir, seconds=round(time.time() - t0, 1), version=version)
        bad = [r["zip"] for r in results if not r["valid"]]
        if not results:
            raise SystemExit(f"build: no zips were written to {out_dir}")
        if bad:
            raise SystemExit(f"build: these zips do not validate: {', '.join(bad)}")
        return info
    finally:
        shutil.rmtree(os.path.join(SRC, "wheels"), ignore_errors=True)
        shutil.rmtree(user, ignore_errors=True)
        tidy_sidecars(scratch, {os.path.basename(user)})


def zip_for_this_platform(info: dict) -> str:
    plat = {"darwin": "macos_arm64", "win32": "windows_x64"}.get(sys.platform, "linux_x64")
    for r in info.get("zips", []):
        if r["platform"] == plat:
            return r["zip"]
    return ""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="build_extension.py", description="Build the Chimera Splat Blender extension")
    ap.add_argument("--blender", default="", help="Blender 5.2 executable")
    ap.add_argument("--out", default="", help="output folder (default: <data>/dist/blender)")
    ap.add_argument("--wheels", default="", help="folder with the wheels the manifest lists (default: <data>/wheels)")
    ap.add_argument("--vendor-only", action="store_true", help="only copy splatgen, blender_apply.py and thin.py in")
    ap.add_argument("--json", default="", help="also write the build report as JSON here")
    a = ap.parse_args(argv)
    with build_lock():
        if a.vendor_only:
            info = vendor()
            print(f"vendored {len(info['splatgen_files'])} splatgen files, blender_apply.py and thin.py into {SRC}")
            return 0
        blender = find_blender(a.blender)
        if not blender:
            print("build: Blender 5.2 not found. give it with --blender /path/to/blender", file=sys.stderr)
            return 1
        data = data_dir()
        out = os.path.abspath(a.out or os.path.join(data, "dist", "blender"))
        wheels = os.path.abspath(a.wheels or os.path.join(data, "wheels"))
        info = build(blender, out, wheels)
    for r in info["zips"]:
        print(f"{os.path.basename(r['zip'])}: {r['bytes'] / 1e6:.1f} MB ({'valid' if r['valid'] else 'INVALID'})")
    print(f"built {len(info['zips'])} zips in {info['out_dir']} ({info['seconds']} s); vendored "
          f"{len(info['vendor']['splatgen_files'])} splatgen files")
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(info, fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
