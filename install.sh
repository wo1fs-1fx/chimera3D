#!/bin/sh
# Chimera3D installer for macOS and Linux.
#
#   ./install.sh                                    data folder: ~/Chimera3D_data
#   ./install.sh --data-dir "/Volumes/Extreme SSD/Chimera3D_SSD"
#   ./install.sh --python /opt/homebrew/bin/python3.12
#   ./install.sh --wheels /path/to/wheels           offline: pip --no-index --find-links
#   ./install.sh --tests                            also install pytest
#   ./install.sh --fresh                            make .venv again from scratch
#   ./install.sh --dry-run                          print the steps, change nothing
#
# It finds Python 3.11+ (3.11-3.13 first: onnxruntime has wheels for them), makes .venv in this folder
# (with copies instead of links on drives without links, like exFAT), installs requirements.txt, writes
# chimera3d.json (data_dir, blender) and runs 'c3d doctor'. An existing chimera3d.json is kept as it is;
# --data-dir changes only its data_dir.
set -eu

HERE=$(cd "$(dirname "$0")" && pwd)
VENV="$HERE/.venv"
CFG="$HERE/chimera3d.json"
DATA=""
PY=""
WHEELS=""
TESTS=0
DRY=0
FRESH=0

usage() { sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'; }
die() { echo "install.sh: $*" >&2; exit 1; }

while [ $# -gt 0 ]; do
  case "$1" in
    --data-dir) [ $# -ge 2 ] || die "--data-dir needs a folder"; DATA="$2"; shift 2 ;;
    --data-dir=*) DATA="${1#*=}"; shift ;;
    --python) [ $# -ge 2 ] || die "--python needs a path"; PY="$2"; shift 2 ;;
    --python=*) PY="${1#*=}"; shift ;;
    --wheels) [ $# -ge 2 ] || die "--wheels needs a folder"; WHEELS="$2"; shift 2 ;;
    --wheels=*) WHEELS="${1#*=}"; shift ;;
    --tests) TESTS=1; shift ;;
    --fresh) FRESH=1; shift ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown option $1 (see ./install.sh --help)" ;;
  esac
done

show() {   # one command as it would be typed (words with spaces in quotes)
  printf '  $'
  for a in "$@"; do
    case "$a" in ""|*[!A-Za-z0-9_./:=@%+,-]*) printf " \"%s\"" "$a" ;; *) printf " %s" "$a" ;; esac
  done
  printf '\n'
}
run() { show "$@"; if [ "$DRY" = 1 ]; then return 0; fi; "$@"; }

tidy_venv() {   # macOS writes a '._name' file beside every file on exFAT/FAT drives: none belongs in .venv
  [ "$DRY" = 1 ] || [ ! -d "$VENV" ] || find "$VENV" -name '._*' -type f -delete 2>/dev/null || true
}

pyver() {  # "3.12" when $1 is a working Python 3.11 or newer, else nothing (and a non-zero exit)
  "$1" -c 'import sys; v = sys.version_info[:2]; print("%d.%d" % v) if v >= (3, 11) else sys.exit(1)' 2>/dev/null
}

find_python() {   # $1 = "best" (3.11-3.13 only) or "any" (3.11 and newer)
  for p in python3.13 python3.12 python3.11 python3 python \
           /opt/homebrew/bin/python3.13 /opt/homebrew/bin/python3.12 /opt/homebrew/bin/python3.11 \
           /usr/local/bin/python3.13 /usr/local/bin/python3.12 /usr/local/bin/python3.11 \
           /Library/Frameworks/Python.framework/Versions/3.13/bin/python3 \
           /Library/Frameworks/Python.framework/Versions/3.12/bin/python3 \
           /Library/Frameworks/Python.framework/Versions/3.11/bin/python3 \
           "$HOME/.pyenv/shims/python3" /usr/bin/python3; do
    case "$p" in /*) [ -x "$p" ] || continue ;; *) p=$(command -v "$p" 2>/dev/null) || continue ;; esac
    v=$(pyver "$p") || continue
    case "$1:$v" in best:3.11|best:3.12|best:3.13|any:*) echo "$p"; return 0 ;; esac
  done
  return 1
}

echo "Chimera3D install in $HERE"
[ -f "$HERE/requirements.txt" ] || die "no requirements.txt next to install.sh (run it from the Chimera3D folder)"

# ---- Python
if [ -n "$PY" ]; then
  V=$(pyver "$PY") || die "$PY is not Python 3.11 or newer. give another: --python /path/to/python3.12"
else
  PY=$(find_python best) || PY=$(find_python any) || die "no Python 3.11 or newer found. install one \
(macOS: brew install python@3.12, or python.org; Linux: your package manager), then run this again, \
or give it: --python /path/to/python3.12"
  V=$(pyver "$PY")
fi
echo "python: $PY ($V)"
case "$V" in 3.11|3.12|3.13) ;; *) echo "note: Python $V is newer than 3.13; onnxruntime (photo -> 3D) may have no wheel for it yet" ;; esac

# ---- .venv
if [ "$FRESH" = 0 ] && [ -x "$VENV/bin/python" ] && pyver "$VENV/bin/python" >/dev/null; then
  echo ".venv: using the one that is there ($(pyver "$VENV/bin/python")); --fresh makes it again"
else
  [ -d "$VENV" ] && run rm -rf "$VENV"
  if ! run "$PY" -m venv "$VENV"; then
    echo "note: a .venv with links failed (a drive without links, like exFAT?): making one with copies"
    run rm -rf "$VENV"
    run "$PY" -m venv --copies "$VENV" || die "could not make $VENV"
  fi
fi
VPY="$VENV/bin/python"
tidy_venv

# ---- packages
NO_ORT=0
pip_reqs() {   # the requirements; when that fails, again without onnxruntime (only photo -> 3D needs it)
  if run "$VPY" -m pip install --disable-pip-version-check "$@" -r "$HERE/requirements.txt"; then return 0; fi
  echo "note: that failed. trying again without onnxruntime (no wheel for this computer?): everything but photo -> 3D works without it"
  REQ2="$VENV/requirements-without-onnxruntime.txt"
  grep -v -i '^[[:space:]]*onnxruntime' "$HERE/requirements.txt" > "$REQ2"
  run "$VPY" -m pip install --disable-pip-version-check "$@" -r "$REQ2" || die "pip could not install the requirements (see above)"
  NO_ORT=1
}
if [ -n "$WHEELS" ]; then
  [ -d "$WHEELS" ] || [ "$DRY" = 1 ] || die "no wheels folder $WHEELS"
  pip_reqs --no-index --find-links "$WHEELS"
  tidy_venv
  if [ "$TESTS" = 1 ]; then
    run "$VPY" -m pip install --disable-pip-version-check --no-index --find-links "$WHEELS" "pytest>=8"
  fi
else
  run "$VPY" -m pip install --disable-pip-version-check --upgrade pip
  tidy_venv
  pip_reqs
  tidy_venv
  if [ "$TESTS" = 1 ]; then run "$VPY" -m pip install --disable-pip-version-check "pytest>=8"; fi
fi
tidy_venv

# ---- chimera3d.json and the data folder
BLENDER=""
for b in "/Applications/Blender.app/Contents/MacOS/Blender" "$(command -v blender 2>/dev/null || true)" \
         /snap/bin/blender /usr/bin/blender; do
  if [ -n "$b" ] && [ -x "$b" ]; then BLENDER="$b"; break; fi
done
if [ -z "$DATA" ] && [ -f "$CFG" ]; then
  echo "chimera3d.json: kept as it is (give --data-dir to change its data folder)"
else
  [ -n "$DATA" ] || DATA="$HOME/Chimera3D_data"
  case "$DATA" in "~") DATA="$HOME" ;; "~/"*) DATA="$HOME/${DATA#\~/}" ;; esac
  case "$DATA" in /*) ;; *) DATA="$(pwd)/$DATA" ;; esac
  echo "chimera3d.json: data_dir = $DATA${BLENDER:+, blender = $BLENDER}"
  run mkdir -p "$DATA"
  if [ "$DRY" = 0 ]; then
    C3D_CFG="$CFG" C3D_DATA="$DATA" C3D_BLENDER="$BLENDER" "$PY" - <<'EOF'
import json, os
path = os.environ["C3D_CFG"]
try:
    with open(path, "r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    if not isinstance(cfg, dict):
        cfg = {}
except (OSError, ValueError):
    cfg = {}
cfg["data_dir"] = os.environ["C3D_DATA"]
if os.environ.get("C3D_BLENDER") and not cfg.get("blender"):
    cfg["blender"] = os.environ["C3D_BLENDER"]
with open(path, "w", encoding="utf-8") as fh:
    json.dump(cfg, fh, indent=2)
    fh.write("\n")
EOF
  fi
fi

# ---- check
chmod +x "$HERE/c3d" 2>/dev/null || true
echo "== c3d doctor"
run "$HERE/c3d" doctor
if [ "$NO_ORT" = 1 ]; then
  echo "note: onnxruntime is not installed, so photo -> 3D does not work on this computer (the rest does)."
  echo "      try later: $VPY -m pip install onnxruntime"
fi
echo "done. try: $HERE/c3d help    photo -> 3D needs a depth model once: $HERE/c3d models fetch da3 (105 MB)"
