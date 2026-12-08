#!/usr/bin/env bash
# Installs Chimera3D's Heads (mesh-tweaks, splat-gen) into Chimera's heads folder on this computer and
# asks Chimera to look at its Heads again. The Heads run Chimera3D from this folder (its .venv).
#
#   heads/install.sh                         both Heads, into this computer's Chimera
#   heads/install.sh splat-gen               one Head
#   heads/install.sh --cache-on "/Volumes/Extreme SSD/Chimera3D_SSD/cache"
#                                            keep each Head's cache on the SSD (a link from Chimera's
#                                            plugin-cache/<id> to <dir>/<id>; HEAD_CACHE_ON=<dir> does the same).
#                                            Unplugged, the Heads can't run; Chimera notices within ~10 min
#                                            (Settings > Heads > Try, or this script again: at once)
#   heads/install.sh --data-dir DIR          another Chimera data folder (as chimera --data-dir DIR uses);
#                                            Chimera is not asked to rescan then
#   heads/install.sh --dry-run               only say what it would do
#
# Mac: ~/Library/Application Support/Chimera/plugins; Linux: ${XDG_CONFIG_HOME:-~/.config}/Chimera/plugins;
# the first folder in $CHIMERA_PLUGINS wins when set. Windows: copy heads/<id> into %AppData%\Chimera\plugins\
# and write this folder's path into chimera3d_home.txt beside run.py.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
home="$(dirname "$here")"
data=""; cache_on="${HEAD_CACHE_ON:-}"; dry=0; heads=()
while [ $# -gt 0 ]; do
  case "$1" in
    --data-dir) data="${2:?--data-dir needs a folder}"; shift 2 ;;
    --cache-on) cache_on="${2:?--cache-on needs a folder}"; shift 2 ;;
    --dry-run) dry=1; shift ;;
    -h|--help) awk 'NR == 1 { next } /^#/ { sub(/^# ?/, ""); print; next } { exit }' "$0"; exit 0 ;;
    -*) echo "unknown option $1. See: heads/install.sh --help"; exit 2 ;;
    *) heads+=("$1"); shift ;;
  esac
done
[ ${#heads[@]} -gt 0 ] || heads=(mesh-tweaks splat-gen)
if [ -n "$cache_on" ]; then
  case "$cache_on" in /*) ;; *) cache_on="$PWD/$cache_on" ;; esac       # the link must not depend on where we ran
  case "$cache_on" in
    /Volumes/*)
      vol="/Volumes/$(printf '%s' "${cache_on#/Volumes/}" | cut -d/ -f1)"
      if [ ! -d "$vol" ]; then
        echo "$vol isn't there: plug the drive in, or give another folder to --cache-on. Nothing was installed."
        exit 2
      fi ;;
  esac
fi
own_data=1
if [ -z "$data" ]; then
  own_data=0
  if [ "$(uname)" = "Darwin" ]; then data="$HOME/Library/Application Support/Chimera"
  else data="${XDG_CONFIG_HOME:-$HOME/.config}/Chimera"; fi
fi
plugins="$data/plugins"
if [ $own_data = 0 ] && [ -n "${CHIMERA_PLUGINS:-}" ]; then plugins="${CHIMERA_PLUGINS%%:*}"; fi
if [ ! -x "$home/.venv/bin/python" ] && [ ! -x "$home/.venv/Scripts/python.exe" ]; then
  echo "note: $home has no .venv yet; the Heads will say they can't run until it has one"
fi

do_() { if [ $dry = 1 ]; then echo "would: $*"; else "$@"; fi; }

for id in "${heads[@]}"; do
  id="${id%/}"; id="${id##*/}"
  src="$here/$id"
  if [ ! -f "$src/plugin.json" ]; then echo "no Head called $id in $here (there are: mesh-tweaks, splat-gen)"; exit 2; fi
  dest="$plugins/$id"
  do_ mkdir -p "$dest"
  do_ cp "$src/plugin.json" "$src/run.py" "$src/README.md" "$dest/"
  if [ -f "$src/model-folders.txt" ] && [ ! -f "$dest/model-folders.txt" ]; then
    do_ cp "$src/model-folders.txt" "$dest/"         # (an edited copy already there is kept)
  fi
  if [ $dry = 1 ]; then echo "would: write $home into $dest/chimera3d_home.txt"
  else printf '%s\n' "$home" > "$dest/chimera3d_home.txt"; fi
  do_ touch "$dest/plugin.json"                  # a new modification time makes Chimera probe it again
  if [ -n "$cache_on" ]; then
    link="$data/plugin-cache/$id"
    do_ mkdir -p "$cache_on/$id" "$data/plugin-cache"
    if [ -L "$link" ]; then
      echo "the cache of $id already links to $(readlink "$link")"
    elif [ -e "$link" ]; then
      echo "$link is already a folder: move it away, then run this again to link it to $cache_on/$id"
    else
      do_ ln -s "$cache_on/$id" "$link"
    fi
    side="$cache_on/._$id"                         # macOS's AppleDouble twin of the new folder (1 MB on exFAT)
    if [ $dry = 0 ] && [ -f "$side" ] && [ "$(head -c 4 "$side" | od -An -tx1 | tr -d ' \n')" = "00051607" ]; then
      rm -f "$side"
    fi
  fi
  if [ $dry = 1 ]; then echo "would install $id in $dest"; continue; fi
  echo "installed $id in $dest"
  /usr/bin/env python3 -E -s "$dest/run.py" --probe
done

if [ $own_data = 0 ] && [ $dry = 0 ]; then
  for port in 7470 7471 7472 7473 7474; do
    if curl -s -m 3 -X POST -H 'X-Chimera: 1' "http://127.0.0.1:$port/api/tools/rescan" >/dev/null 2>&1; then
      echo "Chimera is looking at its Heads again."
      exit 0
    fi
  done
  echo "Chimera isn't running; it finds the Heads when it starts."
fi
