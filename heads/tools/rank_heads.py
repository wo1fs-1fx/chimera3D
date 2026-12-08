#!/usr/bin/env python3
"""Routing simulator: which Heads would Chimera 1.1.0 offer for a request, and how relevant are they?

A port of Chimera's pluginTerms / pluginMatch / relevanceOf / rankPluginCandidates (app/hub_plugins.go),
tokenize (app/library.go) and mentions (app/plugin_chat.go), as in docs/research/chimera-heads.md
Appendix B, with a fixed list of requests. It leaves out star ratings and the gate (the helper model that
answers "should this tool handle the request?"), so read the result as "who gets asked first".

    python3 heads/tools/rank_heads.py                      # our Heads + the Chimera repo's + this Mac's
    python3 heads/tools/rank_heads.py a/plugin.json ...    # these manifests only
    python3 heads/tools/rank_heads.py --markdown           # a table for heads/README.md

Standard library only (Python 3.9+). It reads manifests; it changes nothing.
"""
import glob
import json
import os
import re
import sys

STOP = set("the and for with that this from into your you are how what can use using make write create please "
           "some about have will should in of to on an is it at by or as be do if my me we so up all one new".split())
WEAK = set("picture pictures image images photo photos photograph pic pics file files add put give get need want "
           "like just it thing".split())
ENDINGS = ["", "s", "es", "e", "d", "ed", "er", "ers", "ing", "ion", "ions", "able", "ped", "ping", "ged", "ging",
           "led", "ling", "ure", "or"]
MIN_RELEVANCE = 0.25
NOT_FOR_COST = 1.5

HERE = os.path.dirname(os.path.abspath(__file__))
HEADS = os.path.dirname(HERE)
REPO = "/Volumes/Extreme SSD/Chimera3D_SSD/refs/chimera"
LIVE = os.path.expanduser("~/Library/Application Support/Chimera/plugins")

# (request, attached file type or "" for words only, what should happen)
REQUESTS = [
    ("I want a visual for my EDM song with a Chimera", "", "not ours (Mixxer)"),
    ("I want a 3d visual for my edm song with a Chimera", "", "not ours (Mixxer)"),
    ("make a visual for my song", "", "not ours (Mixxer)"),
    ("a music visualizer for Wraith with dark storm clouds", "", "not ours (Mixxer)"),
    ("render a visualizer for my track with chimera", "", "not ours (Mixxer)"),
    ("what key is Wraith in?", "", "not ours (Mixxer)"),
    ("edit my song so it is shorter", "", "not ours"),
    ("make a picture of a dragon", "", "not ours (picture Head)"),
    ("make a 3d model of a dragon", "", "not ours (3D model Head or a chat)"),
    ("what is a polygon?", "", "not ours (the gate says no to questions; the Head refuses them too)"),
    ("make 3d text that says WRAITH", "", "mesh-tweaks"),
    ("3d letters of my artist name in gold", "", "mesh-tweaks (asks for the words)"),
    ("make a red sphere 2 metres wide", "", "mesh-tweaks"),
    ("decimate this model to 5000 triangles", "", "mesh-tweaks"),
    ("make it half the triangles and 2 metres tall, red, export for mixxer", "", "mesh-tweaks"),
    ("convert this glb to obj", "", "mesh-tweaks"),
    ("make rock low poly", "", "mesh-tweaks"),
    ("make a low poly tree", "", "not ours (a 3D model or picture Head, or a chat: the gate says no)"),
    ("make an album cover with the text WRAITH in chrome letters", "", "not ours (picture Head)"),
    ("draw a red sphere on a table", "", "not ours (picture Head)"),
    ("decimate it to 20k triangles", "model/gltf-binary", "mesh-tweaks"),
    ("make it 2 metres tall and export for mixxer", "model/gltf-binary", "mesh-tweaks"),
    ("export this for blender as the smallest file", "model/gltf-binary", "mesh-tweaks"),
    ("make it smaller and red", "model/gltf-binary", "mesh-tweaks"),
    ("render this model in mixxer for my song", "model/gltf-binary", "mesh-tweaks or nothing"),
    ("make my logo in 3d letters", "", "mesh-tweaks (asks for the words)"),
    ("export my chat as a pdf", "", "not ours"),
    ("make a mixxer visual for my song", "", "not ours (Mixxer)"),
    ("turn this photo into a point cloud", "image/png", "splat-gen"),
    ("gaussian splats of this", "image/png", "splat-gen"),
    ("make a depth mesh of this for mixxer", "image/png", "splat-gen"),
    ("make a mesh of this for mixxer", "image/png", "splat-gen (ahead of better-rated 3D model Heads)"),
    ("add particles to this picture", "image/png", "not ours (the gate says no)"),
    ("make this into a visualizer for my edm song", "image/png", "splat-gen (gate decides)"),
    ("I want a visual for my EDM song with a Chimera", "image/png", "splat-gen or nothing (gate decides)"),
    ("make a 3d model of this", "image/png", "a 3D model Head, not splat-gen"),
    ("turn this room into a 3D scene", "image/png", "room-3d"),
    ("make a music video from this picture", "image/png", "not splat-gen"),
    ("remove the background", "image/png", "not splat-gen"),
]


def tokenize(s):
    out, seen = [], set()
    for w in re.findall(r"[a-z0-9][a-z0-9_+#.-]*", s.lower()):
        w = w.strip(".-")
        if len(w) >= 2 and w not in STOP and w not in seen:
            seen.add(w)
            out.append(w)
    return out


def terms(q, with_input):
    drop = WEAK if with_input else {"it", "just", "thing", "like", "want", "need"}
    return [t for t in tokenize(q) if t not in drop]


def word_byte(c):
    return "a" <= c <= "z" or "0" <= c <= "9"


def mentions(low, hint):
    i = 0
    while True:
        j = low.find(hint, i)
        if j < 0:
            return False
        end = j + len(hint)
        if j == 0 or not word_byte(low[j - 1]):
            rest = end
            while rest < len(low) and word_byte(low[rest]):
                rest += 1
            if low[end:rest] in ENDINGS:
                return True
        i = j + 1


def without_brackets(s):
    out, depth = [], 0
    for ch in s:
        if ch == "(":
            if depth == 0:
                out.append(" ")
            depth += 1
        elif ch == ")" and depth:
            depth -= 1
        elif depth == 0:
            out.append(ch)
    return "".join(out)


def match(ts, p, explain=False):
    if not ts:
        return 0.0, []
    name = (p.get("name", "") + " " + p["id"]).lower()
    tags = " ".join((p.get("tags") or []) + (p.get("task_kinds") or [])).lower()
    summ, when = p.get("summary", "").lower(), p.get("when_to_use", "").lower()
    notf = without_brackets(p.get("when_not_to_use", "")).lower()
    s, why = 0.0, []
    for t in ts:
        if t in name:
            s += 3
            why.append("%s:name+3" % t)
        elif t in tags:
            s += 2.5
            why.append("%s:tags+2.5" % t)
        elif t in summ:
            s += 1.5
            why.append("%s:summary+1.5" % t)
        elif t in when:
            s += 1
            why.append("%s:when+1" % t)
        elif mentions(notf, t):
            s -= NOT_FOR_COST
            why.append("%s:not-for-1.5" % t)
    return s / 6, why


def accepts(acc, mime):
    return any(a == mime or a == "*/*" or (a.endswith("/*") and mime.startswith(a[:-1])) for a in acc)


def candidates(heads, q, mime):
    ts, rows = terms(q, bool(mime)), []
    for p in heads:
        acc = p.get("accepts") or []
        if (mime and not accepts(acc, mime)) or (not mime and acc and not p.get("optional_input")):
            continue
        m, why = match(ts, p)
        rel = round(min(1, max(0, m)), 2)
        if not ts or rel >= MIN_RELEVANCE:
            rows.append((m, p["id"], rel, why))
    rows.sort(key=lambda r: (-r[0], r[1]))
    return rows


def load(paths):
    heads, seen = [], set()
    for p in paths:
        try:
            with open(p) as fh:
                m = json.load(fh)
        except (OSError, ValueError):
            continue
        if m.get("id") in seen:
            continue
        seen.add(m.get("id"))
        heads.append(m)
    return heads


def default_paths():
    ours = sorted(glob.glob(os.path.join(HEADS, "*", "plugin.json")))
    repo = sorted(glob.glob(os.path.join(REPO, "heads", "*", "plugin.json")) +
                  glob.glob(os.path.join(REPO, "app", "heads", "*", "plugin.json")) +
                  glob.glob(os.path.join(REPO, "app", "builtin-heads", "*", "plugin.json")))
    live = sorted(glob.glob(os.path.join(LIVE, "*", "plugin.json")))
    return ours + repo + live


def main(argv):
    md = "--markdown" in argv
    paths = [a for a in argv if not a.startswith("--")] or default_paths()
    heads = load(paths)
    ours = {"mesh-tweaks", "splat-gen"}
    if md:
        print("| Request | Input | Ranked Heads (relevance) | Expected |")
        print("|---|---|---|---|")
    for q, mime, want in REQUESTS:
        rows = candidates(heads, q, mime)
        if md:
            shown = ", ".join(("**%s** %.2f" % (r[1], r[2])) if r[1] in ours else "%s %.2f" % (r[1], r[2])
                              for r in rows[:4]) or "none"
            print("| %s | %s | %s | %s |" % (q, mime.split("/")[-1] if mime else "words", shown, want))
        else:
            print("%-72s %-12s -> %s" % (q[:72], mime.split("/")[-1] if mime else "words",
                                        ", ".join("%s %.2f" % (r[1], r[2]) for r in rows[:5]) or "none"))
            for r in rows:
                if r[1] in ours:
                    print("%88s %s: %s" % ("", r[1], " ".join(r[3])))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
