#!/usr/bin/env python3
"""Gate check: would Chimera 1.1.0 hand these requests to our Heads?

After the ranking (rank_heads.py), Chimera asks a helper model "Should this tool handle the request?" with
the Head's name, summary and when_to_use (headGate in app/plugin_chat.go; Hydra 1.0 when the pool has it).
A picture sent with words is judged on the words alone. Words sent right after a picture reply are asked
inside a frame per use (picture_above: edit, 3d, video); splat-gen makes model files, so it is asked in the
3d frame. This replays both on local Ollama at temperature 0 and compares the answers with EXPECTED. Like
Chimera (ctxBucket in app/hub.go) it asks for an 8192-token context, so it gets Chimera's answers and doesn't
make Ollama load the model a second time beside the one Chimera uses.

    python3 heads/tools/gate_check.py                      # hydra:1.0
    python3 heads/tools/gate_check.py --model qwen3.5:2b   # the fallback when the pool has no Hydra
    OLLAMA_HOST=http://host:11434 python3 heads/tools/gate_check.py

Standard library only (Python 3.9+). Exit 1 when an answer differs from EXPECTED. Run it after any change
to a Head's name, summary or when_to_use, with rank_heads.py.
"""
import json
import os
import sys
import urllib.request

HEADS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Chimera 1.1.0, app/plugin_chat.go: headGatePrompt, headGateSchema and the 3d pictureUse frame.
PROMPT = ("You decide whether a request should be handled by a tool or by a conversational AI model.\n"
          "Say yes only when the person is asking for the thing the tool makes or does — not when they are "
          "asking a question about it, talking about it, or want text. Reply with JSON only: {\"use\": true} or "
          "{\"use\": false}.")
SCHEMA = {"type": "object", "properties": {"use": {"type": "boolean"}}, "required": ["use"]}
FRAME_3D = ("The reply just before in this chat was a picture. Now the person says: %s. Answer yes only if they "
            "are asking to turn that picture, or what is in it, into a 3D model, mesh or object, not if they ask a "
            "question about it or want the picture changed.")

# (Head, how the words arrive, words, should the gate say yes). "picture" = sent with a picture;
# "after picture" = words alone right after a picture reply (the 3d frame); "words" = words alone.
EXPECTED = [
    ("splat-gen", "picture", "I want a visual for my edm song with a Chimera", True),
    ("splat-gen", "picture", "I want a visual for my EDM song", True),
    ("splat-gen", "picture", "make a visualizer for my track with this", True),
    ("splat-gen", "picture", "use this for my song's visual", True),
    ("splat-gen", "picture", "turn this into a 3D visual for my EDM song", True),
    ("splat-gen", "picture", "turn this photo into a point cloud", True),
    ("splat-gen", "picture", "make gaussian splats of it", True),
    ("splat-gen", "picture", "make it a point cloud for mixxer", True),
    ("splat-gen", "picture", "make a mesh of this for mixxer", True),
    ("splat-gen", "picture", "turn this photo into particles", True),
    ("splat-gen", "picture", "put this in mixxer", True),
    ("splat-gen", "picture", "drop this into mixxer", True),
    ("splat-gen", "picture", "what is in this picture?", False),
    ("splat-gen", "picture", "describe this photo", False),
    ("splat-gen", "picture", "make this picture brighter", False),
    ("splat-gen", "picture", "remove the background", False),
    ("splat-gen", "picture", "make a 3D model of this car I can rig", False),
    ("splat-gen", "picture", "write a caption for this for my song release", False),
    ("splat-gen", "picture", "what song would go with this picture?", False),
    ("splat-gen", "picture", "animate this picture", False),
    ("splat-gen", "picture", "make this picture into a video", False),
    ("splat-gen", "picture", "make a logo from this picture", False),
    ("splat-gen", "picture", "is this a good cover for my song?", False),
    ("splat-gen", "picture", "add particles to this picture", False),
    ("splat-gen", "after picture", "turn it into a 3D visual for my EDM song", True),
    ("splat-gen", "after picture", "make it a point cloud", True),
    ("splat-gen", "after picture", "turn it into a point cloud for my EDM visual", True),
    ("splat-gen", "after picture", "make gaussian splats of it", True),
    ("splat-gen", "after picture", "I want a visual for my EDM song with it", True),
    ("splat-gen", "after picture", "make the sky purple", False),
    ("splat-gen", "after picture", "what is this?", False),
    ("splat-gen", "after picture", "make it a video", False),
    ("mesh-tweaks", "words", "make 3d text that says WRAITH in gold", True),
    ("mesh-tweaks", "words", "make a red sphere 2 metres wide", True),
    ("mesh-tweaks", "words", "decimate this model to 5000 triangles", True),
    ("mesh-tweaks", "words", "make rock low poly", True),
    ("mesh-tweaks", "words", "make a low poly sphere", True),
    ("mesh-tweaks", "words", "what is a polygon?", False),
    ("mesh-tweaks", "words", "I want a visual for my EDM song", False),
    ("mesh-tweaks", "words", "make a low poly tree", False),
    ("mesh-tweaks", "words", "a low poly car for my game", False),
    ("mesh-tweaks", "words", "make a 3d model of a dragon", False),
]


def ask(manifest, words, how, model, host):
    desc = manifest["name"] + ": " + manifest["summary"]
    if manifest.get("when_to_use"):
        desc += "\nUse it when: " + manifest["when_to_use"]
    if how == "after picture":
        words = FRAME_3D % json.dumps(words)
    body = {"model": model, "stream": False, "think": False, "format": SCHEMA, "options": {"temperature": 0, "num_ctx": 8192},
            "messages": [{"role": "system", "content": PROMPT},
                         {"role": "user", "content": "Tool: " + desc + "\n\nRequest: " + words +
                          "\n\nShould this tool handle the request?"}]}
    req = urllib.request.Request(host.rstrip("/") + "/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as r:
        content = json.load(r)["message"]["content"]
    try:
        return bool(json.loads(content)["use"])
    except (ValueError, KeyError, TypeError):
        return None


def main(argv):
    model = argv[argv.index("--model") + 1] if "--model" in argv else "hydra:1.0"
    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
    if not host.startswith("http"):
        host = "http://" + host
    manifests = {}
    for hid in sorted({e[0] for e in EXPECTED}):
        with open(os.path.join(HEADS, hid, "plugin.json")) as fh:
            manifests[hid] = json.load(fh)
    misses = 0
    print("gate on %s at %s" % (model, host))
    for hid, how, words, want in EXPECTED:
        got = ask(manifests[hid], words, how, model, host)
        ok = got == want
        misses += not ok
        print("%s %-11s %-13s %-5s %s" % ("ok " if ok else "XX ", hid, how, {True: "yes", False: "no"}.get(got, "?"),
                                           words))
    print("%d of %d as expected" % (len(EXPECTED) - misses, len(EXPECTED)))
    return 1 if misses else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
