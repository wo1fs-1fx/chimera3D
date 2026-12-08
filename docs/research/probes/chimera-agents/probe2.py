#!/usr/bin/env python3
"""Probe 2: the same small models with 32 native tools instead of 8 (does accuracy hold with a bigger surface?)."""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import probe as P

def fn(name, desc, props=None, req=None):
    return {"type": "function", "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props or {}, "required": req or []}}}

S = {"type": "string"}
N = {"type": "number"}
I = {"type": "integer"}
def E(*v): return {"type": "string", "enum": list(v)}

EXTRA = [
 fn("move", "Move the model by an offset in metres.", {"x": N, "y": N, "z": N}),
 fn("mirror", "Mirror the model across an axis.", {"axis": E("x", "y", "z")}, ["axis"]),
 fn("smooth", "Smooth the surface (shade smooth and relax bumps).", {"strength": N}),
 fn("subdivide", "Add detail by subdividing faces.", {"levels": I}),
 fn("merge_by_distance", "Weld vertices closer than a distance.", {"distance": N}),
 fn("fill_holes", "Close holes in the mesh."),
 fn("remesh", "Rebuild the mesh with even faces.", {"voxel_size": N}),
 fn("apply_transforms", "Bake location, rotation and scale into the mesh."),
 fn("set_origin", "Put the model's origin (pivot) somewhere.", {"where": E("center", "bottom", "top", "world")}, ["where"]),
 fn("add_light", "Add a light.", {"kind": E("sun", "point", "area", "spot"), "color": S, "side": E("left", "right", "front", "back", "top"), "power": N}, ["kind"]),
 fn("add_shape", "Add a basic shape.", {"shape": E("cube", "sphere", "cylinder", "cone", "plane", "torus"), "size": N}, ["shape"]),
 fn("metal", "Make the model look metallic.", {"amount": N}),
 fn("roughness", "Set how rough or glossy the surface is (0 glossy, 1 rough).", {"value": N}, ["value"]),
 fn("render_preview", "Render a quick low-quality picture of the scene."),
 fn("render_turntable", "Render frames of the model turning around.", {"frames": I}),
 fn("select", "Select an object by name.", {"name": S}, ["name"]),
 fn("join", "Join the selected objects into one."),
 fn("separate", "Split the mesh into its loose parts."),
 fn("bevel", "Round the model's edges.", {"width": N}),
 fn("extrude", "Push the selected faces out.", {"distance": N}),
 fn("delete", "Delete an object by name.", {"name": S}, ["name"]),
 fn("duplicate", "Copy the model.", {"count": I}),
 fn("background", "Set the background colour.", {"color": S}, ["color"]),
 fn("undo", "Undo the last command."),
]
TOOLS32 = P.TOOLS + EXTRA

PROMPTS = P.PROMPTS + [
 ("p4", "Smooth the mesh, fill any holes, and put its origin at the bottom center.",
  [("smooth", {}), ("fill_holes", {}), ("set_origin", {"where": "bottom"})]),
 ("p5", "Add a warm area light from the left and render a quick preview.",
  [("add_light", {"kind": "area", "side": "left"}), ("render_preview", {})]),
]

def main():
    models = [m for m in sys.argv[1:]] or ["qwen3.5:2b", "hydra:1.0"]
    out = []
    for model in models:
        think_ok = model != "hydra:1.0"
        for i, (pid, text, want) in enumerate(PROMPTS):
            body = {"model": model, "stream": False, "keep_alive": "0s" if i == len(PROMPTS) - 1 else "10m",
                    "messages": [{"role": "system", "content": P.SYS_A}, {"role": "user", "content": text}],
                    "tools": TOOLS32, "options": {"temperature": 0, "num_ctx": 8192, "num_predict": 1024}}
            if think_ok:
                body["think"] = False
            t0 = time.time()
            r = P.post("/api/chat", body)
            calls = []
            for tc in r.get("message", {}).get("tool_calls") or []:
                f = tc.get("function", {})
                calls.append((f.get("name", ""), f.get("arguments") or {}))
            hit, n, extra = P.score(calls, want)
            rec = {"model": model, "prompt": pid, "hit": hit, "of": n, "extra": extra, "secs": round(time.time() - t0, 2),
                   "prompt_tokens": r.get("prompt_eval_count"), "calls": calls, "content": r.get("message", {}).get("content", "")[:200]}
            out.append(rec)
            print(json.dumps(rec), flush=True)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results32.json"), "w") as f:
        json.dump(out, f, indent=1)

if __name__ == "__main__":
    main()
