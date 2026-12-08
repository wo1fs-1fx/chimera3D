#!/usr/bin/env python3
"""Tiny probe: how the user's local Ollama models handle a Chimera3D-like command surface in 3 formats.
A: Ollama native tools; B: JSON with a format schema; C: one command per line (text DSL).
Stdlib only. Prints JSON lines; writes results.json beside itself."""
import json, os, shlex, sys, time, urllib.request

HOST = "http://127.0.0.1:11434"
HERE = os.path.dirname(os.path.abspath(__file__))

TOOLS = [
 {"type":"function","function":{"name":"decimate","description":"Lower the model's triangle count.","parameters":{"type":"object","properties":{"triangles":{"type":"integer","description":"how many triangles to keep"}},"required":["triangles"]}}},
 {"type":"function","function":{"name":"resize","description":"Scale the model so its longest side is this many metres.","parameters":{"type":"object","properties":{"meters":{"type":"number","description":"the longest side in metres"}},"required":["meters"]}}},
 {"type":"function","function":{"name":"scale","description":"Multiply the model's size by a factor (0.5 is half as big).","parameters":{"type":"object","properties":{"factor":{"type":"number"}},"required":["factor"]}}},
 {"type":"function","function":{"name":"rotate","description":"Turn the model around an axis (z is up).","parameters":{"type":"object","properties":{"axis":{"type":"string","enum":["x","y","z"]},"degrees":{"type":"number"}},"required":["axis","degrees"]}}},
 {"type":"function","function":{"name":"color","description":"Paint the model one colour.","parameters":{"type":"object","properties":{"color":{"type":"string","description":"a colour name or #hex"}},"required":["color"]}}},
 {"type":"function","function":{"name":"add_text","description":"Add 3D text to the scene.","parameters":{"type":"object","properties":{"text":{"type":"string"},"color":{"type":"string"},"place":{"type":"string","enum":["above","front","center"]}},"required":["text"]}}},
 {"type":"function","function":{"name":"camera","description":"Add a camera move.","parameters":{"type":"object","properties":{"preset":{"type":"string","enum":["orbit_slow","orbit_fast","dolly_in","crane_up","shake"]},"seconds":{"type":"number"}},"required":["preset"]}}},
 {"type":"function","function":{"name":"export","description":"Save the model as a file.","parameters":{"type":"object","properties":{"format":{"type":"string","enum":["glb","obj","ply"]}},"required":["format"]}}},
]

SIGS = """- decimate: triangles (integer, how many triangles to keep)
- resize: meters (number, the longest side in metres)
- scale: factor (number, 0.5 is half as big)
- rotate: axis (x, y or z; z is up), degrees (number)
- color: color (a colour name or #hex)
- add_text: text, color, place (above, front or center)
- camera: preset (orbit_slow, orbit_fast, dolly_in, crane_up or shake), seconds (number)
- export: format (glb, obj or ply)"""

SYS_A = "You edit a 3D model by calling the tools. Call every tool the request needs, with its arguments."
SYS_B = ("You edit a 3D model with commands. The commands and their arguments:\n" + SIGS +
         '\nReply with JSON only: {"commands": [{"command": "name", "args": {"argument": value}}]}, in the order to run them.')
FMT_B = {"type":"object","properties":{"commands":{"type":"array","items":{"type":"object","properties":{
    "command":{"type":"string","enum":["decimate","resize","scale","rotate","color","add_text","camera","export"]},
    "args":{"type":"object"}},"required":["command","args"]}}},"required":["commands"]}
SYS_C = ("You edit a 3D model with commands, one per line:\n"
         "decimate <triangles>\nresize <metres, the longest side>\nscale <factor, 0.5 is half as big>\n"
         "rotate <x|y|z> <degrees>   (z is up)\ncolor <name or #hex>\nadd_text \"<text>\" <color> <above|front|center>\n"
         "camera <orbit_slow|orbit_fast|dolly_in|crane_up|shake> <seconds>\nexport <glb|obj|ply>\n"
         "For example: rotate x 45\nReply with the commands only, one per line, in the order to run them, nothing else.")

PROMPTS = [
 ("p1", "Make the car about 4 meters long, paint it red, and cut it down to 5000 triangles. Then save it as a GLB.",
  [("resize", {"meters": 4}), ("color", {"color": "red"}), ("decimate", {"triangles": 5000}), ("export", {"format": "glb"})]),
 ("p2", "Turn the statue 90 degrees around the vertical axis and make it half as big.",
  [("rotate", {"axis": "z", "degrees": 90}), ("scale", {"factor": 0.5})]),
 ("p3", "Put the word DROP in gold above it and add a slow orbiting camera for 8 seconds.",
  [("add_text", {"text": "DROP", "color": "gold", "place": "above"}), ("camera", {"preset": "orbit_slow", "seconds": 8})]),
]

POS = {"decimate": ["triangles"], "resize": ["meters"], "scale": ["factor"], "rotate": ["axis", "degrees"], "color": ["color"],
       "add_text": ["text", "color", "place"], "camera": ["preset", "seconds"], "export": ["format"]}


def post(path, body, timeout=300):
    req = urllib.request.Request(HOST + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def same(a, b):
    try:
        return abs(float(a) - float(b)) < 1e-6
    except (TypeError, ValueError):
        return str(a).strip().strip('"').lower() == str(b).strip().lower()


def score(calls, want):
    """calls: [(name, args dict)]. Returns (exact matches, expected, extra calls)."""
    used, hit = set(), 0
    for name, args in want:
        for i, (n, a) in enumerate(calls):
            if i in used or n != name:
                continue
            if all(k in a and same(a[k], v) for k, v in args.items()):
                used.add(i)
                hit += 1
                break
    return hit, len(want), len(calls) - len(used)


def parse_c(text):
    calls = []
    for line in text.strip().splitlines():
        line = line.strip().strip("`").strip()
        if not line or line.startswith("```"):
            continue
        try:
            toks = shlex.split(line)
        except ValueError:
            toks = line.split()
        if not toks:
            continue
        name, rest = toks[0].lower(), toks[1:]
        calls.append((name, dict(zip(POS.get(name, []), rest))))
    return calls


def run(model, think_ok, fmt, prompt, keep):
    msgs = [{"role": "system", "content": {"A": SYS_A, "B": SYS_B, "C": SYS_C}[fmt]}, {"role": "user", "content": prompt}]
    body = {"model": model, "messages": msgs, "stream": False, "keep_alive": keep,
            "options": {"temperature": 0, "num_ctx": 8192, "num_predict": 1024}}
    if think_ok:
        body["think"] = False
    if fmt == "A":
        body["tools"] = TOOLS
    if fmt == "B":
        body["format"] = FMT_B
    t0 = time.time()
    out = post("/api/chat", body)
    secs = round(time.time() - t0, 2)
    msg = out.get("message", {})
    content = msg.get("content", "")
    calls = []
    if fmt == "A":
        for tc in msg.get("tool_calls") or []:
            f = tc.get("function", {})
            a = f.get("arguments")
            if isinstance(a, str):
                try:
                    a = json.loads(a)
                except ValueError:
                    a = {"_raw": a}
            calls.append((f.get("name", ""), a or {}))
    elif fmt == "B":
        try:
            j = json.loads(content)
            for c in j.get("commands", []):
                calls.append((str(c.get("command", "")), c.get("args") or {}))
        except ValueError:
            pass
    else:
        calls = parse_c(content)
    return {"secs": secs, "content": content[:600], "calls": calls, "eval_count": out.get("eval_count"),
            "prompt_eval_count": out.get("prompt_eval_count")}


def main():
    models = [("qwen3.5:2b", True), ("hydra:1.0", False), ("frob/ternary-bonsai-2.5:latest", True)]
    if len(sys.argv) > 1:
        models = [m for m in models if m[0] in sys.argv[1:]]
    results = []
    for model, think_ok in models:
        jobs = [(f, p) for f in "ABC" for p in PROMPTS]
        for i, (fmt, (pid, text, want)) in enumerate(jobs):
            keep = "0s" if i == len(jobs) - 1 else "10m"
            try:
                r = run(model, think_ok, fmt, text, keep)
                hit, n, extra = score(r["calls"], want)
                r.update(model=model, fmt=fmt, prompt=pid, hit=hit, of=n, extra=extra)
            except Exception as e:  # noqa: BLE001
                r = {"model": model, "fmt": fmt, "prompt": pid, "error": "%s: %s" % (type(e).__name__, e)}
            results.append(r)
            print(json.dumps(r), flush=True)
    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
