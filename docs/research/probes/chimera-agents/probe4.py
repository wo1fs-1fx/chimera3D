#!/usr/bin/env python3
"""Probe 4: Chimera's own Head path. The fastest model on the Head's computer fills a flat options schema from the words
(optionsPrompt and the user message exactly as app/plugin_chat.go readPluginOptions builds them; format = the schema;
temperature 0; thinking off). Does one flat schema cover multi-step fix requests?"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import probe as P

OPTIONS_PROMPT = ("You set the options of a tool from what a person asked for. Reply with JSON only, following the schema.\n"
                  "Include only the options the request asks for, in words or numbers; leave everything else out so the tool uses its defaults. An empty object {} is a fine answer.")
NAME, SUMMARY = "Chimera3D fix", "Fixes a 3D model: thins it to fewer triangles, sizes it, turns it, paints it, adds 3D text or a camera move, and saves it as GLB, OBJ or PLY."
SCHEMA = {"type": "object", "properties": {
  "triangles": {"type": "integer", "minimum": 100, "maximum": 2000000, "description": "most triangles to keep, only when a number or 'low poly' is asked for"},
  "length_m": {"type": "number", "minimum": 0.01, "maximum": 1000, "description": "the longest side in metres, only when a size is given"},
  "scale": {"type": "number", "minimum": 0.01, "maximum": 100, "description": "multiply the size by this (0.5 is half as big)"},
  "turn_deg": {"type": "number", "minimum": -360, "maximum": 360, "description": "degrees to turn it about the vertical axis"},
  "color": {"type": "string", "description": "one colour to paint it, a name or #hex"},
  "text": {"type": "string", "description": "words to add as 3D text"},
  "camera": {"type": "string", "enum": ["orbit_slow", "orbit_fast", "dolly_in", "crane_up", "shake"], "description": "a camera move, only when asked"},
  "seconds": {"type": "number", "minimum": 1, "maximum": 600, "description": "how long the camera move lasts"},
  "format": {"type": "string", "enum": ["glb", "obj", "ply"], "description": "the file to save, only when named"}}}
WANT = {"p1": {"length_m": 4, "color": "red", "triangles": 5000, "format": "glb"},
        "p2": {"turn_deg": 90, "scale": 0.5},
        "p3": {"text": "DROP", "camera": "orbit_slow", "seconds": 8}}

def main():
    model = sys.argv[1] if len(sys.argv) > 1 else "qwen3.5:2b"
    for i, (pid, text, _) in enumerate(P.PROMPTS):
        msgs = [{"role": "system", "content": OPTIONS_PROMPT},
                {"role": "user", "content": "Tool: %s. %s\nOptions (JSON schema): %s\n\nRequest: %s" % (NAME, SUMMARY, json.dumps(SCHEMA), text)}]
        body = {"model": model, "stream": False, "keep_alive": "0s" if i == 2 else "10m", "messages": msgs, "format": SCHEMA,
                "options": {"temperature": 0, "num_ctx": 8192}}
        if model != "hydra:1.0":
            body["think"] = False
        t0 = time.time()
        r = P.post("/api/chat", body)
        try:
            got = json.loads(r["message"]["content"])
        except ValueError:
            got = {"_raw": r["message"]["content"][:200]}
        want = WANT[pid]
        hit = sum(1 for k, v in want.items() if k in got and P.same(got[k], v))
        extra = sorted(k for k in got if k not in want)
        print(json.dumps({"model": model, "prompt": pid, "hit": hit, "of": len(want), "extra": extra, "secs": round(time.time() - t0, 2),
                          "prompt_tokens": r.get("prompt_eval_count"), "got": got}), flush=True)

if __name__ == "__main__":
    main()
