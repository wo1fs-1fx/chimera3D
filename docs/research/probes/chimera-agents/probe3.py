#!/usr/bin/env python3
"""Probe 3: an agent loop (up to 6 rounds) with 32 native tools: tool results go back, the model carries on."""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import probe as P
import probe2 as P2

def main():
    models = sys.argv[1:] or ["qwen3.5:2b"]
    out = []
    for model in models:
        think_ok = model != "hydra:1.0"
        for i, (pid, text, want) in enumerate(P2.PROMPTS):
            msgs = [{"role": "system", "content": P.SYS_A + " After each result, call the next tool the request still needs; when everything is done, say so in one line."},
                    {"role": "user", "content": text}]
            calls, t0, rounds = [], time.time(), 0
            for rnd in range(6):
                rounds += 1
                body = {"model": model, "stream": False, "keep_alive": "10m", "messages": msgs, "tools": P2.TOOLS32,
                        "options": {"temperature": 0, "num_ctx": 8192, "num_predict": 1024}}
                if think_ok:
                    body["think"] = False
                r = P.post("/api/chat", body)
                m = r.get("message", {})
                tcs = m.get("tool_calls") or []
                if not tcs:
                    break
                msgs.append({"role": "assistant", "content": m.get("content", ""), "tool_calls": tcs})
                for tc in tcs:
                    f = tc.get("function", {})
                    calls.append((f.get("name", ""), f.get("arguments") or {}))
                    msgs.append({"role": "tool", "tool_name": f.get("name", ""), "content": json.dumps({"ok": True, "did": f.get("name", "")})})
            hit, n, extra = P.score(calls, want)
            rec = {"model": model, "prompt": pid, "hit": hit, "of": n, "extra": extra, "rounds": rounds,
                   "secs": round(time.time() - t0, 2), "calls": calls}
            out.append(rec)
            print(json.dumps(rec), flush=True)
        P.post("/api/chat", {"model": model, "messages": [], "keep_alive": "0s"})
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_loop.json"), "w") as f:
        json.dump(out, f, indent=1)

if __name__ == "__main__":
    main()
