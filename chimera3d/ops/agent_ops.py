"""agent: a local AI model (Ollama, native tools) runs Chimera3D commands for a request in plain words.

    c3d agent "cut the rock to 5000 triangles, make it 2 m tall and export it for mixxer"
    c3d agent "neon logo that says DROP" --model qwen3.5:2b --steps 8 --host http://fx2.local:11434

The loop lives in chimera3d/agent.py. Every tool call runs as a command in this session, so the scene
is saved once, at the end, as one undo step. The printed transcript shows each command, its first
result line, the model's answer and why it stopped. The result's data: model, answer, stop, turns, seconds,
prompt_tokens, missing (the files the request names that were not written), rigged (those written with the
skeleton a request for a static mesh drops), writes (each of those files -> the lines that write it, as the
transcript gives them), lacks (what the request names that the scene still lacks at the end, with the line that does
it: 'character is 1.83 m tall now; the request asks 1.8 m: fit character 1.8 height') and steps (tool, line, ok,
message, auto: a step the loop ran itself).
"""
from __future__ import annotations

import sys

from ..registry import Arg, C3DError, Result, command


def _live(line: str) -> None:
    """Progress on stderr while the model works (only when someone watches a terminal)."""
    try:
        if sys.stderr.isatty():
            print(line, file=sys.stderr, flush=True)
    except (OSError, ValueError):
        pass


@command("agent", group="help", summary="a local AI model (Ollama) runs commands for you",
         args=[Arg("request", "text", "what you want, in plain words"),
               Arg("model", "str", "Ollama model with tools, like hydra:1.0 or qwen3.5:2b", default="hydra:1.0",
                   flag=True),
               Arg("steps", "int", "most commands it may run (1-50)", default=12, flag=True),
               Arg("host", "str", "Ollama address like http://fx2.local:11434 (left out: $OLLAMA_HOST, else "
                   "http://localhost:11434)", default=None, flag=True, show="URL")],
         example='agent "cut the rock to 5000 triangles and export it for mixxer"')
def agent_cmd(scene, request, model="hydra:1.0", steps=12, host=None, session=None, given=frozenset()):
    from .. import agent as A
    if session is None:
        raise C3DError("agent runs commands in a session. use: c3d agent \"<request>\"")
    host = str(host) if (host is not None and "host" in given) else A.default_host()
    run = A.run_agent(request, session, model=str(model), steps=int(steps), host=host, log=_live)
    # missing: the files the request names that the run did not write; rigged: those it wrote with the skeleton a
    # request for a static mesh drops; writes: each of them -> the lines that write it (again); a step's auto: the
    # loop ran it itself (the file the request names, when the model answered without it)
    data = {"model": run.model, "answer": run.answer, "stop": run.stop, "turns": run.turns,
            "seconds": round(run.seconds, 2), "prompt_tokens": run.prompt_tokens, "missing": list(run.missing),
            "rigged": list(run.rigged), "writes": dict(run.writes), "lacks": list(run.lacks),
            "steps": [{"tool": s.tool, "line": s.line, "ok": s.ok, "message": s.message, "auto": s.auto}
                      for s in run.steps]}
    text = run.transcript()
    try:
        text += "\nscene: " + session.scene.summary().splitlines()[0]
    except C3DError:
        pass
    changed = bool(getattr(session, "dirty", False)) and any(s.ok for s in run.steps)
    return Result(text, data=data, files=run.files, changed=changed)
