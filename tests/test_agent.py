"""The agent loop (chimera3d/agent.py, the 'agent' command): tools made from the registry, tool calls ->
command lines, the stop rules, and the Ollama client against a tiny local HTTP server. A scripted client
stands in for the model here; tools/eval_agent.py scores the real models."""
import json
import os
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from chimera3d.registry import C3DError


def A():
    from chimera3d.cli import load_commands
    load_commands()
    from chimera3d import agent
    return agent


class Script:
    """A fake Ollama client: replies[i] is the message of turn i (a dict), or a callable(body) -> message."""

    def __init__(self, *replies, models=("hydra:1.0", "qwen3.5:2b")):
        self.replies = list(replies)
        self.bodies = []
        self._models = list(models)

    def models(self):
        return self._models

    def chat(self, body):
        self.bodies.append(json.loads(json.dumps(body)))
        i = len(self.bodies) - 1
        r = self.replies[i] if i < len(self.replies) else {"content": "done"}
        if callable(r):
            r = r(body)
        out = {"message": {"role": "assistant", "content": r.get("content", "")}, "prompt_eval_count": 4000,
               "eval_count": r.get("eval_count", 20)}
        if r.get("calls"):
            out["message"]["tool_calls"] = [{"function": {"name": n, "arguments": a}} for n, a in r["calls"]]
        return out


def call(name, **args):
    return {"calls": [(name, args)]}


def session(c3d, setup=None):
    from chimera3d.cli import Session
    if setup:
        good, out = c3d(setup)
        assert good, out[-1]["message"]
    return Session(c3d.scene_path)


# ---------------------------------------------------------------- tools

def test_tools_at_most_16_same_bytes_and_real_commands():
    a = A()
    from chimera3d import registry as R
    t1, t2 = a.build_tools(), a.build_tools()
    assert json.dumps(t1) == json.dumps(t2)
    names = [t["function"]["name"] for t in t1]
    assert len(t1) <= 16 and len(set(names)) == len(names) and names[-2:] == ["c3d", "recipe"]
    for t in t1[:-2]:
        cmd = R.lookup(t["function"]["name"].replace("_", "-"))
        assert cmd is not None
        props = t["function"]["parameters"]["properties"]
        assert set(props) <= {a.name for a in cmd.args} and props
        assert all(p.get("description") for p in props.values())
    rec = t1[-1]["function"]
    assert "mixxer-ready <file>" in rec["description"] and "logo <text> [style=chrome|neon|gold|matte" in \
        rec["description"]
    assert "center" in t1[-2]["function"]["description"] and "undo" not in t1[-2]["function"]["description"]


def test_system_prompt_has_rules_sheet_scene_and_files(c3d, tmp_path):
    a = A()
    ses = session(c3d, "add cube rock 1")
    (tmp_path / "boulder.glb").write_bytes(b"x")
    p = a.system_prompt(ses)
    assert p.startswith("You are the Chimera3D helper") and "[mesh]" in p and " decimate <obj> <amount>" in p
    assert "Scene now:" in p and "rock" in p.split("Scene now:")[1]
    assert "Files here: boulder.glb" in p and "Recipes (recipe tool):" in p


# ---------------------------------------------------------------- calls -> lines

@pytest.mark.parametrize("name,args,want", [
    ("decimate", {"object": "rock", "triangles": 5000}, ["decimate rock 5000"]),
    ("decimate", '{"obj": "rock", "amount": "50%"}', ["decimate rock 50%"]),
    ("fit", {"obj": "rock", "height": 2}, ["fit rock 2 height"]),
    ("rotate", {"obj": "statue", "z": 90}, ["rotate statue z 90"]),
    ("export", {"obj": "rock", "target": "mixxer"}, ["export --target mixxer --obj rock"]),
    ("text", {"text": "HELLO WORLD", "size": 0.5, "color": "gold"}, ["text 'HELLO WORLD' --size 0.5 --color gold"]),
    ("cammove", {"move": "slingshot", "tempo": 128.0, "bars": 8}, ["cammove slingshot --bpm 128 --bars 8"]),
    ("c3d", {"command": "./c3d merge rock; ground rock"}, ["merge rock", "ground rock"]),
    ("c3d", {"command": "do \"center rock xy; ground rock\""}, ["center rock xy", "ground rock"]),
    ("recipe", {"name": "logo", "input": "HELLO WORLD", "options": "style=neon"},
     ["recipe logo 'HELLO WORLD' style=neon"]),
    ("recipe", {"name": "shrink", "file": "rock", "mb": 1}, ["recipe shrink rock mb=1"]),
    ("recipe", {"name": "logo", "args": "DROP style=neon"}, ["recipe logo DROP style=neon"]),
    ("move", {"obj": "rock", "to": [0, 0, 1]}, ["move rock --to 0,0,1"]),
])
def test_calls_become_command_lines(name, args, want):
    a = A()
    lines, notes = a.call_to_lines(name, args)
    assert lines == want


def test_unknown_words_and_tools():
    a = A()
    lines, notes = a.call_to_lines("decimate", {"obj": "rock", "amount": 100, "smoothness": 3})
    assert lines == ["decimate rock 100"] and notes and "ignored 'smoothness'" in notes[0]
    lines, notes = a.call_to_lines("fit", {"obj": "rock", "sise": 2})
    assert lines == ["fit rock 2"] and notes == ["read 'sise' as 'size'"]
    with pytest.raises(C3DError, match="no tool called 'teleport'.*use c3d"):
        a.call_to_lines("teleport", {"obj": "rock"})
    with pytest.raises(C3DError, match="needs a command line"):
        a.call_to_lines("c3d", {})


def test_calls_written_as_text():
    a = A()
    got = a.calls_from_text('<tool_call>\n{"name": "decimate", "arguments": {"obj": "rock", "amount": 9}}\n</tool_call>')
    assert got == [{"function": {"name": "decimate", "arguments": {"obj": "rock", "amount": 9}}}]
    got = a.calls_from_text("Here:\n```\nground rock\ncenter rock xy\n```")
    assert [c["function"]["arguments"]["command"] for c in got] == ["ground rock", "center rock xy"]
    assert a.calls_from_text("Export complete. The rock is ready.") == []
    assert a.calls_from_text("```python\nimport bpy\n```") == []


# ---------------------------------------------------------------- the loop

def test_loop_runs_tools_feeds_facts_back_and_stops_on_an_answer(c3d):
    a = A()
    ses = session(c3d, "add sphere rock 1 --segments 64")
    fake = Script(call("decimate", obj="rock", amount=500), call("fit", obj="rock", size=2),
                  {"content": "The rock has 500 triangles and is 2 m long."})
    run = a.run_agent("cut the rock to 500 triangles and make it 2 m long", ses, client=fake)
    assert run.stop == "answered" and [s.line for s in run.steps] == ["decimate rock 500", "fit rock 2"]
    assert run.answer.startswith("The rock has 500")
    tool_msgs = [m for m in fake.bodies[-1]["messages"] if m["role"] == "tool"]
    assert "decimate rock:" in tool_msgs[0]["content"] and "-> 500 tris" in tool_msgs[0]["content"]
    b = fake.bodies[0]
    assert b["think"] is False and b["stream"] is False and b["options"]["temperature"] == 0
    assert b["options"]["num_ctx"] == 8192 and b["keep_alive"] and b["options"]["num_predict"] > 0
    assert len({json.dumps(x["tools"]) for x in fake.bodies}) == 1               # the same bytes every turn
    assert fake.bodies[0]["messages"][0]["role"] == "system"
    ses.save()
    m = c3d.load().objects["rock"].data
    assert m.n_faces <= 520


def test_same_error_twice_stops(c3d):
    a = A()
    ses = session(c3d, "add cube rock 1")
    fake = Script(call("fit", obj="rok", size=2), call("fit", obj="rok", size=2), call("fit", obj="rock", size=2))
    run = a.run_agent("make the rock 2 m", ses, client=fake)
    assert run.stop == "the same error twice" and len(run.steps) == 2 and not any(s.ok for s in run.steps)
    assert "did you mean rock" in run.steps[0].message


def test_step_limit(c3d):
    a = A()
    ses = session(c3d, "add cube rock 1")
    fake = Script(*[call("rotate", obj="rock", axis="z", degrees=10)] * 10)
    run = a.run_agent("spin it", ses, client=fake, steps=3)
    assert run.stop == "step limit (3)" and len(run.steps) == 3


def test_an_empty_reply_gets_a_hint_then_works(c3d):
    a = A()
    ses = session(c3d, "add ico rock 1 --at 3,2,1")
    fake = Script({"content": "", "eval_count": 31}, call("c3d", command="center rock xy"),
                  call("c3d", command="ground rock"), {"content": "Done."})
    run = a.run_agent("put the rock in the middle of the floor", ses, client=fake)
    assert run.stop == "answered" and [s.line for s in run.steps] == ["center rock xy", "ground rock"]
    hint = fake.bodies[1]["messages"][-1]
    assert hint["role"] == "user" and "does not exist" in hint["content"] and "c3d" in hint["content"]
    lo, hi = ses.scene.bounds(ses.scene.objects["rock"])
    assert abs(lo[2]) < 1e-6 and abs((lo[0] + hi[0]) / 2) < 1e-6


def test_a_repeat_on_an_unchanged_scene_is_not_run(c3d, _isolated_data):
    a = A()
    ses = session(c3d, "add cube box 1")
    fake = Script(call("export", obj="box", target="mixxer"), call("c3d", command="clean box"),
                  call("export", obj="box", target="mixxer"), call("c3d", command="clean box"),
                  {"content": "never asked"})
    run = a.run_agent("export the box for mixxer", ses, client=fake)
    assert run.stop == "repeating itself"
    assert [s.message.startswith("(repeat") for s in run.steps] == [False, False, True, True]
    assert "already ran this" in fake.bodies[3]["messages"][-1]["content"]
    fake = Script(call("scale", obj="box", factor=2), call("scale", obj="box", factor=2), {"content": "ok"})
    run = a.run_agent("make it 4 times bigger", session(c3d), client=fake)       # a real change runs again
    assert [s.ok and not s.message.startswith("(repeat") for s in run.steps] == [True, True]


def test_the_agent_cannot_start_an_agent_or_undo(c3d):
    a = A()
    ses = session(c3d, "add cube box 1")
    fake = Script(call("c3d", command="agent do it again"), call("c3d", command="undo"), {"content": "ok"})
    run = a.run_agent("x", ses, client=fake)
    assert "cannot start another agent" in run.steps[0].message and "not inside the agent" in run.steps[1].message


def test_unknown_model_and_empty_request(c3d):
    a = A()
    ses = session(c3d)
    with pytest.raises(C3DError, match="no model 'llama9'.*hydra:1.0"):
        a.run_agent("x", ses, model="llama9", client=Script())
    with pytest.raises(C3DError, match="needs a request"):
        a.run_agent("  ", ses, client=Script())


# ---------------------------------------------------------------- the command and the HTTP client

class _Ollama(BaseHTTPRequestHandler):
    calls = []

    def log_message(self, *args):
        pass

    def _send(self, code, obj):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._send(200, {"models": [{"name": "hydra:1.0"}, {"name": "tiny:1b"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).calls.append(body)
        if body["model"] == "tiny:1b" and "think" in body:
            return self._send(400, {"error": "\"tiny:1b\" does not support thinking"})
        n = sum(1 for m in body["messages"] if m["role"] == "tool")
        if n == 0:
            return self._send(200, {"message": {"role": "assistant", "content": "", "tool_calls": [
                {"function": {"name": "color", "arguments": {"obj": "box", "color": "red"}}}]},
                "prompt_eval_count": 3000, "eval_count": 12})
        return self._send(200, {"message": {"role": "assistant", "content": "The box is red."},
                                "prompt_eval_count": 3100, "eval_count": 6})


@pytest.fixture
def ollama():
    _Ollama.calls = []
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Ollama)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def test_agent_command_end_to_end_over_http(c3d, ollama):
    good, out = c3d("add cube box 1 --color blue")
    assert good
    good, out = c3d(f'agent "paint the box red" --host {ollama}')
    assert good, out[-1]["message"]
    msg = out[-1]["message"]
    assert msg.startswith("agent hydra:1.0: paint the box red") and " 1. color box red -> color box:" in msg
    assert "answer: The box is red." in msg and "stopped: answered" in msg and "scene: 1 objects" in msg
    sc = c3d.load()
    mat = sc.materials[sc.objects["box"].materials[0]]
    assert mat.color[0] > 0.5 and mat.color[2] < 0.1
    assert os.path.exists(os.path.join(os.path.dirname(c3d.scene_path), ".scene.c3d.undo1"))
    assert all(b["think"] is False and b["options"]["temperature"] == 0 for b in _Ollama.calls)


def test_the_agent_command_says_what_is_missing_and_what_the_loop_ran(c3d, monkeypatch, _isolated_data):
    """The agent command's data: 'missing' (the files the request names that the run did not write) and each step's
    'auto' (a step the loop ran itself: the file the request names, after the model answered twice without it)."""
    a = A()
    real = a.run_agent

    def scripted(*replies):
        fake = Script(*replies)
        monkeypatch.setattr(a, "run_agent", lambda request, session, **kw: real(request, session, client=fake, **kw))
    good, _ = c3d("add cube box 1 --color blue")
    said = {"content": "The box is red."}
    scripted(call("color", obj="box", color="red"), said, said)
    good, out = c3d('agent "paint the box red and export it as box_red.glb"')
    assert good, out[-1]["message"]
    d = out[-1]["data"]
    assert [(s["line"], s["ok"], s["auto"]) for s in d["steps"]] == [("color box red", True, False),
                                                                    ("export box_red.glb", True, True)]
    assert d["missing"] == [] and os.path.isfile(out_file(_isolated_data, "box_red.glb"))
    assert "export box_red.glb (run for the request)" in out[-1]["message"]
    scripted(call("color", obj="box", color="green"), said, said)                 # (one step: no room to write it)
    good, out = c3d('agent "paint the box green and export it as box_green.glb" --steps 1')
    d = out[-1]["data"]
    assert good and [(s["line"], s["auto"]) for s in d["steps"]] == [("color box green", False)]
    assert d["missing"] == ["box_green.glb"] and "not written: box_green.glb" in out[-1]["message"]
    assert not os.path.exists(out_file(_isolated_data, "box_green.glb"))


def test_a_model_without_thinking_is_asked_again_without_think(c3d, ollama):
    good, _ = c3d("add cube box 1")
    good, out = c3d(f'agent "paint the box red" --model tiny:1b --host {ollama}')
    assert good, out[-1]["message"]
    assert "think" in _Ollama.calls[0] and "think" not in _Ollama.calls[-1]


def test_ollama_errors_are_one_line(c3d, ollama):
    good, _ = c3d("add cube box 1")
    good, out = c3d(f'agent "x" --model nope:7b --host {ollama}')
    assert not good and "no model 'nope:7b'. models here: hydra:1.0, tiny:1b" in out[-1]["message"]
    good, out = c3d('agent "x" --host http://127.0.0.1:9')
    assert not good and "cannot reach Ollama at http://127.0.0.1:9" in out[-1]["message"]
    good, out = c3d('agent "x" --steps 99')
    assert not good and "steps must be 1-50" in out[-1]["message"]


# ---------------------------------------------------------------- hints, facts and second chances

def test_request_hints_name_the_commands_without_tools(c3d):
    a = A()
    assert a.request_hints("Put the rock in the middle of the floor.") == ["center", "ground"]
    assert a.request_hints("Make a row of 5 posts") == ["array"]
    assert a.request_hints("Cut the rock down to 5000 triangles") == []           # (decimate is a tool)
    p = a.system_prompt(session(c3d, "add cube post 1"), "Make a row of 5 posts")
    assert "these commands may help" in p and "array <obj> <count>" in p


def test_json_written_as_text_runs_and_color_pairs_become_a_gradient(c3d):
    a = A()
    assert a.calls_from_text('{"command": "ground rock"}')[0]["function"] == {"name": "c3d",
                                                                              "arguments": {"command": "ground rock"}}
    lines, notes = a.call_to_lines("color", {"obj": "tower", "color1": "blue", "color2": "pink"})
    assert lines == ["gradient tower blue pink"] and "read as gradient" in notes[0]
    ses = session(c3d, "add ico rock 1 --at 0,0,2")
    fake = Script({"content": '{"command": "ground rock"}'}, {"content": "done"})
    run = a.run_agent("put the rock on the floor", ses, client=fake)
    assert [s.line for s in run.steps] == ["ground rock"] and run.steps[0].via_text and run.steps[0].ok


def test_a_plan_without_a_call_is_asked_for_once(c3d):
    a = A()
    ses = session(c3d, "add cube post 1")
    fake = Script({"content": "I will make 5 copies of the post, 2 m apart."},
                  call("c3d", command="array post 5 2,0,0"), {"content": "Done."})
    run = a.run_agent("make a row of 5 posts 2 m apart", ses, client=fake)
    assert run.stop == "answered" and run.steps[0].line == "array post 5 2,0,0" and run.steps[0].ok
    assert fake.bodies[1]["messages"][-1]["content"].startswith("Do it now")
    fake = Script({"content": "I will do it."}, {"content": "I will do it now."})
    assert a.run_agent("x", session(c3d), client=fake).stop == "answered"           # only once


def test_floor_facts_come_back_with_the_fix(c3d):
    a = A()
    ses = session(c3d, "add ico rock 1 --at 3,2,1.5")
    fake = Script(call("c3d", command="center rock xy"), {"content": "ok"})
    a.run_agent("put the rock in the middle of the floor", ses, client=fake)
    txt = [m for m in fake.bodies[1]["messages"] if m["role"] == "tool"][0]["content"]
    assert "rock is not on the floor yet: it floats 1.50 m above it. ground rock puts it on the floor" in txt
    ses = session(c3d, "add cube box 1")
    fake = Script(call("c3d", command="center box xyz"), {"content": "ok"})     # ('center box' keeps it grounded)
    a.run_agent("center the box", ses, client=fake)
    txt = [m for m in fake.bodies[1]["messages"] if m["role"] == "tool"][0]["content"]
    # center's own answer names the fix now ('... under the floor: ground box puts it on the floor ...'): the agent's
    # fact is not said twice
    assert "ground box puts it on the floor" in txt and "to stand it on the floor: ground box" not in txt
    assert a.floor_notes({"box": (0.0, 0.0, 0.0)}, {"box": (-0.5, 0.0, 0.0)}, "center the box") == [
        "box's bottom is now 0.50 m below the floor (z=0); to stand it on the floor: ground box"]


def test_css_colour_names_are_read(c3d):
    """K34: colour names go through as typed; scene.NAMED_COLORS (every CSS name) is the one list."""
    a = A()
    lines, notes = a.call_to_lines("world", {"color": "dark blue"})
    assert lines == ["world 'dark blue'"] and notes == []
    ses = session(c3d, "add cube box 1")
    fake = Script(call("c3d", command="world darkblue"), {"content": "ok"})
    run = a.run_agent("dark blue background", ses, client=fake)
    assert run.steps[0].ok and run.steps[0].line == "world darkblue"
    assert abs(ses.scene.world["color"][2] - 0.258) < 0.01
    fake = Script(call("world", color="dark blue"), {"content": "ok"})
    ses2 = session(c3d)
    run = a.run_agent("dark blue background", ses2, client=fake)
    assert run.steps[0].ok and abs(ses2.scene.world["color"][2] - 0.258) < 0.01


def test_k34_colours_and_enums_come_from_the_registry():
    a = A()
    from chimera3d import registry as R
    from chimera3d.scene import NAMED_COLORS
    assert a.CSS_COLORS is NAMED_COLORS
    assert a.css_color("Dark Blue") == "#00008b" and a.css_color("#ff0000") is None and a.css_color("") is None
    tools = {t["function"]["name"]: t for t in a.build_tools("make the ring gold")}
    preset = next(x for x in R.COMMANDS["material"].args if x.name == "preset")
    enum = tools["material"]["function"]["parameters"]["properties"]["preset"]["enum"]
    assert enum == list(preset.choices) and "material" not in {k[0] for k in a.ARG_ENUMS}
    assert tools["rotate"]["function"]["parameters"]["properties"]["axis"]["enum"] == ["x", "y", "z"]


def test_dark_grey_is_darker_than_grey_for_the_agent(c3d):
    """'dark grey' became CSS darkgray #a9a9a9 (lighter than grey) in the agent; both models then painted the rock
    a light grey and said it was dark."""
    import numpy as np
    from chimera3d.scene import linear_to_srgb
    a = A()
    assert a.css_color("dark grey") == a.css_color("darkgray") == "#404040"
    lines, _ = a.call_to_lines("color", {"obj": "rock", "color": "dark grey"})
    assert lines == ["color rock 'dark grey'"]
    ses = session(c3d, "add ico rock 1")
    fake = Script(call("color", obj="rock", color="dark grey"), call("c3d", command="color rock darkgrey"),
                  {"content": "ok"})
    run = a.run_agent("Change the rock to a dark grey.", ses, client=fake)
    assert run.steps[0].ok
    sc = ses.scene
    rgb = linear_to_srgb(np.asarray(sc.materials[sc.objects["rock"].materials[0]].color[:3]))
    assert abs(float(rgb[0]) - 0x40 / 255) < 0.01 and float(rgb.max()) < 0x80 / 255


def test_a_recipe_without_its_photo_uses_the_one_the_request_names(c3d, tmp_path, monkeypatch):
    a = A()
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "plugins",
                                    "splatgen"))
    from splatgen import depth as D
    monkeypatch.setenv(D.ENV_FAKE, "sphere")
    monkeypatch.setattr(D, "BACKEND_OVERRIDE", None)
    from PIL import Image
    Image.new("RGB", (64, 48), (200, 120, 40)).save(tmp_path / "photo.png")
    monkeypatch.chdir(tmp_path)
    ses = session(c3d)
    fake = Script({"calls": [("recipe", {"name": "photo-to-mixxer", "input": "", "options": "detail=draft"})]},
                  {"content": "ok"})
    run = a.run_agent("turn photo.png into files for mixxer", ses, client=fake)
    assert run.steps[0].ok and run.steps[0].line == "recipe photo-to-mixxer photo.png detail=draft"
    tool = [m for m in fake.bodies[1]["messages"] if m["role"] == "tool"][0]["content"]
    assert "used photo.png from the request" in tool and "ship (" in tool


def test_the_done_cue_restates_the_request(c3d):
    a = A()
    ses = session(c3d, "add cube box 1")
    fake = Script(call("color", obj="box", color="red"), {"content": "ok"})
    a.run_agent("paint the box red", ses, client=fake)
    txt = [m for m in fake.bodies[1]["messages"] if m["role"] == "tool"][0]["content"]
    assert "Done so far: color box red. Request: paint the box red If all of it is done, answer now" in txt


def test_recipe_flags_become_key_value():
    a = A()
    assert a.recipe_flags("recipe logo DROP --style neon --color=cyan") == "recipe logo DROP style=neon color=cyan"
    assert a.recipe_flags("decimate rock 5000 --mode cluster") == "decimate rock 5000 --mode cluster"
    lines, _ = a.call_to_lines("c3d", {"command": "recipe shrink rock --mb 1"})
    assert lines == ["recipe shrink rock mb=1"]
    lines, _ = a.call_to_lines("recipe", {"name": "logo", "input": "DROP", "options": "--style neon"})
    assert lines == ["recipe logo DROP style=neon"]


def test_commands_a_request_points_at_become_tools_for_that_run():
    a = A()
    t = a.build_tools("Make a row of 5 posts, 2 metres apart.")
    names = [x["function"]["name"] for x in t]
    assert len(t) <= 16 and "array" in names and names[-2:] == ["c3d", "recipe"]
    assert json.dumps(t) == json.dumps(a.build_tools("Make a row of 5 posts, 2 metres apart."))
    assert "array" not in t[-2]["function"]["description"].split(": ", 1)[1].split(". Example")[0].split(", ")
    t = a.build_tools("Cut the rock down to 5000 triangles and export it for Mixxer.")
    assert [x["function"]["name"] for x in t] == [x["function"]["name"] for x in a.build_tools()]
    lines, _ = a.call_to_lines("array", {"obj": "post", "count": 5, "offset": [2, 0, 0]})
    assert lines == ["array post 5 2,0,0"]


def test_a_call_that_changes_hidden_state_is_no_repeat(c3d):
    """normals flip / flat change only the winding and the shading, which the summary does not show."""
    a = A()
    ses = session(c3d, "add sphere vase 1 --segments 16")
    lines = ["normals vase recalc", "normals vase flip", "normals vase flat", "normals vase recalc"]
    fake = Script(*[call("c3d", command=ln) for ln in lines], {"content": "ok"})
    run = a.run_agent("fix the normals", ses, client=fake)
    assert [s.message.startswith("(repeat") for s in run.steps] == [False, False, False, False]
    from chimera3d import mesh_utils as mu
    m = ses.scene.objects["vase"].data
    assert mu.signed_volume(m.positions, m.faces) > 0 and not m.smooth


def test_agents_md_generator_covers_every_command():
    agent = A()
    import importlib.util
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    spec = importlib.util.spec_from_file_location("gen_agents_md", os.path.join(root, "tools", "gen_agents_md.py"))
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    from chimera3d import registry as R
    block = gen.generated()
    assert block.startswith(gen.BEGIN) and block.endswith(gen.END)
    sheet = gen.sheet()
    more = next(ln for ln in sheet.splitlines() if ln.startswith("[more] "))[7:].split(", ")
    lines = {ln.split()[0] for ln in sheet.splitlines() if not ln.startswith("[")}
    for c in R.COMMANDS.values():
        if c.name not in gen.SKIP and c.group not in agent.HAND_GROUPS:
            assert c.name in lines or c.name in more, c.name
        elif c.group in agent.HAND_GROUPS:                    # (the Rig section's commands: for people, by hand)
            assert c.name not in lines and c.name not in more, c.name
    assert "mixxer-ready <file>" in gen.recipe_list()
    with open(gen.DOC, encoding="utf-8") as fh:
        doc = fh.read()
    assert gen.BEGIN in doc and gen.END in doc and "## Examples" in doc
    # (the sheet as the registry gives it now: run tools/gen_agents_md.py after a command's usage or summary changes)
    assert gen.render(doc) == doc, "docs/AGENTS.md is out of date: run tools/gen_agents_md.py"


# ---------------------------------------------------------------- review fixes

class Raw:
    """A client that returns whole replies as they are (odd ones included)."""

    def __init__(self, *replies):
        self.replies, self.n = list(replies), 0

    def chat(self, body):
        self.n += 1
        return self.replies[self.n - 1] if self.n <= len(self.replies) else {"message": {"content": "done"}}


def test_odd_replies_never_crash_the_loop(c3d):
    a = A()
    ses = session(c3d, "add cube rock 1")
    for reply in ("garbage", {"message": None}, {"message": {"content": "", "tool_calls": ["fit rock 2"]}},
                  {"message": {"content": "", "tool_calls": [{"function": None}]}},
                  {"message": {"content": ["x"]}, "eval_count": "abc", "prompt_eval_count": None}):
        run = a.run_agent("make the rock 2 m", ses, client=Raw(reply), check_model=False)
        assert run.stop.startswith("answered") and not run.steps, reply
    one = {"message": {"content": "", "tool_calls": {"function": {"name": "functions.fit",
                                                                  "arguments": {"obj": "rock", "size": 2}}}}}
    run = a.run_agent("make the rock 2 m", ses, client=Raw(one), check_model=False)
    assert [s.line for s in run.steps] == ["fit rock 2"] and run.steps[0].ok


def test_more_call_shapes_become_command_lines():
    a = A()
    assert a.call_to_lines("c3d", {"commands": ["merge rock", "ground rock"]})[0] == ["merge rock", "ground rock"]
    assert a.call_to_lines("c3d", {"cmd": ["merge rock"]})[0] == ["merge rock"]
    assert a.call_to_lines("functions.decimate", {"obj": "rock", "amount": 50})[0] == ["decimate rock 50"]
    assert a.call_to_lines("move", {"obj": "rock", "offset": {"x": 1, "z": 2}})[0] == ["move rock 1,0,2"]
    assert a.call_to_lines("rotate", {"object": "rock", "rotation": [30, 0, 90]})[0] == ["rotate rock 30,0,90"]
    assert a.call_to_lines("rotate", {"obj": "rock", "x": 90, "y": 45})[0] == ["rotate rock 90,45,0"]
    assert a.call_to_lines("rotate", {"obj": "rock", "z": 90})[0] == ["rotate rock z 90"]
    assert a.call_to_lines("rotate", {"obj": "rock", "axis": "z", "degrees": 90})[0] == ["rotate rock z 90"]


def test_a_rotation_vector_turns_as_xyz_euler(c3d):
    import numpy as np
    from chimera3d.scene import euler_to_matrix3
    a = A()
    ses = session(c3d, "add cube box 1")
    fake = Script(call("rotate", obj="box", rotation=[30, 45, 60]), {"content": "ok"})
    run = a.run_agent("turn the box", ses, client=fake)
    assert run.steps[0].ok, run.steps[0].message
    assert np.allclose(euler_to_matrix3(ses.scene.objects["box"].rotation), euler_to_matrix3((30, 45, 60)), atol=1e-6)


def test_the_agent_does_not_download_models(c3d):
    a = A()
    ses = session(c3d, "add cube box 1")
    fake = Script(call("c3d", command="models fetch da3"), {"content": "ok"})
    run = a.run_agent("make a 3d model from cat.jpg", ses, client=fake)
    assert not run.steps[0].ok and "not inside the agent (it downloads" in run.steps[0].message
    lines, _ = a.call_to_lines("c3d", {"command": "models list"})
    assert lines == ["models list"]


def test_a_text_block_with_an_unreadable_line_is_not_run():
    a = A()
    assert a.calls_from_text("```\nground rock\ntext \"oops\n```") == []
    assert len(a.calls_from_text("```\nground rock\ncenter rock xy\n```")) == 2


def test_a_timeout_says_so(monkeypatch):
    import urllib.request
    a = A()

    def slow(*args, **kw):
        raise TimeoutError("timed out")

    monkeypatch.setattr(urllib.request, "urlopen", slow)
    with pytest.raises(C3DError, match="did not answer in 7s"):
        a.Ollama("http://127.0.0.1:9", timeout=7).chat({"model": "hydra:1.0", "messages": []})


def test_a_step_that_was_undone_may_run_again_and_the_undo_is_named(c3d):
    """recalc, flip, recalc: the second recalc was refused as 'the scene has not changed since' (it had: the flip
    undid it). Now only a call that changed nothing is refused, and a step that puts the scene back says so."""
    from chimera3d import mesh_utils as mu
    a = A()
    ses = session(c3d, "add sphere vase 1 --segments 32; cut vase z 0.8 below; normals vase flip; fill-holes vase 0")
    lines = ["normals vase recalc", "normals vase flip", "normals vase recalc", "export vase", "export vase",
             "export vase"]
    fake = Script(*[call("c3d", command=ln) for ln in lines], {"content": "ok"})
    # (the request says flip: a flip of the closed, outward vase is not refused then; see test_k36_*)
    run = a.run_agent("The vase normals point inward. Try recalc and flip to fix it.", ses, client=fake)
    assert [s.message.startswith("(repeat") for s in run.steps] == [False, False, False, False, True, True]
    assert run.stop == "repeating itself"
    tool = [m["content"] for m in fake.bodies[-1]["messages"] if m["role"] == "tool"]
    assert "note: this put the scene back to how it was before 'normals vase flip'" in tool[2]
    m = ses.scene.objects["vase"].data
    assert mu.signed_volume(m.positions, m.faces) > 0


def test_the_agent_finds_ollama_through_ollama_host(c3d, ollama, monkeypatch):
    a = A()
    assert a.ollama_url("fx2.local") == "http://fx2.local:11434"
    assert a.ollama_url("0.0.0.0:11434") == "http://0.0.0.0:11434"
    assert a.ollama_url("https://box.example.com/") == "https://box.example.com"
    good, _ = c3d("add cube box 1")
    monkeypatch.setenv("OLLAMA_HOST", ollama.replace("http://", ""))       # as Ollama's own command line reads it
    good, out = c3d('agent "paint the box red"')
    assert good, out[-1]["message"]
    assert "answer: The box is red." in out[-1]["message"]


def test_a_recipe_the_request_names_is_pointed_out(c3d):
    a = A()
    assert a.recipe_hints("Get statue.glb ready for Mixxer.") == ["mixxer-ready"]
    assert a.recipe_hints("Turn the photo photo.png into 3D files for Mixxer.") == ["photo-to-mixxer"]
    assert a.recipe_hints("Export the rock for Mixxer.") == [] and a.recipe_hints("make it low poly") == []
    p = a.system_prompt(session(c3d, "add cube box 1"), "Get statue.glb ready for Mixxer.")
    assert "The request names a recipe (recipe tool):\nmixxer-ready <file> - clean a model" in p


def test_a_reply_ollama_cannot_read_gets_one_more_chance(c3d):
    """qwen3.5:2b once wrote a tool call Ollama could not parse ('XML syntax error on line 14: unexpected EOF')
    and the run ended after one step."""
    a = A()

    class Flaky(Script):
        def __init__(self, fails, *replies):
            super().__init__(*replies)
            self.fails = list(fails)

        def chat(self, body):
            if self.fails and len(self.bodies) in self.fails[0][0]:
                self.bodies.append(json.loads(json.dumps(body)))
                raise C3DError(self.fails.pop(0)[1])
            return super().chat(body)

    ses = session(c3d, "add cube box 1")
    bad = "Ollama said: XML syntax error on line 14: unexpected EOF"
    fake = Flaky([((1,), bad)], call("color", obj="box", color="red"), {"content": "(never read: this turn fails)"},
                 call("scale", obj="box", factor=2), {"content": "Done."})
    run = a.run_agent("paint the box red and make it twice as big", ses, client=fake)
    assert run.stop == "answered" and [s.line for s in run.steps] == ["color box red", "scale box 2"]
    assert "could not be read" in fake.bodies[2]["messages"][-1]["content"]
    fake = Flaky([((1,), bad), ((2,), bad)], call("color", obj="box", color="red"), {"content": "x"})
    run = a.run_agent("paint the box red", session(c3d), client=fake)
    assert run.stop.startswith("model error: Ollama said: XML syntax error")     # (only once)
    fake = Flaky([((0,), "cannot reach Ollama at http://127.0.0.1:9 (refused)")], {"content": "x"})
    with pytest.raises(C3DError, match="cannot reach Ollama"):                    # (no retry for these)
        a.run_agent("paint the box red", session(c3d), client=fake)


# ---------------------------------------------------------------- phase 3 fixes

def test_k36_agent_help_shows_one_host_default():
    A()
    from chimera3d import registry as R
    cmd = R.COMMANDS["agent"]
    assert "[--host URL]" in cmd.usage()
    host = next(x for x in cmd.args if x.name == "host")
    assert host.default is None and "$OLLAMA_HOST, else http://localhost:11434" in host.help


def _no_network(monkeypatch):
    import socket

    def blocked(*args, **kw):
        raise RuntimeError("NETWORK BLOCKED")
    monkeypatch.setattr(socket, "create_connection", blocked)
    monkeypatch.setattr(socket.socket, "connect", blocked)


@pytest.mark.parametrize("line", ["models fetch da3", "models download da3", "models get da3", "models pull moge",
                                  "models install", "models action=fetch", "models --action=fetch da3",
                                  "models --action fetch", "models fetsh da3", "models FETCH", "models da3"])
def test_no_spelling_of_models_fetch_runs_in_the_agent(c3d, monkeypatch, line):
    """Only 'models fetch' was refused; download/get/pull/install, key=value forms and typos all parse to fetch
    (the models Arg has synonyms and fuzzy choices) and started a 105 MB download from inside the agent."""
    a = A()
    _no_network(monkeypatch)
    ses = session(c3d, "add cube box 1")
    fake = Script(call("c3d", command=line), {"content": "ok"})
    run = a.run_agent("make a 3d model from cat.jpg", ses, client=fake)
    assert not run.steps[0].ok and "not inside the agent" in run.steps[0].message, run.steps[0].message
    assert "NETWORK" not in run.steps[0].message


def test_models_fetch_is_refused_in_every_call_shape_and_inside_a_recipe(c3d, monkeypatch, tmp_path):
    a = A()
    _no_network(monkeypatch)
    ses = session(c3d, "add cube box 1")
    fake = Script(call("models", action="download"), {"content": "```\nmodels get da3\n```"},
                  {"content": "never read"})
    run = a.run_agent("get the depth model", ses, client=fake)
    assert [s.ok for s in run.steps] == [False, False] and run.stop == "the same error twice"
    assert all("not inside the agent" in s.message for s in run.steps)
    fake = Script(call("c3d", command="models list"), {"content": "ok"})
    run = a.run_agent("which depth models are here?", ses, client=fake)
    assert run.steps[0].ok, run.steps[0].message
    rdir = tmp_path / "my_recipes"
    rdir.mkdir()
    (rdir / "getmodel.c3d").write_text("# getmodel: fetches a depth model\n# example: recipe getmodel\n"
                                       "models download da3\n")
    monkeypatch.setenv("CHIMERA3D_RECIPES", str(rdir))
    fake = Script({"calls": [("recipe", {"name": "getmodel", "input": ""})]}, {"content": "ok"})
    run = a.run_agent("get the depth model", session(c3d), client=fake)
    assert not run.steps[0].ok and "not inside the agent" in run.steps[0].message
    assert getattr(ses, "agent_guard", None) is None                   # (the guard goes with the run)
    ok_, out = c3d("recipe getmodel")                                   # (outside the agent the recipe is the user's)
    assert "not inside the agent" not in out[-1]["message"]


def test_ollama_protocol_errors_and_deep_json_are_one_line(monkeypatch, c3d):
    """http.client errors (IncompleteRead, BadStatusLine, LineTooLong) and JSON nested past the recursion limit
    escaped as internal errors, which roll back the whole agent run."""
    import http.client
    import urllib.request
    a = A()

    class Resp:
        def __init__(self, exc):
            self.exc = exc

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            raise self.exc

    for exc in (http.client.IncompleteRead(b'{"message": {"con', 500), http.client.BadStatusLine("x"),
                http.client.LineTooLong("header line")):
        monkeypatch.setattr(urllib.request, "urlopen", lambda *args, _e=exc, **kw: Resp(_e))
        with pytest.raises(C3DError, match="cut off or broken"):
            a.Ollama("http://127.0.0.1:9").chat({"model": "hydra:1.0", "messages": []})
        with pytest.raises(C3DError, match="cannot reach Ollama"):
            a.Ollama("http://127.0.0.1:9").models()
        a.Ollama("http://127.0.0.1:9").unload("hydra:1.0")                 # (quiet)
    deep = "[" * 100000 + "]" * 100000
    assert a.calls_from_text(deep) == [] and a._args_dict(deep)[0] == {"_text": deep}
    assert a.calls_from_text("<tool_call>{" + '"a":' * 50000 + "1" + "}" * 50000 + "</tool_call>") == []
    ses = session(c3d, "add cube box 1")
    run = a.run_agent("paint the box red", ses, client=Raw({"message": {"content": deep}}), check_model=False)
    assert run.stop == "answered" and not run.steps


def test_one_light_and_stray_points_point_at_their_commands():
    """'Add a warm key light' offered no light tool (the model painted the rock orange or cycled light rigs);
    'remove the stray points' pointed at delete, not denoise."""
    a = A()
    r = "Add a warm key light from the left."
    assert a.request_hints(r)[:1] == ["light"] and "light" in [n for n, _ in a.tool_specs(r)]
    assert "light" in [t["function"]["name"] for t in a.build_tools(r)]
    r = "Remove the stray floating points from the point cloud."
    assert a.request_hints(r)[:1] == ["denoise"] and "delete" not in a.request_hints(r)
    assert "denoise" in [n for n, _ in a.tool_specs(r)]
    assert "light" not in a.request_hints("Paint the box a light blue.")
    assert "light" not in a.request_hints("Add club lights and a camera move.")
    assert "denoise" not in a.request_hints("The rock is floating; put it on the floor.")
    assert a.request_hints("Delete the rock.") == ["delete"]


def test_a_fast_request_hears_that_a_calm_move_is_calm(c3d):
    """Both models ran 'cammove orbit' (a calm move) for 'a fast camera move'."""
    a = A()
    tools = {t["function"]["name"]: t for t in a.build_tools("Add a fast camera move for a 140 bpm track, 16 bars.")}
    desc = tools["cammove"]["function"]["parameters"]["properties"]["preset"]["description"]
    assert "orbit, push-in, crane-up, flyby or idle are calm moves; slingshot" in desc and "fast ones" in desc
    ses = session(c3d, "add cube box 1")
    fake = Script(call("cammove", preset="orbit", bpm=140, bars=16), call("cammove", preset="slingshot", bpm=140,
                                                                          bars=16), {"content": "ok"})
    run = a.run_agent("Add a fast camera move for a 140 bpm track, 16 bars.", ses, client=fake)
    tool = [m["content"] for m in fake.bodies[-1]["messages"] if m["role"] == "tool"]
    assert "note: orbit is a calm move, and the request asks for a fast one. fast moves: slingshot" in tool[0]
    assert "calm move" not in tool[1] and run.steps[1].ok
    fake = Script(call("cammove", preset="slingshot", seconds=10), {"content": "ok"})
    a.run_agent("Add a slow camera move", session(c3d, "camclear all"), client=fake)
    tool = [m["content"] for m in fake.bodies[-1]["messages"] if m["role"] == "tool"]
    assert "slingshot is a fast move, and the request asks for a calm one" in tool[0]


def test_the_same_command_on_one_object_a_fourth_time_does_not_run(c3d):
    """qwen3.5:2b turned a logo 11 times to the step limit, tried 7 light rigs and denoised 10 times: the third
    change by one command to one object gets a note, a fourth does not run, and the run stops on the next."""
    a = A()
    ses = session(c3d, "text DROP --name logo; rotate logo z 90")
    fake = Script(*[call("rotate", obj="logo", axis=ax, degrees=d) for ax, d in
                    (("z", -90), ("x", 90), ("y", 90), ("z", 45), ("x", 30))], {"content": "never read"})
    run = a.run_agent("The logo is turned sideways; make it face the camera.", ses, client=fake)
    assert [s.message.startswith("(not run") for s in run.steps] == [False, False, False, True, True]
    assert run.stop == "repeating itself"
    tool = [m["content"] for m in fake.bodies[4]["messages"] if m["role"] == "tool"]
    assert "rotate has now changed logo 3 times in this request; another rotate on it will not run" in tool[2]
    assert tool[3].startswith("not run: rotate already changed logo 3 times in this request")
    fake = Script(*[call("lights", preset=p) for p in ("rim", "soft", "club", "neon")], {"content": "Done."})
    run = a.run_agent("Make the lighting moody.", session(c3d), client=fake)
    assert [s.message.startswith("(not run") for s in run.steps] == [False, False, False, True]
    assert run.stop == "answered"
    ses = session(c3d, "new; add cube a 1; add cube b 1 --at 3,0,0; add cube c 1 --at 6,0,0")
    fake = Script(*[call("c3d", command=f"duplicate a a{i}") for i in range(5)], {"content": "ok"})
    run = a.run_agent("make 5 copies of a", ses, client=fake)                     # (making new things counts not)
    assert all(s.ok and not s.message.startswith("(not run") for s in run.steps) and len(run.steps) == 5


def test_the_answer_leaves_out_hint_text_the_model_copied(c3d):
    a = A()
    ses = session(c3d, "add cube box 1")
    echo = ("The box is red. Done so far: color box red. Request: paint the box red If all of it is done, answer "
            "now in one sentence; call a tool only for a part not done yet.")
    fake = Script(call("color", obj="box", color="red"), {"content": echo})
    run = a.run_agent("paint the box red", ses, client=fake)
    assert run.answer == "The box is red." and run.stop == "answered"
    assert a.clean_answer("Done so far: color box red. Request: paint the") == ""
    assert a.clean_answer("All done: the box is red and 2 m tall.") == "All done: the box is red and 2 m tall."


def test_k36_an_unasked_resize_does_not_run(c3d):
    """qwen3.5:2b stood a Y-up statue upright with upaxis, then ran fit after fit nobody asked for (2 m -> 1 m)."""
    a = A()
    assert not a.asks_for_size("The statue came from a Y-up program and now lies on its back. Stand it upright.")
    assert not a.asks_for_size("The vase mesh has a hole at the top and its normals point inward. Fix it.")
    for r in ("Make it 2 metres tall.", "Make the rock 50 cm wide.", "Make the vase half as big.", "make it 3x",
              "Import boulder.glb and make it 3 metres long.", "make the logo bigger", "resize it to 1.8m"):
        assert a.asks_for_size(r), r
    ses = session(c3d, "add cone statue --radius 0.4 --height 2; rotate statue x -90; apply statue")
    fake = Script(call("upaxis", obj="statue", axis="y"), call("fit", obj="statue", size=1, axis="longest"),
                  call("fit", obj="statue", size=1, axis="height"), {"content": "never read"})
    run = a.run_agent("The statue came from a Y-up program and now lies on its back. Stand it upright.", ses,
                      client=fake)
    assert run.steps[0].ok and [s.message.startswith("(not run") for s in run.steps] == [False, True, True]
    assert run.stop == "repeating itself"
    lo, hi = ses.scene.bounds(ses.scene.objects["statue"])
    assert abs((hi - lo)[2] - 2.0) < 1e-3
    fake = Script(call("fit", obj="statue", size=1, axis="height"), {"content": "ok"})
    run = a.run_agent("Make the statue 1 metre tall.", ses, client=fake)
    assert run.steps[0].ok and not run.steps[0].message.startswith("(not run")


def test_k36_a_flip_that_turns_a_closed_mesh_inside_out_does_not_run(c3d):
    """qwen3.5:2b fixed the vase (normals recalc: outward), then cycled flip / smooth / flat / recalc and ended
    inside out."""
    from chimera3d import mesh_utils as mu
    a = A()
    ses = session(c3d, "add sphere vase 1 --segments 32; cut vase z 0.8 below; normals vase flip")
    lines = ["fill-holes vase 0", "normals vase recalc", "normals vase flip", "normals vase flat",
             "normals vase flip"]
    fake = Script(*[call("c3d", command=ln) for ln in lines], {"content": "never read"})
    run = a.run_agent("The vase mesh has a hole at the top and its normals point inward. Fix it.", ses, client=fake)
    assert [s.message.startswith("(not run") for s in run.steps] == [False, False, True, False, True]
    assert "is closed and its faces point outward" in run.steps[2].message and run.stop == "repeating itself"
    m = ses.scene.objects["vase"].data
    assert mu.signed_volume(m.positions, m.faces) > 0
    ses = session(c3d, "add sphere ball 1")                         # the request says flip: it runs
    fake = Script(call("c3d", command="normals ball flip"), {"content": "ok"})
    run = a.run_agent("Flip the normals of the ball.", ses, client=fake)
    assert run.steps[0].ok and not run.steps[0].message.startswith("(not run")


def test_a_recipe_keeps_the_size_this_run_set(c3d, _isolated_data):
    """hydra:1.0 ran 'fit test_photo 2 height', 'decimate test_photo 0.5', then 'recipe mixxer-ready size=2' for
    'export the smallest file for mixxer': the recipe fits the longest side, so the wide mesh came out 1.02 m
    tall while the answer said 2 m."""
    a = A()
    ses = session(c3d, "add sphere slab 1 --segments 48; scale slab 4,1,1; apply slab")
    req = "make it 2 metres tall, cut the triangles in half, export the smallest file for mixxer"
    fake = Script(call("fit", obj="slab", size=2, axis="height"), call("decimate", obj="slab", amount=0.5),
                  {"calls": [("recipe", {"name": "mixxer-ready", "input": "", "options": "size=2"})]},
                  {"content": "Done."})
    run = a.run_agent(req, ses, client=fake)
    assert all(s.ok for s in run.steps) and run.steps[2].line == "recipe mixxer-ready file=slab size=8"
    tool = [m["content"] for m in fake.bodies[-1]["messages"] if m["role"] == "tool"]
    assert "kept slab's size from 'fit slab 2 height': size=8" in tool[2]
    lo, hi = ses.scene.bounds(ses.scene.objects["slab"])
    assert abs((hi - lo)[2] - 2.0) < 1e-3 and abs((hi - lo)[0] - 8.0) < 1e-3
    from chimera3d import io as c3dio
    glb = os.path.join(str(_isolated_data), "out", "slab__mesh.glb")
    m = c3dio.load_file(glb)
    lo, hi = m.bounds(next(iter(m.objects.values())))
    assert abs((hi - lo)[2] - 2.0) < 1e-3
    fake = Script({"calls": [("recipe", {"name": "mixxer-ready", "input": "slab", "options": "size=3"})]},
                  {"content": "ok"})                                       # nothing sized in this run: as asked
    run = a.run_agent("get the slab ready for mixxer at 3 m", session(c3d, "new; add cube slab 1"), client=fake)
    assert run.steps[0].line == "recipe mixxer-ready slab size=3"


def test_a_fit_to_the_requests_number_takes_the_requests_axis(c3d):
    """qwen3.5:2b ran 'fit slab 2 longest' for 'make the slab 2 metres tall': a wide slab came out 0.5 m tall."""
    a = A()
    ses = session(c3d, "add sphere slab 1 --segments 24; scale slab 4,1,1; apply slab")
    req = "Make the slab 2 metres tall, cut its triangles in half and export the smallest file for Mixxer."
    fake = Script(call("fit", obj="slab", size=2, axis="longest"), {"content": "ok"})
    run = a.run_agent(req, ses, client=fake)
    assert run.steps[0].line == "fit slab 2 height" and run.steps[0].ok
    tool = [m["content"] for m in fake.bodies[-1]["messages"] if m["role"] == "tool"]
    assert "read as height: the request says 2 m tall" in tool[0]
    lo, hi = ses.scene.bounds(ses.scene.objects["slab"])
    assert abs((hi - lo)[2] - 2.0) < 1e-3
    assert a.fit_axis("fit slab 3 longest", ses, req) is None                    # another number: as given
    assert a.fit_axis("fit slab 2 height", ses, req) is None
    assert a.fit_axis("fit slab 2", ses, "Make the rock 50 cm wide and the slab 2 m tall.") is None   # two sizes
    assert a.fit_axis("fit slab 0.5", ses, "Make it 50 cm wide.")[0] == "fit slab 0.5 width"
    assert a.fit_axis("fit slab 2 x", ses, "Make it 2 m long.") is None
    fake = Script(call("scale", obj="slab", factor=0.5), {"content": "ok"})      # a scale: a fact, not a change
    a.run_agent("Make the slab 2 metres tall.", ses, client=fake)
    tool = [m["content"] for m in fake.bodies[-1]["messages"] if m["role"] == "tool"]
    assert "slab is 1.00 m tall now" in tool[0] and "asks for 2 m tall: fit slab 2 height" in tool[0]


def test_k36_upaxis_turns_an_object_once_per_request(c3d):
    """qwen3.5:2b ran 'upaxis statue y' / 'upaxis statue z' by turns: each y turns the statue again from where it
    is, so the statue it had stood up ended lying again."""
    a = A()
    ses = session(c3d, "add cone statue --radius 0.4 --height 2; rotate statue x -90; apply statue")
    fake = Script(*[call("upaxis", obj="statue", axis=ax) for ax in ("y", "z", "y", "z")], {"content": "never"})
    run = a.run_agent("The statue came from a Y-up program and now lies on its back. Stand it upright.", ses,
                      client=fake)
    assert [s.message.startswith("(not run") for s in run.steps] == [False, True, True]
    assert "upaxis already changed statue once in this request" in run.steps[1].message
    assert run.stop == "repeating itself"
    lo, hi = ses.scene.bounds(ses.scene.objects["statue"])
    d = hi - lo
    assert abs(d[2] - 2.0) < 1e-3 and d[2] > d[0] and d[2] > d[1]
    ses = session(c3d, "new; add cone statue --radius 0.4 --height 2; rotate statue x 90; apply statue")
    fake = Script(call("upaxis", obj="statue", axis="y"), call("upaxis", obj="statue", axis="-z"), {"content": "ok"})
    run = a.run_agent("The statue lies on its face. Stand it upright.", ses, client=fake)
    assert [s.ok and not s.message.startswith("(not run") for s in run.steps] == [True, True]   # (upside down: -z)


# ---------------------------------------------------------------- the sweep (recheck-small-models)

def test_face_words_point_at_face_and_lying_words_at_upaxis(c3d):
    """r31: 'The logo is turned sideways; make it face the camera.' gave hydra:1.0 no face tool or hint; r30:
    'lying on its face' now names the upaxis line that stands it up (both models ran 'upaxis statue y', which
    stood the statue on its head)."""
    a = A()
    assert a.request_hints("The logo is turned sideways; make it face the camera.")[:1] == ["face"]
    assert "face" in [n for n, _ in a.tool_specs("The logo is turned sideways; make it face the camera.")]
    assert "face" not in a.request_hints("statue.obj came in lying on its face. Stand it upright.")
    assert a.pose_hints("statue.obj came in lying on its face. Stand it upright.", "statue") == [
        "lying on its face (front down): upaxis statue -y stands it up facing the camera (upaxis statue y would "
        "stand it on its head)"]
    assert a.pose_hints("It lies on its back.", "statue") == ["lying on its back (front up): upaxis statue y stands it up"]
    assert a.pose_hints("Make it red.") == []
    ses = session(c3d, "add cone statue --radius 0.4 --height 2; rotate statue x 90; apply statue")
    prompt = a.system_prompt(ses, "statue.obj came in lying on its face. Stand it upright.")
    assert "How to stand it up:\nlying on its face (front down): upaxis statue -y" in prompt


def test_the_upaxis_refusal_names_the_fix_it_still_allows(c3d):
    a = A()
    ses = session(c3d, "add cone statue --radius 0.4 --height 2; rotate statue x 90; apply statue")
    fake = Script(call("upaxis", obj="statue", axis="y"), call("upaxis", obj="statue", axis="x"),
                  call("upaxis", obj="statue", axis="-z"), {"content": "It stands upright now."})
    run = a.run_agent("The statue lies down. Stand it upright.", ses, client=fake)
    refusal = [m["content"] for m in fake.bodies[2]["messages"] if m["role"] == "tool"][-1]
    assert "If it stands on its head now: upaxis statue -z (that one runs)" in refusal
    assert [s.ok and not s.message.startswith("(not run") for s in run.steps] == [True, False, True]
    assert "looks upside down" in run.steps[0].message          # (the cone stood on its point after 'y')
    lo, hi = ses.scene.bounds(ses.scene.objects["statue"])
    from chimera3d.ops.transform import stands_upright
    assert stands_upright(ses.scene, [ses.scene.objects["statue"]]) is True


def test_a_request_for_mixxer_gets_its_file(c3d):
    """r25: both models made the points and answered without the Mixxer file the request names. A fact after each
    change says it is missing (with the line), and an answer before it gets one reminder."""
    a = A()
    ses = session(c3d, "add sphere rock 1")
    fake = Script(call("color", obj="rock", color="red"), {"content": "The rock is red for Mixxer."},
                  call("export", obj="rock", target="mixxer"), {"content": "Done: rock__mesh.glb."})
    run = a.run_agent("Make the rock red for Mixxer.", ses, client=fake)
    first = [m["content"] for m in fake.bodies[1]["messages"] if m["role"] == "tool"][0]
    assert "no Mixxer file yet, and the request asks for Mixxer: export rock mixxer (writes rock__mesh.glb)" in first
    nudge = fake.bodies[2]["messages"][-1]
    assert nudge["role"] == "user" and "Not done yet" in nudge["content"] and "export rock mixxer" in nudge["content"]
    assert run.stop == "answered" and [s.line for s in run.steps] == ["color rock red",
                                                                     "export --target mixxer --obj rock"]
    assert run.answer.startswith("Done")
    fake = Script({"content": "It is ready."})                     # nothing ran: no reminder
    run = a.run_agent("Is the rock ready for Mixxer?", session(c3d), client=fake)
    assert run.answer == "It is ready." and len(fake.bodies) == 1


def test_a_picture_and_its_kind_point_at_the_photo_recipe():
    a = A()
    assert a.recipe_hints("Turn cat.png into a point cloud for Mixxer.") == ["photo-points"]
    assert a.recipe_hints("Make gaussian splats from photo.jpg") == ["photo-splats"]
    assert a.recipe_hints("Turn cat.png into something for Mixxer.") == ["photo-to-mixxer"]
    assert a.recipe_hints("Turn the photo photo.png into 3D files for Mixxer.") == ["photo-to-mixxer"]
    assert a.recipe_hints("Make the rock a point cloud") == []


def test_lying_on_its_face_reads_upaxis_y_as_minus_y_and_an_unrun_line_is_asked_for(c3d):
    """r30: both models ran 'upaxis statue y' on 'came in lying on its face', which stood it on its head, and
    hydra:1.0 then answered with 'upaxis statue -z' without running it."""
    a = A()
    ses = session(c3d, "add cone statue --radius 0.4 --height 2; rotate statue x 90; apply statue")
    fake = Script(call("upaxis", obj="statue", axis="y"), {"content": "It stands upright now."})
    run = a.run_agent("statue.obj came in lying on its face. Stand it upright.", ses, client=fake)
    assert [s.line for s in run.steps] == ["upaxis statue -y"]
    tool = [m["content"] for m in fake.bodies[1]["messages"] if m["role"] == "tool"][0]
    assert "read as -y: the request says it lies on its face" in tool
    from chimera3d.ops.transform import stands_upright
    assert stands_upright(ses.scene, [ses.scene.objects["statue"]]) is True
    assert a.upaxis_pose("upaxis statue -y", ses, "It lies on its back.") == (
        "upaxis statue y", "read as y: the request says it lies on its back")
    assert a.upaxis_pose("upaxis statue y", ses, "Stand it upright.") is None
    # an answer that names a line a result offered but no step ran gets one question
    ses = session(c3d, "new; add cone statue --radius 0.4 --height 2; rotate statue x -90; rotate statue x 180; "
                       "apply statue")
    fake = Script(call("upaxis", obj="statue", axis="y"), {"content": "upaxis statue -z (now upright). Done."},
                  call("upaxis", obj="statue", axis="-z"), {"content": "It stands upright now."})
    run = a.run_agent("The statue lies down. Stand it upright.", ses, client=fake)
    ask = fake.bodies[2]["messages"][-1]["content"]
    assert ask == ("Your answer names 'upaxis statue -z', which has not run. If it is needed, call it now; else "
                   "answer again without it.")
    assert [s.line for s in run.steps] == ["upaxis statue y", "upaxis statue -z"] and run.answer.startswith("It stands")


def test_upaxis_z_after_an_upside_down_result_is_the_offered_flip_and_a_repeated_claim_runs(c3d):
    """qwen3.5:2b sent 'upaxis statue z' (z alone changes nothing) after the result said the statue looks upside
    down: that is the offered 'upaxis statue -z'. hydra:1.0 named 'upaxis statue -z' in its answer twice without
    calling it: after one question the line runs, so the transcript holds what the answer says."""
    from chimera3d.ops.transform import stands_upright
    a = A()
    setup = "add cone statue --radius 0.4 --height 2; rotate statue x 90; apply statue"
    ses = session(c3d, setup)
    fake = Script(call("upaxis", obj="statue", axis="y"), call("upaxis", obj="statue", axis="z"), {"content": "ok"})
    run = a.run_agent("The statue lies down. Stand it upright.", ses, client=fake)
    assert [s.line for s in run.steps] == ["upaxis statue y", "upaxis statue -z"]
    assert stands_upright(ses.scene, [ses.scene.objects["statue"]]) is True
    ses = session(c3d, "new; " + setup)
    fake = Script(call("upaxis", obj="statue", axis="y"), {"content": "upaxis statue -z"},
                  {"content": "upaxis statue -z (now upright)."}, {"content": "It stands upright now."})
    run = a.run_agent("The statue lies down. Stand it upright.", ses, client=fake)
    assert [s.line for s in run.steps] == ["upaxis statue y", "upaxis statue -z"] and run.steps[1].via_text
    # (since S11 a reply of nothing but a whole command line runs at once, so the next reply is the answer)
    assert run.answer == "upaxis statue -z (now upright)." and stands_upright(ses.scene, [ses.scene.objects["statue"]])
    # a line named inside prose is still asked about first, then run when named again
    ses = session(c3d, "new; " + setup)
    fake = Script(call("upaxis", obj="statue", axis="y"), {"content": "Next: upaxis statue -z (now upright)."},
                  {"content": "upaxis statue -z (now upright)."}, {"content": "It stands upright now."})
    run = a.run_agent("The statue lies down. Stand it upright.", ses, client=fake)
    assert [s.line for s in run.steps] == ["upaxis statue y", "upaxis statue -z"] and run.steps[1].via_text
    assert run.answer == "It stands upright now." and stands_upright(ses.scene, [ses.scene.objects["statue"]])


def test_the_recipe_tool_leaves_expert_options_out():
    """draco=no|yes is for people: listed in the recipe tool it changed the tool bytes and the models copied it."""
    a = A()
    desc = a.recipe_tool()["function"]["description"]
    assert "draco" not in desc and "splat=spz|ply" in desc


def test_request_notes_for_where_models_went_wrong(tmp_path):
    from chimera3d.cli import Session, run_lines
    ag = A()
    sp = str(tmp_path / "s.c3d")
    run_lines(["add sphere rock 1"], sp)
    ses = Session(sp)
    n = ag.request_notes("Three spheres with radii 0.5, 0.35 and 0.25, each resting on the one below.", ses)
    assert any("--radius" in x for x in n) and any("--onto" in x for x in n)
    n = ag.request_notes("Remove the floating bits around the rock.", ses)
    assert any("clean <obj> --bits" in x for x in n)
    assert "clean" in ag.request_hints("Remove the floating bits around the rock.")
    assert "delete" not in ag.request_hints("Remove the floating bits around the rock.")
    assert not any("--bits" in x for x in ag.request_notes("Remove the stray floating points.", ses))   # points
    assert ag.request_notes("Paint the rock red.", ses) == []
    assert not any("rigged" in x for x in ag.request_notes("Keep its skeleton.", ses))   # nothing rigged here
    sc = ses.scene
    sc.objects["rock"].meta["rig"] = {"bones": 65, "animations": 20}             # (keyless: static on import)
    n = ag.request_notes("Make it lighter, keeping its skeleton and all its animations.", ses)
    assert ("rock came from a rigged file whose skeleton (65 bones) and 20 animations Chimera3D could not keep, so it "
            "is a static mesh and there is nothing to remove. If the request asks to keep them, do the rest and say "
            "so in your answer.") in n
    sc.objects["rock"].meta["rig"] = {"bones": "many", "animations": [20]}       # (a hand-edited scene: no error)
    n = ag.request_notes("Keep its skeleton.", ses)
    assert any("rock came from a rigged file whose skeleton Chimera3D could not keep" in x and "keep it," in x
               for x in n), n
    sc.objects["rock"].meta["rig"] = {"bones": 65, "animations": 20}
    p = ag.system_prompt(ses, "Make it lighter, keeping its skeleton and all its animations.")
    head = "For this request these commands may help:"
    hints = p.split(head, 1)[1].split("\n\n", 1)[0] if head in p else ""
    assert "Notes for this request:" in p and "animate" not in hints        # (its own animations: no preview)


# ---------------------------------------------------------------- bench R5: the agent's part (docs/bench-r5)
# The requests as the bench sent them; each failed run the agent caused is replayed with the model's own lines and
# answers (failed-steps.md), and the loop must now lead to the right line or result.

BENCH = {
    "table": "Build a simple table from boxes: a top 1.2 m long (along x), 0.8 m deep (along y) and 0.05 m thick, "
             "whose upper surface is 0.75 m above the floor, and four legs, each 0.05 m square, going from the floor up "
             "to the top, one at each corner.",
    "snowman": "Build a snowman: three white spheres stacked on the floor, with radii 0.5 m, 0.35 m and 0.25 m from the "
               "bottom up, each one resting on the one below, and an orange cone for a nose sticking out of the front "
               "of the top sphere (the front faces -Y).",
    "fence": "Make a fence: six posts, each 0.1 m square and 1 m tall, standing on the floor in a row along x, 0.5 m "
             "apart centre to centre, and one rail, 0.1 m square, running along the tops of the posts from the first "
             "post to the last.",
    "text": "Make 3D text that says HELLO, with letters 0.4 m tall, standing upright on the floor and facing the front, "
            "in a glowing hot pink material.",
    "stage": "Make a small product stage: a square floor plane 4 m wide at z=0, a red sphere with a radius of 0.3 m "
             "resting on the middle of it, a camera 4 m in front of the sphere (the front is -Y) looking at it, and a "
             "warm-coloured light above the sphere.",
    "ring": "Make a gold ring: a torus about 0.3 m across, standing upright on the floor with its hole facing the front "
            "(-Y), with a shiny gold metal material.",
    "slab-robot": "The robot (object robot) came from a 3D generator, which put it on a big flat floor slab about 3 cm "
                  "thick at the very bottom, much wider than the robot. Remove the slab so only the robot is left, put "
                  "the robot on the floor (z=0) in the middle, and export it as robot_only.glb.",
    "rock-game": "The rock (object rock) is a raw generated model with about 150,000 triangles. Make it game-ready: "
                 "reduce it to at most 5,000 triangles, make it 1.5 m long (its longest side), put it on the floor "
                 "(z=0) in the middle, and export it as rock_game.glb.",
    "tree-bits": "The tree (object tree) came from a 3D generator with small floating bits around it: loose pieces "
                 "that are not attached to the tree. Remove the floating bits, keep the tree itself as it is, and "
                 "export the result as tree_clean.glb.",
    "figure-up": "The figure (object figure) came from a program that is Y-up, so it lies on its back here. Stand it "
                 "upright on the floor (z=0), in the middle, make it 1.8 m tall, and export it as figure_upright.glb.",
    "stairs-fix": "The stone stairs (object stairs) came out of a 3D generator broken: there are holes in the surface "
                  "and the normals point inward, so it renders inside out. Fill the holes, make the normals point "
                  "outward, keep its size, and export it as stairs_fixed.glb.",
    "rig-lowpoly": "The character (object character) is a rigged game character with a skeleton and 20 animations. "
                   "Make a lighter version with at most 10,000 triangles for a mobile game, keeping its skeleton and "
                   "all its animations, and export it as ranger_10k.glb.",
    "rig-static": "The character (object character) is a rigged game character. Turn it into one static mesh with no "
                  "skeleton or animations, standing on the floor (z=0), 1.8 m tall, with at most 15,000 triangles, "
                  "and export it as ranger_static.glb.",
    "rig-short": "The character (object character) is a rigged game character about 1.83 m tall. Make it 1.6 m tall "
                 "for a smaller hero, keeping its skeleton and all 20 of its animations, standing on the floor (z=0), "
                 "and export it as ranger_short.glb.",
    "wagon-scale": "The wagon (object wagon) is too small for the game: the characters are 1.86 m tall and the wagon "
                   "should be 1.5 times as tall as them. Scale it up, keeping its proportions, stand it on the floor "
                   "(z=0) in the middle, and export it as wagon_big.glb.",
    "rifle-turn": "The rifle (object rifle) faces the wrong way for the game: turn it half a turn (180 degrees) about "
                  "the vertical axis so its barrel points the other way. Its grip is at the origin and must stay "
                  "there, so turn it about the origin; keep its size, and export it as rifle_turned.glb.",
    "car-red": "Repaint the car (object car): replace its textures with one plain, glossy red car-paint material (no "
               "textures), keep its shape and size, and export it as car_red.glb.",
    "lantern-crate": "Put the lantern (object lantern) on top of the crate (object crate): standing on the crate's lid, "
                     "centred on it. Leave the crate where it is. Export both together as crate_lantern.glb.",
    "crate-lowpoly": "The crate (object crate) is a textured game prop with 8,000 triangles. Make a lighter version "
                     "with at most 2,000 triangles for a phone game, keeping its size and its texture, and export it "
                     "as crate_low.glb.",
}
BUILDS = ("table", "snowman", "fence", "text", "stage", "ring")


def tools_of(t):
    return {x["function"]["name"]: x["function"] for x in t}


def tool_texts(fake, i=-1):
    return [m["content"] for m in fake.bodies[i]["messages"] if m["role"] == "tool"]


def out_file(data, name):
    return os.path.join(str(data), "out", name)


def size_of(ses, name):
    lo, hi = ses.scene.bounds(ses.scene.objects[name])
    return hi - lo, lo, hi


def glb_json(path):
    """The JSON chunk of a .glb file."""
    import struct
    with open(path, "rb") as fh:
        blob = fh.read()
    n = struct.unpack("<I", blob[12:16])[0]
    return json.loads(blob[20:20 + n])


def poster(tmp_path):
    from PIL import Image
    p = tmp_path / "poster.png"
    Image.new("RGB", (32, 32), (200, 120, 40)).save(p)
    return str(p)


# ---- A1: the files a request names

def test_asked_files_are_the_requests_outputs():
    a = A()
    want = {"slab-robot": "robot_only.glb", "rock-game": "rock_game.glb", "tree-bits": "tree_clean.glb",
            "figure-up": "figure_upright.glb", "stairs-fix": "stairs_fixed.glb", "rig-lowpoly": "ranger_10k.glb",
            "rig-static": "ranger_static.glb", "rig-short": "ranger_short.glb", "wagon-scale": "wagon_big.glb",
            "rifle-turn": "rifle_turned.glb", "car-red": "car_red.glb", "lantern-crate": "crate_lantern.glb",
            "crate-lowpoly": "crate_low.glb"}
    for job, r in BENCH.items():
        assert a.asked_files(r) == ([want[job]] if job in want else []), job
    root = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(root, "agent_tasks.json"), encoding="utf-8") as fh:
        tasks = json.load(fh)["tasks"]
    assert tasks and all(a.asked_files(t["request"]) == [] for t in tasks)
    assert a.asked_files("Import boulder.glb and make it 3 metres long.") == []
    assert a.asked_files("Fix broken.obj and export it as fixed.glb") == ["fixed.glb"]
    assert a.asked_files("Convert rock.obj to rock.glb.") == ["rock.glb"]
    assert a.asked_files("Is rock_game.glb written yet?") == []
    assert a.asked_files("Load rock.glb, make it red and save it as rock.glb") == ["rock.glb"]
    assert a.asked_files("Export the rock to ~/Desktop/rock_red.glb and the tree as tree.ply.") == [
        "rock_red.glb", "tree.ply"]
    assert a.asked_files("Export it as car.fbx") == ["car.fbx"]


def test_files_written_are_read_from_the_steps_files_with_exports_own_names():
    a = A()
    assert a._wrote("car.fbx", "/out/car.glb", "export it as car.fbx")          # (a format export cannot write)
    assert a._wrote("cat.ply", "/out/cat__points.ply", "export it as cat.ply")  # (a Blender export's points part)
    assert a._wrote("Rock.GLB", "/x/rock.glb", "")
    assert a._wrote("rock.glb", "/out/rock__mesh.glb", "Export the rock for Mixxer as rock.glb")
    assert not a._wrote("rock.glb", "/out/rock__mesh.glb", "Export the rock as rock.glb")
    step = a.Step("c3d", {}, "export rock.glb", True, "exported rock: glb 1 KB", files=["/o/rock.glb"])
    assert a.missing_files(["rock.glb"], [step], "export it as rock.glb") == []
    later = a.Step("color", {}, "color rock red", True, "color rock: #e01b24", changed=True)
    cam = a.Step("c3d", {}, "camera --aim rock", True, "camera Camera added", changed=True)
    assert a.missing_files(["rock.glb"], [step, cam], "x") == []               # (no model file holds a camera)
    assert a.missing_files(["rock.glb"], [step, later], "x") == [("rock.glb", "color rock red")]
    assert a.missing_files(["rock.glb"], [a.Step("c3d", {}, "export rock.glb", False, "error: x")], "x") == [
        ("rock.glb", None)]


def test_stairs_fix_answer_without_its_file_is_asked_once_then_the_loop_writes_it(c3d, _isolated_data):
    """hydra:1.0 filled the holes, fixed the normals and answered 'Exporting as stairs_fixed.glb is the next step,
    but that is not requested here.' One ask names the file and the line; the same answer again has the loop run
    the export, and the answer says so."""
    a = A()
    ses = session(c3d, "add sphere stairs 1 --segments 32; cut stairs z 0.8 below; normals stairs flip")
    said = ("The stone stairs (object stairs) have been fixed: holes filled, normals now point outward, and the size "
            "is unchanged. Exporting as stairs_fixed.glb is the next step, but that is not requested here.")
    fake = Script(call("c3d", command="fill-holes stairs 0"), call("c3d", command="normals stairs recalc"),
                  {"content": said}, {"content": said}, {"content": "never read"})
    run = a.run_agent(BENCH["stairs-fix"], ses, client=fake)
    assert "- The request names the file to write: stairs_fixed.glb. As the last step: export stairs_fixed.glb" in \
        fake.bodies[0]["messages"][0]["content"]
    assert fake.bodies[3]["messages"][-1] == {"role": "user", "content": (
        "Not done yet: the request asks for stairs_fixed.glb, and it is not written yet. Call: export "
        "stairs_fixed.glb.")}
    assert len(fake.bodies) == 4 and run.stop == "answered"
    last = run.steps[-1]
    assert last.line == "export stairs_fixed.glb" and last.auto and not last.via_text and last.ok
    assert os.path.isfile(out_file(_isolated_data, "stairs_fixed.glb")) and run.missing == []
    assert run.answer.endswith("Also written: stairs_fixed.glb, the file the request names (export stairs_fixed.glb).")
    assert " 3. export stairs_fixed.glb (run for the request) -> exported stairs: glb" in run.transcript()


def test_the_answers_without_the_named_file_from_bench_r5_now_write_it(c3d, _isolated_data, tmp_path):
    """rifle-turn, rig-short and crate-lowpoly (hydra:1.0): the work, then 'ready for export as ...' / 'will be
    exported as ...' and no file. Each ends with the file written."""
    a = A()
    import rigkit
    rigkit.rigged_glb(tmp_path / "ranger.glb")
    img = poster(tmp_path)
    jobs = [
        ("rifle-turn", "add cube rifle 0.24,0.9,0.18; move rifle -0.087,-0.17,-0.017; apply rifle",
         [call("rotate", obj="rifle", axis="z", degrees=180)],
         "The rifle has been rotated 180° about the vertical axis, keeping its grip at the origin and its size "
         "unchanged. It is now ready for export as rifle_turned.glb.", "rifle_turned.glb"),
        # (rigkit's character is 1.8 m tall, the bench's 1.83 m: hydra's 0.87 made that one 1.59 m; on this one 0.89
        # does, and 0.87 would leave it 1.57 m, whose size the loop asks about first: AG1)
        ("rig-short", f"import {tmp_path / 'ranger.glb'} character",
         [call("scale", obj="character", factor=0.89), call("c3d", command="ground character")],
         "The character is now 1.6 m tall and standing on the floor, and will be exported as ranger_short.glb.",
         "ranger_short.glb"),
        ("crate-lowpoly", f"add sphere crate 0.64 --segments 64; texture crate {img}",
         [call("decimate", obj="crate", amount=2000)],
         "The crate has been reduced to 2,000 triangles while keeping its size and texture, and will be exported "
         "as crate_low.glb.", "crate_low.glb"),
    ]
    for job, setup, calls, said, name in jobs:
        ses = session(c3d, "new; " + setup)
        fake = Script(*calls, {"content": said}, {"content": said})
        run = a.run_agent(BENCH[job], ses, client=fake)
        ask = fake.bodies[len(calls) + 1]["messages"][-1]["content"]
        assert ask.startswith(f"Not done yet: the request asks for {name}, and it is not written yet. Call: export "
                              f"{name}"), (job, ask)
        assert run.steps[-1].auto and run.steps[-1].line == f"export {name}" and run.steps[-1].ok, job
        assert os.path.isfile(out_file(_isolated_data, name)) and run.missing == [], job
    ses = session(c3d, "new; " + jobs[0][1])          # (the rifle turned about its grip: the default pivot)
    a.run_agent(BENCH["rifle-turn"], ses, client=Script(call("rotate", obj="rifle", axis="z", degrees=180),
                                                        call("export", obj="rifle", file="rifle_turned.glb"),
                                                        {"content": "Done."}))
    d, lo, hi = size_of(ses, "rifle")
    assert abs(lo[0] + 0.033) < 1e-3 and abs(hi[1] - 0.62) < 1e-3                  # the grip stayed at 0,0,0
    doc = glb_json(out_file(_isolated_data, "ranger_short.glb"))
    assert doc.get("skins") and len(doc.get("animations", [])) == 2                # (README 3: the rig is kept)


def test_a_file_written_under_another_name_or_before_a_change_is_asked_for(c3d, _isolated_data):
    """hydra wrote 'export crate_low.glb mixxer' (crate_low__mesh.glb) for a request that says nothing of Mixxer; a
    file written before a later change is out of date."""
    a = A()
    ses = session(c3d, "add sphere crate 0.64 --segments 32")
    fake = Script(call("c3d", command="decimate crate 500"), call("c3d", command="export crate_low.glb mixxer"),
                  {"content": "Done."}, call("export", file="crate_low.glb", obj="crate"), {"content": "Done now."})
    run = a.run_agent(BENCH["crate-lowpoly"], ses, client=fake)
    assert fake.bodies[3]["messages"][-1]["content"] == (
        "Not done yet: the request asks for crate_low.glb, and it is not written yet (this run wrote "
        "crate_low__mesh.glb). Call: export crate_low.glb.")
    assert run.stop == "answered" and run.answer == "Done now." and run.missing == []
    ses = session(c3d, "new; add sphere rock 1")
    fake = Script(call("c3d", command="export rock_game.glb"), call("c3d", command="ground rock"),
                  call("color", obj="rock", color="red"), {"content": "Done."}, {"content": "Done."})
    run = a.run_agent("Make the rock red and export it as rock_game.glb.", ses, client=fake)
    assert fake.bodies[4]["messages"][-1]["content"] == (
        "Not done yet: the request asks for rock_game.glb, and it was written before 'color rock red' changed the "
        "scene. Call: export rock_game.glb.")
    assert [s.line for s in run.steps][-1] == "export rock_game.glb" and run.steps[-1].auto and run.missing == []


def test_the_loops_export_takes_the_objects_the_request_names_else_everything(c3d, _isolated_data):
    a = A()
    ses = session(c3d, "add sphere rock 1; add cube box 1 --at 3,0,0")
    fake = Script(call("color", obj="rock", color="red"), {"content": "The rock is red."}, {"content": "Done."})
    run = a.run_agent("Make the rock red and export it as red.glb.", ses, client=fake)
    assert fake.bodies[2]["messages"][-1]["content"].endswith("Call: export red.glb --obj rock.")
    assert run.steps[-1].line == "export red.glb --obj rock" and run.steps[-1].auto
    fake = Script(call("color", obj="box", color="blue"), {"content": "ok"}, {"content": "ok"})
    run = a.run_agent("Paint it blue and export it as x.glb.", session(c3d), client=fake)
    assert run.steps[-1].line == "export x.glb" and "exported 2 objects" in run.steps[-1].message
    fake = Script(call("color", obj="box", color="blue"), {"content": "ok"}, {"content": "ok"})
    run = a.run_agent("Export the rock as a.glb and the box as b.glb.", session(c3d), client=fake)
    assert [s.line for s in run.steps if s.auto] == ["export a.glb --obj rock", "export b.glb --obj box"]
    assert run.answer == ("ok Also written: a.glb, the file the request names (export a.glb --obj rock). Also "
                          "written: b.glb, the file the request names (export b.glb --obj box).")


def test_the_step_limit_and_a_mixxer_name(c3d, _isolated_data):
    a = A()
    ses = session(c3d, "add cube rifle 0.24,0.9,0.18")
    fake = Script(call("rotate", obj="rifle", axis="z", degrees=180), {"content": "never read"})
    run = a.run_agent(BENCH["rifle-turn"], ses, client=fake, steps=1)
    assert run.stop == "step limit (1)" and not any(s.auto for s in run.steps) and run.missing == ["rifle_turned.glb"]
    assert "not written: rifle_turned.glb (the request names it)" in run.transcript()
    fake = Script(call("export", obj="rock", target="mixxer", file="rock.glb"), {"content": "Done."})
    run = a.run_agent("Export the rock for Mixxer as rock.glb.", session(c3d, "new; add sphere rock 1"), client=fake)
    assert run.answer == "Done." and len(fake.bodies) == 2 and run.missing == []      # (rock__mesh.glb counts)
    fake = Script({"content": "It is ready."})
    run = a.run_agent("Export the rock as rock.glb.", session(c3d), client=fake)       # (nothing ran: no ask)
    assert run.answer == "It is ready." and len(fake.bodies) == 1 and run.missing == ["rock.glb"]


# ---- A2: add and move for builds, command lines after a second lost reply

def test_build_requests_get_add_and_move_tools(c3d):
    from chimera3d.scene import Scene
    a = A()
    empty = Scene()
    for job in BUILDS:
        names = [x["function"]["name"] for x in a.build_tools(BENCH[job], empty)]
        assert len(names) <= 16 and len(set(names)) == len(names) and names[-2:] == ["c3d", "recipe"], job
        assert ("add" in names) == (job != "text") and ("move" in names) == (job != "text"), job
    assert "array" in [x["function"]["name"] for x in a.build_tools(BENCH["fence"], empty)]     # (it keeps array)
    t = tools_of(a.build_tools(BENCH["table"], empty))
    props = t["add"]["parameters"]["properties"]
    assert set(props) == {"shape", "name", "size", "at", "color", "onto"} and props["size"]["type"] == "string"
    texts = [t[n]["description"] for n in ("add", "move")] + [p["description"] for n in ("add", "move")
                                                                for p in t[n]["parameters"]["properties"].values()]
    assert not any(re.search(r"\d", x.replace("ff0044", "")) for x in texts), texts     # (no numbers to copy)
    assert set(t["move"]["parameters"]["properties"]) == {"obj", "offset", "to", "onto"}
    t = tools_of(a.build_tools(BENCH["ring"], empty))
    assert t["add"]["parameters"]["properties"]["upright"]["type"] == "boolean"
    t = tools_of(a.build_tools(BENCH["snowman"], empty))
    assert "side" in t["move"]["parameters"]["properties"]
    rock = session(c3d, "add ico rock 1").scene
    assert "add" not in tools_of(a.build_tools("Make the rock 2 m tall.", rock))
    assert "add" in tools_of(a.build_tools("Add a red sphere on top of the rock.", rock))
    assert "add" not in tools_of(a.build_tools("Import boulder.glb and make it 3 metres long.", empty))
    assert "add" not in tools_of(a.build_tools("Add a warm key light from the left.", empty))
    assert "add" in tools_of(a.build_tools("Build a table and export it as table.glb.", empty))  # (an output file)
    assert "add" not in tools_of(a.build_tools("Make a row of 5 posts, 2 metres apart.", rock))
    assert json.dumps(a.build_tools(BENCH["table"], empty)) == json.dumps(a.build_tools(BENCH["table"], Scene()))
    lines, _ = a.call_to_lines("add", {"shape": "cube", "name": "post", "size": "0.1 1"})
    assert lines == ["add cube post '0.1 1'"]
    lines, _ = a.call_to_lines("add", {"type": "cube", "name": "top", "size": [1.2, 0.8, 0.05], "position": [0, 0, 0.7]})
    assert lines == ["add cube top 1.2,0.8,0.05 --at 0,0,0.7"]
    lines, _ = a.call_to_lines("move", {"obj": "nose", "on": "head", "side": "front"})
    assert lines == ["move nose --onto head --side front"]


def test_stacking_words_make_move_a_tool(c3d):
    a = A()
    ses = session(c3d, "add cube crate 0.64; add cylinder lantern 0.2 --height 0.6 --at 2,0,0")
    assert a.request_hints(BENCH["lantern-crate"], scene=ses.scene)[0] == "move"
    t = tools_of(a.build_tools(BENCH["lantern-crate"], ses.scene))
    assert "move" in t and "add" not in t and set(t["move"]["parameters"]["properties"]) == {"obj", "offset", "to",
                                                                                              "onto"}


def test_lantern_crate_second_empty_reply_switches_to_command_lines(c3d, _isolated_data):
    """hydra:1.0 sent move calls Ollama dropped and answered empty, 0 steps. After a second lost reply the run sends
    no tools and reads the command lines it writes."""
    a = A()
    ses = session(c3d, "add cube crate 0.64; add cylinder lantern 0.2 --height 0.6 --at 2,0,0")
    fake = Script({"content": "", "eval_count": 27}, {"content": "", "eval_count": 31},
                  {"content": "```c3d\nmove lantern --onto crate\nexport crate_lantern.glb\n```"}, {"content": "Done."})
    run = a.run_agent(BENCH["lantern-crate"], ses, client=fake)
    assert "tools" in fake.bodies[1] and "does not exist" in fake.bodies[1]["messages"][-1]["content"]
    assert "tools" not in fake.bodies[2] and fake.bodies[2]["messages"][-1]["content"] == a.TEXT_HINT
    assert [s.line for s in run.steps] == ["move lantern --onto crate", "export crate_lantern.glb"]
    assert all(s.via_text and s.ok for s in run.steps) and run.stop == "answered" and run.missing == []
    res = fake.bodies[3]["messages"][-1]["content"]
    assert res.startswith("Results:") and res.endswith(a.TEXT_TAIL) and "tools" not in fake.bodies[3]
    d, lo, hi = size_of(ses, "lantern")
    assert abs(lo[2] - 0.64) < 1e-6 and os.path.isfile(out_file(_isolated_data, "crate_lantern.glb"))
    ses = session(c3d, "new; add cube crate 0.64; add cylinder lantern 0.2 --height 0.6 --at 2,0,0")
    fake = Script({"content": ""}, {"content": ""}, {"content": "move lantern --onto crate"}, {"content": "Done."})
    run = a.run_agent("Put the lantern on top of the crate.", ses, client=fake)    # (lines with no block, text mode)
    assert [s.line for s in run.steps] == ["move lantern --onto crate"] and run.answer == "Done."
    assert a.calls_from_text("move lantern --onto crate") == []                      # (never outside text mode)
    assert a.calls_from_text("Move complete.", loose=True, scene=ses.scene) == []


def test_table_from_lines_after_lost_calls(c3d):
    """table: hydra:1.0 answered empty twice (0 steps); qwen3:4b's 'add box top x=1.2 y=0.8 z=0.05' failed to parse.
    Now the build has add and move tools, a second lost reply asks for lines, and qwen's line reads."""
    a = A()
    ses = session(c3d)
    block = "```c3d\nadd box top x=1.2 y=0.8 z=0.05 --at 0,0,0.7\n" + "\n".join(
        f"add cube leg{i} 0.05,0.05,0.7 --at {x},{y},0" for i, (x, y) in
        enumerate(((-0.575, -0.375), (0.575, -0.375), (-0.575, 0.375), (0.575, 0.375)), 1)) + "\n```"
    fake = Script({"content": "", "eval_count": 88}, {"content": "", "eval_count": 88}, {"content": block},
                  {"content": "The table is built."})
    run = a.run_agent(BENCH["table"], ses, client=fake)
    assert {"add", "move"} <= {t["function"]["name"] for t in fake.bodies[0]["tools"]}
    assert len(run.steps) == 5 and all(s.ok for s in run.steps), [s.message for s in run.steps]
    d, lo, hi = size_of(ses, "top")
    assert abs(hi[2] - 0.75) < 1e-6 and abs(d[0] - 1.2) < 1e-6 and abs(d[1] - 0.8) < 1e-6
    assert "not on the floor yet" not in fake.bodies[3]["messages"][-1]["content"]   # (the top is raised on purpose)


# ---- A3: a recipe given the file to write

def test_a_recipe_given_a_file_never_makes_a_folder_and_never_exports_by_itself(c3d, _isolated_data, tmp_path,
                                                                                monkeypatch):
    """'out=crate_low.glb' made a folder of that name (out was only a folder to recipes): recipes that write one model
    file now write the file out= names (ops/recipes.py OUT_FILE_EXTS), so a recipe call that typed the file keeps it
    as out=<file>. The request's file is never added by the loop: a recipe called without it writes its own name, and
    the files the request names are checked when the model answers (qwen3:4b's 'recipe lowpoly crate tris=2000' wrote
    crate__lowpoly.glb: asked, then written)."""
    a = A()
    monkeypatch.chdir(tmp_path)
    ses = session(c3d, "add sphere crate 0.64 --segments 64")
    req = BENCH["crate-lowpoly"]
    from chimera3d.ops import recipes as RC
    assert ".glb" in RC.OUT_FILE_EXTS
    for line in ("recipe lowpoly crate tris=2000 out=crate_low.glb",
                 "recipe lowpoly crate tris=2000 output=crate_low.glb",
                 "recipe lowpoly crate file=crate_low.glb tris=2000", "recipe lowpoly crate_low.glb tris=2000"):
        want = "recipe lowpoly tris=2000" if "lowpoly crate_low" in line else "recipe lowpoly crate tris=2000"
        assert a.recipe_out(line, ses, req) == (want + " out=crate_low.glb",
                                                "read as out=crate_low.glb: the file the call names"), line
    assert a.recipe_out("recipe lowpoly crate tris=2000", ses, req) is None             # (never the request's file)
    assert a.recipe_out("recipe lowpoly crate tris=2000 out=jobs", ses, req) is None    # (a folder: as typed)
    assert a.recipe_out("recipe photo-points cat.png out=cat.ply", ses, "make points as cat.ply") is None
    said = "The lighter crate is exported as crate_low.glb."
    qwen = {"name": "lowpoly", "input": "crate", "options": "tris=2000 out=crate_low.glb"}
    fake = Script({"calls": [("recipe", qwen)]}, {"content": said}, {"content": said})
    run = a.run_agent(req, ses, client=fake)
    assert [s.line for s in run.steps] == ["recipe lowpoly crate tris=2000 out=crate_low.glb"]
    assert run.steps[0].ok and not run.steps[0].auto and run.missing == [] and run.answer == said
    assert "read as out=crate_low.glb" in tool_texts(fake)[0] and "wrote " in tool_texts(fake)[0]
    assert os.path.isfile(out_file(_isolated_data, "crate_low.glb")) and not (tmp_path / "crate_low.glb").exists()
    assert not os.path.exists(out_file(_isolated_data, "crate__lowpoly.glb"))
    ses = session(c3d, "new; add sphere crate 0.64 --segments 64")
    qwen = {"name": "lowpoly", "input": "crate", "options": "tris=2000"}                # (R5: no file given)
    fake = Script({"calls": [("recipe", qwen)]}, {"content": said}, {"content": said})
    run = a.run_agent(req, ses, client=fake)
    assert [s.line for s in run.steps] == ["recipe lowpoly crate tris=2000", "export crate_low.glb"]
    assert not run.steps[0].auto and run.steps[1].auto and all(s.ok for s in run.steps) and run.missing == []
    assert fake.bodies[2]["messages"][-1]["content"] == (
        "Not done yet: the request asks for crate_low.glb, and it is not written yet (this run wrote "
        "crate__lowpoly.glb). Call: export crate_low.glb.")
    assert os.path.isfile(out_file(_isolated_data, "crate_low.glb")) and not (tmp_path / "crate_low.glb").exists()


def test_a_recipe_given_a_file_chimera3d_cannot_write(c3d, _isolated_data, tmp_path, monkeypatch):
    """The R5 crate call with an .fbx name ('out=crate_low.fbx') made a folder of that name, and 'file=crate_low.fbx'
    was read as the model to load: every form now becomes out=crate_low.fbx, and the recipe writes crate_low.glb (as
    export swaps a format it cannot write), the file the request asks for, in one step."""
    a = A()
    monkeypatch.chdir(tmp_path)
    ses = session(c3d, "add sphere crate 0.64 --segments 64")
    req = BENCH["crate-lowpoly"].replace("crate_low.glb", "crate_low.fbx")
    assert "crate_low.fbx" in req and a.asked_files(req) == ["crate_low.fbx"]
    from chimera3d.ops import recipes as RC
    from chimera3d.ops.file_ops import NO_WRITE
    assert all(a._MODEL_NAME_RE.match("x." + e) for e in sorted(NO_WRITE) + [x[1:] for x in RC.OUT_FILE_EXTS])
    for line in ("recipe lowpoly crate tris=2000 out=crate_low.fbx",
                 "recipe lowpoly crate file=crate_low.fbx tris=2000",
                 "recipe lowpoly crate tris=2000 output=crate_low.fbx"):
        assert a.recipe_out(line, ses, req) == ("recipe lowpoly crate tris=2000 out=crate_low.fbx",
                                                "read as out=crate_low.fbx: the file the call names"), line
    said = "The lighter crate is exported as crate_low.fbx."
    qwen = {"name": "lowpoly", "input": "crate", "options": "tris=2000 file=crate_low.fbx"}
    fake = Script({"calls": [("recipe", qwen)]}, {"content": said}, {"content": said})
    run = a.run_agent(req, ses, client=fake)
    assert [s.line for s in run.steps] == ["recipe lowpoly crate tris=2000 out=crate_low.fbx"]
    assert run.steps[0].ok and not run.steps[0].auto and run.missing == [] and run.answer == said
    assert ".fbx cannot be written: wrote crate_low.glb" in tool_texts(fake)[0]
    assert os.path.isfile(out_file(_isolated_data, "crate_low.glb"))
    assert not [d for d, subs, _ in os.walk(str(tmp_path)) if "crate_low.fbx" in subs]


def test_no_export_runs_after_a_recipe_that_failed_or_works_on_another_object(c3d, _isolated_data):
    """hydra's 'recipe fix holes' failed, and an export the loop added wrote the broken stairs as stairs_fixed.glb; a
    recipe on the rock wrote the rock over the crate's crate_low.glb; a logo's export took the rock too."""
    a = A()
    ses = session(c3d, "add sphere stairs 1 --segments 32; cut stairs z 0.8 below; normals stairs flip")
    said = "The stone stairs have been fixed and exported as stairs_fixed.glb."
    fake = Script({"calls": [("recipe", {"name": "fix", "input": "holes"})]}, {"content": said}, {"content": said})
    run = a.run_agent(BENCH["stairs-fix"], ses, client=fake)
    assert [s.line for s in run.steps] == ["recipe fix holes"] and not run.steps[0].ok
    assert not os.path.isfile(out_file(_isolated_data, "stairs_fixed.glb")) and run.missing == ["stairs_fixed.glb"]
    ses = session(c3d, "new; add sphere crate 0.64 --segments 64; add ico rock 1 --at 3,0,0")
    req = "Decimate the crate to 500 triangles and export it as crate_low.glb, then run the fix recipe on the rock."
    fake = Script(call("decimate", obj="crate", amount=500), call("export", obj="crate", file="crate_low.glb"),
                  {"calls": [("recipe", {"name": "fix", "input": "rock"})]}, {"content": "Done."}, {"content": "Done."})
    run = a.run_agent(req, ses, client=fake)
    wrote = [s for s in run.steps if any(f.endswith("crate_low.glb") for f in s.files)]
    assert wrote and all("--obj crate" in s.line for s in wrote), [s.line for s in run.steps]
    good, out = c3d(f"new; import {out_file(_isolated_data, 'crate_low.glb')} x; info x")
    assert good and "500 tris" in out[-1]["message"]                                # (the crate, never the rock)
    ses = session(c3d, "new; add ico rock 1 --at 3,0,0")
    fake = Script({"calls": [("recipe", {"name": "logo", "input": "DROP", "options": "style=neon"})]},
                  {"content": "The DROP logo is in drop.glb."}, {"content": "Done."})
    run = a.run_agent("Make a neon logo that says DROP and export it as drop.glb.", ses, client=fake)
    assert run.steps[-1].auto and run.steps[-1].line == "export drop.glb --obj logo"
    assert run.steps[-1].message.startswith("exported logo:")


def test_rig_lowpoly_and_rig_static_end_with_each_jobs_own_file(c3d, _isolated_data, tmp_path):
    """hydra 'recipe lowpoly tris=10000' and qwen3:4b 'recipe lowpoly character tris=10000' (rig-lowpoly), hydra
    'recipe fix holes=0' (rig-static): each wrote its own file name and answered without the file. rig-lowpoly's
    file keeps the rig; rig-static's never does: the ask names unrig, and the loop does not write a file that
    still has the skeleton the request drops."""
    a = A()
    import rigkit
    rigkit.rigged_glb(tmp_path / "ranger.glb")
    said = "Chimera3D cannot keep a skeleton or animations."
    for line in ("recipe lowpoly tris=10000", "recipe lowpoly character tris=10000"):
        ses = session(c3d, f"new; import {tmp_path / 'ranger.glb'} character")
        fake = Script(call("c3d", command=line), {"content": said}, {"content": said})
        run = a.run_agent(BENCH["rig-lowpoly"], ses, client=fake)
        assert [s.line for s in run.steps] == [line, "export ranger_10k.glb"] and run.steps[1].auto, line
        assert all(s.ok for s in run.steps) and run.missing == []
        assert "character is rigged (3 bones, 2 animations): move, rotate, scale, fit" in \
            fake.bodies[0]["messages"][0]["content"]
        doc = glb_json(out_file(_isolated_data, "ranger_10k.glb"))
        assert doc.get("skins") and len(doc.get("animations", [])) == 2
    ses = session(c3d, f"new; import {tmp_path / 'ranger.glb'} character")
    said = ("The character is now a static mesh (no skeleton or animations) standing on the floor, 1.8 m tall, and "
            "exported as ranger_static.glb.")
    fake = Script(call("c3d", command="recipe fix holes=0"), {"content": said}, {"content": said})
    run = a.run_agent(BENCH["rig-static"], ses, client=fake)
    assert "unrig character (then fit, decimate and export as usual)" in fake.bodies[0]["messages"][0]["content"]
    assert fake.bodies[2]["messages"][-1]["content"] == (
        "Not done yet: the request asks for ranger_static.glb, and it is not written yet (this run wrote "
        "character__fixed.glb); character still has its skeleton, and the request asks for a static mesh. Call: "
        "unrig character; export ranger_static.glb.")
    assert [s.line for s in run.steps] == ["recipe fix holes=0"] and run.missing == ["ranger_static.glb"]
    assert not os.path.isfile(out_file(_isolated_data, "ranger_static.glb"))       # (never a file with the rig)
    assert run.answer == said + (" Not written: ranger_static.glb (character still has its skeleton, and the request "
                                 "asks for a static mesh: unrig character, then export ranger_static.glb).")
    ses = session(c3d, f"new; import {tmp_path / 'ranger.glb'} character")        # the model does what the ask says
    fake = Script(call("c3d", command="recipe fix holes=0"), {"content": said}, call("c3d", command="unrig character"),
                  call("export", obj="character", file="ranger_static.glb"), {"content": "Done."})
    run = a.run_agent(BENCH["rig-static"], ses, client=fake)
    doc = glb_json(out_file(_isolated_data, "ranger_static.glb"))
    assert run.missing == [] and not doc.get("skins") and not doc.get("animations")


# ---- A4: the repeat guard names size

FENCE_SCALES = ("1,1,2.5", "10,1,1", "1,1,0.4", "2.5,1,1")


def test_fence_rail_fourth_scale_names_the_size_line_that_runs(c3d):
    """qwen3.8:27b shaped the rail with three relative scales; the fourth, the right one, was refused with 'Answer
    now with what is done.' and the rail stayed 1 m long."""
    a = A()
    ses = session(c3d, "add cube post 0.1; add cube rail 0.1 --at 1,0,0")
    fake = Script(*[call("scale", obj="rail", factor=f) for f in FENCE_SCALES],
                  call("c3d", command="size rail 2.5,0.1,0.1"), {"content": "The rail is 2.5 m long."})
    run = a.run_agent(BENCH["fence"], ses, client=fake)
    tool = tool_texts(fake)
    assert ("note: scale has now changed rail 3 times in this request; another fit or scale on it will not run. To set "
            "each side in metres: size rail 1,0.1,0.1 is its size now (change the numbers; through the c3d tool). If "
            "the request is done, answer now") in tool[2]
    assert tool[3].startswith(
        "not run: scale already changed rail 3 times in this request (scale rail 1,1,2.5; scale rail 10,1,1; scale "
        "rail 1,1,0.4), and it would change it again from where it is now. To set its size outright: size rail "
        "2.5,0.1,0.1 (it is 1x0.1x0.1m now; through the c3d tool). Else answer now with what is done.")
    assert run.steps[4].line == "size rail 2.5,0.1,0.1" and run.steps[4].ok and run.stop == "answered"
    d, lo, hi = size_of(ses, "rail")
    assert abs(d[0] - 2.5) < 1e-6 and abs(d[1] - 0.1) < 1e-6 and abs(d[2] - 0.1) < 1e-6
    assert not any("asks for 1 m tall" in t for t in tool)            # (the posts' height, never the rail's)


def test_fit_scale_and_size_share_one_count_per_object(c3d, monkeypatch):
    """gemma4 turned the stage's 4 m cube into a floor with scale and fit in turn (4x40x1 m along the way); edit keys
    per command never stopped it."""
    a = A()
    ses = session(c3d, "add cube floor --size 4")
    lines = ["scale floor 0.1 1 0.025", "fit floor 4 width", "scale floor 0.1 0.1 0.025", "fit floor 4 width",
             "size floor 4,4,0.1"]
    fake = Script(*[call("c3d", command=ln) for ln in lines], {"content": "ok"})
    run = a.run_agent(BENCH["stage"], ses, client=fake)
    msgs = [s.message for s in run.steps]
    assert msgs[3].startswith("(not run) fit and scale already changed floor 3 times in this request")
    # (the fit's side set, the other two kept: never the 4x40x0.25 m floor the fit itself would make)
    assert "To set its size outright: size floor 4,4,0.025 (it is 0.4x4x0.025m now; through the c3d tool)" in msgs[3]
    assert "the request asks for 4 m wide: size floor 4,4,0.025 (through the c3d tool)" in tool_texts(fake)[2]
    assert run.steps[4].ok and not msgs[4].startswith("(not run")
    d, lo, hi = size_of(ses, "floor")
    assert abs(d[0] - 4) < 1e-6 and abs(d[1] - 4) < 1e-6 and abs(d[2] - 0.1) < 1e-6
    assert "fit and scale have now changed floor 3 times in this request; another fit or scale on it will not run." \
        in tool_texts(fake)[2]
    assert a.edit_key("scale Floor 2", ses) == a.edit_key("fit floor 1", ses) == a.edit_key("size FLOOR 1", ses) == \
        ("size", "floor")
    ses = session(c3d, "new; add cube rail 0.1; rotate rail z 30")                    # an uneven scale on its own axes
    fake = Script(*[call("c3d", command=f"scale rail {f} --local") for f in FENCE_SCALES], {"content": "ok"})
    run = a.run_agent("Make the rail 2.5 m long.", ses, client=fake)
    assert "To set each side in metres: size rail " in run.steps[3].message and "(change the numbers" in \
        run.steps[3].message
    from chimera3d import registry as R
    monkeypatch.delitem(R.COMMANDS, "size")                                              # (an older core: no size)
    ses = session(c3d, "new; add cube rail 0.1")
    fake = Script(*[call("scale", obj="rail", factor=f) for f in FENCE_SCALES], {"content": "ok"})
    run = a.run_agent("Make the rail 2.5 m long.", ses, client=fake)
    assert run.steps[3].message.endswith("from where it is now. Answer now with what is done.")


def test_size_facts_only_for_the_object_the_size_belongs_to(c3d):
    a = A()
    ses = session(c3d, "add cube post 0.1; add cube rail 0.1 --at 1,0,0")
    assert a.size_notes(ses, BENCH["fence"], "rail") == []                             # ('1 m tall' is the posts')
    # (D7: a box add made gets only the request's side set; 'fit post 1 height' made a 1 m cube of the 0.1 m one)
    assert a.size_notes(ses, BENCH["fence"], "post") == [
        "post is 0.10 m tall now (size 0.10x0.10x0.10 m), and the request asks for 1 m tall: size post 0.1,0.1,1 "
        "(through the c3d tool)"]
    assert a.fit_axis("fit rail 1", ses, BENCH["fence"]) is None
    ses = session(c3d, "new; add cube rock 0.5")
    assert a.size_notes(ses, "Make it 2 m tall.", "rock") and a.size_notes(ses, "Make it 2 m tall.", "")


# ---- A5: 'N times as tall as'

def test_a_size_worked_out_from_times_as_tall_as():
    a = A()
    got = a._size_spec_ex(BENCH["wagon-scale"])
    assert (got.value, got.word, got.how, got.times, got.ref) == (2.79, "tall", "1.5 x 1.86 m", 1.5, 1.86)
    cases = {"Make the wagon 1.5 times as tall as the 1.86 m characters.": 2.79,
             "Make it half as tall as the 64 cm crate.": 0.32, "Make it twice as tall as a 1.8 m person.": 3.6,
             "The door is 2 m high; make the gate three times as high as the door.": 6.0,
             "Make it 1.5 times taller than the 1.86 m characters.": 2.79}
    for r, v in cases.items():
        assert a._size_spec_ex(r).value == v, r
    assert a._size_spec_ex("Make the vase half as big.") is None
    assert a._size_spec_ex("Make it 1.5 times as tall as them and 3 m long; they are 1.86 m tall.") is None
    assert a._size_spec("Make it 2 metres tall.") == (2.0, "tall")
    assert a._size_spec(BENCH["wagon-scale"]) == (2.79, "tall")                       # (never 1.86)


def test_wagon_scale_by_the_requests_multiplier_reads_as_the_fit(c3d, _isolated_data):
    """hydra:1.0 sent 'scale wagon 1.5; center wagon xyz; ground wagon; export wagon_big.glb blender' in one turn:
    a 2.20 m wagon, not 2.79 m."""
    a = A()
    ses = session(c3d, "add cube wagon 1.12,3.2,1.4667")
    p = a.system_prompt(ses, BENCH["wagon-scale"])
    assert ("1.5 times as tall as 1.86 m is 2.79 m tall: fit wagon 2.79 height (scale wagon 1.5 would make it 1.5 "
            "times its own size)") in p
    fake = Script(call("c3d", command="scale wagon 1.5; center wagon xyz; ground wagon; export wagon_big.glb blender"),
                  {"content": "Done."})
    run = a.run_agent(BENCH["wagon-scale"], ses, client=fake)
    assert [s.line for s in run.steps] == ["fit wagon 2.79 height", "center wagon xy", "ground wagon",
                                           "export wagon_big.glb blender"]
    tool = tool_texts(fake)[0]
    assert "read as fit: the request asks for 1.5 x 1.86 m = 2.79 m tall, not 1.5 times its own size" in tool
    assert "read as xy: the request puts it on the floor" in tool
    d, lo, hi = size_of(ses, "wagon")
    assert abs(d[2] - 2.79) < 0.01 and abs(lo[2]) < 1e-6 and os.path.isfile(out_file(_isolated_data, "wagon_big.glb"))
    ses = session(c3d, "new; add cube wagon 1.12,3.2,1.4667; add cube character 0.5,0.3,1.86 --at 3,0,0")
    assert a.times_scale("scale wagon 1.5", ses, BENCH["wagon-scale"]) is None        # (two objects: as typed)
    assert a.size_notes(ses, BENCH["wagon-scale"], "wagon") == [
        "wagon is 1.47 m tall now (size 1.12x3.20x1.47 m), and the request asks for 2.79 m tall (1.5 x 1.86 m): fit "
        "wagon 2.79 height"]


# ---- A6: glowing letters

def test_glowing_text_gets_the_glow_param_and_a_note(c3d):
    a = A()
    t = tools_of(a.build_tools(BENCH["text"]))
    assert t["text"]["parameters"]["properties"]["glow"]["type"] == "boolean"
    assert "glow" not in tools_of(a.build_tools("Make the ring gold."))["text"]["parameters"]["properties"]
    assert "material" in tools_of(a.build_tools("Make a glowing ball."))
    for args, want in (({"words": "HELLO", "size": 0.4, "color": "hotpink", "glowing": True},
                        ["text HELLO --size 0.4 --color hotpink --glow"]),
                       ({"words": "HI", "glow": "hotpink"}, ["text HI --color hotpink --glow"]),
                       ({"words": "HI", "color": "red", "neon": "yes"}, ["text HI --color red --glow"])):
        assert a.call_to_lines("text", args)[0] == want
    note = "Glowing: text <words> --glow makes glowing letters; for any other mesh: material <obj> neon <colour>."
    assert note in a.request_notes(BENCH["text"])
    assert note not in a.request_notes("Make the ring gold.") and note not in a.request_notes("Use glow in the dark paint.")
    ses = session(c3d)
    fake = Script(call("text", words="HELLO", size=0.4, color="hotpink", glow=True), {"content": "ok"})
    run = a.run_agent(BENCH["text"], ses, client=fake)
    sc = ses.scene
    assert run.steps[0].ok and sc.materials[sc.objects["hello"].materials[0]].emission_strength > 0
    ses = session(c3d, "new")                         # hydra's line: no glow -> the fact names the line that glows
    fake = Script({"calls": [("text", {"words": "HELLO", "name": "HELLO", "size": 0.4, "depth": 0.2,
                                       "color": "hotpink"})]}, {"content": "ok"})
    a.run_agent(BENCH["text"], ses, client=fake)
    assert "note: the request asks for a glow and nothing glows yet: text --name HELLO --glow (or material HELLO " \
           "neon)" in tool_texts(fake)[0]


# ---- rig (R6)

def test_rig_notes_for_kept_static_and_shared_rigs(c3d, tmp_path):
    a = A()
    import rigkit
    rigkit.rigged_glb(tmp_path / "ranger.glb")
    rigkit.rigged_glb(tmp_path / "hat.glb", hat=True)
    ses = session(c3d, f"import {tmp_path / 'ranger.glb'} character")
    o = ses.scene.objects["character"]
    o.meta["rig"].update(bones=65, animations=20)                       # (the bench's ranger: 65 bones, 20 clips)
    assert ses.scene.rig_of(o) is not None
    n = a.request_notes(BENCH["rig-short"], ses)
    assert ("character is rigged (65 bones, 20 animations): move, rotate, scale, fit, ground, center and decimate keep "
            "its skeleton and animations, and export to a .glb writes them. Do the job as asked.") in n
    n = a.request_notes(BENCH["rig-static"], ses)
    assert any("unrig character (then fit, decimate and export as usual)" in x for x in n)
    assert "unrig" in a.request_hints("Turn it into one static mesh with no skeleton or animations.")
    for job in ("rig-short", "rig-lowpoly", "rig-static"):
        p = a.system_prompt(ses, BENCH[job])
        hints = p.split("may help:", 1)[1].split("\n\n", 1)[0] if "may help:" in p else ""
        assert "animate" not in hints and "animate" not in tools_of(a.build_tools(BENCH[job], ses.scene)), job
    ses2 = session(c3d, f"new; import {tmp_path / 'hat.glb'} character")
    assert ("character_body and character_hat share one skeleton: fit, scale or move them together (all, or join them "
            "first).") in a.request_notes(BENCH["rig-short"], ses2)
    ses3 = session(c3d, f"new; import {tmp_path / 'ranger.glb'} character; unrig character")
    assert ("character is static now: unrig dropped its skeleton (3 bones) and 2 animations. If the request asks to "
            "keep them, do the rest and say in your answer that undo brings them back.") in \
        a.request_notes(BENCH["rig-short"], ses3)
    assert a.request_notes("Keep its skeleton.", session(c3d, "new; add cube rock 1")) == []


# ---- transform: rotate --about, floor facts, --side, center on the floor

def test_rotate_about_reaches_the_command(c3d):
    a = A()
    assert a.call_to_lines("rotate", {"obj": "rifle", "axis": "z", "degrees": 180, "pivot": "origin"})[0] == [
        "rotate rifle z 180 --about origin"]
    assert a.call_to_lines("rotate", {"obj": "rifle", "rotation": [0, 0, 180], "about": "origin"})[0] == [
        "rotate rifle 0,0,180 --about origin"]
    assert a.call_to_lines("rotate", {"obj": "rifle", "z": 180, "around": "center"})[0] == [
        "rotate rifle z 180 --about center"]
    props = tools_of(a.build_tools(BENCH["rifle-turn"]))["rotate"]["parameters"]["properties"]
    assert props["about"]["description"].startswith("the point it turns around: origin")
    assert "about" not in tools_of(a.build_tools("Turn the logo 90 degrees."))["rotate"]["parameters"]["properties"]
    note = ("rotate turns one object about its own origin when that lies on it; --about origin, --about center or "
            "--about x,y,z names the point (rotate <obj> z 180 --about origin)")
    assert note in a.request_notes(BENCH["rifle-turn"]) and note not in a.request_notes("Put it at the origin.")
    ses = session(c3d, "add cube rifle 0.24,0.9,0.18; move rifle -0.087,-0.17,-0.017; apply rifle")
    run = a.run_agent(BENCH["rifle-turn"], ses, client=Script(
        call("rotate", obj="rifle", axis="z", degrees=180, pivot="origin"), {"content": "ok"}))
    assert run.steps[0].line == "rotate rifle z 180 --about origin" and "around its origin 0,0,0" in run.steps[0].message


def test_snowman_floor_facts_never_ground_a_stacked_part(c3d):
    """qwen3:4b added each sphere --onto the one below and then grounded it ('ground body2: bottom at z=0'), as the
    floor fact told it; gemma4 grounded the stage's sphere after moving it onto a box."""
    a = A()
    ses = session(c3d)
    lines = ["add sphere body --radius 0.5", "add sphere body2 --radius 0.35 --onto body", "ground body2",
             "add sphere body3 --radius 0.25 --onto body2"]
    fake = Script(*[call("c3d", command=ln) for ln in lines], {"content": "ok"})
    run = a.run_agent(BENCH["snowman"], ses, client=fake)
    tool = tool_texts(fake)
    assert not any("not on the floor yet" in t for t in tool) and not any("--force" in t.split("\nnote:", 1)[-1]
                                                                          for t in tool[1:2])
    assert run.steps[2].message.startswith("ground body2: left where it is: it rests on body")
    d, lo, hi = size_of(ses, "body3")
    assert abs(lo[2] - 1.7) < 1e-6
    system = fake.bodies[0]["messages"][0]["content"]
    assert ("To put a part on another's front, back or side, pointing out of it: move <obj> --onto <other> --side "
            "front (add takes --onto and --side too).") in system
    assert "--force" not in system
    ses = session(c3d, "new; add cube floor2 --size 4; add sphere product --radius 0.3")
    fake = Script(call("c3d", command="move product --onto floor2"), {"content": "ok"})
    a.run_agent(BENCH["stage"], ses, client=fake)
    assert "not on the floor yet" not in tool_texts(fake)[0]
    assert not any("--side" in n for n in a.request_notes(BENCH["stage"]))           # ('4 m in front of': no part)
    assert not any("--side" in n for n in a.request_notes("It lies on its back. Stand it up."))


def test_center_xyz_on_the_floor_reads_as_xy(c3d):
    """hydra:1.0 on rock-game: 'ground rock' then 'center rock xyz' sank half the rock under the floor."""
    a = A()
    ses = session(c3d, "add ico rock 1 --at 3,2,1")
    fake = Script(call("c3d", command="ground rock"), call("c3d", command="center rock xyz"), {"content": "ok"})
    run = a.run_agent(BENCH["rock-game"], ses, client=fake)
    assert run.steps[1].line == "center rock xy" and "read as xy: the request puts it on the floor" in tool_texts(fake)[1]
    d, lo, hi = size_of(ses, "rock")
    assert abs(lo[2]) < 1e-6 and abs((lo[0] + hi[0]) / 2) < 1e-6
    assert a.center_floor("center rock xyz", ses, "center the rock") is None          # (no floor words: as typed)
    assert a.center_floor("center rock", ses, BENCH["rock-game"]) is None             # ('center rock' keeps it there)


# ---- add: hidden args, the ring stood up

def test_hidden_args_are_never_shown_and_never_route_a_call(c3d):
    a = A()
    from chimera3d import registry as R
    add = R.COMMANDS["add"]
    assert {x.name for x in add.args if x.hidden} >= {"x", "y", "z", "width"}
    assert not any(x.hidden for x in a._shown_args(add, None)) and not any(x.hidden for x in a._shown_args(add, a.SWAP_ARGS["add"]))
    lines, notes = a.call_to_lines("add", {"shape": "cube", "name": "top", "widht": 1, "smoothness": 2})
    ignored = next(x for x in notes if x.startswith("ignored 'smoothness'"))
    assert "width" not in ignored.split("takes:", 1)[1] and "shape" in ignored
    lines, notes = a.call_to_lines("move", {"obj": "rock", "x": 1, "y": 2, "z": 3})
    assert lines[0].startswith("move rock") and not any("read as add" in x for x in notes)
    lines, _ = a.call_to_lines("add", {"shape": "cube", "name": "top", "width": 1.2, "depth": 0.8, "height": 0.05})
    ses = session(c3d)
    assert ses.run_line(lines[0]).message.startswith("added cube 'top' 1.2x0.8x0.05m")


def test_a_ring_stood_up_gets_the_upright_note_and_no_hole_or_face_hints():
    a = A()
    n = a.request_notes(BENCH["ring"])
    assert ("A torus lies flat with its hole facing up. add torus ring 0.3 --upright stands it up with its hole facing "
            "the front (-y).") in n
    hints = a.request_hints(BENCH["ring"])
    assert "fill-holes" not in hints and "face" not in hints
    assert not any("--upright" in x for x in a.request_notes("Put a gold ring on the table."))
    assert "fill-holes" in a.request_hints("Fill the holes in the vase.")


# ---- mat: texture kept under a colour, texture-off keys (F4)

def test_keep_texture_note_and_tool_arg(c3d, tmp_path):
    a = A()
    ses = session(c3d, f"add cube crate 0.64; texture crate {poster(tmp_path)}")
    note = ("A colour replaces a texture. To keep crate's texture under a new colour: material crate <look> <colour> "
            "--keep-texture.")
    assert note in a.request_notes("Make the crate red but keep its texture", ses)
    assert note not in a.request_notes(BENCH["crate-lowpoly"], ses)                   # (no colour or look)
    assert note not in a.request_notes("Make it red, don't keep the texture", ses)
    assert note not in a.request_notes("Make the crate red but keep its texture", session(c3d, "new; add cube crate 1"))
    t = tools_of(a.build_tools("Make the crate red but keep its texture"))
    assert t["material"]["parameters"]["properties"]["keep-texture"]["type"] == "boolean"
    assert "keep-texture" not in tools_of(a.build_tools(BENCH["car-red"]))["material"]["parameters"]["properties"]


@pytest.mark.parametrize("key", ["remove_texture", "drop_texture", "delete_texture", "reset_texture", "no_texture",
                                 "remove-texture"])
def test_a_texture_off_key_is_never_keep_texture(key):
    """F4: the 0.75 near-miss read 'remove_texture' as --keep-texture, the opposite of what was asked."""
    a = A()
    assert a.call_to_lines("material", {"obj": "car", "preset": "glossy", "color": "red", key: True})[0] == [
        "material car glossy red"]
    assert a.call_to_lines("color", {"obj": "car", "color": "red", key: True})[0] == ["color car red"]
    assert a.call_to_lines("material", {"obj": "car", "preset": "glossy", "color": "red", key: False})[0] == [
        "material car glossy red --keep-texture"]
    assert a.call_to_lines("material", {"obj": "car", "preset": "glossy", key: True})[0] == [
        "material car glossy", "texture car none"]                       # (a look alone keeps the texture)


def test_keep_words_still_read_as_keep():
    a = A()
    assert a.call_to_lines("material", {"obj": "car", "preset": "glossy", "color": "red", "keep_textures": True})[0] \
        == ["material car glossy red --keep-texture"]
    assert a.call_to_lines("decimate", {"obj": "rock", "amount": 500, "keep_edge": True})[0] == [
        "decimate rock 500 --keep-edges"]


def test_car_red_repaint_with_no_textures(c3d, _isolated_data, tmp_path):
    """All five models wrote 'material car glossy red'; it kept the texture, tinted. Now the colour takes it off,
    and a model's 'remove_texture' key never turns into --keep-texture."""
    a = A()
    ses = session(c3d, f"add cube car 1; texture car {poster(tmp_path)}")
    fake = Script(call("material", obj="car", preset="glossy", color="red", remove_texture=True),
                  call("export", obj="car", file="car_red.glb"), {"content": "Done."})
    run = a.run_agent(BENCH["car-red"], ses, client=fake)
    assert run.steps[0].line == "material car glossy red" and "texture removed" in run.steps[0].message
    sc = ses.scene
    assert sc.texture_of(sc.materials[sc.objects["car"].materials[0]]) is None and run.missing == []


# ---- edit: a base slab

def test_slab_robot_gets_the_slab_note_and_no_delete(c3d, _isolated_data):
    """gemma4 ran 'delete robot_on_slab.glb' twice; qwen3:4b 'delete slab'; hydra:1.0 'delete all' and answered
    'exported as robot_only.glb' with nothing written."""
    a = A()
    setup = ("add cube slab 2,2,0.03; add cube body 0.4,0.3,0.5 --at 0,0,0.03; join slab body --name robot; "
             "move robot 0,0,-0.28")
    ses = session(c3d, setup)
    ses.scene.objects["robot"].meta["file"] = "robot_on_slab.glb"
    req = BENCH["slab-robot"]
    assert ("robot stands on a 3 cm slab 2.00x2.00m that is part of its mesh, not an object: clean robot --slab cuts "
            "it off") in a.request_notes(req, ses)
    hints = a.request_hints(req, scene=ses.scene)
    assert "clean" in hints and "delete" not in hints and "delete" in a.request_hints(req)   # (no slab mesh: as before)
    fake = Script(call("c3d", command="delete robot_on_slab.glb"), call("c3d", command="clean robot --slab"),
                  call("c3d", command="center robot xy"), call("c3d", command="ground robot"),
                  call("export", obj="robot", file="robot_only.glb"), {"content": "Done."})
    run = a.run_agent(req, ses, client=fake)
    assert "clean robot --slab cuts it off" in run.steps[0].message and [s.ok for s in run.steps] == [False] + [True] * 4
    d, lo, hi = size_of(ses, "robot")
    assert abs(d[0] - 0.4) < 1e-3 and abs(lo[2]) < 1e-6 and run.missing == []
    ses = session(c3d, "new; " + setup)
    said = "The robot is now on the floor (z=0) and exported as robot_only.glb."
    fake = Script(call("c3d", command="delete all"), call("c3d", command="import robot_on_slab.glb robot"),
                  {"content": said}, {"content": said})
    run = a.run_agent(req, ses, client=fake)
    assert "Not done yet: the request asks for robot_only.glb" in fake.bodies[3]["messages"][-1]["content"]
    assert run.steps[-1].auto and not run.steps[-1].ok and run.missing == ["robot_only.glb"]
    assert run.answer.startswith(said + " Not written: robot_only.glb (export robot_only.glb: nothing to export")
    assert a.request_notes(req, session(c3d, "new; add cube robot 1")) == [
        "The request names the file to write: robot_only.glb. As the last step: export robot_only.glb"]


def test_answers_naming_clean_cut_or_size_are_checked():
    a = A()
    for text in ("Done: clean robot --slab.", "cut robot bottom 0.03 did it", "size rail 2.5,0.1,0.1 sets it"):
        assert a._LINE_IN_TEXT_RE.search(text), text
    offered = a.Step("c3d", {}, "info robot", True, "robot ... on a 3 cm slab: clean robot --slab cuts it off")
    assert a.unrun_claim("I ran clean robot --slab and it is gone.", [offered]) == "clean robot --slab"


# ---- the prompt stays small: nothing new on a request whose words are about none of it

def test_new_notes_and_args_fire_only_on_their_words(c3d):
    a = A()
    ses = session(c3d, "add sphere rock 1")
    for r in ("How many triangles does the rock have?", "Paint the rock red.", "Cut the rock to 500 triangles."):
        assert a.request_notes(r, ses) == [], r
        assert json.dumps(a.build_tools(r, ses.scene)) == json.dumps(a.build_tools(r)), r
    plain = json.dumps(a.build_tools("How many triangles does the rock have?", ses.scene))
    assert plain == json.dumps(a.build_tools()) and '"about"' not in plain and '"glow"' not in plain
    # the final review's notes and args: only on their words (a radius, a top's upper surface, a turn given)
    for r in ("How many triangles does the rock have?", "Paint the rock red.", "Make the rock 2 m tall.",
              "Put the lantern on top of the crate.", "Build a simple table from boxes, 0.75 m tall.",
              BENCH["fence"], BENCH["text"], BENCH["ring"]):
        tools = json.dumps(a.build_tools(r, ses.scene))
        assert '"radius"' not in tools and not any("bottom centre" in n or "radius" in n for n in
                                                   a.request_notes(r, ses)), r
    assert "face" in a.request_hints("The statue faces the wrong way.") and \
        "face" not in a.request_hints("The statue faces the wrong way: turn it 90 degrees.")
    # (review F8) only a wrong facing whose turn the request gives about the vertical axis drops face: a turn with no
    # wrong facing, a facing to make ('make it face the camera') or a turn about a level axis keep it and its tool
    for r in ("Tilt the lamp 15 degrees and make the car face the camera.",
              "Turn the statue 90 degrees about x so it stands up, then make it face the camera.",
              "Rotate the car 45 degrees and make it face the camera.",
              "The statue faces the wrong way: tip it 90 degrees about x."):
        assert "face" in a.request_hints(r) and "face" in tools_of(a.build_tools(r)), r
    assert not a.turn_given("Rotate the car 45 degrees and make it face the camera.") and \
        a.turn_given(BENCH["rifle-turn"])
    # (review F4) 'a light wood colour', 'a light brown' are colours: no light to point at
    for r in ("Paint the crate a light wood colour.", "Paint the box a light brown.", "Give it a light shade of blue."):
        assert "light" not in a.request_hints(r), r
    assert "light" in a.request_hints("Add a warm light above the rock.")


def test_a_texture_taken_off_with_no_colour_gets_the_line(c3d, tmp_path):
    a = A()
    ses = session(c3d, f"add cube crate 0.64; texture crate {poster(tmp_path)}")
    assert "To take crate's image texture off: texture crate none." in a.request_notes("Remove the texture from the "
                                                                                      "crate.", ses)
    assert not any("texture crate none" in x for x in a.request_notes(BENCH["car-red"].replace("car", "crate"), ses))


def test_the_size_refusal_when_size_is_a_tool(c3d):
    """The refusal's exact words when 'size' is a tool of this run ('dimensions' points at it)."""
    a = A()
    req = "Set the rail's dimensions: 2.5 m long, 0.1 m square."
    assert "size" in tools_of(a.build_tools(req))
    ses = session(c3d, "add cube post 0.1; add cube rail 0.1 --at 1,0,0")
    fake = Script(*[call("scale", obj="rail", factor=f) for f in FENCE_SCALES], {"content": "ok"})
    run = a.run_agent(req, ses, client=fake)
    assert run.steps[3].message == (
        "(not run) scale already changed rail 3 times in this request (scale rail 1,1,2.5; scale rail 10,1,1; scale "
        "rail 1,1,0.4), and it would change it again from where it is now. To set its size outright: size rail "
        "2.5,0.1,0.1 (it is 1x0.1x0.1m now). Else answer now with what is done.")


def test_an_object_named_as_a_place_is_not_what_the_file_holds(c3d):
    """'put it on the floor (z=0) ... export it as rock_game.glb' with an object called floor: the file holds the
    rock, never the floor alone; 'both together' is everything."""
    a = A()
    ses = session(c3d, "add sphere rock 1 --at 0,0,1; add plane floor 4")
    assert a.file_line("rock_game.glb", BENCH["rock-game"], ses) == "export rock_game.glb --obj rock"
    ses = session(c3d, "new; add cube crate 0.64; add cylinder lantern 0.2 --height 0.6 --at 2,0,0; add plane floor 4")
    assert a.file_line("crate_lantern.glb", BENCH["lantern-crate"], ses) == "export crate_lantern.glb --obj " \
                                                                               "lantern,crate"
    assert a.file_line("x.glb", "Put the lantern on top of the crate and export both as x.glb.", ses) == \
        "export x.glb --obj lantern,crate"
    assert a.file_line("x.glb", "Export it all as x.glb.", ses) == "export x.glb"
    assert a.file_line("rock.glb", "Export the rock for Mixxer as rock.glb.", session(c3d, "new; add ico rock 1")) == \
        "export rock.glb mixxer"


def test_an_object_its_file_calls_otherwise_has_one_key_and_one_name(c3d):
    """io: crate.glb opened as crate keeps its file's node name 'asset' (name_in_file): lines and requests that say
    'asset' reach the crate (Scene.get, registry._object_words), so its edits count once and its file is named."""
    a = A()
    ses = session(c3d, "add cube crate 0.64; add sphere ball 0.3 --at 2,0,0")
    ses.scene.objects["crate"].meta["name_in_file"] = "asset"
    assert a.edit_key("scale asset 2", ses) == a.edit_key("fit CRATE 1", ses) == ("size", "crate")
    assert a.edit_key("rotate asset z 90", ses) == ("rotate", "crate")
    assert a.file_line("low.glb", "Make the asset lighter and export it as low.glb.", ses) == "export low.glb --obj crate"


# ---- review fixes: the file to write, the size guard's words, text mode, notes that fired on look-alike words

def test_the_loop_writes_the_file_the_request_types_never_over_its_input(c3d, _isolated_data, tmp_path, monkeypatch):
    """'Import <d>/models/rock.glb, make it red and export it as <d>/done/rock.glb': the note and the loop's own export
    took the first rock.glb typed, the input, and wrote over it; done/rock.glb was never made."""
    a = A()
    monkeypatch.chdir(tmp_path)
    req = "Import ~/Downloads/rock.glb, make it red and export it as rock.glb."
    assert a._typed_path(req, "rock.glb") == "rock.glb"
    assert a.request_notes(req, session(c3d, "add ico rock 1"))[-1].endswith("As the last step: export rock.glb")
    two = session(c3d, "new; add ico rock 1; add cone tree 1 --at 3,0,0")              # (the clause of the output)
    assert a.file_line("rock.glb", "Import ~/Downloads/rock.glb, then export the tree as rock.glb.", two) == \
        "export rock.glb --obj tree"
    (tmp_path / "models").mkdir()
    (tmp_path / "done").mkdir()
    src, dst = tmp_path / "models" / "rock.glb", tmp_path / "done" / "rock.glb"
    good, out = c3d(f"new; add ico rock 1; export {src}")
    assert good, out[-1]["message"]
    before = src.read_bytes()
    said = "The rock is red."
    fake = Script(call("c3d", command=f"import {src} rock"), call("color", obj="rock", color="red"), {"content": said},
                  {"content": said})
    run = a.run_agent(f"Import {src}, make it red and export it as {dst}.", session(c3d, "new"), client=fake)
    assert fake.bodies[3]["messages"][-1]["content"].endswith(f"Call: export {dst}.")
    assert run.steps[-1].auto and run.steps[-1].line == f"export {dst}" and dst.is_file() and run.missing == []
    assert src.read_bytes() == before
    good, out = c3d("new; add ico rock 1; export rock.glb")              # (in the out folder, where import finds it)
    assert good
    before = open(out_file(_isolated_data, "rock.glb"), "rb").read()
    fake = Script(call("color", obj="rock", color="red"), {"content": "Done."}, {"content": "Done."})
    run = a.run_agent("Load rock.glb, make it red and save it as rock.glb.", session(c3d, "new; import rock.glb rock"),
                      client=fake)
    assert fake.bodies[2]["messages"][-1]["content"].endswith("Call: export rock.glb.")      # (asked: the model may)
    assert not any(s.auto for s in run.steps) and run.missing == ["rock.glb"]                # (the loop never does)
    assert run.answer == ("Done. Not written: rock.glb (the request reads that file, and the agent never writes over "
                          "it).")
    assert open(out_file(_isolated_data, "rock.glb"), "rb").read() == before
    fake = Script(call("color", obj="rock", color="red"), {"content": "Done."}, {"content": "Done."})
    run = a.run_agent("Make it red and export it as rock.glb.", session(c3d, "new; import rock.glb rock"), client=fake)
    assert run.answer == "Done. Not written: rock.glb (rock came from that file, and the agent never writes over it)."
    assert open(out_file(_isolated_data, "rock.glb"), "rb").read() == before


def test_a_file_the_request_reads_is_never_a_file_to_write(c3d, tmp_path):
    """'Load the file statue.obj, stand it up and export it for Blender.': statue.obj was read as the file to write,
    and after the second answer the loop exported over it."""
    a = A()
    for r, want in (("Load the file statue.obj, stand it up and export it for Blender.", []),
                    ("Import the model named rock.glb, reduce it to 500 triangles and export it as rock_low.glb.",
                     ["rock_low.glb"]),
                    ("Export ~/models/rock.glb as rock.ply.", ["rock.ply"]),
                    ("Save rock.glb as rock_red.glb.", ["rock_red.glb"]),
                    ("Export scan.ply to scan.glb for Blender.", ["scan.glb"]),
                    ("Open the file called scan.ply and save it as scan_clean.ply.", ["scan_clean.ply"]),
                    ("Fix the file ~/models/stairs.glb and export it.", []),
                    ("Apply the texture to crate.glb and export it.", []),
                    ("Export the rock, then fix the file broken.glb.", []),
                    ("Export it with its texture as x.glb.", ["x.glb"]),
                    ("Save it to a file named rock.glb.", ["rock.glb"]),
                    ("Export rock.glb", ["rock.glb"])):
        assert a.asked_files(r) == want, r
    src = tmp_path / "statue.obj"
    good, out = c3d(f"add cube statue 0.5,0.3,1.8; rotate statue x 90; export {src}")
    assert good, out[-1]["message"]
    before = src.read_bytes()
    said = "The statue is standing upright and exported for Blender."
    fake = Script(call("c3d", command=f"import {src} statue"), call("c3d", command="upaxis statue y"),
                  call("export", obj="statue", target="blender"), {"content": said}, {"content": said})
    run = a.run_agent(f"Load the file {src}, stand it up and export it for Blender.", session(c3d, "new"), client=fake)
    assert run.answer == said and len(fake.bodies) == 4 and not any(s.auto for s in run.steps) and run.missing == []
    assert src.read_bytes() == before


def test_the_size_guard_and_the_size_facts_name_one_line_that_runs(c3d):
    """After three scales the size fact said 'fit rock 2 height' and the third-change note 'another scale on it will
    not run'; the fit was then refused for scale's count and the run stopped. A refused fit offered its own result
    as the size line (a 0.25 m thick rail, gemma's 40 m floor), and a size line once size's own three were used."""
    a = A()
    ses = session(c3d, "add ico rock 1")
    fake = Script(*[call("scale", obj="rock", factor=f) for f in (1.5, 1.2, 1.2)],
                  call("fit", obj="rock", size=2, axis="height"), call("c3d", command="size rock 2,2,2"),
                  {"content": "ok"})
    run = a.run_agent("Make the rock 2 m tall and put it on the floor.", ses, client=fake)
    tool = tool_texts(fake)
    assert "the request asks for 2 m tall: fit rock 2 height" in tool[1]               # (a fit still runs then)
    # (D7: a round rock keeps its proportions, as the fit would: never the egg 'size rock 2.16,2.16,2')
    assert ("note: rock is 2.16 m tall now (size 2.16x2.16x2.16 m), and the request asks for 2 m tall: size rock "
            "2,2,2 (through the c3d tool)") in tool[2]
    assert "note: scale has now changed rock 3 times in this request; another fit or scale on it will not run." in \
        tool[2] and "fit rock" not in tool[2]
    assert tool[3] == (
        "not run: scale already changed rock 3 times in this request (scale rock 1.5; scale rock 1.2; scale rock 1.2), "
        "and fit and scale share one count: this fit would change it again from where it is now. To set its size "
        "outright: size rock 2,2,2 (it is 2.16x2.16x2.16m now; through the c3d tool). Else answer now with what "
        "is done.")
    assert run.steps[4].ok and run.stop == "answered" and abs(size_of(ses, "rock")[0][2] - 2) < 1e-6
    ses = session(c3d, "new; add cube post 0.1; add cube rail 0.1 --at 1,0,0")      # qwen3.8's rail, then a fit
    fake = Script(*[call("scale", obj="rail", factor=f) for f in FENCE_SCALES[:3]],
                  call("fit", obj="rail", size=2.5, axis="longest"), {"content": "ok"})
    run = a.run_agent(BENCH["fence"], ses, client=fake)
    assert "To set its size outright: size rail 2.5,0.1,0.1 (it is 1x0.1x0.1m now; through the c3d tool)" in \
        run.steps[3].message
    ses = session(c3d, "new; add cube rail 0.1")                                     # size's own three are used
    fake = Script(*[call("c3d", command=f"size rail {x},0.1,0.1") for x in (2, 2.4, 2.6)],
                  call("fit", obj="rail", size=2.5, axis="longest"), {"content": "ok"})
    run = a.run_agent("Make the rail 2.5 m long and 0.1 m square.", ses, client=fake)
    assert run.steps[3].message == (
        "(not run) size already changed rail 3 times in this request (size rail 2,0.1,0.1; size rail 2.4,0.1,0.1; "
        "size rail 2.6,0.1,0.1), and fit and size share one count: this fit would change it again from where it is "
        "now. Answer now with what is done.")
    assert "another size, fit or scale on it will not run" in tool_texts(fake)[2]
    assert "asks for 2.5 m long" not in tool_texts(fake)[2]                         # (no line that would not run)


def test_text_mode_runs_lines_that_use_names_made_before_them(c3d, _isolated_data):
    """The table's 'add cube top ...' then 'move top ...' never ran in text mode (top was no object yet), and the
    lines became the answer: 0 steps."""
    a = A()
    ses = session(c3d)
    lines = "add cube top 1.2,0.8,0.05\nmove top 0,0,0.7\nadd cube leg1 0.05,0.05,0.7\nmove leg1 -0.575,-0.375,0"
    fake = Script({"content": "", "eval_count": 88}, {"content": "", "eval_count": 88}, {"content": lines},
                  {"content": "The table is built."}, {"content": "The table is built."})
    run = a.run_agent(BENCH["table"], ses, client=fake)
    assert [s.line for s in run.steps[:4]] == lines.split("\n") and all(s.ok and s.via_text for s in run.steps[:4])
    assert run.answer.startswith("The table is built.") and abs(size_of(ses, "top")[2][2] - 0.75) < 1e-6
    # (since RT3: one leg of the four, asked once at the answer, then the loop adds the three left itself)
    assert _asked(fake) == ["Not done yet: the request's top stands on 4 legs, and the scene has 1 (leg1). Call: add "
                            "cube leg 0.05,0.05,0.7 --at 0.575,0.375,0; add cube leg 0.05,0.05,0.7 --at -0.575,0.375,0; "
                            "add cube leg 0.05,0.05,0.7 --at 0.575,-0.375,0."]
    assert [s.auto for s in run.steps[4:]] == [True] * 3 and not run.lacks
    assert "not on the floor yet" not in fake.bodies[3]["messages"][-1]["content"]   # (the top is raised on purpose)
    ses = session(c3d, "new; add cube crate 0.64; add cylinder lantern 0.2 --height 0.6 --at 2,0,0")
    block = "```c3d\nmove lantern --onto crate\nexport crate_lantern.glb --obj lantern,crate\n```"
    fake = Script({"content": ""}, {"content": ""}, {"content": "Sure:\nmove lantern --onto crate"}, {"content": block},
                  {"content": "Done."})
    run = a.run_agent(BENCH["lantern-crate"], ses, client=fake)
    assert fake.bodies[3]["messages"][-1]["content"] == a.TEXT_AGAIN                  # (once: no line ran)
    assert [s.line for s in run.steps] == ["move lantern --onto crate", "export crate_lantern.glb --obj lantern,crate"]
    assert run.answer == "Done." and run.missing == []
    lists = "export x.glb --obj lantern,crate\nadd sphere ball 0.3 --onto floor\narray ball 3 1,0,0\nmove ball_3 0,0,1"
    assert len(a.calls_from_text(lists, loose=True, scene=ses.scene)) == 4
    assert a.calls_from_text("ground it", loose=True, scene=ses.scene) == []


def test_the_side_note_needs_a_part_put_on_a_side(c3d):
    """'lying on its nose', 'turn it so the front of the car faces the camera' and 'so its nose points the other way'
    got the --side note, move as a hint and a move tool."""
    a = A()
    note = ("To put a part on another's front, back or side, pointing out of it: move <obj> --onto <other> --side "
            "front (add takes --onto and --side too).")
    ses = session(c3d, "add cube car 1")
    for r in ("The figure came in lying on its nose. Stand it up on the floor.",
              "The car faces +y; turn it so the front of the car faces the camera.",
              "Turn the statue so the back of its head faces the wall.",
              "Rotate the car half a turn so its nose points the other way and export it as car.glb.",
              "The car came in lying on its side; stand it up."):
        assert note not in a.request_notes(r, ses) and "move" not in a.request_hints(r, scene=ses.scene), r
        assert "move" not in tools_of(a.build_tools(r, ses.scene)), r
    for r in (BENCH["snowman"], "Put a sign on the front of the wall.", "Add a handle on the side of the box.",
              "Give the robot a carrot nose."):
        assert note in a.request_notes(r, ses), r


def test_build_floor_facts_name_only_parts_the_request_stands_on_the_floor(c3d):
    """gemma's table top raised before its legs, its fence rail moved to the post tops, the builder's own '--at
    0,0,0.7' top and qwen3.8's snowman nose all heard 'X is not on the floor yet ... ground X puts it on the floor'."""
    a = A()
    replays = (("table", ["add cube table_top 1.2,0.8,0.05", "move table_top 0,0,0.7", "add cube leg1 0.05,0.05,0.7",
                          "move leg1 -0.575,-0.375,0"]),
               ("table", ["add cube top 1.2,0.8,0.05 --at 0,0,0.7",
                          "add cube leg1 0.05,0.05,0.7 --at -0.575,-0.375,0"]),
               ("fence", ["add cube post1 0.1,1,0.1", "array post1 6 [0.5,0,0]", "add cube rail 2.5,0.1,0.1",
                          "move rail 0,0,1", "move rail --to 1.25,0,1"]),
               ("snowman", ["add sphere bottom --radius 0.5", "add sphere middle --radius 0.35",
                            "add sphere top --radius 0.25", "add cone nose --radius 0.08", "move middle --to 0,0,0.85",
                            "move top --to 0,0,1.45", "move nose --to 0,-0.25,1.45", "rotate nose x 90"]))
    for job, lines in replays:
        fake = Script(*[call("c3d", command=ln) for ln in lines], {"content": "ok"})
        run = a.run_agent(BENCH[job], session(c3d, "new"), client=fake)
        assert all(s.ok for s in run.steps), [s.message for s in run.steps]
        assert not any("not on the floor yet" in t for t in tool_texts(fake)), (job, lines)
    fake = Script(call("c3d", command="add cube post 0.1,0.1,1 --at 0,0,0.5"), {"content": "ok"})
    a.run_agent(BENCH["fence"], session(c3d, "new"), client=fake)                    # (a post the fence stands up)
    assert "note: post is not on the floor yet: it floats 0.50 m above it. ground post puts it on the floor" in \
        tool_texts(fake)[0]
    fake = Script(call("c3d", command="add torus ring 0.3 --upright --at 0,0,0.5"), {"content": "ok"})
    a.run_agent(BENCH["ring"], session(c3d, "new"), client=fake)                     # ('Make a gold ring: ... on the floor')
    assert "note: ring is not on the floor yet" in tool_texts(fake)[0]
    assert {"post", "posts"} <= a.floor_parts(BENCH["fence"]) and "rail" not in a.floor_parts(BENCH["fence"])
    assert "legs" in a.floor_parts(BENCH["table"]) and "top" not in a.floor_parts(BENCH["table"])


def test_a_multiplier_that_only_describes_sets_no_size(c3d):
    """'The tree is twice as tall as the 2 m house; make the house red.' got 'fit house 4 height', and 'scale house
    2' would have become that fit; a multiplier with no length to work from dropped the request's one plain size."""
    a = A()
    ses = session(c3d, "add cube house 2,2,2")
    for r in ("The tree is twice as tall as the 2 m house; make the house red.",
              "The old crate was half as tall as the 1.8 m man. Paint this crate blue."):
        assert a._size_spec_ex(r) is None and a.request_notes(r, ses) == [], r
        assert a.times_scale("scale house 2", ses, r) is None and a.times_scale("scale house 0.5", ses, r) is None
    assert a._size_spec("Make the post 2 m tall and the rail twice as long as the post.") == (2.0, "tall")
    two = session(c3d, "new; add cube wagon 1.12,3.2,1.4667; add cube character 0.5,0.3,1.86 --at 3,0,0")
    assert a.request_notes(BENCH["wagon-scale"], two)[0].startswith("1.5 times as tall as 1.86 m is 2.79 m tall: fit "
                                                                    "wagon 2.79 height")
    assert a.request_notes("Make it twice as tall as the 2 m door.", two)[0].startswith(
        "2 times as tall as 2 m is 4 m tall: fit <obj> 4 height")                     # (no clause names one)


def test_a_glowing_light_is_no_glow_to_make(c3d):
    """'lit by a soft glowing lamp' got the glowing-letters note and, after 'color ball red', the fact 'material ball
    neon': the ball would glow instead of a light."""
    a = A()
    note = "Glowing: text <words> --glow makes glowing letters; for any other mesh: material <obj> neon <colour>."
    for r in ("Add a red ball on the floor, lit by a soft glowing lamp above it.",
              "Add a light that glows orange above the ball.", "Make the lamps glowing and the ball red."):
        assert note not in a.request_notes(r) and '"glow"' not in json.dumps(a.build_tools(r)), r
    assert note in a.request_notes("Make glowing light blue letters that say HI.")
    fake = Script({"calls": [("add", {"shape": "sphere", "name": "ball", "size": 0.6})]},
                  call("color", obj="ball", color="red"), {"content": "ok"})
    a.run_agent("Add a red ball on the floor, lit by a soft glowing lamp above it.", session(c3d), client=fake)
    assert len(tool_texts(fake)) == 2 and not any("nothing glows yet" in t or "neon" in t for t in tool_texts(fake))


def test_wheels_get_no_ring_note_and_hints_need_their_scene(c3d, tmp_path):
    """'stand it up on its wheels' got the torus note; 'static' pointed at unrig and 'base' / 'platform' at clean in
    any scene ('a static camera', 'a stage platform')."""
    a = A()
    for r in ("The car came in lying on its side; stand it up on its wheels and export it as car.glb.",
              "Stand the bike upright on its wheels."):
        assert not any("torus" in n for n in a.request_notes(r)), r
    assert "face" in a.request_hints("Stand the car upright on its wheels, facing the front.")
    assert any("--upright" in n for n in a.request_notes(BENCH["ring"]))
    rock = session(c3d, "add ico rock 1").scene
    assert a.request_hints("Add a static camera 4 m in front of the rock, looking at it.", scene=rock) == []
    assert "clean" not in a.request_hints("Build a stage platform 4 m wide and put a red ball on it.", scene=rock)
    assert "clean" not in a.request_hints("Put the statue on a base 0.5 m tall in the middle of the floor.", scene=rock)
    import rigkit
    rigkit.rigged_glb(tmp_path / "ranger.glb")
    rigged = session(c3d, f"new; import {tmp_path / 'ranger.glb'} character").scene
    assert "unrig" in a.request_hints("Make it one static mesh.", scene=rigged)


def test_a_key_that_says_no_never_turns_its_flag_on(c3d):
    """_canon's near-miss read 'no_force' as --force, 'not_upright' as --upright, 'keep_texture_off' as
    --keep-texture: the opposite of what was asked."""
    a = A()
    from chimera3d import registry as R
    for name, args, want in (("ground", {"obj": "rock", "no_force": True}, "ground rock --no-force"),
                             ("add", {"shape": "torus", "not_upright": True}, "add torus --no-upright"),
                             ("subdivide", {"obj": "rock", "unsmooth": True}, "subdivide rock --no-smooth"),
                             ("color", {"obj": "rock", "color": "red", "keep_texture_off": True},
                              "color rock red --no-keep-texture"),
                             ("decimate", {"obj": "rock", "amount": 500, "remove_edges": True},
                              "decimate rock 500 --no-keep-edges"),
                             ("ground", {"obj": "rock", "no_force": False}, "ground rock --force")):
        assert a.call_to_lines(name, args)[0] == [want], (name, args)
    for cmd in R.ordered_commands():                    # (no command's yes/no arg is ever turned on by a 'no' key)
        for arg in (x for x in cmd.args if x.type == "bool" and cmd.group != "help"):
            n = arg.name.replace("-", "_")
            for key in (f"no_{n}", f"not_{n}", f"un{n}", f"no{n}", f"non_{n}", f"{n}_off", f"dont_{n}", f"never_{n}"):
                try:
                    lines = a.call_to_lines(cmd.name, {"obj": "rock", key: True})[0]
                except C3DError:
                    continue
                assert not any(f"--{arg.name}" in ln.split() for ln in lines), (cmd.name, key, lines)
    ses = session(c3d, "add ico rock 1 --at 0,0,1")
    assert ses.run_line("ground rock --no-force").message.startswith("ground rock")


def test_center_on_the_floor_never_moves_it_sideways(c3d):
    """'center rock z' on a rock the request puts on the floor next to a tree became 'center rock xy', which moved
    it into the tree."""
    a = A()
    ses = session(c3d, "add cone tree 1; add ico rock 1 --at 3,0,0.5; ground rock")
    req = "Put the rock on the floor next to the tree."
    assert a.center_floor("center rock z", ses, req) is None
    assert a.gate("center rock z", ses, req) == (
        "not run: rock stands on the floor, as the request asks, and center rock z would put its middle at z=0, half "
        "of it under the floor. If the request is done, answer now in one sentence.")
    assert a.center_floor("center rock xz", ses, req) == ("center rock x",
                                                         "read as x: the request puts it on the floor")
    run = a.run_agent(req, ses, client=Script(call("c3d", command="center rock z"), {"content": "ok"}))
    d, lo, hi = size_of(ses, "rock")
    assert run.steps[0].message.startswith("(not run) rock stands on the floor") and lo[0] > 2 and abs(lo[2]) < 1e-6


def test_a_move_given_x_y_z_keys_moves_by_them(c3d):
    """'move' with Blender-style x/y/z keys became 'move top' (an error) with 'ignored' notes; 'target' with a point
    became an object name."""
    a = A()
    assert a.call_to_lines("move", {"obj": "top", "x": 0, "y": 0, "z": 0.7}) == (
        ["move top 0,0,0.7"], ["read x, y, z as the offset 0,0,0.7"])
    assert a.call_to_lines("move", {"obj": "top", "z": 0.7})[0] == ["move top 0,0,0.7"]
    assert a.call_to_lines("move", {"obj": "top", "target": [0, 0, 1]})[0] == ["move top --to 0,0,1"]
    assert a.call_to_lines("move", {"obj": "ball", "target": "top"})[0] == ["move ball --onto top"]
    ses = session(c3d, "add cube top 1")
    assert ses.run_line("move top 0,0,0.7").message.startswith("move top: center 0,0,1.2")


def test_notes_never_fire_on_look_alike_words(c3d):
    """A pose, a turn, a multiplier that only describes, a glowing lamp, wheels and a file the request reads get no
    note: each note is for its own words."""
    a = A()
    ses = session(c3d, "add sphere rock 1")
    for r in ("The figure came in lying on its nose. Stand it up on the floor.",
              "The car faces +y; turn it so the front of the car faces the camera.",
              "The tree is twice as tall as the 2 m house; make the house red.",
              "Add a red ball, lit by a soft glowing lamp above it.",
              "Stand the bike upright on its wheels.",
              "Load the file statue.obj and stand it up.",
              "Import the model named rock.glb and paint it red."):
        assert a.request_notes(r, ses) == [], r


# ---- final review: the agent loop (D1-D9, E1, E2, C12) and hydra:1.0's own runs on the bench jobs (RM1-RM6)

SNOWMAN_LINES = ["add sphere bottom_sphere --radius 0.5", "add sphere middle_sphere --radius 0.35 --onto bottom_sphere",
                 "add sphere top_sphere --radius 0.25 --onto middle_sphere", "color all white",
                 "add cone nose 0.1,0.1,0.2 --color orange", "move nose --to 0,-0.1,1.95"]
RIFLE = "add cube rifle 0.238,0.9,0.176; move rifle -0.087,-0.173,-0.071; apply rifle"   # (its grip, the origin, at 0,0,0;
#   moved, so apply bakes it: a part as add made it has nothing to bake)
RIFLE_TURNED = ([-0.032, -0.277, -0.071], [0.206, 0.623, 0.105])                    # (the bench's box after the turn)


def _boxed(ses, name, want, tol=2e-3):
    lo, hi = ses.scene.bounds(ses.scene.objects[name])
    return all(abs(float(a) - b) < tol for a, b in zip(list(lo) + list(hi), want[0] + want[1]))


def test_d1_an_answer_naming_an_offered_line_gets_the_whole_line(c3d):
    """The answer check cut every line to the verb, a word and two more: the snowman's 'move nose --onto top_sphere
    --side front' was quoted and then run without --side (the nose went on top), rotate's '--about 1,0,0' was lost,
    and a refusal's '... --force' line would have run on its own."""
    a = A()
    said = "Done: move nose --onto top_sphere --side front puts the nose on the front."
    fake = Script(*[call("c3d", command=ln) for ln in SNOWMAN_LINES], {"content": said}, {"content": said})
    ses = session(c3d)
    run = a.run_agent(BENCH["snowman"], ses, client=fake)
    assert fake.bodies[7]["messages"][-1]["content"] == (
        "Your answer names 'move nose --onto top_sphere --side front', which has not run. If it is needed, call it "
        "now; else answer again without it.")
    assert run.steps[-1].line == "move nose --onto top_sphere --side front" and run.steps[-1].via_text
    assert size_of(ses, "nose")[2][1] < -0.2                                   # (on the head's front, not its top)
    # a shortened mention of a line that ran is that line: no question, and the nose stays on the front
    fake = Script(*[call("c3d", command=ln) for ln in SNOWMAN_LINES + ["move nose --onto top_sphere --side front"]],
                  {"content": "Done: I used move nose --onto top_sphere, which put the nose on."})
    ses = session(c3d, "new")
    run = a.run_agent(BENCH["snowman"], ses, client=fake)
    assert len(fake.bodies) == 8 and run.stop == "answered" and size_of(ses, "nose")[2][1] < -0.2
    # rotate's turn-about-a-point line keeps its point
    ses = session(c3d, "new; add cube rock 1 --at 3,0,0")
    said = "Done with rotate rock z 90 --about 1,0,0."
    fake = Script(call("c3d", command="rotate rock --about 1 0 0"), {"content": said}, {"content": said})
    run = a.run_agent("Turn the rock (object rock) a quarter turn about the vertical axis around the point 1,0,0.", ses,
                      client=fake)
    assert run.steps[-1].line == "rotate rock z 90 --about 1,0,0" and tuple(ses.scene.objects["rock"].location) == (
        1.0, 2.0, 0.5)
    # a line with --force goes past a refusal: asked about once, never run for the model
    ses = session(c3d, "new; add cube slab 2,2,0.03 --at 0,0,-0.28; add cube body 0.4,0.3,0.5 --at 0,0,-0.25; "
                       "join slab body --name robot")
    said = "Done: cut robot z 0.03 --force removed it."
    fake = Script(call("c3d", command="cut robot z 0.03 above"), {"content": said}, {"content": said})
    run = a.run_agent("The robot (object robot) came from a 3D generator on a 3 cm slab. Remove the slab and export it "
                      "as robot_only.glb.", ses, client=fake)
    assert "Your answer names 'cut robot z 0.03 --force'" in fake.bodies[2]["messages"][-1]["content"]
    assert not any("--force" in s.line for s in run.steps) and run.stop == "answered"
    assert a.unrun_claim("Run move nose --onto top_sphere --side back.", [a.Step(
        "c3d", {}, "move nose --to 0,0,1", True, "...: to put it on top_sphere's front instead: move nose --onto "
        "top_sphere --side front")]) is None                                   # (a cut or another side: no claim)


def test_d2_the_loops_file_holds_the_copies_this_run_made_and_a_whole_build(c3d, _isolated_data):
    """The loop's own export and its 'Call:' line narrowed the file to the object the request names: a row of five
    crates was written as one crate (even over a right file the model wrote), the table as its top, the robot as its
    head."""
    a = A()
    req = "The crate (object crate) is a game prop. Make a row of five crates along x, 1.5 m apart, and export the " \
          "row as crate_row.glb."
    said = {"content": "The row of five crates is made."}
    ses = session(c3d, "add cube crate 0.64; add cube crate2 0.3 --at 0,3,0")       # (crate2: not the row's)
    fake = Script(call("c3d", command="array crate 5 1.5,0,0"), said, said)
    run = a.run_agent(req, ses, client=fake)
    assert fake.bodies[2]["messages"][-1]["content"].endswith(
        "Call: export crate_row.glb --obj crate,crate_2,crate_3,crate_4,crate_5.")
    assert run.steps[-1].auto and run.steps[-1].message.startswith("exported 5 objects")
    # a file out of date: the model's own export again, never a narrower one
    ses = session(c3d, "new; add cube crate 0.64")
    req2 = req.replace("export the row as crate_row.glb", "export them as crates.glb")
    fake = Script(call("c3d", command="array crate 5 1.5,0,0"), call("c3d", command="export crates.glb"),
                  call("c3d", command="color all brown"), said, said)
    run = a.run_agent(req2, ses, client=fake)
    assert fake.bodies[4]["messages"][-1]["content"] == (
        "Not done yet: the request asks for crates.glb, and it was written before 'color all brown' changed the "
        "scene. Call: export crates.glb.")
    assert run.steps[-1].auto and run.steps[-1].line == "export crates.glb" and \
        run.steps[-1].message.startswith("exported 5 objects")
    # a build from an empty scene: the whole build, though its top is called 'table'
    lines = ["add cube table 1.2,0.8,0.05 --at 0,0,0.7"] + [
        f"add cube leg{i} 0.05,0.05,0.7 --at {x},{y},0" for i, (x, y) in
        enumerate(((0.575, 0.375), (-0.575, 0.375), (0.575, -0.375), (-0.575, -0.375)), 1)]
    fake = Script(*[call("c3d", command=ln) for ln in lines], {"content": "The table is built."},
                  {"content": "The table is built."})
    run = a.run_agent(BENCH["table"] + " Export the table as table.glb.", session(c3d, "new"), client=fake)
    assert run.steps[-1].auto and run.steps[-1].line == "export table.glb" and "exported 5 objects" in \
        run.steps[-1].message
    fake = Script({"calls": [("add", {"shape": "sphere", "name": "sphere", "size": 0.5, "color": "red",
                                      "onto": "rock"})]}, {"content": "Done."}, {"content": "Done."})
    run = a.run_agent("Add a red sphere on top of the rock and export the sphere as ball.glb.",
                      session(c3d, "new; add ico rock 1"), client=fake)              # (a build in a scene: as named)
    assert run.steps[-1].auto and run.steps[-1].line == "export ball.glb --obj sphere"
    # the pieces a separate made of the robot the request names
    ses = session(c3d, "new; add cube slab 2,2,0.03; add cube body 0.4,0.3,0.5 --at 0,0,0.03; add sphere head 0.3 "
                       "--at 0,0,0.6; join slab body head --name robot")
    fake = Script(call("c3d", command="separate robot"), {"content": "Done."}, {"content": "Done."})
    run = a.run_agent("Remove the slab under the robot (object robot) and export it as robot_only.glb.", ses,
                      client=fake)
    made = run.steps[0].made
    assert made and run.steps[-1].auto and run.steps[-1].line == "export robot_only.glb", [s.line for s in run.steps]


def test_d3_e2_a_static_mesh_file_written_with_its_skeleton_is_asked_for(c3d, _isolated_data, tmp_path):
    """rig-static: R5's passing lines (decimate, fit, ground, export) now write a skinned file, since a rig is kept on
    import; the answer 'one static mesh' was taken. The model's own export is checked too: asked once, with the unrig
    line; and answered again, the answer says what the file holds (never 'Not written': it is written)."""
    a = A()
    import rigkit
    rigkit.rigged_glb(tmp_path / "ranger.glb")
    lines = [call("decimate", obj="character", amount=15000), call("fit", obj="character", size=1.8, axis="height"),
             call("c3d", command="ground character"), call("export", obj="character", file="ranger_static.glb")]
    said = {"content": "The character is one static mesh, 1.8 m tall, on the floor, exported as ranger_static.glb."}
    ses = session(c3d, f"import {tmp_path / 'ranger.glb'} character")
    fake = Script(*lines, said, call("c3d", command="unrig character"),
                  call("export", obj="character", file="ranger_static.glb"), {"content": "Done."})
    run = a.run_agent(BENCH["rig-static"], ses, client=fake)
    assert fake.bodies[5]["messages"][-1]["content"] == (
        "Not done yet: ranger_static.glb was written with character's skeleton (3 bones, 2 animations), and the "
        "request asks for a static mesh. Call: unrig character; export ranger_static.glb --obj character.")
    doc = glb_json(out_file(_isolated_data, "ranger_static.glb"))
    assert run.missing == [] and not doc.get("skins") and not doc.get("animations")
    ses = session(c3d, f"new; import {tmp_path / 'ranger.glb'} character")
    run = a.run_agent(BENCH["rig-static"], ses, client=Script(*lines, said, said))
    assert run.answer == said["content"] + (
        " ranger_static.glb was written with character's skeleton (3 bones, 2 animations), and the request asks for a "
        "static mesh: unrig character, then export ranger_static.glb --obj character.")
    assert "Not written" not in run.answer and run.missing == [] and not any(s.auto for s in run.steps)
    assert a.rigged_files(["ranger_static.glb"], run.steps, BENCH["rig-short"], ses) == []    # (it keeps its rig)


def test_d4_rm3_a_radius_request_gets_add_s_radius(c3d):
    """The snowman's and the stage's add tools showed no radius, though the note said to use --radius; hydra:1.0's
    'add sphere snowman_bottom 0.5' made a 0.5 m ball for radius 0.5 (RM3)."""
    from chimera3d.scene import Scene
    a = A()
    for job in ("snowman", "stage"):
        props = tools_of(a.build_tools(BENCH[job], Scene()))["add"]["parameters"]["properties"]
        assert "radius" in props and not re.search(r"\d", props["radius"]["description"]), job
    assert "radius" not in tools_of(a.build_tools(BENCH["table"], Scene()))["add"]["parameters"]["properties"]
    assert any("the add tool's radius" in n for n in a.request_notes(BENCH["snowman"], session(c3d)))
    # (review F11) a run with no add tool hears only the line form: Ollama drops a call to a tool that is not there
    ses = session(c3d, "new; add sphere ball 0.4")
    req = "Make the ball's radius 0.5 m."
    assert "add" not in tools_of(a.build_tools(req, ses.scene))
    assert [n for n in a.request_notes(req, ses) if "radius" in n] == [
        "add takes a size, which is a width (a diameter): a ball of radius 0.3 is size 0.6 (add sphere ball 0.6), or "
        "give the radius itself (--radius 0.3 in a line)."]
    # hydra's own calls, with the radius the tool now shows: the bench's 1, 0.7 and 0.5 m spheres, stacked
    calls = [("add", {"shape": "sphere", "name": "snowman_bottom", "radius": 0.5, "color": "white"}),
             ("add", {"shape": "sphere", "name": "snowman_middle", "radius": 0.35, "color": "white",
                      "onto": "snowman_bottom", "side": "top"}),
             ("add", {"shape": "sphere", "name": "snowman_top", "radius": 0.25, "color": "white",
                      "onto": "snowman_middle", "side": "top"}),
             ("add", {"shape": "cone", "name": "snowman_nose", "size": 0.1, "color": "orange", "onto": "snowman_top",
                      "side": "front"})]
    ses = session(c3d, "new")
    run = a.run_agent(BENCH["snowman"], ses, client=Script(*[{"calls": [c]} for c in calls], {"content": "Done."}))
    assert run.steps[0].line == "add sphere snowman_bottom --radius 0.5 --color white" and all(s.ok for s in run.steps)
    assert [round(float(size_of(ses, n)[0][0]), 3) for n in ("snowman_bottom", "snowman_middle", "snowman_top")] == [
        1.0, 0.7, 0.5]
    assert abs(size_of(ses, "snowman_top")[1][2] - 1.7) < 1e-3 and size_of(ses, "snowman_nose")[2][1] < -0.2


def test_d5_a_placement_still_runs_after_three_moves_by_an_offset(c3d):
    """Move's inside note offers 'move nose --onto head --side front', and the repeat guard refused it after three
    offset moves of the nose with 'Answer now with what is done.' (review F10) The note and the refusal name the
    placement on the face the request puts the nose on (steps 4 and 5 offered '--side front'; step 6, the last, offered
    to rest it on top of the head), and following the note puts the nose on the front."""
    a = A()
    lines = ["add sphere body --radius 0.5", "add sphere head --radius 0.25 --onto body",
             "add cone nose 0.08,0.08,0.2 --color orange", "move nose 0,-0.2,1", "move nose 0,0,0.25",
             "move nose 0,0.1,0", "move nose --onto head --side front"]
    ses = session(c3d)
    run = a.run_agent(BENCH["snowman"], ses, client=Script(*[call("c3d", command=ln) for ln in lines],
                                                           {"content": "ok"}))
    msgs = [s.message for s in run.steps]
    assert run.steps[6].ok and not msgs[6].startswith("(not run") and size_of(ses, "nose")[2][1] < -0.2
    ses = session(c3d, "new")
    fake = Script(*[call("c3d", command=ln) for ln in lines[:6] + ["move nose 0,-0.1,0"]], {"content": "ok"})
    run = a.run_agent(BENCH["snowman"], ses, client=fake)
    assert "to rest it on head instead: move nose --onto head" in tool_texts(fake)[5]     # (the last offer: on top)
    assert ("note: move has now moved nose by an offset 3 times in this request; another move by an offset on it will "
            "not run. move nose --onto head --side front still runs (it puts it in one place).") in tool_texts(fake)[5]
    assert run.steps[6].message == (
        "(not run) move already changed nose 3 times in this request (move nose 0,-0.2,1; move nose 0,0,0.25; move "
        "nose 0,0.1,0), and it would change it again from where it is now. move nose --onto head --side front still "
        "runs (it puts nose in one place); else answer now with what is done.")
    assert a.edit_count("move nose --to 0,0,1", ("move", "nose"), {("move", "nose"): lines[3:6]}) == 0

    def follow(body):                                   # the model types the line the loop's note names
        note = next(x for x in body["messages"][-1]["content"].splitlines() if x.startswith("note: move has now"))
        return call("c3d", command=note.split(" still runs")[0].split(". ")[-1])
    ses = session(c3d, "new")
    run = a.run_agent(BENCH["snowman"], ses, client=Script(*[call("c3d", command=ln) for ln in lines[:6]], follow,
                                                           {"content": "ok"}))
    assert run.steps[6].line == "move nose --onto head --side front" and size_of(ses, "nose")[2][1] < -0.2
    assert a._offered_move("nose", ["...: move nose --onto head --side front", "...: move nose --onto head"],
                           "Put the lamp on the table.") == "move nose --onto head"    # (no side asked: the last)
    assert a._offered_move("nose", ["...: move nose --onto head --side front", "...: move nose --onto head --side "
                                    "bottom", "...: move nose --onto head"], BENCH["snowman"]) == \
        "move nose --onto head --side front"                                   # (never 'from the bottom up')


def test_d7_a_size_fact_sets_one_side_of_a_box_and_keeps_a_ball_round(c3d):
    """Before the shared count was used, the size fact always named a fit: gemma's 0.4x4x0.1 m floor heard 'fit floor 4
    width' and came out 4x40x1 m. A box add made gets its one side set; a ball, text or a model keeps its proportions
    (size ball 0.6,1,1 would make an egg)."""
    a = A()
    fake = Script(*[call("c3d", command=ln) for ln in ("add cube floor --size 4", "scale floor 0.1 1 0.025")],
                  {"content": "ok"})
    a.run_agent(BENCH["stage"], session(c3d), client=fake)
    assert ("note: floor is 0.40 m wide now (size 0.40x4.00x0.10 m), and the request asks for 4 m wide: size floor "
            "4,4,0.1 (through the c3d tool)") in tool_texts(fake)[1]
    ses = session(c3d, "new; add sphere ball 0.5; scale ball 2")
    req = "Make a red ball 0.6 m wide on the floor."
    assert a.size_notes(ses, req, "ball")[0].endswith(": fit ball 0.6 width")
    assert a.size_notes(ses, req, "ball", fit_ok=False)[0].endswith(": size ball 0.6,0.6,0.6 (through the c3d tool)")
    ses = session(c3d, "new; add cube wagon 1.12,3.2,1.4667")                           # (kept in proportion: a fit)
    assert a.size_notes(ses, "Make the wagon 2.79 m tall, keeping its proportions.", "wagon")[0].endswith(
        ": fit wagon 2.79 height")
    ses = session(c3d, "new; add cube post 0.1; scale post 0.1,1,1")               # (qwen3:4b's post: 0.01x0.1x0.1 m)
    assert a.size_notes(ses, BENCH["fence"], "post") == [
        "post is 0.10 m tall now (size 0.01x0.10x0.10 m), and the request asks for 1 m tall: size post 0.1,0.1,1 "
        "(through the c3d tool)"]                                                  # ('each 0.1 m square': all three)


def test_d8_a_part_hung_under_another_below_the_floor_raises_both(c3d):
    """A lamp hung under a low shelf heard 'ground lamp'; ground refuses and offers --force, which pushes the lamp up
    into the shelf. The pieces of one model a separate made get no floor facts either."""
    a = A()
    req = "Hang the lamp (object lamp) under the shelf (object shelf); the shelf stands on the floor."
    ses = session(c3d, "add cube shelf 1,0.3,0.05 --at 0,0,0.2; add cone lamp 0.2,0.2,0.4 --at 2,0,0")
    fake = Script(call("c3d", command="move lamp --onto shelf --side bottom"), {"content": "ok"})
    run = a.run_agent(req, ses, client=fake)
    tool = tool_texts(fake)[0]
    assert ("note: lamp hangs under shelf, 0.20 m below the floor (z=0); to raise both: move shelf 0,0,0.2; move lamp "
            "--onto shelf --side bottom") in tool and "ground lamp" not in tool
    # (the lines run as written: asked once, then, since RT2, the loop runs them itself)
    assert _asked(fake) == ["Not done yet: lamp hangs under shelf, 0.20 m under the floor (z=0). Call: move shelf "
                            "0,0,0.2; move lamp --onto shelf --side bottom."]
    assert [(s.line, s.auto, s.ok) for s in run.steps[-2:]] == [("move shelf 0,0,0.2", True, True),
                                                               ("move lamp --onto shelf --side bottom", True, True)]
    d, lo, hi = size_of(ses, "lamp")
    assert abs(lo[2]) < 1e-3 and abs(hi[2] - size_of(ses, "shelf")[1][2]) < 1e-3
    ses = session(c3d, "new; add cube slab 2,2,0.03; add cube body 0.4,0.3,0.5 --at 0,0,0.03; add sphere head 0.3 "
                       "--at 0,0,0.6; join slab body head --name robot")
    fake = Script(call("c3d", command="separate robot"), {"content": "ok"})
    a.run_agent("Remove the slab so only the robot is left, and put the robot on the floor (z=0) in the middle.", ses,
                client=fake)
    assert "not on the floor yet" not in tool_texts(fake)[0] and "ground robot" not in tool_texts(fake)[0]


def test_d9_a_side_given_in_other_words_reaches_side(c3d):
    """The move and add tools dropped a side given as direction, where, on_side or facing (the nose landed on top),
    read 'position' as a point ('front' is not a number) and 'the floor' as an object name."""
    a = A()
    for key, val in (("direction", "front"), ("where", "front"), ("on_side", "front"), ("facing", "-y"),
                     ("position", "the front"), ("side", "front side")):
        assert a.call_to_lines("move", {"obj": "nose", "onto": "head", key: val})[0] == [
            "move nose --onto head --side front"], key
    assert a.call_to_lines("move", {"obj": "nose", "onto": "head's front"})[0] == ["move nose --onto head --side front"]
    assert a.call_to_lines("add", {"shape": "cone", "name": "nose", "size": 0.1, "onto": "head",
                                   "location": "front"}) == (
        ["add cone nose 0.1 --onto head --side front"], ["read 'location' as --side front"])
    assert a.call_to_lines("move", {"obj": "table", "onto": "the floor"})[0] == ["move table --onto floor"]
    assert a.call_to_lines("add", {"shape": "sphere", "name": "ball", "radius": 0.3, "on": "the ground"})[0] == [
        "add sphere ball --radius 0.3 --onto ground"]
    assert a.call_to_lines("move", {"obj": "s", "onto": "table", "position": [1, 0, 0.3]})[0] == [
        "move s --to 1,0,0.3 --onto table"]                                          # (numbers stay a point)
    ses = session(c3d, "add sphere head 0.5; add cone nose 0.05,0.05,0.15 --at 2,0,0")
    assert ses.run_line(a.call_to_lines("move", {"obj": "nose", "onto": "head", "direction": "front"})[0][0]).message \
        .startswith("move nose: on the front (-y) of head")


def test_e1_a_turn_about_the_grip_gets_no_floor_fact(c3d):
    """Since rotate turns an imported prop about its origin, the rifle's box centre moves and its bottom (-0.07 m, as
    deep as before the turn) got 'to stand it on the floor: ground rifle', on a request that pins the grip at the
    origin and never names the floor; following it fails the job."""
    a = A()
    for line in ("rotate rifle z 180", "rotate rifle z 180 --about origin"):
        ses = session(c3d, "new; " + RIFLE)
        fake = Script(call("c3d", command=line), call("export", obj="rifle", file="rifle_turned.glb"),
                      {"content": "ok"})
        a.run_agent(BENCH["rifle-turn"], ses, client=fake)
        assert not any("ground rifle" in t for t in tool_texts(fake)), line
        assert _boxed(ses, "rifle", RIFLE_TURNED), line
    assert a.floor_notes({"box": (0.0, 0.0, 0.0)}, {"box": (-0.5, 0.0, 0.0)}, "center the box")        # (deeper)
    assert a.floor_notes({"box": (-0.07, 0.0, 0.0)}, {"box": (-0.07, 1.0, 0.0)}, "turn the box") == []
    assert a.floor_notes({"box": (-0.07, 0.0, 0.0)}, {"box": (-0.07, 1.0, 0.0)}, "put the box on the floor") == [
        "box's bottom is now 0.07 m below the floor (z=0); to stand it on the floor: ground box"]


def test_c12_a_glow_the_request_says_no_to_is_no_glow(c3d):
    """glow_words read 'no glow', 'make it not glow' and 'turn off the glow' as a glow to make: the text tool showed
    glow and the prompt said 'Glowing: text <words> --glow'."""
    a = A()
    for r in ("Make 3D text HELLO in pink, no glow", "Make the sign pink and make it not glow.", "It shouldn't glow.",
              "Turn off the glow.", "Remove the glow from the sign.", "Make a non-glowing sign.", "Turn the glow off.",
              "Make the letters without any glow."):
        assert not a.glow_words(r), r
        assert '"glow"' not in json.dumps(a.build_tools(r)) and not any("Glowing" in n for n in a.request_notes(r)), r
    for r in (BENCH["text"], "Don't forget to make it glow.", "Make the sign glow, not the post.",
              "Make a sign with no frame that glows."):
        assert a.glow_words(r), r


# ---- hydra:1.0's own runs (the real-model spot check after the merge): its lines, replayed

def test_rm1_a_face_after_the_requests_own_turn_does_not_undo_it(c3d, _isolated_data):
    """hydra:1.0 ran 'rotate rifle z 180 --about origin' (right: the grip stayed at the origin), then 'face rifle auto'
    ('faces the wrong way' pointed at face), which turned it back, and wrote the file unturned."""
    a = A()
    said = ("The rifle has been rotated 180° about its origin, its size remains unchanged, and it has been exported "
            "as rifle_turned.glb.")
    ses = session(c3d, RIFLE)
    fake = Script(call("rotate", obj="rifle", axis="z", degrees=180, about="origin"),
                  call("face", obj="rifle", axis="auto"), call("export", file="rifle_turned.glb", obj="rifle"),
                  {"content": said})
    run = a.run_agent(BENCH["rifle-turn"], ses, client=fake)
    assert [s.line for s in run.steps] == ["rotate rifle z 180 --about origin", "face rifle auto",
                                           "export rifle_turned.glb --obj rifle"]
    assert tool_texts(fake)[1] == (
        "not run: 'rotate rifle z 180 --about origin' turned rifle 180 degrees already, as the request asks, and face "
        "would turn it again. If the request is done, answer now in one sentence.")
    assert _boxed(ses, "rifle", RIFLE_TURNED) and run.stop == "answered" and run.missing == []
    good, out = c3d(f"new; import {out_file(_isolated_data, 'rifle_turned.glb')} back")
    assert good and _boxed(session(c3d), "back", RIFLE_TURNED)                    # (the file holds the turn)
    t = tools_of(a.build_tools(BENCH["rifle-turn"]))
    assert "face" not in t and "face" not in a.request_hints(BENCH["rifle-turn"])    # (the request gives the turn)
    assert "face" in a.request_hints("The car faces the wrong way; turn it so it faces the camera.")
    assert a.turn_angles(BENCH["rifle-turn"]) == [180.0] and a.turn_angles("a quarter turn") == [90.0]
    ses = session(c3d, "new; add cone statue 0.5 --height 2; rotate statue x 90; apply statue")
    assert a.turned_already("upaxis statue y", ses, "It lies on its back: stand it up and turn it 90 degrees.",
                            [a.Step("c3d", {}, "rotate statue z 90", True, "rotate statue: 90 deg", changed=True)]) \
        is None                                                                  # (lying words: upaxis still runs)
    tipped = [a.Step("c3d", {}, "rotate statue x 90", True, "rotate statue: 90 deg about x", changed=True)]
    assert a.turned_already("face statue auto", ses, "Tip the statue over 90 degrees and make it face the camera.",
                            tipped) is None                                      # (face turns about z: not that turn)
    assert a.turned_already("face statue auto", ses, "Turn the statue 90 degrees.", [a.Step(
        "c3d", {}, "rotate statue 0,0,-90", True, "rotate statue: ...", changed=True)]).startswith("not run:")


def test_rm2_a_run_stopped_for_repeating_itself_still_writes_the_named_file(c3d, _isolated_data, tmp_path):
    """hydra:1.0 on rig-static: unrig, ground, center (refused), decimate, then 'export ranger_static.glb mixxer --obj
    character' (Mixxer's name: ranger_static__mesh.glb) twice. The repeat stopped the run with no answer and no
    ranger_static.glb; at the step limit the line that writes it was nowhere."""
    a = A()
    import rigkit
    rigkit.rigged_glb(tmp_path / "ranger.glb")
    lines = ["unrig character", "ground character", "center character z", "decimate character 0.05",
             "export ranger_static.glb mixxer --obj character", "export ranger_static.glb mixxer --obj character"]
    ses = session(c3d, f"import {tmp_path / 'ranger.glb'} character")
    run = a.run_agent(BENCH["rig-static"], ses, client=Script(*[call("c3d", command=ln) for ln in lines],
                                                              {"content": "never read"}))
    assert run.stop == "repeating itself" and run.missing == []
    assert run.steps[-1].auto and run.steps[-1].line == "export ranger_static.glb" and run.steps[-1].ok
    doc = glb_json(out_file(_isolated_data, "ranger_static.glb"))
    assert not doc.get("skins") and not doc.get("animations")
    assert " 7. export ranger_static.glb (run for the request) -> exported character" in run.transcript()
    ses = session(c3d, f"new; import {tmp_path / 'ranger.glb'} character")         # (the repeat says which file)
    fake = Script(*[call("c3d", command=ln) for ln in lines[:2] + lines[3:]], {"content": "Done."})
    a.run_agent(BENCH["rig-static"].replace("ranger_static", "ranger_2"), ses, client=fake)
    said = tool_texts(fake)[-1]
    assert said.startswith("not run: you already ran this and the scene has not changed since (exported character for "
                           "mixxer: glb ") and said.endswith(
        "). Not done yet: the request asks for ranger_2.glb, and it is not written yet (this run wrote "
        "ranger_static__mesh.glb). Call: export ranger_2.glb.")
    ses = session(c3d, f"new; import {tmp_path / 'ranger.glb'} character")         # the step limit: the line is said
    run = a.run_agent(BENCH["rig-static"], ses, client=Script(*[call("c3d", command=ln) for ln in lines]), steps=5)
    assert run.stop == "step limit (5)" and run.missing == ["ranger_static.glb"]
    assert "not written: ranger_static.glb (the request names it): export ranger_static.glb" in run.transcript()


def test_rm4_rm5_an_answer_that_claims_what_the_scene_lacks_is_asked_once(c3d):
    """stage: no camera was ever added, and 'move product 0,0,0 --to 0,0,0' sank the sphere 0.30 m under the floor;
    ring: no material was set. Both answers claimed them and were taken. Now one ask names what is lacking and the
    lines that do it; the run ends right when the model runs them."""
    a = A()
    said = ("A small product stage is created: a 4 m wide floor plane at z=0, a red sphere (radius 0.3 m) resting on "
            "its center, a warm-coloured spotlight above the sphere, and a camera 4 m in front of the sphere (front "
            "-Y) looking at it.")
    hydra = [{"calls": [("add", {"shape": "plane", "name": "floor", "size": [4, 4, 0.01], "at": [0, 0, 0],
                                 "color": "gray"})]},
             {"calls": [("add", {"shape": "sphere", "name": "product", "size": 0.6, "at": [0, 0, 0], "color": "red",
                                 "onto": "floor"})]},
             call("move", obj="product", offset=[0, 0, 0], to=[0, 0, 0]),
             call("move", obj="floor", offset=[0, 0, 0], to=[0, 0, 0]),
             call("c3d", command="light --name main --at 0,0,4 --aim 0,0,0"),
             call("c3d", command="light spot main --power 1000 --color orange --at 0,0,4 --aim 0,0,0")]
    ses = session(c3d)
    fake = Script(*hydra, {"content": said}, call("c3d", command="ground product"),
                  call("c3d", command="camera --at 0,-4,0.3 --aim product"), {"content": said})
    run = a.run_agent(BENCH["stage"], ses, client=fake)
    assert fake.bodies[7]["messages"][-1]["content"] == (
        "Not done yet: product's bottom is 0.30 m under the floor (z=0); the scene has no camera. Call: ground "
        "product; camera --at 0,-4,0.3 --aim product.")
    assert run.stop == "answered" and len(fake.bodies) == 10                        # (asked once)
    sc = ses.scene
    lo, hi = sc.bounds(sc.objects["product"])
    cam = next(o for o in sc.objects.values() if o.kind == "camera")
    assert abs(lo[2]) < 1e-6 and [round(float(v), 3) for v in sc.world_matrix(cam)[:3, 3]] == [0, -4, 0.3]
    said = ("The torus ring is upright on the floor with its hole facing the front and has a shiny gold metal "
            "material.")
    ses = session(c3d, "new")
    fake = Script({"calls": [("add", {"shape": "torus", "name": "ring", "size": 0.3, "upright": True})]},
                  {"content": said}, call("c3d", command="material ring gold"), {"content": said})
    run = a.run_agent(BENCH["ring"], ses, client=fake)
    assert fake.bodies[2]["messages"][-1]["content"] == "Not done yet: no object is gold. Call: material ring gold."
    mat = ses.scene.materials[ses.scene.objects["ring"].materials[0]]
    assert run.stop == "answered" and mat.preset == "gold" and mat.metallic == 1.0
    # only what the request and the answer name, and the scene plainly lacks: no ask otherwise
    ses = session(c3d, "new")
    fake = Script({"calls": [("add", {"shape": "torus", "name": "ring", "size": 0.3, "upright": True})]},
                  call("material", obj="ring", preset="gold"), {"content": said})
    assert a.run_agent(BENCH["ring"], ses, client=fake).stop == "answered" and len(fake.bodies) == 3
    fake = Script({"calls": [("add", {"shape": "sphere", "name": "ball", "size": 0.6, "color": "red"})]},
                  {"content": "A red ball is on the floor; no camera was needed."})
    a.run_agent("Add a red ball on the floor.", session(c3d, "new"), client=fake)
    assert len(fake.bodies) == 2                                                     # (no camera asked for)
    ses = session(c3d, "new; add cube rifle 0.2,0.9,0.2 --at 0,0,-0.1")
    fake = Script(call("rotate", obj="rifle", axis="z", degrees=90), {"content": "Turned it 90 degrees."})
    a.run_agent("Turn the rifle 90 degrees.", ses, client=fake)
    assert len(fake.bodies) == 2                                                     # (no floor words: as it is)
    assert a.lacking(BENCH["stage"], "Done.", ses, []) == []                         # (the answer claims nothing)
    car = session(c3d, "new; add cube car 1 --color blue; add sphere s 1 --at 3,0,0")
    for r, said in (("Make the red car blue.", "The red car is blue now."),             # ('the red car': what was)
                    ("Turn the car so it faces the camera.", "The car faces the camera now."),
                    ("Make the background navy and the car blue.", "The background is navy, the car blue."),
                    ("Light the car with a warm orange light.", "An orange light is on the car.")):
        assert all("light" in w for w, _ in a.lacking(r, said, car, ["car"])), r    # (no colour, no camera)
    assert a.lacking("Paint the sphere red.", "The sphere is red.", car, ["s"]) == [
        ("no object is red", "color s red")]


def test_rm6_the_tops_upper_surface_gets_its_bottom_and_corners(c3d):
    """hydra:1.0: 'add cube table_top 1.2,0.8,0.05 --at 0,0,0.75' (the upper surface came out at 0.8 m) and its legs at
    the top's corners, half a leg outside them (1.25 x 0.85 overall). The note says where --at puts a part, and the
    lines it gives build the bench's table."""
    a = A()
    note = ("add's --at is a part's bottom centre: the 0.05 m thick top goes --at 0,0,0.7 (its upper surface at 0.75 "
            "m), and parts from the floor up to it are 0.7 m tall; corner legs go --at 0.575,0.375,0 / -0.575,0.375,0 / "
            "0.575,-0.375,0 / -0.575,-0.375,0.")
    assert note in a.request_notes(BENCH["table"])
    for r in ("Build a simple table from boxes, 0.75 m tall.", "Put the box on the floor.", BENCH["fence"]):
        assert a.surface_note(r) is None, r
    ses = session(c3d)
    top = {"shape": "cube", "name": "table_top", "size": [1.2, 0.8, 0.05], "at": [0, 0, 0.7]}
    calls = [{"calls": [("add", top)]}] + [
        {"calls": [("add", {"shape": "cube", "name": f"table_leg{i}", "size": [0.05, 0.05, 0.7], "at": [x, y, 0]})]}
        for i, (x, y) in enumerate(((0.575, 0.375), (0.575, -0.375), (-0.575, 0.375), (-0.575, -0.375)), 1)]
    run = a.run_agent(BENCH["table"], ses, client=Script(*calls, {"content": "The table is built."}))
    assert all(s.ok for s in run.steps) and run.stop == "answered"
    import numpy as np
    sc = ses.scene
    lo = np.min([sc.bounds(o)[0] for o in sc.objects.values()], axis=0)
    hi = np.max([sc.bounds(o)[1] for o in sc.objects.values()], axis=0)
    assert np.allclose(hi - lo, [1.2, 0.8, 0.75], atol=1e-3) and abs(lo[2]) < 1e-6
    assert abs(sc.bounds(sc.objects["table_top"])[1][2] - 0.75) < 1e-6


# ---- the review of that fix pass (F1-F12): what its new checks misread, replayed

def _asked(fake):
    """The loop's asks in the last body sent ('Not done yet: ...')."""
    return [m["content"] for m in fake.bodies[-1]["messages"] if m["role"] == "user" and
            m["content"].startswith("Not done yet")]


def test_f1_a_shade_is_never_asked_for_as_its_plain_colour(c3d):
    """lacking() checked the second word of 'dark green', 'dark blue', 'navy blue' and 'dark grey' alone, so a right
    answer was asked to repaint in the plain colour: eval task dark-grey-rock passes with 'color rock black' and
    fails after the ask's 'color rock grey'."""
    a = A()
    for req, setup, line, said in (
            ("Paint the box dark green.", "add cube box 1", "color box dark green", "The box is dark green now."),
            ("Paint the box dark blue.", "add cube box 1", "color box dark blue", "The box is dark blue now."),
            ("Paint the box navy blue.", "add cube box 1", "color box navy", "The box is navy blue now."),
            ("Change the rock to a dark grey.", "add ico rock 1 --color orange", "color rock black",
             "The rock is now a dark grey."),
            ("Change the rock to a dark grey.", "add ico rock 1 --color orange", "color rock #333333",
             "The rock is now a dark grey."),
            ("Paint the box dark pink.", "add cube box 1", "color box #a0306a", "The box is dark pink now.")):
        fake = Script(call("c3d", command=line), {"content": said}, {"content": said})
        run = a.run_agent(req, session(c3d, "new; " + setup), client=fake)
        assert run.stop == "answered" and len(fake.bodies) == 2 and run.answer == said, (req, line)
    ses = session(c3d, "new; add cube box 1 --color red")                        # (a red box still hears it)
    assert a.lacking("Paint the box dark green.", "The box is dark green now.", ses, ["box"]) == [
        ("no object is dark green", "color box darkgreen")]
    assert ses.run_line("color box darkgreen").message.startswith("color box: #006400")


def test_f2_a_gradient_is_no_one_colour_to_ask_for(c3d):
    """Eval task gradient-tower done right ('gradient tower blue pink') and answered in the request's words was asked
    to 'color tower pink', which turns the vertex colours off: the gradient was gone."""
    a = A()
    req = "Colour the tower with a gradient from blue at the bottom to pink at the top."
    said = {"content": "The tower has a gradient from blue at the bottom to pink at the top."}
    ses = session(c3d, "add cylinder tower 0.5 --height 2; subdivide tower 2")
    fake = Script(call("c3d", command="gradient tower blue pink"), said, said)
    run = a.run_agent(req, ses, client=fake)
    assert run.stop == "answered" and len(fake.bodies) == 2 and ses.scene.objects["tower"].data.colors is not None
    assert None in a._srgb_of(ses.scene, ses.scene.objects["tower"])              # (vertex colours: no one colour)
    red = session(c3d, "new; add cylinder tower 0.5 --height 2 --color red")     # (a gradient's words: no colour ask)
    assert a.lacking(req, said["content"], red, ["tower"]) == []
    assert a.lacking("Paint the tower pink.", "The tower is pink.", red, ["tower"]) == [
        ("no object is pink", "color tower pink")]


def test_f3_f4_a_lights_or_a_views_words_ask_for_no_look_light_or_camera(c3d):
    """The metal look check read 'a golden light' and 'golden hour lighting' as a gold object (material <obj> gold),
    the light check 'a light wood colour' as a light, the camera check 'from a low camera angle' as a camera."""
    a = A()
    for req, setup, line, said in (
            ("Add a golden light above the statue.", "add cone statue 0.4 --height 1.5",
             "light spot key --color gold --at 0,0,3 --aim statue", "A golden light now shines down on the statue."),
            ("Light the box with a warm golden light from the left.", "add cube box 1",
             "light area key --color #ffcc66 --side left", "A warm golden light now lights the box from the left."),
            ("Set up golden hour lighting for the statue.", "add cone statue 0.4 --height 1.5", "lights sunset",
             "Golden hour lighting is set up for the statue."),
            ("Paint the crate a light wood colour.", "add cube crate 1", "color crate #c19a6b",
             "The crate is a light wood colour now."),
            ("Render the box from a low camera angle.", "add cube box 1", "info box",
             "I rendered the box from a low camera angle.")):
        fake = Script(call("c3d", command=line), {"content": said}, {"content": said})
        run = a.run_agent(req, session(c3d, "new; " + setup), client=fake)
        assert run.stop == "answered" and _asked(fake) == [] and len(fake.bodies) == 2, req
    assert a.camera_asked(BENCH["stage"]) and a.camera_asked("Add a camera.") and \
        a.camera_asked("Make a stage with a camera looking at the ball.")
    assert not a.camera_asked("Render the box from a low camera angle.") and \
        not a.camera_asked("Turn the car so it faces the camera.")
    ses = session(c3d, "new; add cone statue 0.4 --height 1.5")                  # (a gold statue still hears it)
    assert a.lacking("Make the statue golden.", "The statue is golden now.", ses, []) == [
        ("no object is golden", "material statue gold")]


def test_f5_a_builds_file_holds_the_part_its_own_clause_names(c3d, _isolated_data):
    """D2's 'whole' (a build from an empty scene writes all of it) wrote every part into each file: 'Export the ball
    as ball.glb and the box as box.glb', 'Export only the ball', 'Export just the nose'. A part named for the file is
    kept; only the build's own name (the top called 'table') means all of it."""
    a = A()
    req = "Make a red ball and a blue box next to it. Export the ball as ball.glb and the box as box.glb."
    fake = Script(call("c3d", command="add sphere ball 0.5 --color red"),
                  call("c3d", command="add cube box 0.5 --color blue --at 1,0,0"), {"content": "Done."},
                  {"content": "Done."})
    run = a.run_agent(req, session(c3d), client=fake)
    assert _asked(fake) == ["Not done yet: the request asks for ball.glb and box.glb, and they are not written yet. "
                            "Call: export ball.glb --obj ball; export box.glb --obj box."]
    assert [s.line for s in run.steps if s.auto] == ["export ball.glb --obj ball", "export box.glb --obj box"]
    for f, want in (("ball.glb", ["ball"]), ("box.glb", ["box"])):
        assert [n.get("name") for n in glb_json(out_file(_isolated_data, f))["nodes"]] == want
    for req, lines, line in (
            ("Make a red sphere called ball and a blue cube called box. Export only the ball as ball.glb.",
             ["add sphere ball 0.5 --color red", "add cube box 0.5 --color blue --at 1,0,0"],
             "export ball.glb --obj ball"),
            (BENCH["snowman"] + " Export just the nose as nose.glb.",
             SNOWMAN_LINES[:3] + ["add cone nose 0.1,0.1,0.2 --color orange --onto top_sphere --side front"],
             "export nose.glb --obj nose"),
            ("Build a simple robot from a box body and a sphere head on top, and export it as robot.glb.",
             ["add cube body 0.4,0.3,0.5", "add sphere head 0.3 --onto body", "add cone antenna 0.05,0.05,0.2 --onto "
              "head"], "export robot.glb")):
        fake = Script(*[call("c3d", command=ln) for ln in lines], {"content": "Done."}, {"content": "Done."})
        run = a.run_agent(req, session(c3d, "new"), client=fake)
        assert run.steps[-1].auto and run.steps[-1].line == line, req
    assert a.build_subject(BENCH["table"]) == "table" and a.build_subject(BENCH["snowman"]) == "snowman"
    assert a.build_subject("Make a red ball and a blue box next to it.") is None


def test_f6_a_stale_files_own_export_line_is_used_only_while_it_reads(c3d, _isolated_data):
    """D2's '_writer' asked for, and ran, the model's own 'export robot.glb --obj body,head' after 'join body head
    --name robot': the line failed, and the answer said 'Not written' with the old two-part file still there."""
    a = A()
    req = "Build a simple robot from a box body and a sphere head on top, and export it as robot.glb."
    lines = ["add cube body 0.4,0.3,0.5", "add sphere head 0.3 --onto body", "export robot.glb --obj body,head",
             "join body head --name robot"]
    fake = Script(*[call("c3d", command=ln) for ln in lines], {"content": "The robot is built and exported."},
                  {"content": "Done."})
    run = a.run_agent(req, session(c3d), client=fake)
    assert _asked(fake) == ["Not done yet: the request asks for robot.glb, and it was written before 'join body head "
                            "--name robot' changed the scene. Call: export robot.glb."]
    assert run.steps[-1].auto and run.steps[-1].ok and run.steps[-1].line == "export robot.glb"
    assert "Not written" not in run.answer and run.missing == [] and \
        [n.get("name") for n in glb_json(out_file(_isolated_data, "robot.glb"))["nodes"]] == ["robot"]
    ses = session(c3d, "new; add cube crate 0.64; array crate 5 1.5,0,0")       # (a line that reads: as typed)
    steps = [a.Step("c3d", {}, "export crates.glb --obj crate..crate_5", True, "exported 5 objects",
                    files=[out_file(_isolated_data, "crates.glb")])]
    assert a._file_lines([("crates.glb", "color all brown")], "Export the row as crates.glb.", ses, steps) == [
        "export crates.glb --obj crate..crate_5"]


def test_f7_upaxis_still_stands_a_model_up_after_the_requests_turn_about_z(c3d):
    """The RM1 guard refused 'upaxis statue -x' after 'rotate statue z 90' on 'The statue fell over. Stand it up, then
    turn it 90 degrees': upaxis turns about x or y and never undoes a turn about the vertical axis; the statue stayed
    lying."""
    a = A()
    for req in ("The statue fell over. Stand it up, then turn it 90 degrees so it faces the door.",
                "Stand the statue up and turn it a quarter turn."):
        ses = session(c3d, "new; add cone statue --radius 0.4 --height 2; rotate statue x -90; apply statue")
        run = a.run_agent(req, ses, client=Script(call("c3d", command="rotate statue z 90"),
                                                  call("c3d", command="upaxis statue -x"), {"content": "Done."}))
        assert not run.steps[1].message.startswith("(not run"), req
        assert [round(float(v), 2) for v in size_of(ses, "statue")[0]] == [0.8, 0.8, 2.0], req
    ses = session(c3d, "new; add cone statue --radius 0.4 --height 2")
    tipped = [a.Step("c3d", {}, "rotate statue x 90", True, "rotate statue: 90 deg about x", changed=True)]
    assert a.turned_already("upaxis statue y", ses, "Tip the statue over 90 degrees.", tipped).startswith(
        "not run: 'rotate statue x 90' turned statue 90 degrees already")         # (a level turn: upaxis undoes it)
    assert a.turned_already("upaxis statue y", ses, "The statue fell over: tip it 90 degrees.", tipped) is None


def test_f9_a_rigged_file_at_a_stop_that_is_no_answer_is_said(c3d, _isolated_data, tmp_path):
    """rig-static: the model exported without unrig and sent the export again (hydra:1.0's habit). The run stopped
    'repeating itself' with ranger_static.glb skinned, and nothing said so: the repeat said 'If the request needs
    nothing more, answer now', and run.missing and run.writes were empty."""
    a = A()
    import rigkit
    rigkit.rigged_glb(tmp_path / "ranger.glb")
    lines = ["decimate character 15000", "fit character 1.8 height", "export ranger_static.glb",
             "export ranger_static.glb", "export ranger_static.glb"]
    ses = session(c3d, f"import {tmp_path / 'ranger.glb'} character")
    fake = Script(*[call("c3d", command=ln) for ln in lines], {"content": "Done."})
    run = a.run_agent(BENCH["rig-static"], ses, client=fake)
    assert tool_texts(fake)[-1].endswith(
        "Not done yet: ranger_static.glb was written with character's skeleton (3 bones, 2 animations), and the "
        "request asks for a static mesh. Call: unrig character; export ranger_static.glb.")
    assert ("still rigged: ranger_static.glb (written with the skeleton, and the request asks for a static mesh): "
            "unrig character; export ranger_static.glb") in run.transcript()
    assert run.stop == "repeating itself" and run.missing == [] and run.rigged == ["ranger_static.glb"]
    ses = session(c3d, f"new; import {tmp_path / 'ranger.glb'} character")      # the step limit: said the same way
    run = a.run_agent(BENCH["rig-static"], ses, client=Script(*[call("c3d", command=ln) for ln in lines[:3]]), steps=3)
    assert run.stop == "step limit (3)" and run.writes == {
        "ranger_static.glb": "unrig character; export ranger_static.glb"}
    ses = session(c3d, f"new; import {tmp_path / 'ranger.glb'} character")      # following the repeat's lines
    fake = Script(*[call("c3d", command=ln) for ln in lines[:4] + ["unrig character", "export ranger_static.glb"]],
                  {"content": "Done."})
    run = a.run_agent(BENCH["rig-static"], ses, client=fake)
    doc = glb_json(out_file(_isolated_data, "ranger_static.glb"))
    assert run.stop == "answered" and run.rigged == [] and not doc.get("skins") and not doc.get("animations")


def test_f12_a_separate_that_made_no_pieces_keeps_the_floor_facts(c3d):
    """'separate robot' on a robot of one piece ('one piece already') still put it among the separated pieces, so it
    got no floor fact for the rest of the run (qwen3.8 began slab-robot with this line)."""
    a = A()
    ses = session(c3d, "add cube robot 0.4,0.3,0.5 --at 0,0,-0.25")                # (sunk half into the floor)
    fake = Script(call("c3d", command="separate robot"), call("c3d", command="rotate robot x 90"), {"content": "ok"})
    run = a.run_agent("Put the robot (object robot) on the floor (z=0) in the middle.", ses, client=fake)
    assert run.steps[0].message.startswith("separate robot: one piece already") and run.steps[0].made == []
    assert "note: robot's bottom is now 0.15 m below the floor (z=0); to stand it on the floor: ground robot" in \
        tool_texts(fake)[1]


# ---- the prompt stays inside the 8K window

def _qwen(shape, name, size, **kw):
    """qwen3.5:2b's add call: the add tool with its sides typed apart ('1.2 0.8 0.05')."""
    return {"calls": [("add", dict({"shape": shape, "name": name, "size": size}, **kw))]}


# 12-step builds with one call per turn, as qwen3.5:2b made them in its real runs (s5, RR5: table, snowman and fence all
# stopped 'the conversation filled the model's context' at turn 9), continued to 12 steps
QWEN12 = {
    "table": [_qwen("cube", "table-top", "1.2 0.8 0.05", color="darkgray")] +
             [_qwen("cube", f"leg-{i}", "0.05 0.05 0.75", at=at, color="darkgray")
              for i, at in enumerate(("0,0,0", "1,0,0", "1,0.8,0", "0,0.8,0"), 1)] +
             [call("c3d", command=f"apply {n}") for n in ("table-top", "leg-1", "leg-2", "leg-3")] +
             [call("move", obj="table-top", to="0.5,0.4,0.725"), call("c3d", command="info"),
              call("move", obj="table-top", onto="leg-1..leg-4")],
    "snowman": [_qwen("sphere", "snowman_bottom", "1.0", color="ff0000"),
                _qwen("sphere", "snowman_middle", "0.7", color="ff0000"),
                _qwen("sphere", "snowman_top", "0.5", color="ff0000"),
                _qwen("cone", "snowman_nose", "0.25", color="ff8800", onto="snowman_top"),
                call("c3d", command="face snowman_nose y"), call("move", obj="snowman_nose", offset="0.25,0,0"),
                call("move", obj="snowman_nose", onto="snowman_bottom", side="right"),
                call("move", obj="snowman_nose", offset="0.25,0,0"), call("move", obj="snowman_nose", offset="0.25,0,0"),
                call("move", obj="snowman_middle", onto="snowman_bottom"),
                call("move", obj="snowman_top", onto="snowman_middle"), call("color", obj="all", color="white")],
    "fence": [_qwen("cube", f"post{i + 1}", "0.1 0.1 1", at=f"{i * 0.5:g},0,0") for i in range(6)] +
             [_qwen("cube", "rail", "0.1 0.1 0.1", at="0,0.5,0"), call("c3d", command="size rail 2.6,0.1,0.1"),
              call("move", obj="rail", onto="post1..post6"), call("color", obj="all", color="brown"),
              call("c3d", command="info"), call("c3d", command="ground all")],
}


def test_twelve_steps_of_a_build_fit_the_8k_window(c3d, tmp_path):
    """The system prompt, the tools and 12 steps of results (with the new notes) must fit the 8K context at every turn,
    counted at the rate small models' tokenizers cut them (prompt_tokens: calibrated on the recorded runs; RR5: chars / 4
    said 6.6K for builds that took over 9K real tokens and stopped at turn 9), with at most 16 tools: the bench's
    builds and qwen3.5:2b's one call per turn, and the reminder ('Done so far ... Request ...') on the newest result
    only."""
    a = A()
    budget = 8192 - 300

    def check(fake, job):
        for i, body in enumerate(fake.bodies):
            assert len(body["tools"]) <= 16 and a.prompt_tokens(body["messages"], body["tools"]) < budget, (job, i)
            assert sum(str(m.get("content") or "").count("Done so far:") for m in body["messages"]) <= 1, (job, i)
    for job, script in QWEN12.items():
        fake = Script(*script, {"content": "Done."})
        run = a.run_agent(BENCH[job], session(c3d, "new"), client=fake)
        assert len(run.steps) == 12 and len(fake.bodies) == 12 and run.shortened == 0, job
        check(fake, job)
    runs = {"table": ["add cube table_top 1.2,0.8,0.05", "move table_top 0,0,0.7", "add cube leg1 0.05,0.05,0.7",
                      "move leg1 -0.575,-0.375,0", "duplicate leg1 leg2", "move leg2 -1.15,-0.375,0",
                      "duplicate leg1 leg3", "move leg3 -0.575,0.375,0", "duplicate leg1 leg4",
                      "move leg4 -1.15,0.375,0", "move leg1 0.575,0.375,0", "move leg1 0.575,-0.375,0"],
            "snowman": ["add sphere bottom_sphere 0.5", "add sphere middle_sphere 0.35", "add sphere top_sphere 0.25",
                        "move middle_sphere --onto bottom_sphere", "move top_sphere --onto middle_sphere",
                        "color bottom_sphere white", "color middle_sphere white", "color top_sphere white",
                        "add cone nose 0.2", "move nose --onto top_sphere", "rotate nose x 90",
                        "move nose --to 0,-0.1,1.95"],
            "stage": ["add plane floor 4 4", "add cube floor --size 4 4 0.1", "info", "add sphere product --radius 0.3",
                      "move product --onto floor2", "info", "camera --to 0,-4,0.3", "light spot key --at 0,0,1 "
                      "--color orange", "info", "add cube floor --size 4", "scale floor 0.1 0.1 0.025", "info"],
            # (the fence's note, and its rail fact again after each change of the line: AL2)
            "fence": ["add cube post 0.1,0.1,1 --upright", "array post 6 0.5,0,0",
                      "add cube rail 0.1,0.1,0.1 --upright", "move rail 0,0,0.5", "move rail 0,0,0.5", "info",
                      "scale rail 26,1,1", "move rail 1.25,0,0", "info", "color all brown", "info",
                      "move rail --onto post"]}
    for job, lines in runs.items():
        fake = Script(*[call("c3d", command=ln) for ln in lines], {"content": "Done."})
        a.run_agent(BENCH[job], session(c3d, "new"), client=fake)
        check(fake, job)
    # rig-static with a repeated export that names the skeleton (review F9) among 12 steps
    import rigkit
    rigkit.rigged_glb(tmp_path / "ranger.glb")
    lines = ["decimate character 15000", "fit character 1.8 height", "export ranger_static.glb",
             "export ranger_static.glb", "unrig character", "ground character", "center character xy", "info",
             "decimate character 14000", "info character", "fit character 1.8 height", "export ranger_static.glb"]
    fake = Script(*[call("c3d", command=ln) for ln in lines], {"content": "Done."})
    run = a.run_agent(BENCH["rig-static"], session(c3d, f"new; import {tmp_path / 'ranger.glb'} character"),
                      client=fake)
    text = "".join((m.get("content") or "") for m in fake.bodies[-1]["messages"])
    assert len(run.steps) == 12 and "unrig character; export ranger_static.glb" in text
    check(fake, "rig-static")


def test_ag4_the_token_count_and_old_results_cut_near_the_window(c3d):
    """RR5: the loop stopped at turn 9 on Ollama's own count (num_ctx - 300). Now it counts the next prompt before each
    turn (prompt_tokens, raised by how far Ollama's last count came over it) and, near the window, cuts the oldest
    results to their first clause, oldest first (never the newest reply's), and stops only when even that does not
    fit."""
    a = A()
    assert a.text_tokens("added cube 'leg-1' 0.05x0.05x0.75m") == 22          # (a word, a digit, a mark: one each)
    assert a.prompt_tokens([{"role": "user", "content": "Paint it red."}]) == a.PER_MESSAGE + 4
    assert a.first_clause("added cube 'leg-1' 0.05x0.05x0.75m, bottom at z=0, #404040") == \
        "added cube 'leg-1' 0.05x0.05x0.75m ..."
    assert a.first_clause("move rail: center 0,0,1.05 (moved 0,0,1), bottom z=1.00") == "move rail: center 0,0,1.05 ..."
    assert a.first_clause("error: no object named 'cam'. objects: floor") == "error: no object named 'cam' ..."
    assert a.first_clause("ground rock") == "ground rock"

    class Counting(Script):                                     # (a model whose words take 5% more tokens than counted)
        def chat(self, body):
            out = Script.chat(self, body)
            out["prompt_eval_count"] = int(a.prompt_tokens(body["messages"], body.get("tools")) * 1.05)
            return out
    fake = Counting(*QWEN12["table"], {"content": "Done."})
    run = a.run_agent(BENCH["table"], session(c3d, "new"), client=fake, num_ctx=7900)
    assert run.stop.startswith("step limit") and len(run.steps) == 12 and run.shortened > 0
    sent = [a.prompt_tokens(b["messages"], b["tools"]) for b in fake.bodies]
    assert max(sent) * 1.05 <= 7900 - 300 + 5                   # (every prompt the model read fit its window)
    tool = tool_texts(fake)
    assert tool[0] == "added cube 'table-top' 1.2x0.8x0.05m ..." and tool[-1].startswith("5 objects | 60 tris")
    assert "table-top    mesh" in tool[-1] and "Done so far:" in tool[-1]    # (the newest result whole, the reminder)
    fake = Counting(*QWEN12["table"], {"content": "Done."})     # (a window too small even cut: the run stops)
    run = a.run_agent(BENCH["table"], session(c3d, "new"), client=fake, num_ctx=7600)
    assert run.stop == "the conversation filled the model's context" and 1 <= len(run.steps) < 12


# ---- the alignment pass with the commands' final wording (AL1-AL7)

def _fence_ok(sc):
    """The bench's fence checks: six 0.1 x 0.1 x 1 m posts on the floor 0.5 m apart along x, and a 0.1 m square rail on
    their tops from the first post to the last."""
    import numpy as np
    ms = [o for o in sc.objects.values() if o.kind == "mesh" and sc.bounds(o) is not None]
    box = {o.name: sc.bounds(o) for o in ms}
    posts = [n for n, (lo, hi) in box.items() if np.allclose(hi - lo, [0.1, 0.1, 1], atol=0.02) and abs(lo[2]) < 0.02]
    xs = sorted(float(box[n][0][0] + box[n][1][0]) / 2 for n in posts)
    rails = [n for n, (lo, hi) in box.items() if len(xs) == 6 and hi[0] - lo[0] >= xs[-1] - xs[0] - 0.01 and
             np.allclose((hi - lo)[1:], [0.1, 0.1], atol=0.02) and 0.9 <= (lo[2] + hi[2]) / 2 <= 1.1 and
             lo[0] <= xs[0] + 0.06 and hi[0] >= xs[-1] - 0.06]
    return len(posts) == 6 and np.allclose(np.diff(xs), 0.5, atol=0.05) and bool(rails)


def _table_ok(sc):
    """The bench's table checks: 1.2 x 0.8 x 0.75 m overall on the floor, a 0.05 m top whose upper surface is at
    0.75 m, and four 0.05 m legs from the floor at its corners."""
    import numpy as np
    box = [sc.bounds(o) for o in sc.objects.values() if o.kind == "mesh" and sc.bounds(o) is not None]
    lo, hi = np.min([b[0] for b in box], axis=0), np.max([b[1] for b in box], axis=0)
    c = (lo + hi) / 2
    legs = [(b[0] + b[1]) / 2 for b in box
            if (b[1] - b[0])[0] <= 0.08 and (b[1] - b[0])[2] >= 0.6 and abs(b[0][2]) < 0.03]
    corners = sum(any(np.linalg.norm(lg[:2] - (c[:2] + [sx * 0.575, sy * 0.375])) <= 0.06 for lg in legs)
                  for sx in (-1, 1) for sy in (-1, 1))
    tops = [b for b in box if np.allclose(b[1] - b[0], [1.2, 0.8, 0.05], atol=0.02) and abs(b[1][2] - 0.75) < 0.02]
    return np.allclose(hi - lo, [1.2, 0.8, 0.75], atol=0.03) and abs(lo[2]) < 0.02 and corners == 4 and bool(tops)


def test_al1_the_rig_mates_note_offers_join_only_where_join_keeps_the_skeleton(c3d, tmp_path):
    """A2's agent part: the note for meshes of one skeleton said '(all, or join them first)' whatever their skins, and
    join drops the skeleton of a hat on a skin of its own that the body's cannot hold (undo is refused in the loop).
    The note asks rig.joinable now, and says join only where join keeps the skeleton."""
    a = A()
    import rigkit
    for i, (kw, keeps) in enumerate(((dict(hat=True), True),                       # one skin
                                     (dict(hat=True, hat_skin=0.0), True),         # a skin each, that join keeps
                                     (dict(hat=True, hat_skin=0.5), False))):      # parts join cannot merge
        rigkit.rigged_glb(tmp_path / f"hat{i}.glb", **kw)
        ses = session(c3d, f"new; import {tmp_path / f'hat{i}.glb'} character")
        note = [n for n in a.request_notes(BENCH["rig-short"], ses) if "share one skeleton" in n]
        assert note == ["character_body and character_hat share one skeleton: fit, scale or move them together "
                        + ("(all, or join them first)." if keeps else "(all).")], kw
        joined = ses.run_line("join character_body character_hat")              # (what join really does)
        assert (ses.scene.rig_of(ses.scene.objects["character_body"]) is not None) == keeps, joined.message
        assert ("a static mesh" in joined.message) != keeps


def test_al2_onto_takes_a_group_in_the_add_and_move_tools(c3d):
    """RM7: the tools never said that --onto takes a group, so no model could find 'on top of all the posts'."""
    from chimera3d.scene import Scene
    a = A()
    t = tools_of(a.build_tools(BENCH["fence"], Scene()))
    for n in ("add", "move"):
        d = t[n]["parameters"]["properties"]["onto"]["description"]
        assert d == ("an object to stand it on, centred on its top (or on the side given); a list a,b, a range "
                     "first..last or a wildcard leg* stands it on top of all of them together")
        assert not re.search(r"\d", d)
    assert a.call_to_lines("add", {"shape": "cube", "name": "rail", "size": "2.6,0.1,0.1", "onto": ["post", "post_6"]})[
        0] == ["add cube rail 2.6,0.1,0.1 --onto post,post_6"]
    assert a.call_to_lines("move", {"obj": "rail", "onto": "post..post_6"})[0] == ["move rail --onto post..post_6"]
    ses = session(c3d, "add cube post 0.1,0.1,1; array post 6 0.5,0,0; add cube rail 0.3")
    res = ses.run_line(a.call_to_lines("move", {"obj": "rail", "onto": "post*"})[0][0])
    assert res.message.startswith("move rail: on top of post* (6 objects, x -0.05..2.55), centred")


def test_al2_rm7_the_fence_rail_goes_on_top_of_the_posts(c3d):
    """RM7: hydra:1.0 made the posts with array, then 'add cube rail 0.1,0.1,0.1 --upright' (never sized or placed) and
    answered that the rail ran along the tops. The request's words get a note; once array has made the six posts, the
    result names the line with their real names and span; the rail made too short gets the size and the move; the
    answer is asked once with that line, and the fence passes the bench's checks."""
    a = A()
    note = ("To put the rail on top of all the posts at once: --onto takes a range first..last, a list a,b or a "
            "wildcard post*, and centres it over them.")
    assert note in a.request_notes(BENCH["fence"], session(c3d))
    said = ("The fence is complete: six posts (0.1 m × 0.1 m × 1 m) are placed 0.5 m apart along the x-axis, and a "
            "rail (0.1 m × 0.1 m × 0.1 m) runs along the tops of the posts.")
    hydra = [{"calls": [("add", {"shape": "cube", "name": "post", "size": "0.1,0.1,1", "upright": True})]},
             call("c3d", command="array post 6 0.5,0,0"),
             {"calls": [("add", {"shape": "cube", "name": "rail", "size": "0.1,0.1,0.1", "upright": True})]}]
    ses = session(c3d, "new")
    fake = Script(*hydra, {"content": said},
                  call("c3d", command="size rail 2.6,0.1,0.1; move rail --onto post..post_6"), {"content": said})
    run = a.run_agent(BENCH["fence"], ses, client=fake)
    tool = tool_texts(fake)
    assert ("note: the rail goes on top of post..post_6 (6 objects, x -0.05..2.55, 2.6 m long): add cube rail "
            "2.6,0.1,0.1 --onto post..post_6") in tool[1]
    assert ("note: the rail goes on top of post..post_6 (6 objects, x -0.05..2.55, 2.6 m long): size rail 2.6,0.1,0.1; "
            "move rail --onto post..post_6") in tool[2]
    assert _asked(fake) == ["Not done yet: the rail goes on top of post..post_6 (6 objects, x -0.05..2.55, 2.6 m "
                            "long). Call: size rail 2.6,0.1,0.1; move rail --onto post..post_6."]
    assert run.stop == "answered" and _fence_ok(ses.scene)
    # the line the note gives after array runs as written and makes the fence
    ses = session(c3d, "new")
    fake = Script(*hydra[:2], call("c3d", command="add cube rail 2.6,0.1,0.1 --onto post..post_6"), {"content": said})
    run = a.run_agent(BENCH["fence"], ses, client=fake)
    assert run.stop == "answered" and len(fake.bodies) == 4 and _fence_ok(ses.scene)        # (no ask: it is done)
    # qwen3.8's R5 fence: scales of the rail, the array, the note's line then makes it (the scales that took the rail
    # off its 0.1 m square are not run since AH2: named_size_gate; so the fourth scale is no fourth change)
    lines = ["add cube post 0.1", "add cube rail 0.1", "scale post 1,1,10", "scale rail 1,1,2.5", "scale rail 10,1,1",
             "scale rail 1,1,0.4", "array post 6 0.5,0,0", "info", "scale rail 2.5,1,1",
             "size rail 2.6,0.1,0.1; move rail --onto post..post_6"]
    ses = session(c3d, "new")
    fake = Script(*[call("c3d", command=ln) for ln in lines], {"content": "The fence is built."})
    run = a.run_agent(BENCH["fence"], ses, client=fake)
    assert "note: the rail goes on top of post..post_6 (6 objects, x -0.05..2.55, 2.6 m long): size rail " \
           "2.6,0.1,0.1; move rail --onto post..post_6" in tool_texts(fake)[6]
    assert [run.steps[i].message.startswith("(not run) scale would make rail") for i in (3, 5, 8)] == \
        [True, True, False]
    assert run.stop == "answered" and _fence_ok(ses.scene)
    # posts made one by one, a request that gives no number: no line before the rail's turn, never a part of them
    req = "Make a fence: posts in a row along x and one rail, 0.1 m square, running along the tops of the posts."
    ses = session(c3d, "new")
    fake = Script(*[call("c3d", command=f"add cube post{i} 0.1,0.1,1 --at {i * 0.5},0,0") for i in range(3)],
                  call("c3d", command="color all brown"), {"content": "ok"})
    a.run_agent(req, ses, client=fake)
    assert [("goes on top of" in t) for t in tool_texts(fake)] == [False, False, False, True]
    assert "add cube rail 1.1,0.1,0.1 --onto post0..post2" in tool_texts(fake)[3]


def test_al2_rm6_the_top_goes_onto_the_legs_where_they_stand(c3d):
    """RM6 with groups: where the four legs stand, as tall as the request's numbers make them (upper surface less the
    top's thickness), the top's line is '--onto' them; legs as tall as the upper surface get no such line (the top
    would come out 0.05 m too high)."""
    a = A()
    legs = [f"add cube leg{i} 0.05,0.05,0.7 --at {x},{y},0" for i, (x, y) in
            enumerate(((0.575, 0.375), (0.575, -0.375), (-0.575, 0.375), (-0.575, -0.375)), 1)]
    ses = session(c3d, "new")
    fake = Script(*[call("c3d", command=ln) for ln in legs], {"content": "The table is built."},
                  call("c3d", command="add cube top 1.2,0.8,0.05 --onto leg1..leg4"),
                  {"content": "The table is built."})
    run = a.run_agent(BENCH["table"], ses, client=fake)
    want = ("the top goes on top of leg1..leg4 (4 objects, x -0.6..0.6, y -0.4..0.4): add cube top 1.2,0.8,0.05 --onto "
            "leg1..leg4")
    assert [("goes on top of" in t) for t in tool_texts(fake)[:4]] == [False, False, False, True]
    assert f"note: {want}" in tool_texts(fake)[3]
    assert _asked(fake) == ["Not done yet: the top goes on top of leg1..leg4 (4 objects, x -0.6..0.6, y -0.4..0.4). "
                            "Call: add cube top 1.2,0.8,0.05 --onto leg1..leg4."]
    assert run.stop == "answered" and _table_ok(ses.scene)
    ses = session(c3d, "new; " + "; ".join(legs))           # (legs there already: the prompt's note says it too)
    assert a.surface_note(BENCH["table"], ses).endswith("; on the legs there: add cube top 1.2,0.8,0.05 --onto "
                                                        "leg1..leg4.")
    assert a.surface_note(BENCH["table"], session(c3d, "new")) == a.surface_note(BENCH["table"])
    ses = session(c3d, "new; " + "; ".join(legs) + "; add cube top 1.2,0.8,0.05")    # (the top on the floor)
    assert a.several_line(BENCH["table"], ses) == (want.split(": ")[0], "move top --onto leg1..leg4")
    ses = session(c3d, "new; " + "; ".join(x.replace("0.05,0.05,0.7", "0.05,0.05,0.75") for x in legs))
    assert a.several_line(BENCH["table"], ses) is None
    assert "on the legs there" not in a.surface_note(BENCH["table"], ses)
    ses = session(c3d, "new; add cube table_top 1.2,0.8,0.05 --at 0,0,0.7; " + "; ".join(legs))   # (s5's hydra: right)
    assert a.several_line(BENCH["table"], ses) is None and _table_ok(ses.scene)


def test_al3_the_size_tool_asks_for_its_sides_and_reads_one_side_keys(c3d):
    """size's dims is no Arg.required since it has one-side flags; the agent's size tool keeps it required (small
    models give the sides), and calls with a side key run through _canon."""
    from chimera3d.scene import Scene
    a = A()
    t = tools_of(a.build_tools("Set the dimensions of the box to 2 by 1 by 0.5 metres.", Scene()))
    assert t["size"]["parameters"]["required"] == ["dims"] and "dims" in t["size"]["parameters"]["properties"]
    assert not any(k in t["size"]["parameters"]["properties"] for k in ("height", "radius", "x"))     # (hidden)
    ses = session(c3d, "add cube rail 1; add sphere ball 0.6 --at 3,0,0")
    for args, want, size in (({"obj": "rail", "height": 0.2}, "size rail --height 0.2", [1, 1, 0.2]),
                             ({"obj": "ball", "radius": 0.5}, "size ball --radius 0.5", [1, 1, 1]),
                             ({"obj": "rail", "dims": [2.6, 0.1, 0.1]}, "size rail 2.6,0.1,0.1", [2.6, 0.1, 0.1])):
        lines, notes = a.call_to_lines("size", args)
        assert lines == [want] and notes == [], args
        assert ses.run_line(lines[0]).message.startswith(f"size {args['obj']}: ")
        assert [round(float(v), 3) for v in size_of(ses, args["obj"])[0]] == size, args


def test_al4_a_hung_part_resized_under_the_floor_still_gets_the_moves_that_raise_both(c3d):
    """A resize keeps a held part on what holds it. Its answer used to end 'ground lamp --force puts it on the floor'
    (--force takes it off the shelf), and the floor fact read 'ground lamp' in it as said and dropped the two moves
    that keep the lamp under the shelf. The answer now gives those two moves itself, so the floor fact says nothing:
    the model reads them once, never twice."""
    a = A()
    ses = session(c3d, "add cube shelf 1,0.3,0.05 --at 0,0,0.5; add cylinder lamp 0.1 --height 0.3; move lamp --onto "
                       "shelf --side bottom")
    fake = Script(call("c3d", command="scale lamp 3"), {"content": "ok"})
    a.run_agent("Make the lamp under the shelf three times as big; it hangs above the floor.", ses, client=fake)
    tool = tool_texts(fake)[0]
    assert ("its bottom is now under the floor, z=-0.4: to raise both: move shelf 0,0,0.4; move lamp --onto shelf "
            "--side bottom") in tool.split("\n")[0]                                     # (the command's own words)
    assert tool.count("to raise both: move shelf 0,0,0.4; move lamp --onto shelf --side bottom") == 1   # (once)
    assert "note: lamp hangs under shelf" not in tool and "ground lamp --force" not in tool
    ses = session(c3d, "new; add sphere product 0.6 --onto floor")      # (a plain 'ground X' in the answer: said once)
    fake = Script(call("c3d", command="move product 0,0,0 --to 0,0,0"), {"content": "ok"})
    a.run_agent(BENCH["stage"], ses, client=fake)
    assert "'ground product' stands it on the floor" in tool_texts(fake)[0]
    assert "note: product" not in tool_texts(fake)[0]


def test_al4_placements_offered_and_typed_as_groups_or_in_words(c3d):
    """move --onto a group: the 'a list takes commas: move rail --onto post,post_6' line an error offers is the
    placement that still runs after three moves by an offset, and 'move rail onto post..post_6' (in words) is a
    placement, never a fourth offset move."""
    a = A()
    setup = "add cube post 0.1,0.1,1; array post 6 0.5,0,0; add cube rail 2.6,0.1,0.1"
    req = "Make the rail run along the tops of the posts."
    lines = ["move rail --onto post post_6", "move rail 0,0,0.5", "move rail 0,0,0.3", "move rail 0,0,0.1",
             "move rail 0,0,0.1"]
    fake = Script(*[call("c3d", command=ln) for ln in lines], {"content": "ok"})
    run = a.run_agent(req, session(c3d, setup), client=fake)
    assert run.steps[0].message == "error: move: a list takes commas: move rail --onto post,post_6"
    assert run.steps[4].message.startswith("(not run)")
    assert tool_texts(fake)[4].endswith("move rail --onto post,post_6 still runs (it puts rail in one place); else "
                                        "answer now with what is done.")
    assert a._offered_move("rail", ["error: move: a list takes commas: move rail --onto leg*,post"]) == \
        "move rail --onto leg*,post"
    assert a._placing("move rail onto post..post_6") and a._placing("move nose onto the front of head") and \
        a._placing("move rock to 0,0,0") and not a._placing("move rock up 0.5") and not a._placing("move rock 0,0,1")
    ses = session(c3d, "new; " + setup)
    fake = Script(*[call("c3d", command=ln) for ln in lines[1:4] + ["move rail onto post..post_6"]], {"content": "ok"})
    run = a.run_agent(req, ses, client=fake)
    assert run.steps[3].message.startswith("move rail: on top of post..post_6 (6 objects") and _fence_ok(ses.scene)
    # an answer naming a line a result offered with a group: the whole line, never its head
    said = [a.Step("c3d", {}, "move rail --onto post post_6", False,
                   "error: move: a list takes commas: move rail --onto post,post_6")]
    assert a.unrun_claim("I put it there: move rail --onto post,post_6.", said) == "move rail --onto post,post_6"
    assert a.unrun_claim("I ran move rail --onto post.", said) is None
    said = [a.Step("c3d", {}, "move rail --onto leg* post", False,
                   "error: move: a list takes commas: move rail --onto leg*,post")]
    assert a.unrun_claim("Done: move rail --onto leg*,post", said) == "move rail --onto leg*,post"


def test_al4_a_resize_that_carries_other_parts_is_bookkept_for_all_of_them(c3d):
    """scale, fit and size on one part now carry what rides on its top (its answer: 'middle, head and nose moved up
    0.2m with it'): the step's change and the parts it moved include them, they get no floor fact (they rest on it),
    and the answer is not asked about them."""
    a = A()
    ses = session(c3d, "add cube body 1; add sphere middle 0.6 --onto body; add sphere head 0.4 --onto middle; "
                       "add cone nose 0.1 --onto head --side front")
    fake = Script(call("scale", obj="body", factor=1.2), {"content": "The snowman stands on the floor, 1.2 m wide."})
    run = a.run_agent("Make the body 1.2 times as big; it stands on the floor.", ses, client=fake)
    assert run.steps[0].message.endswith("(kept on the ground; middle, head and nose moved up 0.2m with it)")
    assert run.steps[0].changed and run.stop == "answered" and len(fake.bodies) == 2           # (nothing asked)
    assert "note:" not in tool_texts(fake)[0]
    assert abs(size_of(ses, "middle")[1][2] - size_of(ses, "body")[2][2]) < 1e-6           # (still on the body)


def test_al5_one_reading_of_no_glow(c3d):
    """C12: the loop read 'Nothing should glow.' as a glow to make, while ask (words.glow_off_says) reads it as none; it
    now reads no glow as ask does, keeps 'non-glowing' and "don't forget to make it glow" as it read them, and 'neon
    pink but not glowing' gets the matte look ask writes."""
    a = A()
    from chimera3d import words as W
    for r in ("Make 3D text HELLO in pink, no glow.", "Make the crate neon pink but not glowing.",
              "Nothing should glow.", "It shouldn't glow.", "turn off the glow", "No more glowing letters.",
              "switch off the neon glow"):
        assert not a.glow_words(r) and W.glow_off(r), r
        assert '"glow"' not in json.dumps(a.build_tools(r)) and not any("Glowing" in n for n in a.request_notes(r)), r
    for r in ("make it glow", "glowing pink letters", BENCH["text"], "Don't forget to make it glow.",
              "Do not forget to make it glow."):
        assert a.glow_words(r), r
    assert not W.glow_off("glow in the dark") and not a.glow_words("glow in the dark")   # (paint: neither)
    ses = session(c3d, "add cube crate 1 --color red; material crate neon")
    note = "Not glowing: neon glows, so use the matte look: material crate matte pink."
    assert note in a.request_notes("Make the crate neon pink but not glowing.", ses)
    assert ses.run_line("material crate matte pink").message.startswith("material crate: matte #ff6eb4")
    assert ses.scene.materials[ses.scene.objects["crate"].materials[0]].emission_strength == 0
    assert a.glow_off_note("Make the crate neon pink.", ses.scene) is None
    assert a.glow_off_note("Make the crate pink, no glow.", ses.scene) is None           # (no look that glows)
    assert a.glow_off_note("Make the crate pink, no neon.", ses.scene) is None


def test_al6_the_agent_data_and_eval_records_say_what_is_missing_rigged_and_the_lines(c3d, monkeypatch, tmp_path,
                                                                                      _isolated_data):
    """AgentRun.rigged and AgentRun.writes showed only in the transcript; the agent command's data and eval_agent's
    records carry them now, beside missing and each step's auto."""
    a = A()
    import importlib.util
    import rigkit
    rigkit.rigged_glb(tmp_path / "ranger.glb")
    real = a.run_agent
    lines = ["decimate character 15000", "fit character 1.8 height", "export ranger_static.glb"]
    monkeypatch.setattr(a, "run_agent", lambda request, session, **kw: real(
        request, session, client=Script(*[call("c3d", command=ln) for ln in lines]), **kw))
    good, _ = c3d(f"import {tmp_path / 'ranger.glb'} character")
    good, out = c3d(f'agent "{BENCH["rig-static"]}" --steps 3')
    d = out[-1]["data"]
    assert good and d["stop"] == "step limit (3)" and d["missing"] == [] and d["rigged"] == ["ranger_static.glb"]
    assert d["writes"] == {"ranger_static.glb": "unrig character; export ranger_static.glb"}
    assert {"model", "answer", "stop", "turns", "seconds", "prompt_tokens", "missing", "steps"} <= set(d)
    assert [s["auto"] for s in d["steps"]] == [False, False, False] and d["lacks"] == []
    # (AG1: what the request names that the scene still lacks, with its line: a size not reached)
    lines = ["unrig character", "fit character 1.7 height", "export ranger_static.glb"]
    good, out = c3d(f'agent "{BENCH["rig-static"]}" --steps 3')
    assert good and out[-1]["data"]["lacks"] == [
        "character is 1.70 m tall now; the request asks 1.8 m: fit character 1.8 height"]
    lines = ["decimate character 15000", "fit character 1.8 height", "export ranger_static.glb"]
    monkeypatch.setattr(a, "run_agent", real)           # (eval_agent calls run_agent with its own client)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    spec = importlib.util.spec_from_file_location("eval_agent", os.path.join(root, "tools", "eval_agent.py"))
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    task = {"id": "rig-static", "request": BENCH["rig-static"],
            "setup": [f"import {tmp_path / 'ranger.glb'} character"], "checks": [{"file": "ranger_static.glb"}]}
    rec = ev.run_task(task, "hydra:1.0", 3, "http://localhost:1", client=Script(
        *[call("c3d", command=ln) for ln in lines]), work=str(tmp_path))
    assert rec["rigged"] == ["ranger_static.glb"] and rec["missing"] == [] and rec["writes"] == {
        "ranger_static.glb": "unrig character; export ranger_static.glb"} and rec["lacks"] == []
    assert [s["auto"] for s in rec["steps"]] == [False, False, False] and "file still rigged" in ev.failure_modes(rec)
    task = dict(task, id="stairs", request="Paint the character red and export it as red.glb.", checks=[])
    rec = ev.run_task(task, "hydra:1.0", 1, "http://localhost:1", client=Script(
        call("c3d", command="color character red")), work=str(tmp_path))
    assert rec["missing"] == ["red.glb"] and rec["writes"] == {"red.glb": "export red.glb"} and rec["rigged"] == []


# requests none of the new notes or facts are about (a rail on posts, a top on legs, a look that glows said no to)
PLAIN = ["Make the rock red.", "Paint the box dark green.", "Put the lantern on top of the crate.",
         "Put the lanterns on the crates.", "Put a ball on each of the posts.", "Make a row of five posts 2 m apart.",
         "Stack the boxes on top of each other.", "Add a red sphere on top of the rock.", "Make the posts taller.",
         "Make a table with four legs.", "Put the box on the floor between the two posts.",
         "Scatter rocks across the floor.", "Make the crate neon pink.", "Make a glowing ball.",
         "Use glow in the dark paint.", "Make 3D text HELLO in pink.", "The rails go along the posts.",
         "Turn the logo 90 degrees.", "Make it 2 m tall.", "Add a warm key light from the left.",
         "Export the rock as rock.glb.", "Decimate the statue to 5000 triangles.",
         "Center the rock and put it on the floor.", "Make a snowman from three spheres stacked on top of each other.",
         "Add a camera 4 m in front of the ball.", "Hang the lamp under the shelf.",
         "Put the nose on the front of the head.", "Make the fence posts brown.", "Make the legs 0.7 m tall.",
         "Make the crate glow pink but not the barrel.", "Make the sign glow, not the post.",
         "Put a cushion on the stools.", "Put the lid on the boxes.",
         # (review AL2-b: a camera, a light, a verb, an adverb, a banner or a chain before 'over/across the crates')
         "Fly the camera over the crates.", "Make the camera fly over the boxes.", "Add a camera flyby over the crates.",
         "Pan the camera along the posts.", "Move the camera across the crates.", "Put the light over the boxes.",
         "Add a warm light over the crates.", "Spread the light evenly over the boxes.",
         "Walk the character across the blocks.", "Make a path connecting the blocks.", "Add a chain linking the posts.",
         "Draw a line joining the cubes.", "Make an orbit over the boxes.", "Put a spotlight over the pillars.",
         "Hang a banner across the two poles.", "Render a turntable over the crates.",
         "Animate the ball bouncing across the crates.", "Make the text run along the posts.",
         "Put the logo across all the walls.", "Put the sun over the walls.", "Hang a rail across the two posts.",
         "Add a chain linking the two posts, hanging between them.", "Add a pipe connecting the two boxes.",
         "Put the ball on top of the posts."]


def test_al7_new_notes_fire_only_on_their_words(c3d):
    """The new notes and facts (a part on top of several, the top onto the legs, the matte look for a glow said no to)
    fire on their words only: none on plain requests, in an empty scene or one with posts, legs and a crate."""
    a = A()
    new = ("on top of all the", "goes on top of", "on the legs there", "Not glowing:")
    for setup in ("new", "new; add cube post 0.1,0.1,1; array post 6 0.5,0,0; add cube rail 1 --at 0,2,0; add cube "
                         "leg1 0.05,0.05,0.7; add cube crate 1 --at 3,3,0"):
        ses = session(c3d, setup)
        for r in PLAIN + list(BENCH.values()):
            if r in (BENCH["fence"], BENCH["table"]):
                continue
            p = a.system_prompt(ses, r)
            assert not any(x in p for x in new), (r, setup)
            assert a.on_several(r) is None and a.several_line(r, ses) is None, r
            assert a.glow_off_note(r, ses.scene) is None, r
    assert a.on_several(BENCH["fence"]).part == "rail" and a.on_several(BENCH["table"]).box == (1.2, 0.8, 0.05)


# ---- the review of the alignment pass (AL2-a .. AL2-f, AL4-a, AL4-b, AL5-a, AL5-b)

_LEGS = [f"add cube leg{i} 0.05,0.05,0.7 --at {x},{y},0" for i, (x, y) in
         enumerate(((0.575, 0.375), (0.575, -0.375), (-0.575, 0.375), (-0.575, -0.375)), 1)]
_FENCE_SAID = "The fence is built: the rail runs along the tops of the posts."


def test_al2_a_a_part_of_another_name_on_the_holders_is_the_part(c3d):
    """Review AL2-a: a seat, a 'tabletop' or a 'railing' already on top of the legs or posts was taken for no part (no
    name held the request's word, and a table's part was 'top' whatever the request said), so the answer was asked to
    add a second one. The part is the request's own word ('a seat 0.4 m long'), or a mesh of another name over all of
    them on their tops (done), or one of its own size (the line moves that one)."""
    a = A()
    stool = ("Build a stool from boxes: a seat 0.4 m long, 0.4 m deep and 0.03 m thick, whose upper surface is 0.45 m "
             "above the floor, and four legs, each 0.04 m square, going from the floor up to the seat, one at each "
             "corner.")
    assert a.on_several(stool).part == "seat" and a.surface_note(stool).startswith(
        "add's --at is a part's bottom centre: the 0.03 m thick seat goes --at 0,0,0.42 (its upper surface at 0.45 m)")
    legs = [f"add cube leg{i} 0.04,0.04,0.42 --at {x},{y},0" for i, (x, y) in
            enumerate(((0.18, 0.18), (0.18, -0.18), (-0.18, 0.18), (-0.18, -0.18)), 1)]
    ses = session(c3d, "new")
    fake = Script(*[call("c3d", command=ln) for ln in legs + ["add cube seat 0.4,0.4,0.03 --onto leg1..leg4"]],
                  {"content": "The stool is built: the seat sits on the four legs."})
    run = a.run_agent(stool, ses, client=fake)
    assert "note: the seat goes on top of leg1..leg4 (4 objects, x -0.2..0.2, y -0.2..0.2): add cube seat " \
           "0.4,0.4,0.03 --onto leg1..leg4" in tool_texts(fake)[3]
    assert run.stop == "answered" and _asked(fake) == [] and len(fake.bodies) == 6 and len(ses.scene.objects) == 5
    for top in ("add cube tabletop 1.2,0.8,0.05 --at 0,0,0.7", "add cube table 1.2,0.8,0.05 --at 0,0,0.7",
                "add cube board 1.2,0.8,0.05 --onto leg1..leg4"):
        ses = session(c3d, "new")
        fake = Script(*[call("c3d", command=ln) for ln in _LEGS + [top]], {"content": "The table is built."})
        run = a.run_agent(BENCH["table"], ses, client=fake)
        assert run.stop == "answered" and _asked(fake) == [] and len(ses.scene.objects) == 5, top
        assert _table_ok(ses.scene), top
    for name in ("railing", "beam", "top_bar", "rails"):
        ses = session(c3d, "new")
        lines = ["add cube post 0.1,0.1,1", "array post 6 0.5,0,0", f"add cube {name} 2.6,0.1,0.1 --onto post..post_6"]
        fake = Script(*[call("c3d", command=ln) for ln in lines], {"content": _FENCE_SAID})
        run = a.run_agent(BENCH["fence"], ses, client=fake)
        assert run.stop == "answered" and _asked(fake) == [] and len(ses.scene.objects) == 7, name
        assert _fence_ok(ses.scene) and "goes on top of" not in tool_texts(fake)[2], name
    # one of the rail's own size under another name, left on the floor: the line moves that one, and it runs
    ses = session(c3d, "new; add cube post 0.1,0.1,1; array post 6 0.5,0,0; add cube railing 2.6,0.1,0.1 --at 1.25,1,0")
    what, line = a.several_line(BENCH["fence"], ses)
    assert line == "move railing --onto post..post_6"
    assert ses.run_line(line).message.startswith("move railing: on top of post..post_6") and _fence_ok(ses.scene)
    assert a.several_line(BENCH["fence"], ses) is None


def test_al2_b_the_rail_note_is_only_for_a_part_laid_on_several(c3d):
    """Review AL2-b: the note took any word before 'over/across/along the <holders>' for the part: 'To put the camera
    on top of all the crates', 'the fly', 'the evenly', and a banner hung across two poles was asked to go on top of
    them. The part is a span part now (a rail, a plank, a shelf, a deck ...), never in a sentence that hangs it or puts it
    between or under them; 'linking', 'joining' and 'connecting' need the tops or a placing verb."""
    a = A()
    ses = session(c3d, "new; add cube crate 1; array crate 3 1.5,0,0; add cube post 0.1,0.1,1 --at 0,3,0; "
                       "array post 3 0.5,0,0")
    for r in ("Fly the camera over the crates.", "Make the camera fly over the boxes.",
              "Spread the light evenly over the boxes.", "Animate the ball bouncing across the crates.",
              "Hang a banner across the two poles.", "Add a chain linking the two posts, hanging between them.",
              "Add a pipe connecting the two boxes.", "Make the text run along the posts."):
        assert a.on_several(r) is None, r
        assert "on top of all the" not in a.system_prompt(ses, r), r
    for r, part in (("Make a bench: a seat on two legs.", "seat"), ("Put a plank across the two crates.", "plank"),
                    ("Lay the pipe along the supports.", "pipe"), ("Make a bridge: a deck over two piers.", "deck"),
                    ("Lay a beam linking the two pillars.", "beam"), (BENCH["fence"], "rail"),
                    ("Make a fence: six posts and a rail, 0.1 m square, along the tops of the posts between the first "
                     "post and the last.", "rail"), ("Add a rail along the posts and a gate between the posts.", "rail"),
                    ("Put a glass plate on the three blocks.", "plate")):
        assert a.on_several(r).part == part, r
    for req, setup, said in (
            ("Hang a banner across the two poles, 1.5 m above the floor.",
             "new; add cylinder pole 0.1 --height 2; add cylinder pole2 0.1 --height 2 --at 2,0,0; add cube banner "
             "1.9,0.02,0.5 --at 1,0,1.25", "The banner hangs across the two poles, 1.5 m above the floor."),
            ("Add a chain linking the two posts, hanging between them.",
             "new; add cube post 0.1,0.1,1; add cube post2 0.1,0.1,1 --at 2,0,0; add cylinder chain 0.03 --height 1.9 "
             "--at 1,0,0.5; rotate chain y 90", "The chain links the two posts.")):
        fake = Script(call("c3d", command="color all grey"), {"content": said})
        run = a.run_agent(req, session(c3d, setup), client=fake)
        assert run.stop == "answered" and _asked(fake) == [] and "goes on top of" not in tool_texts(fake)[0], req


def test_al2_c_a_part_placed_three_times_is_offered_the_offset_that_still_runs(c3d):
    """Review AL2-c: after three placements of the rail (--to), the fact and the ask offered 'move rail --onto
    post..post_6', which the edit limit then refused. With the run's edits, the line is the offset move that puts it on
    them (offsets count apart), and it runs."""
    a = A()
    for job, lines, want, ok, said in (
            ("fence", ["add cube post 0.1,0.1,1", "array post 6 0.5,0,0", "add cube rail 2.6,0.1,0.1",
                       "move rail --to 0,0,1", "move rail --to 1,0,1", "move rail --to 1.25,0,0.9"],
             "move rail 0,0,0.15", _fence_ok, _FENCE_SAID),
            ("table", _LEGS + ["add cube top 1.2,0.8,0.05", "move top --to 0,0,0.6", "move top --to 0,0,0.8",
                               "move top --to 0,0,0.74"], "move top 0,0,-0.015", _table_ok, "The table is built.")):
        ses = session(c3d, "new")
        fake = Script(*[call("c3d", command=ln) for ln in lines], {"content": said},
                      lambda body: call("c3d", command=re.search(r"Call: (.*)\.$", body["messages"][-1]["content"])
                                        .group(1)), {"content": said})
        run = a.run_agent(BENCH[job], ses, client=fake)
        assert _asked(fake)[0].endswith(f"Call: {want}."), _asked(fake)
        assert f": {want}" in tool_texts(fake)[len(lines) - 1]                  # (the fact after the third placement)
        assert run.steps[-1].line == want and run.steps[-1].changed and not run.steps[-1].message.startswith("(not")
        assert run.stop == "answered" and ok(ses.scene), job
    # placed three times and three offsets too: no line to offer
    ses = session(c3d, "new; add cube post 0.1,0.1,1; array post 6 0.5,0,0; add cube rail 2.6,0.1,0.1")
    edits = {("move", "rail"): ["move rail --to 0,0,1", "move rail --to 1,0,1", "move rail --to 1,0,2",
                                "move rail 0,0,1", "move rail 0,0,1", "move rail 0,0,-1"]}
    assert a.several_line(BENCH["fence"], ses, edits=edits) is None
    assert a.several_line(BENCH["fence"], ses) == (
        "the rail goes on top of post..post_6 (6 objects, x -0.05..2.55, 2.6 m long)", "move rail --onto post..post_6")


def test_al2_d_the_tops_sizes_are_its_own_never_the_legs(c3d):
    """Review AL2-d: with the legs described first ('four legs, each 0.05 m wide, and a top 1.2 m long, 0.8 m deep and
    0.05 m thick'), the legs' width was read as the top's depth and the line added a 1.2 x 0.05 x 0.05 bar. The top's
    sizes are read from its own words now."""
    a = A()
    r = ("Build a table: four legs, each 0.05 m wide, and a top 1.2 m long, 0.8 m deep and 0.05 m thick, whose upper "
         "surface is 0.75 m above the floor.")
    assert a.on_several(r).box == (1.2, 0.8, 0.05) and a.on_several(r).top_z == 0.7
    ses = session(c3d, "new; " + "; ".join(_LEGS))
    line = "add cube top 1.2,0.8,0.05 --onto leg1..leg4"
    assert a.several_line(r, ses)[1] == line and a.surface_note(r, ses).endswith(f"; on the legs there: {line}.")
    assert ses.run_line(line).message.startswith("added cube 'top' 1.2x0.8x0.05m") and _table_ok(ses.scene)
    assert a.on_several("Build a desk: a tabletop 1.4 m long, 0.7 m wide and 0.04 m thick, whose upper surface is "
                        "0.74 m above the floor, on 4 legs.")[:5] == ("tabletop", "leg", "legs", 4, None)
    # the RM6 note's corners too: the legs' '0.7 m long' said first is never the top's length
    r = ("Build a table: four legs 0.05 m square and 0.7 m long, and a top 1.2 m long, 0.8 m deep and 0.05 m thick, "
         "whose upper surface is 0.75 m above the floor.")
    assert a.surface_note(r).endswith("; corner legs go --at 0.575,0.375,0 / -0.575,0.375,0 / 0.575,-0.375,0 / "
                                      "-0.575,-0.375,0.")
    assert a.surface_note(r) == a.surface_note(BENCH["table"])


def test_al2_e_the_post_count_is_never_read_from_a_measurement(c3d):
    """Review AL2-e: 'six 1.2 m tall posts' was read as 2 posts (the 2 of 1.2), so the rail fact came after the second
    post with a 0.6 m rail, and again after every later post."""
    a = A()
    r = ("Make a fence: six 1.2 m tall posts in a row along x, 0.5 m apart, and one rail, 0.1 m square, running along "
         "the tops of the posts.")
    assert a.on_several(r).count == 6
    assert a.on_several(r.replace("six 1.2 m tall posts", "6 posts 1.5 m tall")).count == 6
    assert a.on_several(r.replace("six 1.2 m tall posts", "two rows of six posts")).count == 6
    assert a.on_several(r.replace("six 1.2 m tall posts", "2 m tall posts")).count is None
    lines = [f"add cube post{i} 0.1,0.1,1.2 --at {(i - 1) * 0.5},0,0" for i in range(1, 7)]
    fake = Script(*[call("c3d", command=ln) for ln in lines], {"content": "ok"})
    a.run_agent(r, session(c3d, "new"), client=fake)
    assert [("goes on top of" in t) for t in tool_texts(fake)] == [False] * 5 + [True]
    assert tool_texts(fake)[5].count("note: the rail goes on top of post1..post6 (6 objects, x -0.05..2.55, 2.6 m "
                                     "long): add cube rail 2.6,0.1,0.1 --onto post1..post6") == 1


def test_al2_f_the_rail_fact_comes_once_per_call_after_all_its_lines(c3d):
    """Review AL2-f: typing the ask's own 'size rail 2.6,0.1,0.1; move rail --onto post..post_6' as one call put a fact
    under the size line telling the model to type the move the same call ran next; hydra's R5 lines then re-typed it
    into the placement limit. The fact comes once per call now, after all of its lines."""
    a = A()
    said = ("The fence is complete: six posts are placed 0.5 m apart along the x-axis, and a rail runs along the tops "
            "of the posts.")
    lines = ["add cube post 0.1,0.1,1 --upright", "array post 6 0.5,0,0", "add cube rail 0.1,0.1,0.1 --upright"]
    ses = session(c3d, "new")
    fake = Script(*[call("c3d", command=ln) for ln in lines], {"content": said},
                  call("c3d", command="size rail 2.6,0.1,0.1; move rail --onto post..post_6"), {"content": said})
    run = a.run_agent(BENCH["fence"], ses, client=fake)
    last = tool_texts(fake)[-1]
    assert last.startswith("size rail 2.6,0.1,0.1: size rail: 2.6x0.1x0.1m") and "note:" not in last
    assert run.stop == "answered" and _fence_ok(ses.scene) and len(fake.bodies) == 6
    # the same two lines as two calls of one reply: no fact under the first one either
    ses = session(c3d, "new")
    fake = Script(*[call("c3d", command=ln) for ln in lines], {"content": said},
                  {"calls": [("c3d", {"command": "size rail 2.6,0.1,0.1"}),
                             ("c3d", {"command": "move rail --onto post..post_6"})]}, {"content": said})
    run = a.run_agent(BENCH["fence"], ses, client=fake)
    assert [t.startswith(("size rail: 2.6x0.1x0.1m", "move rail: on top of post..post_6")) for t in
            tool_texts(fake)[-2:]] == [True, True]
    assert not any("note:" in t for t in tool_texts(fake)[-2:])
    assert run.stop == "answered" and _fence_ok(ses.scene) and len(fake.bodies) == 6
    # several lines in one call that complete the posts: one fact, under the last line that changed the scene
    lines = [f"add cube post{i} 0.1,0.1,1 --at {(i - 1) * 0.5},0,0" for i in range(1, 7)]
    fake = Script(call("c3d", command="; ".join(lines[:3])), call("c3d", command="; ".join(lines[3:] + ["info"])),
                  {"content": "ok"})
    a.run_agent(BENCH["fence"], session(c3d, "new"), client=fake)
    first, second = tool_texts(fake)
    assert "goes on top of" not in first and second.count("goes on top of") == 1
    assert "post6 0.1,0.1,1 --at 2.5,0,0: added cube 'post6'" in second.split("note: the rail goes on top of")[0]
    assert second.split("note: the rail goes on top of")[1].split("\n")[0].endswith(
        "add cube rail 2.6,0.1,0.1 --onto post1..post6")


def test_al4_a_an_unrun_line_in_markdown_is_still_caught(c3d):
    """Review AL4-a: with '*' read inside a line (wildcards), markdown emphasis stuck to the line ('-z**', 'front**'),
    so an answer naming an offered line in bold or italics was no longer caught (R5 answers use bold)."""
    a = A()
    steps = [a.Step("c3d", {}, "upaxis statue y", True,
                    "upaxis statue: ... looks upside down: use upaxis statue -z (now z-up, upright)"),
             a.Step("c3d", {}, "add cone nose 0.1", True,
                    "added cone 'nose'. on the front of head: move nose --onto head --side front"),
             a.Step("c3d", {}, "scale rail 2", True, "(not run) ... To set its size outright: size rail 2.5,0.1,0.1"),
             a.Step("c3d", {}, "move rail --onto leg* post", False,
                    "error: move: a list takes commas: move rail --onto leg*,post")]
    for ans, want in (("Done: **upaxis statue -z**.", "upaxis statue -z"),
                      ("Done, I ran *upaxis statue -z*.", "upaxis statue -z"),
                      ("*Done: upaxis statue -z*", "upaxis statue -z"),
                      ("Done: ***upaxis statue -z***", "upaxis statue -z"),
                      ("The nose: **move nose --onto head --side front**", "move nose --onto head --side front"),
                      ("Set it with **size rail 2.5,0.1,0.1**.", "size rail 2.5,0.1,0.1"),
                      ("Set it with `size rail 2.5,0.1,0.1`.", "size rail 2.5,0.1,0.1"),
                      ("**Done:** move rail --onto leg*,post", "move rail --onto leg*,post"),
                      ("Done: move rail --onto leg*,post", "move rail --onto leg*,post"),
                      ("Done: move rail --onto leg", None)):
        assert a.unrun_claim(ans, steps) == want, ans


def test_al4_b_the_mixxer_line_names_the_moved_part_never_one_of_its_group(c3d):
    """Review AL4-b: mixxer_line took names inside 'post*' and 'post,post_6' from a group answer ('move rail: on top of
    post* (6 objects ...)') and offered 'export post mixxer'; and 'on top of crate' named the crate. The object at the
    answer's head comes first now."""
    a = A()
    for grp in ("post..post_6", "post*", "post,post_6"):
        ses = session(c3d, "new; add cube rail 2.6,0.1,0.1; add cube post 0.1,0.1,1; array post 6 0.5,0,0")
        res = ses.run_line(f"move rail --onto {grp}")
        step = a.Step("c3d", {}, f"move rail --onto {grp}", True, res.message)
        assert a.mixxer_line(ses, [step]) == "export rail mixxer (writes rail__mesh.glb)", grp
    ses = session(c3d, "new; add cylinder lantern 0.2 --height 0.6 --at 3,0,0; add cube crate 0.6")
    res = ses.run_line("move lantern --onto crate")
    step = a.Step("c3d", {}, "move lantern --onto crate", True, res.message)
    assert a.mixxer_line(ses, [step]) == "export lantern mixxer (writes lantern__mesh.glb)"


def test_al5_a_b_a_look_said_no_to_and_do_not_forget(c3d):
    """Review AL5-a: 'fluorescent', 'emissive' and 'luminous' are glow words too, so '... fluorescent green but not
    glowing' got the Glowing and the Not glowing notes and the glow arg, and after the note's own matte line the loop
    asked for neon. A look that glows in a request that says no to the glow asks for no glow now. AL5-b: 'Do not forget
    to make it glow' was read as no glow (words' span starts at its 'not')."""
    a = A()
    ses = session(c3d, "new; add cube logo 1")
    for r, colour in (("Make the logo fluorescent green but not glowing.", "green"),
                      ("Give the logo an emissive pink look but not glowing.", "pink"),
                      ("Make the logo luminous yellow but not glowing.", "yellow")):
        assert not a.glow_words(r), r
        notes = a.request_notes(r, ses)
        assert not any(n.startswith("Glowing") for n in notes), r
        assert any(n.endswith(f"use the matte look: material logo matte {colour}.") for n in notes), r
        assert '"glow"' not in json.dumps(a.build_tools(r, ses.scene)), r
        fake = Script(call("c3d", command=f"material logo matte {colour}"), {"content": "The logo is done; no glow."})
        run = a.run_agent(r, session(c3d, "new; add cube logo 1"), client=fake)
        assert run.stop == "answered" and len(fake.bodies) == 2 and "note:" not in tool_texts(fake)[0], r
    for r in ("Make the sign glow pink and the crate neon green but not glowing.", "Make glowing pink letters.",
              "Do not forget to make it glow.", "Don't forget to make it glow.",
              "Do not forget to make the logo glow pink."):
        assert a.glow_words(r), r
    fake = Script(call("c3d", command="color logo pink"), {"content": "The logo is pink and glows."},
                  call("c3d", command="material logo neon"), {"content": "The logo is pink and glows."})
    run = a.run_agent("Do not forget to make the logo glow pink.", session(c3d, "new; add cube logo 1"), client=fake)
    assert "note: the request asks for a glow and nothing glows yet: material logo neon" in tool_texts(fake, 1)[0]
    assert _asked(fake) == ["Not done yet: nothing glows. Call: material logo neon."] and run.stop == "answered"


# ---- the real-model runs on snapshot 5 (realmodel-findings-2: RR1, RR3-RR5, RR7) and the review's AG1-AG8

def test_ag1_a_size_the_request_names_is_noted_asked_and_reported(c3d, tmp_path, _isolated_data):
    """RR1: rig-static's character is 1.83 m tall and the request asks 1.8 m; hydra:1.0 ran unrig, ground, center z
    (refused), decimate and its Mixxer export twice: the repeat stopped the run and the loop wrote the file 1.83 m tall,
    and the notes said only 'unrig character (then fit, decimate and export as usual)'. The size the request names now
    has a note with its line (after unrig's), the same item before an answer is taken, the repeat that would stop the
    run names it with the file's line after it, and a stop reports it."""
    a = A()
    import rigkit
    rigkit.rigged_glb(tmp_path / "ranger.glb")
    setup = f"new; import {tmp_path / 'ranger.glb'} character; fit character 1.83 height"
    item = "character is 1.83 m tall now; the request asks 1.8 m"
    notes = a.request_notes(BENCH["rig-static"], session(c3d, setup))
    assert f"{item}: fit character 1.8 height" in notes
    assert notes.index(f"{item}: fit character 1.8 height") == next(i for i, n in enumerate(notes) if "unrig" in n) + 1
    hydra = ["unrig character", "ground character", "center character z", "decimate character 0.05",
             "export ranger_static.glb mixxer --obj character", "export ranger_static.glb mixxer --obj character"]
    ses = session(c3d, setup)
    fake = Script(*[call("c3d", command=ln) for ln in hydra],
                  call("c3d", command="fit character 1.8 height; export ranger_static.glb"), {"content": "Done."})
    run = a.run_agent(BENCH["rig-static"], ses, client=fake)
    assert tool_texts(fake)[5].endswith(
        f"Not done yet: {item}; the request asks for ranger_static.glb, and it is not written yet (this run wrote "
        f"ranger_static__mesh.glb). Call: fit character 1.8 height; export ranger_static.glb.")
    d, lo, hi = size_of(ses, "character")
    assert run.stop == "answered" and abs(d[2] - 1.8) < 1e-3 and run.missing == [] and run.lacks == []
    doc = glb_json(out_file(_isolated_data, "ranger_static.glb"))
    assert not doc.get("skins") and not doc.get("animations")
    said = "The character is one static mesh, 1.8 m tall on the floor, exported as ranger_static.glb."
    ses = session(c3d, setup)                                  # (answered without it: asked once, then reported)
    fake = Script(call("c3d", command="unrig character"), call("c3d", command="export ranger_static.glb"),
                  {"content": said}, {"content": said})
    run = a.run_agent(BENCH["rig-static"], ses, client=fake)
    assert _asked(fake) == [f"Not done yet: {item}. Call: fit character 1.8 height."] and run.stop == "answered"
    # (since RT2: answered again with the size still off, the loop runs the fit itself, and then writes the file
    # again, which the fit put out of date: the request's file with the request's size)
    assert [(x.line, x.auto) for x in run.steps[2:]] == [("fit character 1.8 height", True),
                                                       ("export ranger_static.glb", True)]
    assert run.lacks == [] and run.missing == [] and abs(size_of(ses, "character")[0][2] - 1.8) < 1e-3
    assert run.answer.endswith("Also done for the request: fit character 1.8 height. Also written: ranger_static.glb, "
                               "the file the request names (export ranger_static.glb).")
    # rock-game, rig-short (1.83 m said, 1.6 m to reach), wagon-scale (worked out: its own note says it) and figure-up
    # (lying: the height once it stands, the upaxis first; asked only once a step stood it up)
    ses = session(c3d, "new; add ico rock 1")
    assert a.size_note(BENCH["rock-game"], ses) == \
        "rock is 1.00 m long now; the request asks 1.5 m: fit rock 1.5 longest"
    assert a.size_note(BENCH["rig-short"], session(c3d, setup)) == \
        "character is 1.83 m tall now; the request asks 1.6 m: fit character 1.6 height"
    ses = session(c3d, "new; add cube wagon 1.12,3.2,1.4667")
    assert a.size_note(BENCH["wagon-scale"], ses) is None
    assert a.size_lack(BENCH["wagon-scale"], ses) == ("wagon is 1.47 m tall now; the request asks 2.79 m (1.5 x 1.86 m)",
                                                       "fit wagon 2.79 height")
    ses = session(c3d, "new; add cylinder figure 0.4 --height 1.99; rotate figure x 90; apply figure")
    assert a.size_note(BENCH["figure-up"], ses) == ("figure lies down now; standing it is 1.99 m tall and the request "
                                                    "asks 1.8 m: upaxis figure y; fit figure 1.8 height")
    said = "The figure stands upright on the floor, 1.8 m tall, exported as figure_upright.glb."
    a.run_agent(BENCH["figure-up"], ses, client=Script(call("c3d", command="center figure xy"), {"content": said},
                                                       {"content": said}, {"content": said}))
    assert a.size_lack(BENCH["figure-up"], ses) is None        # (still lying: its height is no height yet)
    fake = Script(call("upaxis", obj="figure", axis="y"), {"content": said}, call("fit", obj="figure", size=1.8,
                                                                                   axis="height"), {"content": said})
    a.run_agent(BENCH["figure-up"], ses, client=fake)
    assert _asked(fake)[0] == \
        "Not done yet: figure is 1.99 m tall now; the request asks 1.8 m. Call: fit figure 1.8 height."
    assert abs(size_of(ses, "figure")[0][2] - 1.8) < 1e-3
    # never a part being built, an object the size words are not about, nor a size the request keeps
    ses = session(c3d, "new; add cube post 0.1,0.1,0.5")
    assert a.size_lack(BENCH["fence"], ses, build=False) is None and a.size_note(BENCH["fence"], ses) is None
    for setup in ("new; add cube rifle 0.2,0.9,0.2", "new; add sphere product --radius 0.3"):
        assert a.size_lack(BENCH["stage"], session(c3d, setup), build=False) is None, setup   # ('a ... plane 4 m wide')
    crate = session(c3d, "new; add sphere crate 1")
    assert a.size_note("The crate (2 m tall) should be red; keep its size.", crate) is None
    assert a.size_note("Make the crate 2 m tall and keep its proportions.", crate) == \
        "crate is 1.00 m tall now; the request asks 2 m: fit crate 2 height"


def test_ag2_a_light_or_camera_the_request_places_is_checked_where_it_is(c3d):
    """RR3: hydra put its spot at 0,0,0 (inside the 0.6 m sphere), qwen3.5:2b at 0,1.5,0.3 (beside it); both answered
    that the light was above the sphere. Before the answer is taken, a light the request puts above a part that is not
    over its top gets one ask whose line re-places that light, aimed at the part (a move would keep its old turn); a
    camera the request puts 4 m in front of a part, or looking at it, the same."""
    a = A()
    said = ("A small product stage: a 4 m floor, a red sphere resting on it, a camera 4 m in front looking at it and a "
            "warm light above the sphere.")
    for name, lines, line in (
            ("hydra", ["add plane floor 4,4", "add sphere product --radius 0.3", "move product --onto floor",
                       "light spot main --power 1000 --color orange --at 0,0,0", "camera --at 0,-4,0.3 --aim product",
                       "color product red"], "light spot main --at 0,0,2.6 --aim product"),
            ("qwen3.5:2b", ["add plane --size 4 --color black", "add sphere --size 0.6 --color red",
                            "light spot warm_light --color orange --at 0,1.5,0.3",
                            "camera --at '[0,-4,0.3]' --aim sphere"],
             "light spot warm_light --at 0,0,2.6 --aim sphere")):
        ses = session(c3d, "new")
        fake = Script(*[call("c3d", command=ln) for ln in lines], {"content": said}, call("c3d", command=line),
                      {"content": said})
        run = a.run_agent(BENCH["stage"], ses, client=fake)
        asked = _asked(fake)
        assert len(asked) == 1 and asked[0].endswith(f". Call: {line}.") and " is not above " in asked[0], name
        sc = ses.scene
        light = next(o for o in sc.objects.values() if o.kind == "light")
        top = max(float(sc.bounds(o)[1][2]) for o in sc.objects.values() if o.kind == "mesh" and "plane" not in
                  (a._kind_of(o) or "plane"))
        m = sc.world_matrix(light)
        assert run.stop == "answered" and m[2, 3] > top and abs(m[0, 3]) < 1e-6 and abs(m[1, 3]) < 1e-6, name
        assert -m[2, 2] < -0.99 and float(light.data.color[0]) > 1.4 * float(light.data.color[2])     # (aimed down)
    # the camera this run put 2 m in front (4 asked), or aimed away: that one, re-placed (the review's F3: only a light
    # or camera the run made or set; one the scene had gets the line that adds or sets one, never its name)
    lit = "new; add sphere product --radius 0.3 --color red; light spot main --color warm --at 0,0,2 --aim product"
    for lines, what, line in (
            (["camera --at 0,-2,0.3 --aim product"], "Camera is not 4 m in front of product (Camera at 0,-2,0.3)",
             "camera Camera --at 0,-4,0.3 --aim product"),
            (["add cube box 0.2 --at 2,0,0 --color red", "camera --at 0,-4,0.3 --aim box"],
             "Camera is not looking at product", "camera Camera --at 0,-4,0.3 --aim product")):
        ses = session(c3d, lit)
        fake = Script(*[call("c3d", command=ln) for ln in lines], {"content": said}, {"content": said})
        a.run_agent(BENCH["stage"], ses, client=fake)
        assert _asked(fake) == [f"Not done yet: {what}. Call: {line}."], lines
    ses = session(c3d, lit + "; camera --at 0,-2,0.3 --aim product")
    assert a.lacking(BENCH["stage"], said, ses, []) == [
        ("no camera is 4 m in front of product", "camera --at 0,-4,0.3 --aim product")]
    # none when it is there, when the answer says nothing of it, nor for a light colour
    ses = session(c3d, lit + "; camera --at 0,-4,0.3 --aim product")
    assert a.lacking(BENCH["stage"], said, ses, []) == []
    ses = session(c3d, "new; add sphere product --radius 0.3 --color red; light spot main --at 0,0,0")
    assert a.lacking(BENCH["stage"], "The sphere is red.", ses, []) == []
    assert a._asked_place("Put a light blue box above the floor and add a warm light.", "light") is None
    # no light yet: its line puts it above the part
    ses = session(c3d, "new; add sphere product --radius 0.3 --color red")
    assert ("the scene has no light", "light point key --color warm --at 0,0,2.6 --aim product") in \
        a.lacking(BENCH["stage"], said, ses, [])


def test_ag5_a_size_the_request_keeps_is_no_size_request(c3d, _isolated_data):
    """RR7: qwen3.5:2b turned the rifle right, then ran 'fit rifle 0.24 longest' (0.24 m long) on '... keep its size,
    and export it as rifle_turned.glb': any 'size' word read as a size request. A size the request keeps is none; a real
    size in the same request still counts; 'half a turn' is no size."""
    a = A()
    for r in (BENCH["rifle-turn"], BENCH["car-red"], BENCH["stairs-fix"], BENCH["crate-lowpoly"],
              "Keep the size but make it red.", "Don't resize it, just paint it red.",
              "Paint it without changing its size.",
              "Keep its proportions and size, and paint it gold.", "Keep it the same size as before; make it red.",
              "Its size stays the same; paint it blue.", "Turn it half a turn."):
        assert not a.asks_for_size(r), r
    for r in ("Make it 2 m tall and keep its proportions.", BENCH["wagon-scale"], BENCH["rig-static"],
              BENCH["rig-short"], BENCH["rock-game"], BENCH["figure-up"], "Make the vase half as big.",
              "Make the box the same size as the crate.", "Keep its size and make it 2 m tall."):
        assert a.asks_for_size(r), r
    ses = session(c3d, "new; " + RIFLE)
    fake = Script(call("rotate", obj="rifle", axis="z 180", about="origin"),
                  call("c3d", command="fit rifle 0.24 longest"),
                  call("export", obj="rifle", file="rifle_turned.glb", target="blender"), {"content": "Done."})
    run = a.run_agent(BENCH["rifle-turn"], ses, client=fake)
    assert run.steps[1].message.startswith("(not run) the request asks for no size change")
    assert run.stop == "answered" and _boxed(ses, "rifle", RIFLE_TURNED)


def test_ag6_size_tool_keys_reach_its_side_flags(c3d):
    """agent._canon dropped size tool-call keys ("ignored 'thickness' (size takes: obj, dims)"): they map to size's own
    side flags now, 'thickness' to the side the object is thinnest along (with the scene; without, size's own answer)."""
    a = A()
    ses = session(c3d, "new; add cube rail 2.6,0.1,0.3; add cube slab 2,2,0.5 --at 4,0,0")
    for args, want, sides in (({"obj": "rail", "thickness": 0.05}, "size rail --y 0.05", (2.6, 0.05, 0.3)),
                              ({"obj": "slab", "thick": "0.1"}, "size slab --z 0.1", (2, 2, 0.1)),
                              ({"obj": "rail", "tall": 0.2}, "size rail --height 0.2", (2.6, 0.05, 0.2)),
                              ({"obj": "rail", "high": 0.25}, "size rail --height 0.25", (2.6, 0.05, 0.25)),
                              ({"obj": "rail", "wide": 3}, "size rail --width 3", (3, 0.05, 0.25)),
                              ({"obj": "rail", "deep": 0.1}, "size rail --depth 0.1", (3, 0.1, 0.25)),
                              ({"obj": "rail", "long": 2.6}, "size rail --length 2.6", (2.6, 0.1, 0.25))):
        lines, notes = a.call_to_lines("size", args, ses.scene)
        assert lines == [want] and not any(n.startswith("ignored") for n in notes), args
        ses.run_line(lines[0])
        assert [round(float(v), 3) for v in size_of(ses, args["obj"])[0]] == list(sides), args
    assert a.call_to_lines("size", {"obj": "rail", "thickness": 0.05}, ses.scene)[1] == \
        ["read 'thickness' as y: rail's thinnest side"]
    assert a.call_to_lines("size", {"obj": "rail", "thickness": 0.05})[0] == ["size rail --thickness 0.05"]
    fake = Script(call("size", obj="rail", thickness=0.08), {"content": "ok"})
    run = a.run_agent("Make the rail 0.08 m thick.", ses, client=fake)
    assert run.steps[0].line == "size rail --y 0.08" and run.steps[0].ok


def test_ag7_a_step_that_changes_nothing_says_so_and_what_is_lacking(c3d):
    """qwen3.5:2b's table: after the top and four legs, 'apply table-top', 'apply leg-1' ... each on a fresh part with
    nothing to bake, each with the full reminder; the window filled before the top was put on the legs. A step that
    changes nothing the scene shows now gets a short result that says so and what the request still lacks with its
    lines, no count toward the repeat stop (the recorded runs: four such applies in a row, the table unfinished), and
    no place in 'Done so far'."""
    a = A()
    fake = Script(*QWEN12["table"][:9], {"content": "Done."})
    run = a.run_agent(BENCH["table"], session(c3d, "new"), client=fake)
    tool = tool_texts(fake)
    # (the command's own words first: the review's F5; since AH3 the legs off the request's 0.7 m are what it lacks,
    # and since RT3 the top left on the floor, said once: never the same ask again on the next idle step)
    ask = ("nothing in the scene changed. Not done yet: leg-1..leg-4 are 0.75 m tall now; the request's legs are 0.7 m "
           "tall; table-top's upper surface is at 0.05 m, not 0.75 m. Call: size leg-1..leg-4 0.05,0.05,0.7; move "
           "table-top --to 0.5,0.4,0.725.")
    assert [t.split("\n")[:2] for t in tool[5:9]] == [[f"apply {n}: nothing to bake: it has no move, turn or scale",
                                                       ask if n == "table-top" else "nothing in the scene changed"]
                                                      for n in ("table-top", "leg-1", "leg-2", "leg-3")]
    assert run.stop == "answered" and [s.idle for s in run.steps] == [False] * 5 + [True] * 4
    assert "apply" not in tool[8].split("Done so far:")[1].split("Request:")[0]
    # hydra's stage: 'move floor --to 0,0,0' moved nothing, and the camera and the light were still to come
    ses = session(c3d, "new; add plane floor 4,4; add sphere product --radius 0.3 --onto floor")
    fake = Script(call("c3d", command="move floor --to 0,0,0"), {"content": "ok"})
    a.run_agent(BENCH["stage"], ses, client=fake)
    assert tool_texts(fake)[0].split("\n")[1] == (
        "nothing in the scene changed. Not done yet: the scene has no camera; the scene has no light. Call: camera --at "
        "0,-4,0.3 --aim product; light point key --color warm --at 0,0,2.6 --aim product.")
    # a step that moves a part is no idle step, nor one that writes a file
    ses = session(c3d, "new; add cube box 1")
    fake = Script(call("c3d", command="move box 0,0,1"), call("c3d", command="export box.glb"),
                  call("c3d", command="move box 0,0,0"), {"content": "ok"})
    run = a.run_agent("Raise the box 1 m and export it as box.glb.", ses, client=fake)
    assert [s.idle for s in run.steps] == [False, False, True]


def test_ag8_word_args_show_only_where_they_change_something(c3d):
    """add's upright showed for any request saying 'standing' ('six posts ... standing on the floor'), and hydra typed
    '--upright' on the fence's cubes; it shows only for the shapes it stands up now (a torus, disc or plane). Text's glow
    only for text the request makes; '(the front faces -Y)' points at no face."""
    from chimera3d.scene import Scene
    a = A()
    for r in (BENCH["fence"], BENCH["table"], "Build a table standing on the floor.",
              "Make a fence of five posts standing on the floor."):
        assert '"upright"' not in json.dumps(a.build_tools(r, Scene())), r
    for r in (BENCH["ring"], "Add a disc standing upright.", "Make a plane standing upright facing the front."):
        assert "upright" in tools_of(a.build_tools(r, Scene()))["add"]["parameters"]["properties"], r
    assert "glow" in tools_of(a.build_tools(BENCH["text"]))["text"]["parameters"]["properties"]
    for r in ("Make a glowing ball.", "Make the crate glow pink but not the barrel."):
        assert "glow" not in tools_of(a.build_tools(r))["text"]["parameters"]["properties"], r
    assert "face" not in a.request_hints(BENCH["snowman"])
    assert "face" in a.request_hints("The statue faces the wrong way.")
    assert "face" in a.request_hints("Make the car face the camera (the front faces -Y).")


# ---- the review of that pass (F1-F10): what its new checks misread, replayed

STAGE_SAID = ("A small product stage: a 4 m floor, a red sphere resting on it, a camera 4 m in front looking at it and "
              "a warm light above the sphere.")


def _typing(answer):
    """A reply that types the line the loop's last ask offers ('Not done yet: ... Call: X.'), else answers."""
    def reply(body):
        last = body["messages"][-1]
        m = re.search(r"Call: (.+?)\.$", last["content"]) if last["role"] == "user" else None
        return call("c3d", command=m.group(1)) if m else {"content": answer}
    return reply


def test_review_f1_a_size_goes_to_the_object_the_request_gives_it(c3d, tmp_path):
    """AG1 bound the request's size to any object named within 40 characters before it (a place too) or to the scene's
    one object, and to sizes the request only describes: rig-static with a floor asked 'size floor 6,6,1.8' (a model
    that typed it made the floor a 1.8 m block, and the character stayed 1.83 m); 'Put the lantern on the 1 m tall
    crate' asked to make the lantern 1 m tall. Now only a size to reach, for the object its clause names (never as a
    place) or for 'it' (the request's subject)."""
    a = A()
    import rigkit
    rigkit.rigged_glb(tmp_path / "ranger.glb")
    char = f"new; import {tmp_path / 'ranger.glb'} character; fit character 1.83 height"
    item = ("character is 1.83 m tall now; the request asks 1.8 m", "fit character 1.8 height")
    for floor in ("add plane floor 4,4", "add cube floor 6,6,0.1 --at 0,0,-0.1"):
        ses = session(c3d, f"{char}; {floor}")
        notes = a.request_notes(BENCH["rig-static"], ses)
        assert [n for n in notes if " now; the request asks " in n] == [": ".join(item)], floor
        assert a.lacking(BENCH["rig-static"], BENCH["rig-static"], ses, []) == [item], floor
        # (the fact after a size step: never the floor's either)
        assert not a._spec_for(a._size_spec_ex(BENCH["rig-static"]), BENCH["rig-static"], ses.scene, "floor")
    said = "The character is a static mesh, 1.8 m tall, exported as ranger_static.glb."
    fake = Script(call("c3d", command="unrig character"), call("c3d", command="export ranger_static.glb"),
                  {"content": said}, _typing(said), {"content": said}, _typing(said), {"content": said})
    run = a.run_agent(BENCH["rig-static"], ses, client=fake)
    assert _asked(fake)[0] == f"Not done yet: {item[0]}. Call: {item[1]}." and run.stop == "answered" and \
        run.lacks == []
    assert abs(size_of(ses, "character")[0][2] - 1.8) < 1e-3 and \
        [round(float(v), 3) for v in size_of(ses, "floor")[0]] == [6, 6, 0.1]
    # figure-up and rock-game with a floor: the figure's and the rock's
    ses = session(c3d, "new; add cylinder figure 0.4 --height 1.99; rotate figure x 90; apply figure; "
                       "add plane floor 4,4")
    assert [n for n in a.request_notes(BENCH["figure-up"], ses) if "lies down" in n] == [
        "figure lies down now; standing it is 1.99 m tall and the request asks 1.8 m: upaxis figure y; fit figure 1.8 "
        "height"]
    ses = session(c3d, "new; add ico rock 1; add plane floor 6,6")
    assert a.size_note(BENCH["rock-game"], ses) == "rock is 1.00 m long now; the request asks 1.5 m: fit rock 1.5 longest"
    # a size that says how things are, a new part's, or a place's: none
    for setup, req in (
            ("add cube crate 1", "Put a 2 m tall box next to the crate."),
            ("add cylinder statue 0.4 --height 1.5", "Place a 1 m wide crate next to the statue."),
            ("add cube lantern 0.2,0.2,0.3; add cube crate 1 --at 2,0,0", "Put the lantern on the 1 m tall crate."),
            ("add cube lantern 0.2,0.2,0.3; add cube crate 0.8 --at 2,0,0",
             "Put the lantern on top of the crate (the crate is 1 m tall) and export both as both.glb."),
            ("add cube lantern 0.2,0.2,0.3; add cube crate 0.8 --at 2,0,0",
             "Make the lantern sit on the crate, which is 1 m tall."),
            ("add cylinder statue 0.4 --height 1.5", "Export the 2 m tall statue as statue.glb."),
            ("add cylinder statue 0.4 --height 1.5", "The statue is 2 m tall; paint it gold."),
            ("add cylinder statue 0.4 --height 1.5", "Make a 2 m tall copy of the statue."),
            ("add cylinder statue 0.4 --height 1.5", "Add a 2 m tall pedestal under the statue.")):
        ses = session(c3d, "new; " + setup)
        assert a.size_note(req, ses) is None and a.size_lack(req, ses, build=False) is None, req
    ses = session(c3d, "new; add cube lantern 0.2,0.2,0.3; add cube crate 1 --at 2,0,0")
    fake = Script(call("c3d", command="move lantern --onto crate"), {"content": "The lantern is on the crate."})
    run = a.run_agent("Put the lantern on the 1 m tall crate.", ses, client=fake)
    assert run.stop == "answered" and _asked(fake) == [] and abs(size_of(ses, "lantern")[0][2] - 0.3) < 1e-3
    # still: a size to reach, for the object its clause names, or 'it'
    for setup, req, note in (
            ("add cube crate 1; add plane floor 4,4", "Make the crate on the floor 2 m tall.",
             "crate is 1.00 m tall now; the request asks 2 m: size crate 1,1,2"),
            ("add cube lantern 0.2,0.2,0.3; add cube crate 1 --at 2,0,0",
             "Put the lantern on the crate and make it 0.5 m tall.",
             "lantern is 0.30 m tall now; the request asks 0.5 m: size lantern 0.2,0.2,0.5"),
            ("add cylinder statue 0.4 --height 1.5; add plane floor 4,4",
             "The statue (object statue) is too small: put it on the floor and make it 2 m tall.",
             "statue is 1.50 m tall now; the request asks 2 m: fit statue 2 height")):
        assert a.size_note(req, session(c3d, "new; " + setup)) == note, req


def test_review_f2_the_size_note_for_a_model_lying_down_runs_as_written(c3d):
    """The figure-up note offered 'upaxis figure y, then fit figure 1.8 height': typed as given (qwen3.5:2b copies
    lines), "error: upaxis: unexpected 'then fit figure 1.8 height'". Its lines are joined with '; ', as every note's."""
    a = A()
    ses = session(c3d, "new; add cylinder figure 0.4 --height 1.99; rotate figure x 90; apply figure")
    line = next(n for n in a.request_notes(BENCH["figure-up"], ses) if "lies down" in n).split(": ", 1)[1]
    assert a.call_to_lines("c3d", {"command": line})[0] == ["upaxis figure y", "fit figure 1.8 height"]
    run = a.run_agent(BENCH["figure-up"], ses, client=Script(call("c3d", command=line), {"content": "Done."}))
    assert [(s.line, s.ok and not s.message.startswith("(not run)")) for s in run.steps[:2]] == [
        ("upaxis figure y", True), ("fit figure 1.8 height", True)]
    assert abs(size_of(ses, "figure")[0][2] - 1.8) < 1e-3


def test_review_f3_the_light_judged_is_this_runs_own_of_the_colour_asked(c3d):
    """AG2 judged the last light a step named, else the scene's last: a warm key above the sphere and a white fill made
    after it got an ask to move the fill; a warm key beside it and a white light above got none (the bench wants a warm
    light above); R5 qwen3:4b's warm sun and white spot, both beside the sphere, got the white spot moved; and 'Add a
    warm light above the table' re-placed a lamp (or a 'lights studio' rim) the scene had. Now: nothing when a light of
    the colour and kind asked is there; else the line re-places the last one this run made or set of that colour (else
    the last, made that colour), and when it made or set none, adds one under a name no object has."""
    a = A()
    base = "new; add plane floor 4,4; add sphere product --radius 0.3 --color red --onto floor; camera --at 0,-4,0.3 " \
           "--aim product"
    for lines, ask in (
            (["light spot key --color orange --at 0,0,2.6 --aim product", "light point fill --at 2,-2,1"], None),
            (["light spot key --color orange --at 2,-2,1 --aim product", "light point top --at 0,0,2.6"],
             "key is not above product (key at 2,-2,1; product's top at z=0.6). Call: light spot key --at 0,0,2.6 --aim "
             "product"),
            (["light point top --at 0,0,2.6 --aim product"],
             "top is not warm. Call: light point top --color warm --at 0,0,2.6 --aim product"),
            (["light sun --color orange --at 0,0.5,0.5", "light spot key --at 0,0.5,0.5"],
             "sun is not above product (sun at 0,0.5,0.5; product's top at z=0.6). Call: light sun sun --at 0,0,2.6 "
             "--aim product")):
        ses = session(c3d, base)
        fake = Script(*[call("c3d", command=ln) for ln in lines], {"content": STAGE_SAID}, _typing(STAGE_SAID),
                      {"content": STAGE_SAID})
        run = a.run_agent(BENCH["stage"], ses, client=fake)
        assert _asked(fake) == ([f"Not done yet: {ask}."] if ask else []), lines
        sc = ses.scene
        assert run.lacks == [] and any(o.kind == "light" and sc.world_matrix(o)[2, 3] > 0.6 and float(o.data.color[0]) >
                                       1.4 * float(o.data.color[2]) for o in sc.objects.values()), lines
    req = "Add a warm light above the table."
    for setup, name in (("light spot lamp --at 2,2,1", "key"), ("lights studio", "key2")):
        ses = session(c3d, "new; add cube table 1.2,0.8,0.75; " + setup)
        assert a.lacking(req, req, ses, []) == [
            ("no warm light is above table", f"light point {name} --color warm --at 0,0,2.75 --aim table")], setup
    ses = session(c3d, "new; add cube table 1.2,0.8,0.75; lights studio")    # ('the key light': that one, by name)
    assert a.lacking("Move the key light above the table.", "The key light is above the table.", ses, []) == [
        ("key is not above table (key at 1.28,-1.53,1.77; table's top at z=0.75)",
         "light area key --at 0,0,2.75 --aim table")]
    for req, colour in (("Add a cool light above the table.", "cool"), ("Add a yellow lamp over the table.", "yellow")):
        ses = session(c3d, f"new; add cube table 1.2,0.8,0.75; light point a --color {colour} --at 0,0,2.75 --aim table")
        assert a.lacking(req, req, ses, []) == [], req          # (light's own cool and yellow are the ones asked)


def test_review_f4_every_part_of_the_kind_named_is_the_place(c3d):
    """R5 qwen3:4b made the floor and the sphere twice: 'sphere' named two meshes, so AG2 fell back to the one object the
    request names (the floor): the camera was asked onto the floor, and a light beside the spheres counted as above
    it. Now each part of the kind named is the place (any one will do) and the line aims at the first."""
    a = A()
    lines = ["add plane floor --size 4", "add sphere ball --radius 0.3 --color red --onto floor", "add plane floor --size 4",
             "add sphere ball --radius 0.3 --color red --onto floor", "camera cam --at 0,0,4",
             "light spot key --color orange --at 0,0.5,0.5"]
    ses = session(c3d, "new")
    fake = Script(*[call("c3d", command=ln) for ln in lines], {"content": STAGE_SAID}, _typing(STAGE_SAID),
                  {"content": STAGE_SAID})
    run = a.run_agent(BENCH["stage"], ses, client=fake)
    assert _asked(fake) == [
        "Not done yet: cam is not 4 m in front of ball (cam at 0,0,4); key is not above ball (key at 0,0.5,0.5; ball's "
        "top at z=0.6). Call: camera cam --at 0,-4,0.3 --aim ball; light spot key --at 0,0,2.6 --aim ball."]
    assert run.lacks == []
    ses = session(c3d, "new; add sphere ball --radius 0.3 --color red; add sphere ball2 --radius 0.3 --color red --at "
                       "2,0,0; camera --at 2,-4,0.3 --aim ball2; light spot key --color warm --at 2,0,2.6 --aim ball2")
    assert a.lacking(BENCH["stage"], STAGE_SAID, ses, []) == []


def test_review_f5_f6_a_step_that_changed_nothing_keeps_its_own_words(c3d):
    """AG7's short result replaced the command's own words, and with them the reason and the line some commands give
    exactly when they change nothing (face's 'say where it faces now', ground's '--force'); its 'Not done yet' was
    worked out before the rest of the reply ran (it named a camera and a light the next two calls added), and a line
    of a multi-line call was named twice. Now the result is the command's own, then 'nothing in the scene changed';
    what the request lacks, after the whole reply, under its last such step."""
    a = A()
    for setup, req, line in (
            ("add cylinder statue 0.4 --height 1.5", "The statue faces the wrong way: turn it so it faces the camera.",
             "face statue auto"),
            ("add sphere body 1; add sphere head 0.5 --onto body", "Put the head on the floor.", "ground head")):
        fake = Script(call("c3d", command=line), {"content": "Done."})
        run = a.run_agent(req, session(c3d, "new; " + setup), client=fake)
        assert run.steps[0].idle and tool_texts(fake)[0].split("\nDone so far:")[0] == \
            run.steps[0].message.splitlines()[0] + "\nnothing in the scene changed", line
    ses = session(c3d, "new; add plane floor 4,4; add sphere product --radius 0.3 --color red --onto floor")
    fake = Script({"calls": [("c3d", {"command": "ground product"}),
                             ("light", {"kind": "spot", "name": "key", "color": "orange", "at": "0,0,2.6",
                                        "aim": "product"}),
                             ("camera", {"at": "0,-4,0.3", "aim": "product"})]}, {"content": "Done."})
    run = a.run_agent(BENCH["stage"], ses, client=fake)
    assert [s.idle for s in run.steps] == [True, False, False]
    assert not any("Not done yet" in t for t in tool_texts(fake))
    ses = session(c3d, "new; add cube box 1")
    fake = Script(call("c3d", command="move box 0,0,0; ground box; color box blue"), {"content": "Done."})
    run = a.run_agent("Paint the box red and put it on the floor.", ses, client=fake)
    text = tool_texts(fake)[0].split("\nDone so far:")[0]
    assert [s.idle for s in run.steps] == [True, True, False] and text.count("move box 0,0,0") == 1
    assert text.count("Not done yet") == 1 and text.split("\n")[3] == \
        "nothing in the scene changed. Not done yet: no object is red. Call: color box red."


def test_review_f7_close_wordings_of_a_kept_size(c3d):
    """AG5 read close variants of a kept size as a size request ("Keep the rifle's size", 'without changing its shape
    or size', 'its size should stay the same', 'half-turn' ...), and 'Make the two boxes the same size' as a kept one."""
    a = A()
    for r in ("Keep the rifle's size and export it.", "Rotate it without changing its shape or size.",
              "Rotate it, keeping its position and size.", "Paint it red; its size should stay the same.",
              "Paint it red; the size must not change.", "Leave its size as is and paint it red.",
              "Leave the size alone and paint it red.", "Don't change size, paint it red.",
              "Don't make it bigger or smaller, just paint it red.", "Keep it to scale.", "Rotate it and keep its height.",
              "It should stay the same size; make it red.",
              "Give the rifle a half-turn about the vertical axis and keep its size.", "Rotate it a half-rotation.",
              "Turn the rifle half way round.", "Spin it half around."):
        assert not a.asks_for_size(r), r
    for r in ("Make the two boxes the same size.", "Make all the posts the same height.", "Keep the height at 2 m.",
              "Make it the same height as the table.", "Turn it half a turn and make it 2 m long.",
              "Make it half as tall."):
        assert a.asks_for_size(r), r


def test_review_f8_size_thickness_keys_never_send_the_call_to_another_command(c3d):
    """AG6 took 'thick' out of a size call before the reroute looked at its keys: {'name': 'rail', 'thick': 0.04} read
    as 'duplicate --name rail --thick 0.04' ("unknown option --thick"). It stays size."""
    a = A()
    ses = session(c3d, "new; add cube rail 2.6,0.1,0.3")
    for args in ({"name": "rail", "thick": 0.04}, {"name": "rail", "thickness": 0.04}):
        lines, notes = a.call_to_lines("size", args, ses.scene)
        assert lines[0].split()[0] == "size" and not any(n.startswith("read as") for n in notes), args


def test_review_f9_upright_and_glow_show_for_every_word_of_their_shapes_and_text(c3d):
    """AG8 hid add's upright for a circle, a square or a rectangle (add reads them as a disc and a plane, which it stands
    up) and text's glow for text worded 'lettering', 'name', 'label', 'type that reads', 'the number 42'. The posts of
    'each 0.1 m square ... standing on the floor' still get no upright."""
    from chimera3d.scene import Scene
    a = A()
    for r in ("Add a circle 1 m across, standing upright and facing the front.",
              "Make a 1 m square standing upright facing the front, like a sign board.",
              "Add a rectangle 2 m wide standing upright as a backdrop.", "Add a disc 1 m across standing upright."):
        assert "upright" in tools_of(a.build_tools(r, Scene()))["add"]["parameters"]["properties"], r
    for r in (BENCH["fence"], BENCH["table"], "Make a fence of posts, each 0.1 m square, standing on the floor."):
        assert '"upright"' not in json.dumps(a.build_tools(r, Scene())), r
    for r in ("Spell HELLO in glowing pink 3D lettering.", "Make a glowing 3D name: Chimera.",
              "Make glowing neon 3D type that reads OPEN.", "Make a glowing label CHIMERA.",
              "Make the number 42 in glowing green."):
        assert "glow" in tools_of(a.build_tools(r))["text"]["parameters"]["properties"], r
    for r in ("Make a glowing ball.", "Make the crate glow pink but not the barrel."):
        assert "glow" not in tools_of(a.build_tools(r))["text"]["parameters"]["properties"], r


# ---- the last fixes before R6 (AH1-AH5): the stage camera, parts built wrong, the slab undone

def test_ah1_a_placed_camera_and_light_get_their_tools(c3d):
    """RS1: the stage's 16 tools held cammove (a beat-synced move) and lights (a rig that replaces every light), kept by
    the words 'camera' and 'light', and no camera tool: hydra:1.0 placed no camera. A camera the request places takes
    cammove's place (name, at, aim, lens) and a light it places lights' (with its aim), unless the request has their own
    words, read whole ('lit' was in 'split', 'little', 'quality')."""
    from chimera3d.scene import Scene
    a = A()
    for sc in (Scene(), session(c3d, "new; add plane floor 4; add sphere product --radius 0.3 --onto floor").scene):
        t = tools_of(a.build_tools(BENCH["stage"], sc))
        assert len(t) <= 16 and "cammove" not in t and "lights" not in t
        assert list(t["camera"]["parameters"]["properties"]) == ["name", "at", "aim", "lens"]
        assert list(t["light"]["parameters"]["properties"]) == ["kind", "name", "power", "color", "at", "aim"]
        texts = [t["camera"]["description"], t["light"]["parameters"]["properties"]["power"]["description"]] + \
            [p["description"] for p in t["camera"]["parameters"]["properties"].values()]
        assert not any(re.search(r"\d", x) for x in texts), texts          # (no numbers to copy)
    for r, keep in (("Add club lights and a slingshot camera move at 128 bpm for 8 bars.", ("lights", "cammove")),
                    ("Light the scene with the sunset light rig and render a preview picture.", ("lights",)),
                    ("Add a slow orbiting camera move that lasts 10 seconds.", ("cammove",)),
                    ("Add a fast camera move for a 140 bpm track, 16 bars.", ("cammove",)),
                    ("Fly the camera over the crates.", ("cammove",))):
        names = [x["function"]["name"] for x in a.build_tools(r, Scene())]
        assert all(k in names for k in keep) and "camera" not in names, r
    t = tools_of(a.build_tools("Add a camera 4 m in front of the ball looking at it.", Scene()))
    assert "camera" in t and "cammove" not in t
    t = tools_of(a.build_tools("Add a warm key light from the left.", Scene()))
    assert "light" in t and "lights" not in t and "aim" in t["light"]["parameters"]["properties"]
    for r in ("Split the rock in two.", "Make a little box.", "Improve the quality of the scan.", "Add a metal bar."):
        assert not a._core_words("lights", r) and not a._core_words("cammove", r), r
    for r in ("Add club lights.", "Make it well lit.", "Use studio lighting.", "Turn off the lights."):
        assert a._core_words("lights", r), r
    for r in ("Orbit the camera.", "8 bars at 120 bpm.", "Animate the camera around the car.", "A slow dolly in."):
        assert a._core_words("cammove", r), r


def test_ah1_tools_change_only_where_camera_and_light_words_are(c3d, monkeypatch):
    """Every request without a camera or a light it places gets the tools it got before (the old substring words, no
    placed tools, the light tool without its aim), in an empty scene and one with posts and a crate; the stage and the
    light and camera requests get camera or light in the place of cammove or lights."""
    import copy
    from chimera3d.scene import Scene
    a = A()
    scenes = (Scene(), session(c3d, "new; add cube post 0.1,0.1,1; array post 6 0.5,0,0; add cube crate 1 --at "
                                    "3,3,0").scene)
    reqs = list(dict.fromkeys(PLAIN + list(BENCH.values()) + [
        "Split the rock in two.", "Make a little box.", "Improve the quality of the rock.", "Make the lights warmer.",
        "Add club lights and a slingshot camera move at 128 bpm for 8 bars.", "Render the box from a low camera angle.",
        "Turn the car so it faces the camera.", "Light the scene with the sunset light rig."]))
    now = {(i, r): json.dumps(a.build_tools(r, sc)) for i, sc in enumerate(scenes) for r in reqs}
    monkeypatch.setattr(a, "CORE_RE", {})
    monkeypatch.setitem(a.CORE_WORDS, "lights", ("light", "rig", "club", "studio", "sunset", "lit"))
    monkeypatch.setitem(a.CORE_WORDS, "cammove", ("camera", "orbit", "bpm", "bar", "beat", "fly", "dolly"))
    monkeypatch.setattr(a, "PLACED", {})
    monkeypatch.setattr(a, "SWAP_ARGS", {k: v for k, v in a.SWAP_ARGS.items() if k != "light"})
    monkeypatch.setattr(a, "ARG_HELP", {k: v for k, v in copy.copy(a.ARG_HELP).items()
                                        if k not in (("light", "power"), ("camera", "aim"), ("camera", "lens"))})
    placed = ("Add a camera 4 m in front of the ball.", "Add a warm key light from the left.",
              "Hang the lamp under the shelf.", "Add a warm light over the crates.",
              "Put a spotlight over the pillars.", BENCH["stage"])
    same = 0
    for (i, r), tools in now.items():
        if r in placed:
            assert tools != json.dumps(a.build_tools(r, scenes[i])), r
        else:
            assert tools == json.dumps(a.build_tools(r, scenes[i])), r
            same += 1
    assert same >= 2 * 60


def test_ah1_an_answer_that_says_a_part_is_not_done_is_asked_once(c3d):
    """RS1: hydra:1.0 was asked for the camera ('Not done yet: the scene has no camera. Call: camera ...'), then
    answered 'Add a camera 4 m in front of the sphere ... (Camera not added yet.)', and the loop took that. An answer
    that says a part is not done gets what lacking() lists again, or one short nudge when it lists nothing; once a
    run."""
    a = A()
    said = ("Add a camera 4 m in front of the sphere (the front is -Y) looking at it. (Camera not added yet.)\n\n(No "
            "further tools called; answer will be given after camera is added.)")
    setup = "new; add plane floor 4; add sphere product --radius 0.3 --color red --onto floor; light spot main " \
            "--color orange --at 0,0,4 --aim product"
    ask = "Not done yet: the scene has no camera. Call: camera --at 0,-4,0.3 --aim product."
    fake = Script(call("c3d", command="ground product"), {"content": STAGE_SAID}, {"content": said}, {"content": said})
    run = a.run_agent(BENCH["stage"], session(c3d, setup), client=fake)
    users = [m["content"] for m in fake.bodies[-1]["messages"] if m["role"] == "user"][1:]
    # (since RT2: asked once, the answer still names the camera, so the loop runs its line itself)
    assert users == [ask] and run.stop == "answered" and len(fake.bodies) == 3 and run.answer.startswith("Add a")
    assert run.answer.endswith("Also done for the request: camera --at 0,-4,0.3 --aim product.") and run.steps[-1].auto
    ses = session(c3d, setup)
    fake = Script(call("c3d", command="ground product"), {"content": STAGE_SAID},
                  call("c3d", command="camera --at 0,-4,0.3 --aim product"), {"content": said}, {"content": said})
    run = a.run_agent(BENCH["stage"], ses, client=fake)
    users = [m["content"] for m in fake.bodies[-1]["messages"] if m["role"] == "user"][1:]
    assert users == [ask, a.UNDONE_HINT] and run.stop == "answered" and not run.lacks
    for text in ("Camera not added yet.", said, "The sphere still needs a red colour.", "TODO: the light.",
                 "Remaining: the camera.", "It is not done yet.", "I will add the camera next."):
        assert a.says_undone(text), text
    for text in ("The table is built.", "If you want, I will add a floor.", "Done. Let me know if you want more.",
                 "I kept the remaining triangles.", "The crate was not moved.", "Would you like me to add a light?",
                 "Done so far: add cube box 1. Request: Add a box. If all of it is done, answer now in one sentence; "
                 "call a tool only for a part not done yet."):
        assert not a.says_undone(text), text


def test_ah2_a_resize_that_breaks_a_named_size_is_refused_with_the_line_meant(c3d):
    """RS2: qwen3.5:2b's 'fit table-top 0.75 height' (it meant the upper surface at 0.75 m) made the 1.2 x 0.8 x 0.05 m
    top 18 x 12 x 0.75 m. In a build, a fit, scale or size that takes a part off a side the request names for it is not
    run, and the refusal gives the line the request means: the move to that height (onto the legs once they stand
    right), or the size line with its named sides; each such line once uncounted (a model shaping a part by steps)."""
    a = A()
    legs = "; ".join(f"add cube leg-{i} 0.05,0.05,0.75 --at {at}" for i, at in
                     enumerate(("0,0,0", "1.2,0,0", "1.2,0.8,0", "0,0.8,0"), 1))
    ses = session(c3d, "new; add cube table-top 1.2,0.8,0.05; " + legs)
    fake = Script(call("fit", obj="table-top", size=0.75, axis="height"), call("fit", obj="table-top", size=0.75,
                                                                                axis="height"), {"content": "ok"})
    run = a.run_agent(BENCH["table"], ses, client=fake)
    no = ("not run: fit would make table-top 18x12x0.75 m, and the request's top is 1.2x0.8x0.05 m, as table-top is "
          "now. Its upper surface 0.75 m above the floor: move table-top --to 0.6,0.4,0.725")
    assert tool_texts(fake)[0].startswith(no) and run.steps[0].message == "(not run) " + no.split(": ", 1)[1]
    # (since S10: sent again after the refusal, the line the refusal offered runs in its place, with a note)
    assert run.steps[1].line == "move table-top --to 0.6,0.4,0.725" and run.steps[1].ok and \
        "read as move table-top --to 0.6,0.4,0.725: sent again after its refusal" in tool_texts(fake)[1]
    assert abs(float(size_of(ses, "table-top")[2][2]) - 0.75) < 1e-6 and \
        abs(float(size_of(ses, "table-top")[0][0]) - 1.2) < 1e-6
    # the legs where the request puts them: the line is the move onto them
    good = "; ".join(f"add cube leg{i} 0.05,0.05,0.7 --at {x},{y},0" for i, (x, y) in
                     enumerate(((0.575, 0.375), (-0.575, 0.375), (0.575, -0.375), (-0.575, -0.375)), 1))
    ses = session(c3d, "new; add cube top 1.2,0.8,0.05; " + good)
    assert a.named_size_gate("fit top 0.75 height", ses, BENCH["table"]).endswith(": move top --onto leg1..leg4")
    ses.run_line("move top --onto leg1..leg4")
    assert _table_ok(ses.scene)
    # a part not at its named sides yet: the size line; a sphere: its radius; a line that keeps them runs
    ses = session(c3d, "new; add cube post1 0.1")
    assert a.named_size_gate("fit post1 1 height", ses, BENCH["fence"]) == \
        "not run: fit would make post1 1x1x1 m, and the request's posts are 0.1x0.1x1 m: size post1 0.1,0.1,1"
    assert a.named_size_gate("size post1 0.1,0.1,1", ses, BENCH["fence"]) is None
    assert a.named_size_gate("fit rail 2.6 longest", session(c3d, "new; add cube rail 0.1"), BENCH["fence"]) == \
        "not run: fit would make rail 2.6x2.6x2.6 m, and the request's rail is 0.1 m square: size rail 2.6,0.1,0.1"
    assert a.named_size_gate("scale rail 26,1,1", session(c3d, "new; add cube rail 0.1"), BENCH["fence"]) is None
    ses = session(c3d, "new; add sphere snowman_bottom 1; add sphere snowman_middle 0.7; add sphere snowman_top 0.5")
    assert "the request's bottom sphere has radius 0.5 m, as snowman_bottom is now" in \
        a.named_size_gate("fit snowman_bottom 0.5", ses, BENCH["snowman"])
    assert a.named_size_gate("fit leg-1 0.7 height", session(c3d, "new; " + legs), BENCH["table"]) is None
    # never outside a build, nor for a part whose size the request does not name
    ses = session(c3d, "new; add cube table-top 1.2,0.8,0.05")
    fake = Script(call("fit", obj="table-top", size=2, axis="longest"), {"content": "ok"})
    run = a.run_agent("Make the table top 2 m long.", ses, client=fake)
    assert run.steps[0].ok and not run.steps[0].message.startswith("(not run)")
    assert a.named_size_gate("fit nose 0.5", session(c3d, "new; add cone nose 0.2"), BENCH["snowman"]) is None


def test_ah3_parts_off_their_named_size_or_colour_get_one_fact(c3d):
    """RS3: qwen3.5:2b made the fence's posts 0.1 m cubes one by one, the snowman's spheres red for 'three white
    spheres', the table's legs 0.75 m tall for 'from the floor up to the top' (0.7 m). After the reply that made or
    changed such a part, one short fact with the line that fixes it, for the group of that kind that is off (the group
    word --onto reads, which size, color ... take once the command batch's groups are merged: their text pinned here,
    the per-part lines it stands for run); never a part the request names no size or colour for, nor one a later call
    of the same reply finishes, nor the same fact twice."""
    a = A()
    fake = Script(*[call("c3d", command=f"add cube post{i + 1} 0.1 --at {i * 0.5:g},0,0") for i in range(6)],
                  call("c3d", command="add cube rail 0.1 --onto post1..post6"), {"content": "ok"})
    a.run_agent(BENCH["fence"], session(c3d, "new"), client=fake)
    notes = [t.split("\nnote: ")[1].split("\n")[0] if "\nnote: " in t else "" for t in tool_texts(fake)]
    assert notes[0] == "post1 is 0.1 m tall now; the request's posts are 1 m tall: size post1 0.1,0.1,1"
    assert notes[1] == ("post1 and post2 are 0.1 m tall now; the request's posts are 1 m tall: size post1..post2 "
                        "0.1,0.1,1")
    assert notes[5] == "post1..post6 are 0.1 m tall now; the request's posts are 1 m tall: size post1..post6 0.1,0.1,1"
    assert notes[6] == ""                           # (the rail on them: the posts' same fact again is never said)
    ses = session(c3d, "new; " + "; ".join(f"add cube post{i + 1} 0.1 --at {i * 0.5:g},0,0" for i in range(6)))
    for i in range(6):                              # (what 'size post1..post6 0.1,0.1,1' does once size takes groups)
        ses.run_line(f"size post{i + 1} 0.1,0.1,1")
    assert all(abs(float(v) - w) < 1e-6 for i in range(6) for v, w in zip(size_of(ses, f"post{i + 1}")[0], (.1, .1, 1)))
    ses.run_line("add cube rail 0.1 --onto post1..post6")
    assert a.built_wrong(BENCH["fence"], ses, ["rail"]) == [            # (the request gives the rail no length: F6)
        ("rail is 0.1 m long now; the request's rail runs from the first post to the last", "size rail 2.6,0.1,0.1")]
    ses.run_line("size rail 2.6,0.1,0.1")
    assert _fence_ok(ses.scene) and a.built_wrong(BENCH["fence"], ses, ["rail"]) == []
    # the snowman's spheres red, then the per-part lines the group line stands for
    fake = Script(*[call("c3d", command=f"add sphere snowman_{n} {d} --color ff0000") for n, d in
                    (("bottom", 1), ("middle", 0.7), ("top", 0.5))],
                  call("c3d", command="add cone snowman_nose 0.25 --color ff8800 --at 2,0,0"), {"content": "ok"})
    ses = session(c3d, "new")
    a.run_agent(BENCH["snowman"], ses, client=fake)
    notes = [t.split("\nnote: ")[1].split("\n")[0] if "\nnote: " in t else "" for t in tool_texts(fake)]
    assert notes == ["the request's spheres are white, and snowman_bottom is not: color snowman_bottom white",
                     "the request's spheres are white, and snowman_bottom and snowman_middle are not: color "
                     "snowman_bottom..snowman_middle white",
                     "the request's spheres are white, and snowman_bottom..snowman_top are not: color "
                     "snowman_bottom..snowman_top white", ""]
    stack = ("the request stacks the spheres bottom up, and snowman_middle is not on snowman_bottom",
             "move snowman_middle --onto snowman_bottom; move snowman_top --onto snowman_middle")      # (since RT4)
    assert a.lacking(BENCH["snowman"], "The snowman is built.", ses, build=True) == [
        ("the request's spheres are white, and snowman_bottom..snowman_top are not",
         "color snowman_bottom..snowman_top white"), stack]
    for n in ("bottom", "middle", "top"):
        ses.run_line(f"color snowman_{n} white")
    assert a.lacking(BENCH["snowman"], "The snowman is built.", ses, build=True) == [stack]
    # R5 hydra:1.0's snowman: the bottom sphere 0.5 m across for a radius of 0.5 m; the line runs as written
    ses = session(c3d, "new; add sphere snowman_bottom 0.5; add sphere snowman_middle --radius 0.35 --onto "
                       "snowman_bottom; add sphere snowman_top --radius 0.25 --onto snowman_middle")
    got = a.built_wrong(BENCH["snowman"], ses, ["snowman_top"])
    assert got == [("snowman_bottom is 0.5 m across now; the request's bottom sphere has radius 0.5 m",
                    "size snowman_bottom radius 0.5")]
    ses.run_line(got[0][1])
    assert a.built_wrong(BENCH["snowman"], ses, ["snowman_bottom"]) == []
    # a colour said for a part not made yet is never asked of another part (R5 qwen3:4b: 'color body orange')
    ses = session(c3d, "new; add sphere body --radius 0.5 --color white")
    assert a.lacking(BENCH["snowman"], "The snowman has an orange nose.", ses, ["body"], build=True) == []
    # spheres made top first, of the sizes asked, are not off; a part with no named size or colour never is
    ses = session(c3d, "new; add sphere head 0.5; add sphere body 0.7; add sphere base 1; add cone nose 1 --color "
                       "orange")
    assert a.built_wrong(BENCH["snowman"], ses, ["head", "body", "base", "nose"]) == []
    for r in ("Make a table with four legs.", BENCH["ring"], BENCH["text"], "Make a row of five posts 2 m apart."):
        assert a.parts_named(r) == [], r
    # the table's legs one by one, and a call later in the same reply that finishes the part: no fact
    fake = Script(call("c3d", command="add cube leg-1 0.05,0.05,0.75"), {"calls": [
        ("c3d", {"command": "add cube leg-2 0.05,0.05,0.75 --at 1,0,0"}),
        ("c3d", {"command": "size leg-2 0.05,0.05,0.7"})]}, {"content": "ok"})
    a.run_agent(BENCH["table"], session(c3d, "new"), client=fake)
    tool = tool_texts(fake)
    assert "note: leg-1 is 0.75 m tall now; the request's legs are 0.7 m tall: size leg-1 0.05,0.05,0.7" in tool[0]
    assert "\nnote: " not in tool[1] + tool[2]    # (leg-2 sized right by the reply's next call; leg-1 not touched)


def test_ah4_a_slab_topped_at_the_floor_is_the_floor(c3d):
    """F2: size's slab line for a floor plane under a ball ('delete floor; add cube floor 4,4,0.1 --at 0,0,-0.1') drew
    the fact '... to stand it on the floor: ground floor' and the ask 'Call: ground floor.', which raised the slab 0.1 m
    into the ball. A part whose top is at the floor that is a wide, flat slab or has parts resting on its top is the
    floor itself; a part sunk under the floor otherwise still gets its line."""
    a = A()
    lines = ["add plane floor 4", "add sphere product 0.6 --onto floor --color red", "size floor 4,4,0.1",
             "delete floor", "add cube floor 4,4,0.1 --at 0,0,-0.1", "camera --at 0,-4,0.3 --aim product",
             "light point key --color warm --at 0,0,2.6 --aim product"]
    ses = session(c3d, "new")
    fake = Script(*[call("c3d", command=ln) for ln in lines], {"content": STAGE_SAID})
    run = a.run_agent(BENCH["stage"], ses, client=fake)
    assert not any("ground floor" in t for t in tool_texts(fake)) and _asked(fake) == [] and not run.lacks
    assert abs(float(size_of(ses, "product")[1][2])) < 1e-6 and abs(float(size_of(ses, "floor")[2][2])) < 1e-6
    ses = session(c3d, "new; add cube base 1,1,0.5 --at 0,0,-0.5; add sphere ball 0.4 --onto base")
    assert a._floor_itself(ses, "base")
    ses = session(c3d, "new; add cube box 1 --at 0,0,-0.3")
    assert not a._floor_itself(ses, "box") and \
        a.lacking("Put the box on the floor.", "The box is on the floor.", ses, ["box"]) == [
            ("box's bottom is 0.30 m under the floor (z=0)", "ground box")]


def test_ah5_glow_words_read_as_words_reads_them_and_size_round_keys(c3d):
    """The command side reads "don't forget to make it glow" as a glow and 'non-glowing' as none (words.glow_off_says);
    the agent's own _FORGET_RE and 'non-' check repeated that and are gone, with the same answers (a glow word words
    does not read keeps the agent's 'non-'). size tool keys radius and diameter reach size's --radius and --diameter."""
    a = A()
    assert not hasattr(a, "_FORGET_RE")
    for r, glows in (("Don't forget to make it glow.", True), ("Do not forget to make it glow.", True),
                     ("Never forget to make it glow.", True), ("Make it non-glowing red.", False),
                     ("a non glowing sign", False), ("Make the sign nonglowing.", False),
                     ("Make it non-fluorescent green.", False), ("Make it not only pink but glowing.", True),
                     ("Do not forget to not make it glow.", False), ("Make it no-glow pink.", False),
                     ("Make the letters glow; do not forget the pink.", True)):
        assert a.glow_words(r) is glows, r
    ses = session(c3d, "new; add sphere ball 1")
    for args, want, side in (({"obj": "ball", "radius": 0.3}, "size ball --radius 0.3", 0.6),
                             ({"obj": "ball", "diameter": 1.2}, "size ball --diameter 1.2", 1.2)):
        lines, notes = a.call_to_lines("size", args, ses.scene)
        assert lines == [want] and not notes, args
        ses.run_line(lines[0])
        assert [round(float(v), 3) for v in size_of(ses, "ball")[0]] == [side] * 3, args


# ---- the review of that pass (F1-F8): parts the scene had, not-done answers, the rail 'from the first post to the last'

def test_ah_review_f1_parts_told_by_their_shape_are_the_ones_the_run_made(c3d):
    """F1: AH3's facts and asks counted every mesh of the shape a request names as one of its parts, the ones the scene
    had too: 'Put a blue box on the crate.' asked 'color crate blue', a white moon got the red ball's colour, and a
    sphere the scene had kept the one the run made from its radius fact. A part told by its shape is one this run made
    (its steps' Step.made); one told by its name (post1, table-top) is as before."""
    a = A()
    for setup, req, line, said in (
            ("add ico rock 1", "Add a red sphere on top of the rock.", "add sphere ball 0.4 --color red --onto rock",
             "The red sphere is on top of the rock."),
            ("add cube crate 1", "Put a blue box on the crate.", "add cube box 0.3 --color blue --onto crate",
             "The blue box is on the crate."),
            ("add cube crate 1; add cube crate2 1 --at 2,0,0", "Add a green cube between the crates.",
             "add cube block 0.3 --color green --at 1,0,0", "A green cube is between the crates."),
            ("add sphere moon 1 --color white --at 3,0,0", "Make a red ball 0.5 m across on the floor.",
             "add sphere ball 0.5 --color red", "The red ball is on the floor.")):
        ses = session(c3d, "new; " + setup)
        fake = Script(call("c3d", command=line), {"content": said}, {"content": "Done."})
        run = a.run_agent(req, ses, client=fake)
        assert "the request's" not in "".join(tool_texts(fake)), req
        assert _asked(fake) == [] and run.lacks == [] and run.answer == said, req
    # a sphere the scene had, moved: none of the sphere's facts; the one the run makes gets its radius
    req = "Add a red sphere with a radius of 0.3 m on the floor."
    fact = "ball is 0.3 m across now; the request's sphere has radius 0.3 m"
    ses = session(c3d, "new; add sphere moon 1 --at 3,0,0")
    fake = Script(call("c3d", command="move moon 0,1,0"), call("c3d", command="add sphere ball 0.3 --color red"),
                  {"content": "The red sphere is on the floor."}, {"content": "Done."})
    run = a.run_agent(req, ses, client=fake)
    tool = tool_texts(fake)
    assert "\nnote: " not in tool[0] and f"\nnote: {fact}: size ball radius 0.3" in tool[1]
    assert _asked(fake) == [f"Not done yet: {fact}. Call: size ball radius 0.3."]
    ses.run_line("size ball radius 0.3")
    made = a._run_made(run.steps)
    assert a.named_size_gate("fit moon 0.6", ses, req, made) is None and a.named_size_gate("fit ball 2", ses, req, made) \
        == "not run: fit would make ball 2x2x2 m, and the request's sphere has radius 0.3 m, as ball is now."


def test_ah_review_f2_close_variants_of_a_not_done_answer_are_read(c3d):
    """F2: says_undone missed close variants of hydra:1.0's '(Camera not added yet.)': 'Next, I will add the camera' (the
    plan words took its 'I'), contractions ("hasn't been added yet", "I haven't added the camera yet") and a curly
    apostrophe ('I’ll add the camera next'); each was taken as the answer with the camera missing."""
    a = A()
    for t in ("Next, I will add the camera.", "First, I'll add the camera in front of the sphere.",
              "Next I'll add the camera.", "The camera hasn't been added yet.", "I haven't added the camera yet.",
              "The camera isn't placed yet.", "The camera isn't done yet.", "I\u2019ll add the camera next.",
              "The camera hasn\u2019t been added yet.", "The camera remains to be added.",
              "I'm going to add the camera."):
        assert a.says_undone(t), t
    setup = ("new; add plane floor 4; add sphere product --radius 0.3 --color red --onto floor; light spot main --color "
             "orange --at 0,0,4 --aim product")
    ask = "Not done yet: the scene has no camera. Call: camera --at 0,-4,0.3 --aim product."
    for said in ("The floor, the sphere and the light are done. Next, I will add the camera 4 m in front of the sphere.",
                 "The floor, the sphere and the light are done; the camera hasn't been added yet.",
                 "The floor, the sphere and the light are done. I haven\u2019t added the camera yet."):
        ses = session(c3d, setup)
        fake = Script(call("c3d", command="ground product"), {"content": STAGE_SAID}, {"content": said},
                      _typing("The camera is added."), _typing("The camera is added."))
        run = a.run_agent(BENCH["stage"], ses, client=fake)
        # (since RT2: asked once, and an answer that still names the camera gets its line run by the loop)
        assert _asked(fake) == [ask] and run.answer == \
            f"{said} Also done for the request: camera --at 0,-4,0.3 --aim product.", said
        assert any(o.kind == "camera" for o in ses.scene.objects.values()) and not run.lacks, said


def test_ah_review_f3_a_part_whose_size_is_named_gets_no_other_size_note(c3d):
    """F3: on the stage from an empty scene, after the right 'fit product 0.6' the older size note read the floor's '4 m
    wide' as the sphere's ('a small product stage') and offered 'fit product 4 width', which AH2's gate then refused:
    the loop contradicted itself. In a build, a part of a kind whose size the request names (parts_named) gets
    built_wrong's fact only; the floor keeps size's own note."""
    a = A()
    ses = session(c3d, "new")
    fake = Script(call("c3d", command="add plane floor 4"),
                  call("c3d", command="add sphere product 0.3 --onto floor --color red"),
                  call("c3d", command="fit product 0.6"), call("c3d", command="fit floor 3"), {"content": "Done."})
    a.run_agent(BENCH["stage"], ses, client=fake)
    tool = tool_texts(fake)
    assert "\nnote: product is 0.3 m across now; the request's sphere has radius 0.3 m: size product radius 0.3" in \
        tool[1]
    assert "\nnote: " not in tool[2] and "fit product 4" not in "".join(tool)
    assert "\nnote: floor is 3.00 m wide now" in tool[3]


def test_ah_review_f4_the_holders_sizes_are_read_from_their_own_words(c3d):
    """F4: _held_size read the rail's '0.05 m square' as the posts' own when the rail came in with 'the' or after other
    words ('and the rail, 0.05 m square', 'then lay the rail, ...'), and a square anywhere before the posts' own wide:
    a post made as asked got a fact to shrink it, the request's own size was refused and the rail was never offered."""
    a = A()
    req = ("Make a fence: six posts, 1 m tall and 0.2 m wide, and the rail, 0.05 m square, running along the tops of the "
           "posts.")
    for r, held in ((req, (0.2, None, 1.0)),
                    ("Make a fence: six posts 1 m tall in a row along x, 0.5 m apart, then lay the rail, 0.05 m square, "
                     "along the tops of the posts.", (None, None, 1.0)),
                    (BENCH["fence"], (0.1, 0.1, 1.0)), (BENCH["table"], (0.05, 0.05, 0.7)),
                    ("Build a table: four legs, each 0.05 m square, and a top 1.2 m long, 0.8 m deep and 0.05 m thick, "
                     "whose upper surface is 0.75 m above the floor.", (0.05, 0.05, None))):
        assert a.on_several(r).held == held, r
    ses = session(c3d, "new")
    fake = Script(call("c3d", command="add cube post 0.2,0.2,1"), call("c3d", command="array post 6 0.5,0,0"),
                  {"content": "ok"})
    a.run_agent(req, ses, client=fake)
    tool = tool_texts(fake)
    assert "the request's posts" not in "".join(tool)
    assert "\nnote: the rail goes on top of post..post_6 (6 objects, x -0.1..2.6, 2.7 m long): add cube rail " \
           "2.7,0.05,0.05 --onto post..post_6" in tool[1]
    assert a.named_size_gate("size post 0.2,0.2,1", session(c3d, "new; add cube post 0.05,0.05,1"), req) is None


def test_ah_review_f5_a_finished_answer_that_negates_the_undone_words_is_taken(c3d):
    """F5: the not-done reading fired on finished answers that negate its words ('There are no remaining steps.',
    'Remaining: none.'), and, its words sitting in _PLAN_RE, the plan check answered them with 'Do it now' after a step
    that did not run. The plan check reads plan words only, as before; says_undone drops a negated reading."""
    a = A()
    for t in ("There are no remaining steps.", "The red cube is added; nothing still needs to be done.",
              "Remaining: none.", "No work is remaining.", "The cube is red; nothing is still missing.",
              "I could not complete it: the cube was already red.", "I can't finish it: the box is red already.",
              "I have not done anything else.", "I will add nothing else.", "TODO: none.", "Remaining steps: 0."):
        assert not a.says_undone(t), t
    for said in ("Done: the red cube is added. There are no remaining steps.", "Added the red 1 m cube. Remaining: none."):
        fake = Script(call("c3d", command="add cube box 1 --color red"), {"content": said}, {"content": "Done."})
        run = a.run_agent("Add a red cube 1 m wide.", session(c3d, "new"), client=fake)
        assert run.answer == said and run.turns == 2, said
    for said in ("The cube is red now. There are no remaining steps.", "The cube is red; nothing is still missing.",
                 "I could not complete it: the cube was already red."):
        fake = Script(call("c3d", command="color box red"), call("c3d", command="normals box flip"), {"content": said},
                      {"content": "Done."})
        run = a.run_agent("Paint the box red.", session(c3d, "new; add cube box 1"), client=fake)
        assert run.steps[1].message.startswith("(not run)") and run.answer == said and run.turns == 3, said
    fake = Script({"content": "I\u2019ll add a red cube."}, call("c3d", command="add cube box 1 --color red"),
                  {"content": "Done."})
    run = a.run_agent("Add a red cube 1 m wide.", session(c3d, "new"), client=fake)      # (a plan: still its hint)
    assert fake.bodies[1]["messages"][-1]["content"] == a.PLAN_HINT and run.answer == "Done."


def test_ah_review_f6_a_rail_from_the_first_post_to_the_last_is_any_run_that_reaches_them(c3d):
    """F6: with no length given ('from the first post to the last') the rail's named length was the posts' outer span
    (2.6 m): a rail from the first post's centre to the last's (2.5 m), which several_line and the bench take as done,
    got a fact, an ask and a lacks item, 'the request's rail is 2.6 m long', a number the request never gives. Any run
    from centre to centre up to their span is the request's; a shorter one is told in its words."""
    a = A()
    lines = ["add cube post 0.1,0.1,1", "array post 6 0.5,0,0", "add cube rail 2.5,0.1,0.1 --onto post..post_6"]
    ses = session(c3d, "new")
    fake = Script(*[call("c3d", command=x) for x in lines], {"content": "The fence is built: six posts and a rail."},
                  {"content": "Done."})
    run = a.run_agent(BENCH["fence"], ses, client=fake)
    assert _fence_ok(ses.scene) and _asked(fake) == [] and not run.lacks
    assert "the request's rail" not in "".join(tool_texts(fake))
    no = "not run: scale would make rail 1.25x0.1x0.1 m, and the request's rail is 0.1 m square and runs from the " \
         "first post to the last, as rail is now."
    assert a.named_size_gate("scale rail 0.5,1,1", ses, BENCH["fence"]) == no
    ses.run_line("size rail 2.6,0.1,0.1")
    assert a.named_size_gate("size rail 2.5,0.1,0.1", ses, BENCH["fence"]) is None      # (both reach them)
    ses.run_line("size rail 1,0.1,0.1")
    assert a.built_wrong(BENCH["fence"], ses, ["rail"]) == [
        ("rail is 1 m long now; the request's rail runs from the first post to the last", "size rail 2.6,0.1,0.1")]
    ses.run_line("size rail 2.5,0.3,0.3")
    assert a.built_wrong(BENCH["fence"], ses, ["rail"]) == [
        ("rail is 0.3 m deep and 0.3 m tall now; the request's rail is 0.1 m deep and 0.1 m tall",
         "size rail 2.6,0.1,0.1")]
    req = BENCH["fence"].replace("one rail, 0.1 m square,", "one rail, 2.6 m long and 0.1 m square,")
    ses.run_line("size rail 2.5,0.1,0.1")                       # (a length the request gives is its number)
    assert a.built_wrong(req, ses, ["rail"]) == [
        ("rail is 2.5 m long now; the request's rail is 2.6 m long", "size rail 2.6,0.1,0.1")]


def test_ah_review_f7_pan_and_move_are_a_camera_move_only_with_the_camera(c3d):
    """F7: AH1's camera-move words read a bare 'pan' (a frying pan) and 'move the camera' as a camera move: a camera
    placed in front of a pan kept cammove, got no camera tool, and lacking() skipped its camera check (70cff60 asked)."""
    a = A()
    from chimera3d.scene import Scene
    for r in ("Add a camera 4 m in front of the frying pan, looking at it.",
              "Add a camera 2 m above the pan and move the camera closer to it."):
        names = [t["function"]["name"] for t in a.build_tools(r, Scene())]
        assert "camera" in names and "cammove" not in names and not a._core_words("cammove", r), r
    for r in ("Pan the camera across the room.", "Add a slow camera pan over the city.", "Move the camera around the car.",
              "A panning shot of the street.", "Animate the camera.", "Add a fast camera move at 128 bpm."):
        assert a._core_words("cammove", r), r
    ses = session(c3d, "new; add disc pan 0.3; add sphere ball 0.5 --at 2,0,0")
    fake = Script(call("c3d", command="color pan black"), {"content": "I added a camera 4 m in front of it."},
                  {"content": "Done."})
    a.run_agent("Add a camera 4 m in front of the frying pan, looking at it.", ses, client=fake)
    assert _asked(fake) == ["Not done yet: the scene has no camera. Call: camera --at 0,-4,0 --aim pan."]


def test_ah_review_f8_a_colour_goes_to_the_part_made_under_its_word(c3d):
    """F8: _part_for's early None (the kind named not made yet, every mesh made by add) also dropped a part the model
    made as another shape under the request's word: 'Make a red ball 1 m across.' with 'add cube ball 1' was asked
    'color ball red' on 70cff60 and nothing after. A mesh named by the part's word is that part; never another one."""
    a = A()
    ses = session(c3d, "new; add cube ball 1")
    assert a.lacking("Make a red ball 1 m across.", "The red ball is made.", ses, ["ball"], build=True) == [
        ("no object is red", "color ball red")]
    ses = session(c3d, "new; add sphere body --radius 0.5 --color white")       # (R5 qwen3:4b: never 'color body orange')
    assert a.lacking(BENCH["snowman"], "The snowman has an orange nose.", ses, ["body"], build=True) == []
    ses = session(c3d, "new; add cube box 1")
    assert a.lacking("Put an orange cone on the box.", "The orange cone is on the box.", ses, ["box"], build=True) == []
    ses = session(c3d, "new; add cube crate 1 --color red")     # (any mesh the request names: 70cff60 asked this)
    assert a.lacking("Make the crate red and add a blue cone.", "The crate is red and the blue cone is added.", ses,
                     ["crate"], build=True) == []


# ---- real runs on snapshot 7 (RT1-RT4): an empty reply, an answer that only describes what lacks, parts placed wrong

def _users(fake):
    """The loop's own messages to the model in the last body sent (asks and hints)."""
    return [m["content"] for m in fake.bodies[-1]["messages"] if m["role"] == "user"][1:]


STAGE_HYDRA = ["add plane floor 4,4,0.001 --at 0,0,0 --color gray",
               "add sphere product 0.6 --color red --onto floor",
               "light spot main --power 1000 --color orange --at 0,0,4 --aim 0,0,0"]


def test_rt1_an_empty_reply_is_no_answer(c3d):
    """RT1: qwen3.5:2b's table and snowman ended 'answered (empty reply)' with the build half done (eval_count 0, so no
    lost-call nudge). Once, an empty reply hears what the request still lacks with its lines (the request's words as the
    answer, as an idle step reads it), else BLANK_HINT; a second empty reply ends the run as before."""
    a = A()
    fake = Script(*[call("c3d", command=x) for x in STAGE_HYDRA[:2]], {"content": "", "eval_count": 0},
                  call("c3d", command="camera --at 0,-4,0.3 --aim product"), {"content": "", "eval_count": 0},
                  {"content": "", "eval_count": 0})
    ses = session(c3d, "new")
    run = a.run_agent(BENCH["stage"], ses, client=fake)
    assert _users(fake) == ["Not done yet: the scene has no camera; the scene has no light. Call: camera --at "
                            "0,-4,0.3 --aim product; light point key --color warm --at 0,0,2.6 --aim product."]
    assert run.stop == "answered (empty reply)" and len(fake.bodies) == 5      # (the second empty reply: as before)
    assert any(o.kind == "camera" for o in ses.scene.objects.values())
    # nothing left to name: the nudge, and the answer after it is taken
    fake = Script(call("c3d", command="add cube box 1"), {"content": "", "eval_count": 0}, {"content": "A 1 m box."})
    run = a.run_agent("Add a 1 m box.", session(c3d, "new"), client=fake)
    assert _users(fake) == [a.BLANK_HINT] and run.stop == "answered" and run.answer == "A 1 m box."
    # an empty first reply too (nothing ran yet)
    fake = Script({"content": "", "eval_count": 0}, call("c3d", command="add cube box 1"), {"content": "Done."})
    ses = session(c3d, "new")
    run = a.run_agent("Add a 1 m box.", ses, client=fake)
    assert _users(fake) == [a.BLANK_HINT] and run.stop == "answered" and "box" in ses.scene.objects


def test_rt2_an_answer_that_still_names_what_lacks_after_the_ask_gets_it_run(c3d):
    """RT2: hydra:1.0's stage placed the floor, the sphere and a light, was asked for the camera ('Not done yet: the
    scene has no camera. Call: camera ...'), and answered 'Add a camera at (0,-4,0.3) looking at the product (0,0,0).
    Use the c3d tool for this.': taken, no camera. As for a file the request names, the loop now runs the line itself
    (auto, '(run for the request)') and the answer says so; an answer that no longer names it is taken, and run.lacks
    keeps it."""
    a = A()
    said = "Add a camera at (0,-4,0.3) looking at the product (0,0,0). Use the c3d tool for this."
    fake = Script(*[call("c3d", command=x) for x in STAGE_HYDRA],
                  {"content": "The stage has a floor, a red sphere, a warm light and a camera."}, {"content": said})
    ses = session(c3d, "new")
    run = a.run_agent(BENCH["stage"], ses, client=fake)
    assert _asked(fake) == ["Not done yet: the scene has no camera. Call: camera --at 0,-4,0.3 --aim product."]
    assert run.stop == "answered" and run.answer == f"{said} Also done for the request: camera --at 0,-4,0.3 --aim " \
                                                    f"product."
    assert run.steps[-1].line == "camera --at 0,-4,0.3 --aim product" and run.steps[-1].auto and run.steps[-1].ok
    assert [o.name for o in ses.scene.objects.values() if o.kind == "camera"] and not run.lacks
    assert "(run for the request)" in run.transcript()
    # the answer after the ask no longer names the camera: taken as it is, and the run's lacks say what is missing
    fake = Script(*[call("c3d", command=x) for x in STAGE_HYDRA],
                  {"content": "The stage has a floor, a red sphere, a warm light and a camera."}, {"content": "Done."})
    ses = session(c3d, "new")
    run = a.run_agent(BENCH["stage"], ses, client=fake)
    assert run.answer == "Done." and not any(s.auto for s in run.steps)
    assert not any(o.kind == "camera" for o in ses.scene.objects.values())
    assert run.lacks == ["the scene has no camera: camera --at 0,-4,0.3 --aim product"]
    assert "not done: the scene has no camera: camera --at 0,-4,0.3 --aim product" in run.transcript()
    # never a line with --force, a delete, or what no ask was about
    ran = []
    out = a._run_lacking([("x", "ground box --force"), ("y", "delete box"), ("z", "color box red")],
                         {("place", "box"), ("look", "crate")}, session(c3d, "new; add cube box 1"), {},
                         a.AgentRun(request="r", model="m"), 12, lambda s: None, lambda ln: ran.append(ln))
    assert out == [] and ran == []
    assert a._lack_keys("size rail 2.6,0.1,0.1; move rail --onto post..post_6") == {("size", "rail"),
                                                                                    ("place", "rail")}
    assert a._lack_keys("add cube rail 2.6,0.1,0.1 --onto post..post_6") == {("place", "rail")}
    assert a._lack_keys("light point key --color warm --at 0,0,2.6 --aim product") == {("light", "")}


_LINE_WORDS = r"(?:move|size|color|ground|add|fit|scale|camera|light|material)"


def _obeying(answer, lines=()):
    """A model that types the given lines one per turn, then every line the last result's notes or the loop's last ask
    offers (all in one call), and answers once nothing is offered (one callable for every turn: Script(*[f] * n))."""
    state = {"i": 0}

    def reply(body):
        i = state["i"]
        state["i"] += 1
        if i < len(lines):
            return call("c3d", command=lines[i])
        text = str(body["messages"][-1]["content"] or "")
        want = []
        for ln in text.split("\n"):
            m = re.match(r"^note: .*?: (%s\s[^;]+(?:; %s\s[^;]+)*)$" % (_LINE_WORDS, _LINE_WORDS), ln.strip())
            if m:
                want += m.group(1).split("; ")
        m = re.search(r"Call: (.+?)\.$", text.strip())
        if m:
            want += m.group(1).split("; ")
        return call("c3d", command="; ".join(dict.fromkeys(want))) if want else {"content": answer}
    return reply


QWEN_TABLE = ["add cube table-top 1.2,0.8,0.05", "add cube leg-1 0.05,0.05,0.75 --at 0,0,0",
              "add cube leg-2 0.05,0.05,0.75 --at 1.2,0,0", "add cube leg-3 0.05,0.05,0.75 --at 1.2,0.8,0",
              "add cube leg-4 0.05,0.05,0.75 --at 0,0.8,0", "apply table-top", "apply leg-1", "apply leg-2"]
QWEN_SNOWMAN = ["add sphere bottom-sphere 0.5 --color white", "add sphere middle-sphere 0.35 --color white",
                "add sphere top-sphere 0.25 --color white", "add cone nose 0.25 --color orange",
                "add cone nose 0.25 --color orange --onto top-sphere --side front", "move nose2 0,-0.12,0",
                "move nose2 0,-0.12,0"]


def _hyphen_table_ok(sc):
    from chimera3d.ops.transform import world_bounds
    top = world_bounds(sc, [sc.objects["table-top"]])
    legs = [world_bounds(sc, [sc.objects[f"leg-{i}"]]) for i in range(1, 5)]
    c = (top[0] + top[1]) / 2
    corners = {(round(float(c[0]) + sx * 0.575, 3), round(float(c[1]) + sy * 0.375, 3)) for sx in (-1, 1) for sy in (-1, 1)}
    got = {(round(float(b[0][0] + b[1][0]) / 2, 3), round(float(b[0][1] + b[1][1]) / 2, 3)) for b in legs}
    return abs(float(top[1][2]) - 0.75) < 1e-3 and got == corners and all(
        abs(float(b[0][2])) < 1e-3 and abs(float(b[1][2]) - 0.7) < 1e-3 for b in legs)


def test_rt3_table_parts_away_from_where_the_request_puts_them_get_the_moves(c3d):
    """RT3: qwen3.5:2b's table on snapshot 7: the top left on the floor, the legs 0.75 m tall at 0,0 / 1.2,0 / 1.2,0.8 /
    0,0.8 (the top's corner points, none under a corner of the top at 0,0), then three applies and an empty reply. The
    top at its sides but not at its height gets the move to it ('move table-top --to 0,0,0.725', over the legs' middle
    once all stand); the legs, all made at their sizes, get the moves under its corners (each to the nearest, its height
    kept); facts after the reply, and lacking() items. A model typing what it is offered ends with the table."""
    a = A()
    ses = session(c3d, "new")
    fake = Script(*[_obeying("The table is built.", QWEN_TABLE[:5])] * 30)
    run = a.run_agent(BENCH["table"], ses, client=fake, steps=20)
    tool = tool_texts(fake)
    assert "note: table-top's upper surface is at 0.05 m, not 0.75 m: move table-top --to 0,0,0.725" in tool[0]
    assert "not under the corners" not in "".join(tool[1:5])                # (the legs: once all stand at their size)
    assert "note: table-top's upper surface is at 0.05 m, not 0.75 m: move table-top --to 0.6,0.4,0.725" in tool[4]
    assert "note: leg-1..leg-4 are 0.75 m tall now; the request's legs are 0.7 m tall: size leg-1..leg-4 0.05,0.05," \
           "0.7" in tool[4]
    assert ("note: leg-1..leg-4 are not under the corners of the top: move leg-1 --to 0.025,0.025,0.35; move leg-2 "
            "--to 1.175,0.025,0.35; move leg-3 --to 1.175,0.775,0.35; move leg-4 --to 0.025,0.775,0.35") in \
        "".join(tool)
    assert _hyphen_table_ok(ses.scene) and run.stop == "answered" and not run.lacks
    # the top at its height first: the legs go under it, where it stands
    ses = session(c3d, "new; add cube table-top 1.2,0.8,0.05 --at 0,0,0.7; add cube leg-1 0.05,0.05,0.7 --at 0,0,0; "
                       "add cube leg-2 0.05,0.05,0.7 --at 1.2,0,0; add cube leg-3 0.05,0.05,0.7 --at 1.2,0.8,0; "
                       "add cube leg-4 0.05,0.05,0.7 --at 0,0.8,0")
    assert a.placed_off(BENCH["table"], ses, ["leg-4"]) == [
        ("leg-1..leg-4 are not under the corners of the top", "move leg-1 --to -0.575,-0.375,0.35; move leg-2 --to "
         "0.575,-0.375,0.35; move leg-3 --to 0.575,0.375,0.35; move leg-4 --to -0.575,0.375,0.35")]
    assert a.lacking(BENCH["table"], "The table is built.", ses, ["leg-4"], build=True)[-1][0] == \
        "leg-1..leg-4 are not under the corners of the top"
    assert a.lacking(BENCH["table"], "Done.", ses, ["leg-4"], build=True) == []      # (an answer that names no part)
    for i, at in enumerate(("-0.575,-0.375,0.35", "0.575,-0.375,0.35", "0.575,0.375,0.35", "-0.575,0.375,0.35"), 1):
        ses.run_line(f"move leg-{i} --to {at}")
    assert _hyphen_table_ok(ses.scene) and a.placed_off(BENCH["table"], ses, ["leg-1"]) == []
    # a leg off its size says nothing of its place yet (built_wrong's size first: a move a size line would undo)
    ses = session(c3d, "new; add cube table-top 1.2,0.8,0.05 --at 0,0,0.7; add cube leg-1 0.05,0.05,0.75 --at 0,0,0; "
                       "add cube leg-2 0.05,0.05,0.7; add cube leg-3 0.05,0.05,0.7; add cube leg-4 0.05,0.05,0.7")
    assert a.placed_off(BENCH["table"], ses, ["leg-1"]) == []
    # R5 qwen3:4b: one leg and two tops, answered 'The table is built.': at an answer (lacking), the legs there to the
    # corners and an add for each corner left, around the (first) top; the lines run and leave nothing lacking
    ses = session(c3d, "new; add box top x=1.2 y=0.8 z=0.05; add box leg x=0.05 y=0.05 z=0.75; add box top x=1.2 y=0.8 "
                       "z=0.05; size leg 0.05,0.05,0.7")
    got = a.lacking(BENCH["table"], "The table is built.", ses, ["top", "leg", "top2"], build=True)
    assert got == [("top's upper surface is at 0.05 m, not 0.75 m", "move top --to 0,0,0.725"),
                   ("the request's top stands on 4 legs, and the scene has 1 (leg)",
                    "move leg --to 0.575,0.375,0.35; add cube leg 0.05,0.05,0.7 --at -0.575,0.375,0; add cube leg "
                    "0.05,0.05,0.7 --at 0.575,-0.375,0; add cube leg 0.05,0.05,0.7 --at -0.575,-0.375,0")]
    assert a.placed_off(BENCH["table"], ses, ["leg"]) == [got[0]]      # (a step: legs may still be on their way)
    for _, ln in got:
        for x in ln.split("; "):
            assert not ses.run_line(x).message.startswith("error"), x
    assert a.lacking(BENCH["table"], "The table is built.", ses, list(ses.scene.objects), build=True) == []


def test_rt4_spheres_stacked_bottom_up_and_the_nose_on_the_top_one(c3d):
    """RT4: qwen3.5:2b's snowman typed the radii as sizes ('add sphere bottom-sphere 0.5' is 0.5 m across), left the
    three side by side on the floor and never stacked them. Sizes first (built_wrong's radius facts), then the stack
    from the lowest that is off up ('move middle-sphere --onto bottom-sphere; move top-sphere --onto middle-sphere'),
    then the nose on the front of the top one; a model typing what it is offered ends with the snowman."""
    a = A()
    ses = session(c3d, "new")
    fake = Script(*[_obeying("The snowman is built.", QWEN_SNOWMAN)] * 30)
    run = a.run_agent(BENCH["snowman"], ses, client=fake, steps=20)
    tool = "\n".join(tool_texts(fake))
    assert "size bottom-sphere radius 0.5" in tool and "the request stacks the spheres bottom up" in tool
    assert tool.index("size bottom-sphere radius 0.5") < tool.index("the request stacks") < tool.index(
        "nose2 is not on the front of top-sphere: move nose2 --onto top-sphere --side front")
    from chimera3d.ops.transform import held_by
    sc = ses.scene
    assert held_by(sc, sc.objects["middle-sphere"])[0].name == "bottom-sphere"
    assert held_by(sc, sc.objects["top-sphere"])[0].name == "middle-sphere"
    assert [x.name for x in [held_by(sc, sc.objects["nose2"])[0]]] == ["top-sphere"] and \
        held_by(sc, sc.objects["nose2"])[1] == "front"
    assert run.stop == "answered" and not run.lacks
    # right sizes side by side: the stack; told by the words of their names, else by their sizes
    ses = session(c3d, "new; add sphere top --radius 0.25 --at 3,0,0; add sphere bottom --radius 0.5; add sphere middle "
                       "--radius 0.35 --at 1.5,0,0")
    assert a.placed_off(BENCH["snowman"], ses, ["middle"]) == [
        ("the request stacks the spheres bottom up, and middle is not on bottom",
         "move middle --onto bottom; move top --onto middle")]
    ses = session(c3d, "new; add sphere s1 --radius 0.25 --at 3,0,0; add sphere s2 --radius 0.5; add sphere s3 --radius "
                       "0.35 --onto s2")
    assert a.placed_off(BENCH["snowman"], ses, ["s1"]) == [
        ("the request stacks the spheres bottom up, and s1 is not on s3", "move s1 --onto s3")]
    ses.run_line("move s1 --onto s3")
    assert a.placed_off(BENCH["snowman"], ses, ["s1"]) == []        # (no nose made: nothing to say of it)
    ses.run_line("add cone nose 0.1,0.1,0.2 --color orange")
    assert a.placed_off(BENCH["snowman"], ses, ["nose"]) == [
        ("nose is not on the front of s1", "move nose --onto s1 --side front")]
    assert a.lacking(BENCH["snowman"], "The snowman has an orange nose.", ses, ["nose"], build=True)[-1] == \
        ("nose is not on the front of s1", "move nose --onto s1 --side front")
    ses.run_line("move nose --onto s1 --side front")
    assert a.placed_off(BENCH["snowman"], ses, ["nose"]) == []
    # sizes off: no stack yet (the radius facts first)
    ses = session(c3d, "new; add sphere bottom 0.5; add sphere middle 0.35 --at 1,0,0; add sphere top 0.25 --at 2,0,0")
    assert a.placed_off(BENCH["snowman"], ses, ["top"]) == []


def test_cn3_group_lines_in_the_agent_count_and_read_per_object(c3d):
    """Groups run in an object slot now (CN3: 'size post1..post6 0.1,0.1,1', 'ground post*'), and the loop offers them
    (built_wrong). The loop reads them per object: a group's change counts toward each object's edit limit (and the
    group's line toward theirs), the answer's own 'ground <group>' covers each object in the floor facts, and 'center
    <group> z' on parts standing on the floor is the gate's, as for one part. The group lines the facts offer run."""
    a = A()
    posts = "; ".join(f"add cube post{i} 0.1 --at {0.5 * (i - 1):g},0,0" for i in range(1, 7))
    ses = session(c3d, "new; " + posts)
    lines = ["size post1..post6 0.1,0.1,0.5", "size post1..post6 0.1,0.1,0.8", "size post1..post6 0.1,0.1,1",
             "size post1 0.1,0.1,1.2"]
    fake = Script(*[call("c3d", command=x) for x in lines], {"content": "The fence posts are sized."})
    run = a.run_agent("Make six posts 0.1 m square and 1 m tall.", ses, client=fake)
    assert [s.message.startswith("(not run)") for s in run.steps] == [False, False, False, True]
    assert "size post1" in run.steps[-1].message and size_of(ses, "post1")[0][2] == pytest.approx(1.0)
    # the answer's own 'ground post1..post6': no note per post
    ses = session(c3d, "new; " + posts)
    fake = Script(call("c3d", command="move post1..post6 0,0,-0.2"), {"content": "ok"})
    a.run_agent(BENCH["fence"], ses, client=fake)
    tool = tool_texts(fake)[0]
    assert "ground post1..post6" in tool and "post1's bottom" not in tool and "post2's bottom" not in tool
    # 'center post* z' on posts that stand on the floor: not run, as for one part; 'xyz' runs as xy
    ses = session(c3d, "new; " + posts)
    assert a.gate("center post* z", ses, BENCH["fence"]).startswith("not run: post* stands on the floor")
    assert a.center_floor("center post* xyz", ses, BENCH["fence"])[0] == "center 'post*' xy"
    # the group lines the facts offer run as written
    ses = session(c3d, "new; " + posts)
    got = a.built_wrong(BENCH["fence"], ses, ["post1"])
    assert got == [("post1..post6 are 0.1 m tall now; the request's posts are 1 m tall", "size post1..post6 0.1,0.1,1")]
    assert ses.run_line(got[0][1]).message.startswith("size post1..post6: 6 objects, each 0.1x0.1x1m")
    assert a.built_wrong(BENCH["fence"], ses, ["post1"]) == []


def test_rt3_fence_posts_in_their_row_and_as_many_as_counted(c3d):
    """R5 qwen3:4b's fence: three posts on one spot (one made a 1 m cube, fitted and sized since), answered 'The fence is
    built.' with nothing asked. Posts the request stands in a row a step apart ('in a row along x, 0.5 m apart centre to
    centre'), at their size: the moves to their places from the first one along the row, and at an answer an add for
    each place left; the rail's line waits for them (it would take their span as it is). The lines run and leave
    only the rail, then nothing."""
    a = A()
    ses = session(c3d, "new; add cube post 0.1 1; add cube post 0.1 0.1; add cube post 1; fit post 1 height; size "
                       "post2..post3 0.1,0.1,1")
    names = list(ses.scene.objects)
    assert a.placed_off(BENCH["fence"], ses, names) == []                  # (a step: more may be on their way)
    got = a.lacking(BENCH["fence"], "The fence is built.", ses, names, build=True)
    assert got == [("the request has 6 posts in a row along x, 0.5 m apart, and the scene has 3 (post..post3)",
                    "move post2 --to 0.5,0,0.5; move post3 --to 1,0,0.5; add cube post 0.1,0.1,1 --at 1.5,0,0; add cube "
                    "post 0.1,0.1,1 --at 2,0,0; add cube post 0.1,0.1,1 --at 2.5,0,0")]
    for x in got[0][1].split("; "):
        assert not ses.run_line(x).message.startswith("error"), x
    assert a.lacking(BENCH["fence"], "The fence is built.", ses, list(ses.scene.objects), build=True) == [
        ("the rail goes on top of post..post6 (6 objects, x -0.05..2.55, 2.6 m long)",
         "add cube rail 2.6,0.1,0.1 --onto post..post6")]
    # all six there, 0.4 m apart: the moves, and no rail line before them
    ses = session(c3d, "new; " + "; ".join(f"add cube post{i} 0.1,0.1,1 --at {0.4 * (i - 1):g},0,0" for i in range(1, 7)))
    want = ("post1..post6 are not in a row along x, 0.5 m apart", "move post2 --to 0.5,0,0.5; move post3 --to 1,0,0.5; "
            "move post4 --to 1.5,0,0.5; move post5 --to 2,0,0.5; move post6 --to 2.5,0,0.5")
    assert a.placed_off(BENCH["fence"], ses, ["post6"]) == [want]
    assert a.lacking(BENCH["fence"], "The fence is built.", ses, ["post6"], build=True) == [want]
    assert a.several_line(BENCH["fence"], ses) is None
    for x in want[1].split("; "):
        ses.run_line(x)
    assert a.placed_off(BENCH["fence"], ses, ["post6"]) == [] and a.several_line(BENCH["fence"], ses) == (
        "the rail goes on top of post1..post6 (6 objects, x -0.05..2.55, 2.6 m long)",
        "add cube rail 2.6,0.1,0.1 --onto post1..post6")


def test_s9_a_point_typed_as_an_offset_a_group_resize_and_a_repeated_error(c3d):
    """Real runs on snapshot 9 (qwen3.5:2b): 'move table-top 0,0,0.725' three times after the fact offered 'move
    table-top --to 0,0,0.725' (the top went up to 2.2 m), 'move snowman_nose 0,-0.38,1.95' after the result said
    'center 0,-0.38,1.95' (the nose left the head), 'scale post1..post6 10' (the row of 0.1 m posts, resized as one,
    came out 26 m wide), and 'camera camera --at 2,-4' twice (the second error stopped the stage with no camera)."""
    a = A()
    # an offset whose numbers are the point offered for it, or its own centre: read as --to
    ses = session(c3d, "new")
    fake = Script(call("c3d", command="add cube table-top 1.2,0.8,0.05"), call("c3d", command="move table-top 0,0,0.725"),
                  call("c3d", command="move table-top 0,0,0.725"), {"content": "The table is built."},
                  {"content": "The table is built."})
    run = a.run_agent(BENCH["table"], ses, client=fake)
    assert [s.line for s in run.steps[1:3]] == ["move table-top --to 0,0,0.725"] * 2 and run.steps[2].idle
    assert "(note: read as --to 0,0,0.725: the point offered for table-top)" in tool_texts(fake)[1]
    assert size_of(ses, "table-top")[2][2] == pytest.approx(0.75) and _hyphen_table_ok is not None
    ses = session(c3d, "new; add sphere head 0.5 --at 0,0,1.7; add cone nose 0.25 --onto head --side front")
    c = ses.scene.bounds(ses.scene.objects["nose"])
    mid = ",".join(a._num_text(round(float(v), 2)) for v in (c[0] + c[1]) / 2)
    assert a.offset_point(f"move nose {mid}", ses, "")[0] == f"move nose --to {mid}"
    assert a.offset_point("move nose 0,0,1", ses, "") is None                       # (a real offset)
    assert a.offset_point("move nose 0,0,1", ses, "note: x: move nose --to 0,0,1")[0] == "move nose --to 0,0,1"
    assert a.offset_point("move nose up 0.5", ses, "") is None and a.offset_point("move nose --to 0,0,1", ses, "") is None
    # a group resized as one past the size the request gives its parts: not run, with the group's size line
    posts = "; ".join(f"add cube post{i} 0.1 --at {0.5 * (i - 1):g},0,0" for i in range(1, 7))
    ses = session(c3d, "new; " + posts)
    assert a.named_size_gate("scale post1..post6 10", ses, BENCH["fence"]) == (
        "not run: scale would take post1..post6 off the size the request gives its posts (0.1x0.1x1 m): size "
        "post1..post6 0.1,0.1,1")
    assert a.named_size_gate("size post1..post6 0.1,0.1,1", ses, BENCH["fence"]) is None
    ses.run_line("size post1..post6 0.1,0.1,1")
    assert a.named_size_gate("scale post1..post6 1,1,2", ses, BENCH["fence"]).startswith("not run: scale would take")
    assert a.named_size_gate("move post1..post6 0,0,1", ses, BENCH["fence"]) is None
    # the same error twice: once, what the request still lacks, and the run goes on
    ses = session(c3d, "new")
    fake = Script(*[_obeying("The stage is built.", ["add plane floor 4", "add sphere sphere 0.6 --color red",
                                                     "camera camera --at 2,-4", "camera camera --at 2,-4"])] * 12)
    run = a.run_agent(BENCH["stage"], ses, client=fake)
    assert tool_texts(fake)[3].startswith("error: at: need 3 numbers") and \
        "Not done yet: the scene has no camera; the scene has no light. Call: camera --at 0,-4,0.3 --aim sphere; " \
        "light point key --color warm --at 0,0,2.6 --aim sphere." in tool_texts(fake)[3]
    assert run.stop == "answered" and any(o.kind == "camera" for o in ses.scene.objects.values())


def test_s10_colour_texts_a_refused_line_again_and_a_camera_that_did_not_read(c3d):
    """Real runs on snapshot 10 (qwen3.5:2b): every snowman part added '--color ff0044' (the add tool's own example),
    then painted again; 'scale post1..post6 10' sent four times after its refusal offered 'size post1..post6 0.1,0.1,1'
    (the fence stopped on the repeats); 'scale leg-2 0.7' on a leg at its size, refused 'as leg-2 is now' with nothing
    to type; 'light spot warm_light --color warm --at 0,2.6' twice (the stage stopped with no light)."""
    a = A()
    from chimera3d.scene import Scene
    texts = json.dumps(a.build_tools(BENCH["snowman"], Scene()))
    assert "ff0044" not in texts and not re.search(r"\b[0-9a-f]{6}\b", texts)
    posts = [f"add cube post{i} 0.1 --at {0.5 * (i - 1):g},0,0" for i in range(1, 7)]
    ses = session(c3d, "new")
    fake = Script(*[call("c3d", command=x) for x in posts], *[call("c3d", command="scale post1..post6 10")] * 2,
                  {"content": "The fence posts are done."}, {"content": "Done."})
    run = a.run_agent(BENCH["fence"], ses, client=fake)
    assert run.steps[6].message.startswith("(not run)") and run.steps[7].line == "size post1..post6 0.1,0.1,1"
    assert size_of(ses, "post3")[0][2] == pytest.approx(1.0) and size_of(ses, "post3")[0][0] == pytest.approx(0.1)
    # a refusal with nothing to type instead names what the request still lacks
    ses = session(c3d, "new")
    made = ["add cube table-top 1.2,0.8,0.05 --at 0,0,0.7", "add cube leg-1 0.05,0.05,0.05 --at 0,0.375,0",
            "add cube leg-2 0.05,0.05,0.7 --at 0.6,0.375,0"]
    fake = Script(*[call("c3d", command=x) for x in made], call("c3d", command="scale leg-2 0.7"), {"content": "ok"},
                  {"content": "ok"})
    a.run_agent(BENCH["table"], ses, client=fake)
    assert tool_texts(fake)[3].startswith("not run: scale would make leg-2") and \
        "as leg-2 is now. Not done yet: leg-1 is 0.05 m tall now; the request's legs are 0.7 m tall" in \
        tool_texts(fake)[3]
    # a light that did not read: the request's line for it with the first error
    ses = session(c3d, "new; add plane floor 4; add sphere sphere 0.6 --color red; camera --at 0,-4,0.3 --aim sphere")
    fake = Script(call("c3d", command="light spot warm_light --color warm --at 0,2.6"), {"content": "ok"},
                  {"content": "ok"})
    a.run_agent(BENCH["stage"], ses, client=fake)
    assert tool_texts(fake)[0].startswith("error: at: need 3 numbers") and tool_texts(fake)[0].endswith(
        "Not done yet: the scene has no light. Call: light point key --color warm --at 0,0,2.6 --aim sphere.") or \
        "Not done yet: the scene has no light. Call: light point key --color warm --at 0,0,2.6 --aim sphere." in \
        tool_texts(fake)[0]


def test_s9_an_offset_up_by_half_its_height_is_an_offset(c3d):
    """offset_point reads a move whose numbers are the part's own centre as --to (the snowman's nose), but never a plain
    lift: a 1 m box at the origin has its centre at 0,0,0.5, and 'move box 0,0,0.5' raises it by half its height."""
    a = A()
    ses = session(c3d, "new; add cube box 1")
    assert a.offset_point("move box 0,0,0.5", ses, "") is None
    assert a.offset_point("move box 0,0,0.5", ses, "note: x: move box --to 0,0,0.5")[0] == "move box --to 0,0,0.5"
    ses = session(c3d, "new; add cube box 1 --at 1,0,0")
    assert a.offset_point("move box 1,0,0.5", ses, "")[0] == "move box --to 1,0,0.5"


def test_s11_legs_stood_on_the_top_and_an_answer_that_is_a_command(c3d):
    """Real runs on snapshot 11 (hydra:1.0): the table's legs added '--at <corner> --onto top' (--onto stood them on
    the top, at the right corners), then answered 'all standing on the floor'; the snowman's answer was the line the
    stack's fact had offered, 'move top --onto middle --side top', taken as the answer text."""
    a = A()
    legs = [f"add cube leg{i} 0.05,0.05,0.7 --at {x},{y},0 --onto top" for i, (x, y) in
            enumerate(((0.575, 0.375), (-0.575, 0.375), (0.575, -0.375), (-0.575, -0.375)), 1)]
    ses = session(c3d, "new")
    fake = Script(*[_obeying("The table is built.", ["add cube top 1.2,0.8,0.05 --at 0,0,0.7"] + legs)] * 20)
    run = a.run_agent(BENCH["table"], ses, client=fake)
    assert ("note: leg1..leg4 are not under the corners of the top: move leg1 --to 0.575,0.375,0.35; move leg2 --to "
            "-0.575,0.375,0.35; move leg3 --to 0.575,-0.375,0.35; move leg4 --to -0.575,-0.375,0.35") in \
        "\n".join(tool_texts(fake))
    from chimera3d.ops.transform import world_bounds
    assert all(abs(float(world_bounds(ses.scene, [ses.scene.objects[f"leg{i}"]])[0][2])) < 1e-6 for i in range(1, 5))
    assert run.stop == "answered" and not run.lacks
    # an answer that is nothing but a whole command line runs as a call
    ses = session(c3d, "new; add sphere bottom 1; add sphere middle 0.7 --onto bottom; add sphere top 0.5 --at 2,0,0")
    fake = Script({"content": "move top --onto middle --side top"}, {"content": "The snowman is built."})
    run = a.run_agent(BENCH["snowman"], ses, client=fake)
    assert [s.line for s in run.steps] == ["move top --onto middle --side top"] and run.steps[0].via_text
    from chimera3d.ops.transform import held_by
    assert held_by(ses.scene, ses.scene.objects["top"])[0].name == "middle"
    # prose is never run
    fake = Script({"content": "The top sphere sits on the middle one."}, {"content": "Done."})
    run = a.run_agent("Put the top sphere on the middle one.", session(c3d, "new; add sphere middle 0.7; add sphere top "
                                                                             "0.5 --at 2,0,0"), client=fake)
    assert run.steps == [] or not run.steps[0].via_text


def test_s11_the_same_add_line_again_is_no_new_part(c3d):
    """S11: qwen3.5:2b sent 'add cube --size 4 --at 0,0,0 --color black' ten times: ten 4 m cubes in one place, the
    stage's camera and light never made. The same add line again, while what it made is still where it made it, is not
    run (a repeat: the second names what the request still lacks); a line that places it elsewhere, or after the
    first one moved, runs."""
    a = A()
    ses = session(c3d, "new")
    lines = ["add plane --size 4 --at 0,0,0 --color black", "add sphere --size 0.6 --at 2,0,0 --color red"] + \
        ["add cube --size 4 --at 0,0,0 --color black"] * 4
    fake = Script(*[call("c3d", command=x) for x in lines], {"content": "Done."}, {"content": "Done."})
    run = a.run_agent(BENCH["stage"], ses, client=fake)
    assert [o for o in ses.scene.objects if o.startswith("cube")] == ["cube"]
    assert run.steps[3].message == "(repeat, not run) made 'cube' already"
    assert "Not done yet: the scene has no camera" in tool_texts(fake)[4]
    ses = session(c3d, "new; add cube box 1; move box 2,0,0")
    fake = Script(call("c3d", command="add cube box 1"), call("c3d", command="add cube box 1"), {"content": "ok"})
    run = a.run_agent("Add two 1 m boxes.", ses, client=fake)
    assert run.steps[0].ok and not run.steps[0].message.startswith("(repeat")      # (the first in this run)
    assert run.steps[1].message.startswith("(repeat, not run)")                    # (box2 is still at 0,0,0)


def test_s11_a_part_resting_on_the_middle_of_another(c3d):
    """S11: qwen3.5:2b put the stage's sphere at 2,0,0 on the 4 m plane ('a red sphere ... resting on the middle of it',
    it: the floor plane): the move that centres it on the plane's top; nothing for one centred on it."""
    a = A()
    ses = session(c3d, "new; add plane --size 4 --at 0,0,0 --color black; add sphere --size 0.6 --at 2,0,0 --color red")
    want = ("sphere is not on the middle of plane", "move sphere --onto plane")
    assert a.placed_off(BENCH["stage"], ses, ["sphere"]) == [want]
    assert a.lacking(BENCH["stage"], "The red sphere rests on the plane.", ses, ["sphere"], build=True) == [want]
    assert a.lacking(BENCH["stage"], "Done.", ses, ["sphere"], build=True) == []
    ses.run_line(want[1])
    assert a.placed_off(BENCH["stage"], ses, ["sphere"]) == []
    lo, hi = ses.scene.bounds(ses.scene.objects["sphere"])
    assert abs(float(lo[0] + hi[0])) < 1e-6 and abs(float(lo[2])) < 1e-6
    ses = session(c3d, "new; add plane floor 4; add sphere product 0.6 --onto floor")
    assert a.placed_off(BENCH["stage"], ses, ["product"]) == []


def test_s12_another_refused_resize_of_the_same_part_runs_the_offered_line(c3d):
    """S12: qwen3.5:2b's 'scale leg-1 0.7' was refused with 'size leg-1 0.05,0.05,0.7' (leg-1 made 0.05 m tall), then
    it sent 'scale leg-1 1.4', refused again, and ran out of steps. A second resize of a part the size gate refused runs
    the line the refusal offers, as the same line sent again does."""
    a = A()
    ses = session(c3d, "new")
    made = ["add cube table-top 1.2,0.8,0.05 --at 0,0,0.7", "add cube leg-1 0.05,0.05,0.05 --at 0.575,0.375,0"]
    fake = Script(*[call("c3d", command=x) for x in made], call("c3d", command="scale leg-1 0.7"),
                  call("c3d", command="scale leg-1 1.4"), {"content": "ok"}, {"content": "ok"})
    run = a.run_agent(BENCH["table"], ses, client=fake)
    assert run.steps[2].message.startswith("(not run)") and run.steps[3].line == "size leg-1 0.05,0.05,0.7"
    assert size_of(ses, "leg-1")[0][2] == pytest.approx(0.7)
    assert "read as size leg-1 0.05,0.05,0.7: sent again after its refusal" in tool_texts(fake)[3]
