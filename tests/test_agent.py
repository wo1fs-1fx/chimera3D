"""The agent loop (chimera3d/agent.py, the 'agent' command): tools made from the registry, tool calls ->
command lines, the stop rules, and the Ollama client against a tiny local HTTP server. A scripted client
stands in for the model here; tools/eval_agent.py scores the real models."""
import json
import os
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
    assert "below the floor (z=0); to stand it on the floor: ground box" in txt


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
    A()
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
        if c.name not in gen.SKIP:
            assert c.name in lines or c.name in more, c.name
    assert "mixxer-ready <file>" in gen.recipe_list()
    with open(gen.DOC, encoding="utf-8") as fh:
        doc = fh.read()
    assert gen.BEGIN in doc and gen.END in doc and "## Examples" in doc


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
    sc.objects["rock"].meta["rig"] = {"bones": 65, "animations": 20}
    n = ag.request_notes("Make it lighter, keeping its skeleton and all its animations.", ses)
    assert any("rock came from a rigged file" in x and "65 bones) and 20 animations were not kept" in x for x in n)
    sc.objects["rock"].meta["rig"] = {"bones": "many", "animations": [20]}       # (a hand-edited scene: no error)
    n = ag.request_notes("Keep its skeleton.", ses)
    assert any("rock came from a rigged file" in x and "only: its skeleton was not kept" in x for x in n), n
    sc.objects["rock"].meta["rig"] = {"bones": 65, "animations": 20}
    p = ag.system_prompt(ses, "Make it lighter, keeping its skeleton and all its animations.")
    head = "For this request these commands may help:"
    hints = p.split(head, 1)[1].split("\n\n", 1)[0] if head in p else ""
    assert "Notes for this request:" in p and "animate" not in hints        # (its own animations: no preview)
