"""Chimera3D Studio: a window for people on the scenes and files that agents make with Chimera3D.

    python -m chimera3d.studio [FILE] [--scene PATH] [--port N] [--no-browser]

A small local web server (127.0.0.1 only, a random token per run) serves a WebGL page: see the scene, select, move,
turn, resize, delete, recolour, change materials and lights, cut away a stray floor, undo and redo, save and export.
Every change is a Chimera3D command line run through the same code the agents use (chimera3d.cli.run_lines), so the
Studio and the agents always agree; the page lists the lines it ran. The Studio watches the scene file, so what an
agent does in the terminal shows up at once.

Chimera3D Studio.app (tools/make_mac_app.py) is this page in a Mac window. Other harnesses can run the server and
embed the page or drive the JSON API: docs/STUDIO.md.
"""
