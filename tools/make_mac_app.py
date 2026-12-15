"""Make the Mac apps, run from this Chimera3D folder (its .venv):

* Chimera3D.app: the Chimera3D prompt (chimera3d/prompt.py) in a Terminal window: where agents and people type
  commands;
* Chimera3D Studio.app: the Studio (chimera3d/studio) in its own window: where people look at what agents made and
  tweak it with the mouse. Its program is tools/studio_app.swift, compiled here with swiftc (Xcode or the Command
  Line Tools).

Run it with the project's own Python:

    .venv/bin/python tools/make_mac_app.py                      # both apps -> /Applications
    .venv/bin/python tools/make_mac_app.py --only studio        # one of them (prompt or studio)
    .venv/bin/python tools/make_mac_app.py --to ~/Applications  # another Applications folder
    .venv/bin/python tools/make_mac_app.py --dry-run            # say what it would do
    .venv/bin/python tools/make_mac_app.py --icon icon.png      # only draw an icon (1024 x 1024 PNG; --only picks)

The apps are small (an icon, a short program and the path of this folder); they hold no copy of Chimera3D, so make
them again after moving this folder. An app already at the destination is replaced only when this script made it
(same bundle identifier).
"""
from __future__ import annotations

import argparse
import math
import os
import platform
import plistlib
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP = "Chimera3D"
BUNDLE_ID = "engineering.chimera.chimera3d"
STUDIO_APP = "Chimera3D Studio"
STUDIO_EXE = "Chimera3DStudio"
STUDIO_ID = "engineering.chimera.chimera3d.studio"
STUDIO_SWIFT = os.path.join(ROOT, "tools", "studio_app.swift")
URL_SCHEME = "chimera3d"
LSREGISTER = ("/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/"
              "lsregister")

# Contents/MacOS/Chimera3D: hands the Terminal script to Terminal (no Apple Events, so no permission prompt), and
# touches nothing outside the app itself (the Chimera3D folder may be in a protected place such as the Desktop).
LAUNCHER = """#!/bin/sh
# Chimera3D.app: open the Chimera3D prompt in a Terminal window (made by tools/make_mac_app.py).
RES="$(cd "$(dirname "$0")/../Resources" && pwd)"
exec open -a Terminal "$RES/Chimera3D.command"
"""

# Contents/Resources/Chimera3D.command: what Terminal runs.
COMMAND = """#!/bin/sh
# Opened in Terminal by Chimera3D.app: the Chimera3D prompt, run from the Chimera3D folder named in
# chimera3d_home.txt beside this file (written by tools/make_mac_app.py).
C3D_HOME="$(cat "$(dirname "$0")/chimera3d_home.txt" 2>/dev/null)"
if [ -z "$C3D_HOME" ] || [ ! -f "$C3D_HOME/chimera3d/prompt.py" ]; then
  echo "Chimera3D: its folder is not at ${C3D_HOME:-(no folder written)} any more."
  echo "Put it back there, or make the app again from where it is now:"
  echo "  <the Chimera3D folder>/.venv/bin/python <the Chimera3D folder>/tools/make_mac_app.py"
  exit 1
fi
if [ -x "$C3D_HOME/.venv/bin/python" ]; then PY="$C3D_HOME/.venv/bin/python"; else PY="$(command -v python3)"; fi
cd "$C3D_HOME" || exit 1
PYTHONPATH="$C3D_HOME${PYTHONPATH:+:$PYTHONPATH}" exec "$PY" -m chimera3d.prompt --app
"""


def version() -> str:
    sys.path.insert(0, ROOT)
    try:
        from chimera3d import __version__
        return __version__
    finally:
        sys.path.remove(ROOT)


def info_plist(ver: str) -> dict:
    return {
        "CFBundleDevelopmentRegion": "en",
        "CFBundleDisplayName": APP,
        "CFBundleExecutable": APP,
        "CFBundleIconFile": APP,
        "CFBundleIdentifier": BUNDLE_ID,
        "CFBundleInfoDictionaryVersion": "6.0",
        "CFBundleName": APP,
        "CFBundlePackageType": "APPL",
        "CFBundleShortVersionString": ver,
        "CFBundleVersion": ver,
        "LSApplicationCategoryType": "public.app-category.graphics-design",
        "LSMinimumSystemVersion": "13.0",
        "LSUIElement": True,               # (it only opens a Terminal window and quits: no Dock icon of its own)
        "NSHighResolutionCapable": True,
        "NSHumanReadableCopyright": "Chimera3D, GPL-3.0-or-later",
    }


def studio_info_plist(ver: str) -> dict:
    """Chimera3D Studio: opens .c3d and model files (as an alternative app, never the default), the chimera3d:// URL
    (chimera3d://open?file=<path>), and says why it asks for the Desktop, Downloads and removable drives."""
    def doc(name, utis, rank="Alternate"):
        return {"CFBundleTypeName": name, "CFBundleTypeRole": "Editor", "LSHandlerRank": rank,
                "LSItemContentTypes": utis}
    return {
        "CFBundleDevelopmentRegion": "en",
        "CFBundleDisplayName": STUDIO_APP,
        "CFBundleExecutable": STUDIO_EXE,
        "CFBundleIconFile": STUDIO_EXE,
        "CFBundleIdentifier": STUDIO_ID,
        "CFBundleInfoDictionaryVersion": "6.0",
        "CFBundleName": STUDIO_APP,
        "CFBundlePackageType": "APPL",
        "CFBundleShortVersionString": ver,
        "CFBundleVersion": ver,
        "LSApplicationCategoryType": "public.app-category.graphics-design",
        "LSMinimumSystemVersion": "13.0",
        "NSHighResolutionCapable": True,
        "NSSupportsAutomaticGraphicsSwitching": True,
        "NSHumanReadableCopyright": "Chimera3D, GPL-3.0-or-later",
        "CFBundleDocumentTypes": [
            doc("Chimera3D Scene", ["engineering.chimera.c3d"], "Owner"),
            doc("3D Model", ["org.khronos.glb", "org.khronos.gltf", "public.geometry-definition-format",
                             "public.polygon-file-format", "public.standard-tesselated-geometry-format"]),
            doc("Gaussian Splats", ["engineering.chimera.spz", "engineering.chimera.splat"]),
        ],
        "UTExportedTypeDeclarations": [{
            "UTTypeIdentifier": "engineering.chimera.c3d", "UTTypeDescription": "Chimera3D Scene",
            "UTTypeConformsTo": ["public.data", "public.3d-content"],
            "UTTypeTagSpecification": {"public.filename-extension": ["c3d"]},
        }],
        "UTImportedTypeDeclarations": [
            {"UTTypeIdentifier": "engineering.chimera.spz", "UTTypeDescription": "Gaussian Splats (SPZ)",
             "UTTypeConformsTo": ["public.data", "public.3d-content"],
             "UTTypeTagSpecification": {"public.filename-extension": ["spz"]}},
            {"UTTypeIdentifier": "engineering.chimera.splat", "UTTypeDescription": "Gaussian Splats",
             "UTTypeConformsTo": ["public.data", "public.3d-content"],
             "UTTypeTagSpecification": {"public.filename-extension": ["splat"]}},
        ],
        "CFBundleURLTypes": [{"CFBundleURLName": STUDIO_ID, "CFBundleURLSchemes": [URL_SCHEME]}],
        "NSDesktopFolderUsageDescription": "Chimera3D Studio opens the Chimera3D folder and models kept on the Desktop.",
        "NSDocumentsFolderUsageDescription": "Chimera3D Studio opens and saves models you keep in Documents.",
        "NSDownloadsFolderUsageDescription": "Chimera3D Studio opens models you downloaded.",
        "NSRemovableVolumesUsageDescription": "Chimera3D Studio works on scenes and models on your external drive "
                                              "(Chimera3D's data folder).",
        "NSNetworkVolumesUsageDescription": "Chimera3D Studio opens models on network drives.",
    }


# ---------------------------------------------------------------------------------------------------------------
# The icon: Chimera's three-triangle mark as three solid blocks standing on a dotted floor, seen from above and in
# front, on the dark rounded square of Chimera's own apps. Chimera3D's has all three blocks selected (orange
# outlines, as the Studio draws a selection) with x/y/z arrows at the floor's origin, where their tips meet. The
# Studio's has the left block selected with the arrows on it, and a blue point at the origin (ChimeraLink and
# Chimera Voice have a blue centre too).

TRIANGLES = (                               # in Chimera's icon (1024 grid, y down): top, left, right
    ((382.0, 290.0), (640.0, 290.0), (511.0, 522.0)),
    ((225.0, 460.0), (225.0, 715.0), (462.0, 587.0)),
    ((800.0, 460.0), (800.0, 715.0), (562.0, 587.0)),
)
MARK_CENTRE = (512.0, 562.0)                # where the three points meet: the floor's origin
BLUE = (128, 205, 238)


def _rounded(points, r: float, steps: int = 14):
    """A convex polygon with its corners rounded to radius r (outline points, in order)."""
    out = []
    n = len(points)
    for i in range(n):
        px, py = points[i]
        ax, ay = points[i - 1][0] - px, points[i - 1][1] - py
        bx, by = points[(i + 1) % n][0] - px, points[(i + 1) % n][1] - py
        la, lb = math.hypot(ax, ay), math.hypot(bx, by)
        ax, ay, bx, by = ax / la, ay / la, bx / lb, by / lb
        half = math.acos(max(-1.0, min(1.0, ax * bx + ay * by))) / 2
        t, c = r / math.tan(half), r / math.sin(half)
        mx, my = ax + bx, ay + by
        lm = math.hypot(mx, my)
        cx, cy = px + mx / lm * c, py + my / lm * c
        a0 = math.atan2(py + ay * t - cy, px + ax * t - cx)
        a1 = math.atan2(py + by * t - cy, px + bx * t - cx)
        da = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi       # the short way round
        out += [(cx + r * math.cos(a0 + da * s / steps), cy + r * math.sin(a0 + da * s / steps)) for s in range(steps + 1)]
    return out


SELECTED = (255, 159, 67)                   # the Studio's selection orange
AXES = ((255, 64, 90), (139, 214, 30), (52, 148, 255))   # x, y, z as Blender draws them


def draw_icon(px: int = 1024, variant: str = "prompt"):
    """The app icon as a px x px RGBA Pillow image (drawn 4x larger, then scaled down). variant 'prompt'
    (Chimera3D.app): all three blocks selected, with the move gizmo at the origin between them. variant 'studio'
    shows what the Studio does: the left block selected (an orange outline) with a move gizmo on it, and a blue
    point at the origin."""
    from PIL import Image, ImageChops, ImageDraw, ImageFilter
    W = px * 4
    k = W / 1024.0                                   # icon-grid units -> pixels

    def lerp(a, b, t):
        return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(len(a)))

    def layer_of(colour, alpha):
        return Image.merge("RGBA", (*[Image.new("L", (W, W), v) for v in colour], alpha))

    def vertical(c0, c1, y0, y1):                    # an RGB gradient image, c0 at y0 to c1 at y1
        ramp = Image.linear_gradient("L").resize((W, max(2, int(y1 - y0))))
        g = Image.new("L", (W, W), 0)
        g.paste(ramp, (0, int(y0)))
        g.paste(255, (0, int(y1), W, W))
        return Image.merge("RGB", [g.point(lambda v, i=i: int(c0[i] + (c1[i] - c0[i]) * v / 255)) for i in range(3)])

    canvas = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    box, radius = (100 * k, 100 * k, 924 * k, 924 * k), 185 * k     # the macOS icon grid, as Chimera's icons
    body = Image.new("L", (W, W), 0)
    ImageDraw.Draw(body).rounded_rectangle(box, radius, fill=255)
    shadow = Image.new("L", (W, W), 0)
    ImageDraw.Draw(shadow).rounded_rectangle((box[0], box[1] + 10 * k, box[2], box[3] + 10 * k), radius, fill=100)
    canvas.alpha_composite(layer_of((0, 0, 0), shadow.filter(ImageFilter.GaussianBlur(14 * k))))
    canvas.paste(vertical((47, 51, 59), (20, 22, 26), box[1], box[3]).convert("RGBA"), (0, 0), body)

    # the camera: looking down at the floor at 56 degrees, from far enough that the perspective stays gentle
    pitch, dist = math.radians(56.0), 6.5
    sp, cp = math.sin(pitch), math.cos(pitch)
    focal = 0.9 * dist * 412.0 * k

    def project(gx, gy, h=0.0):                      # mark-grid point (y toward the viewer), h up -> screen x, y
        u, w, hh = (gx - MARK_CENTRE[0]) / 412.0, (gy - MARK_CENTRE[1]) / 412.0, h / 412.0
        dy, dz = hh - dist * sp, w - dist * cp
        z = -sp * dy - cp * dz
        return focal * u / z, -focal * (cp * dy - sp * dz) / z, z

    height = 58.0                                    # the blocks' height, in icon units
    shapes = [_rounded(t, 34.0) for t in TRIANGLES]
    xs = [project(x, y, hh)[0] for sh in shapes for x, y in sh for hh in (0.0, height)]
    ys = [project(x, y, hh)[1] for sh in shapes for x, y in sh for hh in (0.0, height)]
    ox, oy = 512 * k - (min(xs) + max(xs)) / 2, 520 * k - (min(ys) + max(ys)) / 2

    def screen(pts, h):
        return [(project(x, y, h)[0] + ox, project(x, y, h)[1] + oy) for x, y in pts]

    # the floor: faint points that fade into the distance
    floor = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    fd = ImageDraw.Draw(floor)
    near = project(*MARK_CENTRE)[2]
    for j in range(-18, 14):
        for i in range(-16, 17):
            x, y, z = project(MARK_CENTRE[0] + i * 31.0, MARK_CENTRE[1] + j * 31.0)
            x, y, scale = x + ox, y + oy, near / z
            r = 5.2 * k * scale
            a = int(max(0.0, min(1.0, (scale - 0.78) / 0.4)) * 120)
            if a:
                fd.ellipse((x - r, y - r, x + r, y + r), fill=(78, 84, 96, a))
    floor.putalpha(Image.composite(floor.getchannel("A"), Image.new("L", (W, W), 0), body))
    canvas.alpha_composite(floor)

    # the origin, where the three tips meet: the Studio's icon has a blue glow and point there
    gx, gy, _ = project(*MARK_CENTRE)
    gx, gy = gx + ox, gy + oy
    if variant == "studio":
        glow = Image.new("L", (W, W), 0)
        ImageDraw.Draw(glow).ellipse((gx - 70 * k, gy - 52 * k, gx + 70 * k, gy + 52 * k), fill=170)
        glow = glow.filter(ImageFilter.GaussianBlur(30 * k)).point(lambda v: v * 3 // 5)
        canvas.alpha_composite(layer_of(BLUE, glow))
        dot = Image.new("L", (W, W), 0)
        ImageDraw.Draw(dot).ellipse((gx - 11 * k, gy - 9 * k, gx + 11 * k, gy + 9 * k), fill=255)
        canvas.alpha_composite(layer_of(BLUE, dot.filter(ImageFilter.GaussianBlur(1.5 * k))))

    # the blocks, far one first: a soft shadow, the sides (layers from the floor up), then the lit top
    for n, shape in sorted(enumerate(shapes), key=lambda e: -project(*e[1][0])[2]):
        sh = Image.new("L", (W, W), 0)
        ImageDraw.Draw(sh).polygon(screen(shape, 0.0), fill=200)
        sh = sh.filter(ImageFilter.GaussianBlur(16 * k))
        canvas.alpha_composite(layer_of((0, 0, 0), ImageChops.offset(sh, int(6 * k), int(14 * k))))
        d = ImageDraw.Draw(canvas)
        layers = int(height * k * 0.6)
        for s in range(layers + 1):
            t = s / layers
            d.polygon(screen(shape, height * t), fill=lerp((34, 36, 41), (92, 96, 104), t ** 1.5) + (255,))
        top = screen(shape, height)
        ys_top = [p[1] for p in top]
        mask = Image.new("L", (W, W), 0)
        ImageDraw.Draw(mask).polygon(top, fill=255)
        light = ((228, 230, 234), (156, 160, 167)) if n != 2 else ((205, 208, 213), (138, 142, 149))
        canvas.paste(vertical(light[0], light[1], min(ys_top), max(ys_top)).convert("RGBA"), (0, 0), mask)
        edge = Image.new("L", (W, W), 0)
        ImageDraw.Draw(edge).line(top + [top[0]], fill=150, width=int(2.5 * k), joint="curve")
        canvas.alpha_composite(layer_of((248, 249, 251), edge))

    if variant == "studio":
        _studio_marks(canvas, shapes[1], height, screen, project, ox, oy, k, layer_of)
    else:                                            # all three selected: the gizmo sits at their centre
        for shape in shapes:
            _outline(canvas, shape, height, screen, k, layer_of)
        _gizmo(canvas, (gx, gy), k, layer_of, shadow=True)

    rim = Image.new("L", (W, W), 0)                  # a faint light edge, as on Chimera's icons
    ImageDraw.Draw(rim).rounded_rectangle(box, radius, outline=34, width=int(3 * k))
    canvas.alpha_composite(layer_of((255, 255, 255), rim))
    return canvas.resize((px, px), Image.LANCZOS)



def _studio_marks(canvas, shape, height, screen, project, ox, oy, k, layer_of) -> None:
    """An orange outline round the block's silhouette, and x/y/z move arrows standing on its top."""
    _outline(canvas, shape, height, screen, k, layer_of)
    cx = sum(p[0] for p in shape) / len(shape)
    cy = sum(p[1] for p in shape) / len(shape)
    x0, y0, _ = project(cx, cy, height)
    _gizmo(canvas, (x0 + ox, y0 + oy), k, layer_of)


def _outline(canvas, shape, height, screen, k, layer_of) -> None:
    """An orange outline round a block's silhouette: the Studio's selection."""
    from PIL import Image, ImageChops, ImageDraw
    W = canvas.size[0]
    inside = Image.new("L", (W, W), 0)
    ring = Image.new("L", (W, W), 0)
    di, dr = ImageDraw.Draw(inside), ImageDraw.Draw(ring)
    steps = 24
    for s_ in range(steps + 1):
        poly = screen(shape, height * s_ / steps)
        di.polygon(poly, fill=255)
        dr.line(poly + [poly[0]], fill=255, width=int(7 * k), joint="curve")
    canvas.alpha_composite(layer_of(SELECTED, ImageChops.subtract(ring, inside)))


def _gizmo(canvas, o, k, layer_of, shadow: bool = False) -> None:
    """x/y/z move arrows from the screen point o, with a white point there. shadow: a soft dark edge under them, which
    keeps them apart from the silver blocks they cross."""
    from PIL import Image, ImageDraw, ImageFilter
    W = canvas.size[0]
    # drawn as a gizmo is drawn from a little to the side, so the three arrows stay apart at icon sizes
    dirs = ((0.98, 0.2, 112), (0.62, -0.78, 92), (-0.06, -1.0, 112))      # x, y, z: screen direction, length
    tips = [(o[0] + dx * n * k, o[1] + dy * n * k) for dx, dy, n in dirs]

    def arrows(d, fill_of, grow=0.0):                # grow: how much wider all round (for the shadow)
        for (tx, ty), col in zip(tips, AXES):
            dx, dy = tx - o[0], ty - o[1]
            n = math.hypot(dx, dy) or 1.0
            ux, uy = dx / n, dy / n
            head = 30 * k + grow
            base = (tx - ux * head, ty - uy * head)
            d.line([o, base], fill=fill_of(col), width=int(9 * k + 2 * grow))
            d.polygon([(tx + ux * grow, ty + uy * grow), (base[0] - uy * head * 0.55, base[1] + ux * head * 0.55),
                       (base[0] + uy * head * 0.55, base[1] - ux * head * 0.55)], fill=fill_of(col))
        r = 13 * k + grow
        d.ellipse((o[0] - r, o[1] - r, o[0] + r, o[1] + r), fill=fill_of((245, 246, 248)))

    if shadow:
        sh = Image.new("L", (W, W), 0)
        arrows(ImageDraw.Draw(sh), lambda c: 255, grow=3 * k)
        sh = sh.filter(ImageFilter.GaussianBlur(6 * k)).point(lambda v: v * 3 // 5)
        canvas.alpha_composite(layer_of((0, 0, 0), sh))
    arrows(ImageDraw.Draw(canvas), lambda c: c + (255,))


def make_icns(dest: str, work: str, variant: str = "prompt") -> None:
    """dest: the .icns file, made with iconutil from the drawn icon."""
    from PIL import Image
    iconset = os.path.join(work, f"{variant}.iconset")
    os.makedirs(iconset)
    big = draw_icon(1024, variant)
    for size in (16, 32, 128, 256, 512):
        for scale in (1, 2):
            px = size * scale
            name = f"icon_{size}x{size}{'@2x' if scale == 2 else ''}.png"
            big.resize((px, px), Image.LANCZOS).save(os.path.join(iconset, name))
    subprocess.run(["iconutil", "-c", "icns", iconset, "-o", dest], check=True)



# ---------------------------------------------------------------------------------------------------------------

def _write(path: str, text: str, mode: int = 0o644) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.chmod(path, mode)


def build(bundle: str, home: str, work: str) -> None:
    """Write the app at `bundle` (a new folder), pointing at the Chimera3D folder `home`."""
    contents = os.path.join(bundle, "Contents")
    macos, res = os.path.join(contents, "MacOS"), os.path.join(contents, "Resources")
    os.makedirs(macos)
    os.makedirs(res)
    with open(os.path.join(contents, "Info.plist"), "wb") as fh:
        plistlib.dump(info_plist(version()), fh)
    _write(os.path.join(contents, "PkgInfo"), "APPL????")
    _write(os.path.join(macos, APP), LAUNCHER, 0o755)
    _write(os.path.join(res, "Chimera3D.command"), COMMAND, 0o755)
    _write(os.path.join(res, "chimera3d_home.txt"), home + "\n")
    make_icns(os.path.join(res, f"{APP}.icns"), work)


def compile_studio(out: str) -> None:
    """tools/studio_app.swift -> the Studio's program (this Mac's architecture, macOS 13 or later)."""
    swiftc = shutil.which("swiftc")
    if not swiftc:
        raise SystemExit("error: Chimera3D Studio.app needs swiftc (Xcode, or the Command Line Tools: "
                         "xcode-select --install). Without it the Studio still runs in a browser: "
                         "python -m chimera3d.studio")
    arch = "arm64" if platform.machine() in ("arm64", "aarch64") else "x86_64"
    cmd = [swiftc, "-O", "-swift-version", "5", "-target", f"{arch}-apple-macos13.0", "-framework", "AppKit",
           "-framework", "WebKit", "-framework", "UniformTypeIdentifiers", STUDIO_SWIFT, "-o", out]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not os.path.isfile(out):
        raise SystemExit("error: swiftc could not build the Studio app:\n" + (r.stderr or r.stdout)[-3000:])


def build_studio(bundle: str, home: str, work: str) -> None:
    """Write Chimera3D Studio.app at `bundle` (a new folder), pointing at the Chimera3D folder `home`."""
    contents = os.path.join(bundle, "Contents")
    macos, res = os.path.join(contents, "MacOS"), os.path.join(contents, "Resources")
    os.makedirs(macos)
    os.makedirs(res)
    with open(os.path.join(contents, "Info.plist"), "wb") as fh:
        plistlib.dump(studio_info_plist(version()), fh)
    _write(os.path.join(contents, "PkgInfo"), "APPL????")
    compile_studio(os.path.join(macos, STUDIO_EXE))
    _write(os.path.join(res, "chimera3d_home.txt"), home + "\n")
    make_icns(os.path.join(res, f"{STUDIO_EXE}.icns"), work, "studio")
    if shutil.which("codesign"):            # an ad-hoc signature over the whole app, as Chimera's own apps have
        subprocess.run(["codesign", "--force", "--sign", "-", "--timestamp=none", bundle], check=True,
                       capture_output=True)


SPECS = {
    "prompt": {"name": APP, "id": BUNDLE_ID, "build": build, "needs": os.path.join("chimera3d", "prompt.py"),
               "does": "opens the Chimera3D prompt in Terminal"},
    "studio": {"name": STUDIO_APP, "id": STUDIO_ID, "build": build_studio,
               "needs": os.path.join("chimera3d", "studio", "__main__.py"),
               "does": "opens Chimera3D Studio in its own window"},
}


def bundle_id(app: str) -> str:
    try:
        with open(os.path.join(app, "Contents", "Info.plist"), "rb") as fh:
            return str(plistlib.load(fh).get("CFBundleIdentifier", ""))
    except (OSError, plistlib.InvalidFileException, ValueError):
        return ""


def install(folder: str, dry_run: bool = False, which: str = "prompt") -> str:
    """Make <folder>/Chimera3D.app (which='prompt') or <folder>/Chimera3D Studio.app (which='studio'); returns its
    path. Raises SystemExit with a message when it cannot."""
    spec = SPECS[which]
    folder = os.path.abspath(os.path.expanduser(folder))
    dest = os.path.join(folder, f"{spec['name']}.app")
    if not os.path.isfile(os.path.join(ROOT, spec["needs"])):
        raise SystemExit(f"error: {ROOT} has no {spec['needs']}: run this from a whole Chimera3D folder")
    if os.path.lexists(dest) and bundle_id(dest) != spec["id"]:
        raise SystemExit(f"error: {dest} is there and was not made by this script (bundle id "
                         f"{bundle_id(dest) or 'unknown'}): move it away first")
    if not os.path.isdir(folder):
        raise SystemExit(f"error: no folder {folder}")
    if dry_run:
        print(f"would: {'replace' if os.path.lexists(dest) else 'make'} {dest} ({spec['id']} {version()}): it "
              f"{spec['does']}, from {ROOT}")
        if not os.path.isfile(os.path.join(ROOT, ".venv", "bin", "python")):
            print(f"note: {ROOT}/.venv is missing: the app would use python3 from the PATH (run ./install.sh)")
        return dest
    with tempfile.TemporaryDirectory(prefix="c3d_app_") as work:
        staged = os.path.join(work, f"{spec['name']}.app")
        spec["build"](staged, ROOT, work)
        old = None
        if os.path.lexists(dest):                   # ours (checked above): keep it until the new one is in
            old = os.path.join(folder, f".{spec['name']}.app.old-{os.getpid()}")
            os.rename(dest, old)
        try:
            shutil.copytree(staged, dest, symlinks=True)
        except BaseException:
            if os.path.lexists(dest):
                shutil.rmtree(dest, ignore_errors=True)
            if old:
                os.rename(old, dest)
            raise
        if old:
            shutil.rmtree(old, ignore_errors=True)
    if os.path.basename(folder) == "Applications" and os.path.exists(LSREGISTER):
        subprocess.run([LSREGISTER, "-f", dest], check=False)   # (Spotlight and Launchpad see it at once)
    print(f"made {dest}: {spec['does']}, from {ROOT}")
    if not os.path.isfile(os.path.join(ROOT, ".venv", "bin", "python")):
        print(f"note: {ROOT}/.venv is missing: the app uses python3 from the PATH until ./install.sh makes it")
    return dest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="make_mac_app.py", description="Make Chimera3D.app and Chimera3D Studio.app "
                                                                     "(macOS)")
    ap.add_argument("--to", default="/Applications", help="the folder to put the apps in (default /Applications)")
    ap.add_argument("--only", choices=sorted(SPECS), help="make only this app (prompt or studio)")
    ap.add_argument("--dry-run", action="store_true", help="say what it would do, change nothing")
    ap.add_argument("--icon", metavar="PNG", help="only draw the icon, as a 1024 x 1024 PNG")
    a = ap.parse_args(argv)
    if a.icon:
        draw_icon(1024, a.only or "prompt").save(a.icon)
        print(f"wrote {a.icon}")
        return 0
    if sys.platform != "darwin" and not a.dry_run:
        print("error: these are macOS apps (elsewhere: ./c3d, python -m chimera3d.prompt and "
              "python -m chimera3d.studio)")
        return 1
    for which in ([a.only] if a.only else ["prompt", "studio"]):
        install(a.to, a.dry_run, which)
    return 0


if __name__ == "__main__":
    sys.exit(main())
