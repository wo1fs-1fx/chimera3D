"""Depth model registry and the only downloader.

Standard library only. Files are pinned to a repository revision and checked by size and sha256.
Layout on disk: ``<models_dir>/<key>/<path in the repo>``, for example
``models/da3-small/onnx/model.onnx`` (+ ``model.onnx_data`` beside it).

``fetch()`` is the only code that touches the network. Nothing else downloads: a missing model is a
:class:`ModelMissing` error whose message names the fetch command (``FETCH_HINT``, which a host such as
Chimera3D rewrites to its own command line).
"""
from __future__ import annotations

import difflib
import hashlib
import http.client
import os
import shutil
import socket
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

ENV_MODELS = "CHIMERA3D_MODELS"
DEFAULT_MODELS_DIR: Optional[str] = None      # a host may set this (Chimera3D: config.models_dir())
FETCH_HINT = "python -m splatgen fetch {short}"   # how to fetch, as the user types it in this host
URL = "https://huggingface.co/{repo}/resolve/{revision}/{path}"
USER_AGENT = "splatgen/0.1 (python urllib)"


class SplatgenError(Exception):
    """An error with a short message meant for people and small models (no traceback needed)."""


class ModelMissing(SplatgenError):
    def __init__(self, message: str, key: str = "", folder: str = ""):
        super().__init__(message)
        self.key = key
        self.folder = folder


class FetchError(SplatgenError):
    pass


@dataclass(frozen=True)
class ModelFile:
    path: str        # path inside the repo; also the path under <models_dir>/<key>/
    size: int        # bytes
    sha256: str


@dataclass(frozen=True)
class ModelSpec:
    key: str
    short: str                      # what people type: da3, da2, moge
    role: str                       # default | fallback | quality
    title: str
    licence: str
    repo: str
    revision: str
    files: Tuple[ModelFile, ...]
    kind: str                       # da3 | da2 | moge: selects pre/post-processing in depth.py
    predicts: str                   # one line for listings
    inputs: Tuple[str, ...]
    outputs: Tuple[str, ...]
    free_dims: Tuple[str, ...]      # symbolic input dims fixed per session (CoreML needs static shapes)
    net_long_side: Dict[str, int] = field(default_factory=dict)   # DA2/DA3: network input long side per detail
    tokens: Dict[str, int] = field(default_factory=dict)          # MoGe: num_tokens per detail
    aliases: Tuple[str, ...] = ()

    @property
    def size(self) -> int:
        return sum(f.size for f in self.files)

    def url(self, f: ModelFile) -> str:
        return URL.format(repo=self.repo, revision=self.revision, path=f.path)


# Sizes and sha256 (= Hugging Face LFS oid) from docs/research/depth-splat-research.md section 2.0,
# re-checked against downloaded copies on 2026-12-06.
MODELS: Dict[str, ModelSpec] = {
    "da3-small": ModelSpec(
        key="da3-small", short="da3", role="default", title="Depth Anything 3 Small", licence="Apache-2.0",
        repo="onnx-community/depth-anything-v3-small", revision="0b6a7f3bf5595f9950b91389e0da3a0de130324c",
        files=(ModelFile("onnx/model.onnx", 640_691,
                         "396008798244a074297fd88e450433b1357fc687f534939375c804ded86e7b2a"),
               ModelFile("onnx/model.onnx_data", 104_702_464,
                         "802bb24741e67f5bb2b369fc64d40afe11439cc895d676d658d65cfb75c9860f")),
        kind="da3", predicts="depth + camera + confidence, fast",
        inputs=("pixel_values",), outputs=("predicted_depth", "confidence", "extrinsics", "intrinsics"),
        free_dims=("batch_size", "num_images", "height", "width"),
        net_long_side={"draft": 336, "normal": 504, "high": 756},
        aliases=("da3", "da3small", "dav3", "v3", "depthanything3", "depthanythingv3", "depthanything3small")),
    "da2-small": ModelSpec(
        key="da2-small", short="da2", role="fallback", title="Depth Anything V2 Small", licence="Apache-2.0",
        repo="onnx-community/depth-anything-v2-small", revision="4472b7362082ad9968fee890ca0f1e5aca36b93d",
        files=(ModelFile("onnx/model.onnx", 99_060_839,
                         "afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c"),),
        kind="da2", predicts="relative depth (camera guessed), fast",
        inputs=("pixel_values",), outputs=("predicted_depth",),
        free_dims=("batch_size", "height", "width"),
        net_long_side={"draft": 336, "normal": 518, "high": 770},
        aliases=("da2", "da2small", "dav2", "v2", "depthanything2", "depthanythingv2", "depthanythingv2small")),
    "moge2-vits": ModelSpec(
        key="moge2-vits", short="moge", role="quality", title="MoGe-2 ViT-S (normals)", licence="MIT",
        repo="Ruicheng/moge-2-vits-normal-onnx", revision="e50ffda41565591092adea54c6ac83d6212e1e23",
        files=(ModelFile("model.onnx", 140_852_051,
                         "24eacb5dc7a2c54c7bc98f7de085ffbed79ad006ea5b664c2c2cdc02ff3a52f0"),),
        kind="moge", predicts="3D points + normals + sky mask, slower",
        inputs=("image", "num_tokens"), outputs=("points", "normal", "mask", "scale"),
        free_dims=("batch_size", "height", "width"),
        tokens={"draft": 1200, "normal": 1800, "high": 2500},
        aliases=("moge", "moge2", "moge-2", "mogev2", "moge2vits", "moge2s", "mogevits", "moge2vitsnormal")),
}
ORDER = ("da3-small", "da2-small", "moge2-vits")
DEFAULT = "da3-small"


# --------------------------------------------------------------------------------------------- lookup
def _norm(name: str) -> str:
    return "".join(ch for ch in str(name).strip().lower() if ch.isalnum())


def resolve_key(name: Optional[str]) -> str:
    """'da3', 'DA3-Small', 'depth-anything-v2', 'moge2' ... -> registry key. Errors list the choices."""
    if name is None or str(name).strip().lower() in ("", "auto", "default"):
        return DEFAULT
    n = _norm(name)
    for key, spec in MODELS.items():
        if n in (_norm(key), _norm(spec.short)) or n in spec.aliases:
            return key
    pool = {}
    for key, spec in MODELS.items():
        for a in (key, spec.short) + spec.aliases:
            pool[_norm(a)] = key
    close = difflib.get_close_matches(n, list(pool), n=1, cutoff=0.6)
    if close:
        return pool[close[0]]
    raise SplatgenError(f"unknown depth model '{name}'. choose da3, da2 or moge")


def short_name(key: str) -> str:
    return MODELS[key].short if key in MODELS else key


def resolve_dir(folder: Optional[str] = None, default: Optional[str] = None) -> str:
    """The folder that holds the weights: the argument, else env CHIMERA3D_MODELS, else the caller's
    default, else DEFAULT_MODELS_DIR (set by a host), else ~/.cache/splatgen/models."""
    for d in (folder, os.environ.get(ENV_MODELS), default, DEFAULT_MODELS_DIR):
        if d:
            return os.path.abspath(os.path.expanduser(str(d)))
    return os.path.join(os.path.expanduser("~"), ".cache", "splatgen", "models")


def file_paths(key: str, folder: Optional[str] = None) -> List[str]:
    spec = MODELS[key]
    root = resolve_dir(folder)
    return [os.path.join(root, spec.key, *f.path.split("/")) for f in spec.files]


def installed(key: str, folder: Optional[str] = None) -> bool:
    """All files present with the expected size (sha256 is checked by fetch, not on every run)."""
    spec = MODELS[key]
    for f, p in zip(spec.files, file_paths(key, folder)):
        try:
            if os.path.getsize(p) != f.size:
                return False
        except OSError:
            return False
    return True


def fetch_hint(key: str) -> str:
    return FETCH_HINT.format(short=short_name(key), key=key)


def _mb(n: int) -> str:
    return f"{n / 1e6:.0f} MB"


def model_path(key: str, models_dir: Optional[str] = None, default: Optional[str] = None) -> str:
    """Path of the model's .onnx graph. Raises ModelMissing (naming the fetch command) when it is not there."""
    key = resolve_key(key)
    spec = MODELS[key]
    folder = resolve_dir(models_dir, default)
    paths = file_paths(key, folder)
    if installed(key, folder):
        return paths[0]
    partial = [os.path.basename(p) for p, f in zip(paths, spec.files)
               if os.path.exists(p) and os.path.getsize(p) != f.size]
    why = f" ({', '.join(partial)} is incomplete)" if partial else ""
    others = [k for k in ORDER if k != key and installed(k, folder)]
    alt = f", or use --model {short_name(others[0])} (installed)" if others else ""
    raise ModelMissing(f"{spec.short} ({spec.key}) depth model is not installed{why}. type: {fetch_hint(key)} "
                       f"({_mb(spec.size)}, once){alt}", key=key, folder=folder)


def first_installed(folder: Optional[str] = None) -> Optional[str]:
    for k in ORDER:
        if installed(k, folder):
            return k
    return None


def list_models(folder: Optional[str] = None) -> List[dict]:
    root = resolve_dir(folder)
    out = []
    for k in ORDER:
        s = MODELS[k]
        out.append({"key": k, "short": s.short, "role": s.role, "title": s.title, "licence": s.licence,
                    "bytes": s.size, "installed": installed(k, root), "predicts": s.predicts,
                    "path": os.path.join(root, k), "repo": s.repo, "revision": s.revision})
    return out


# --------------------------------------------------------------------------------------------- download
def _sha256_file(path: str, h=None, chunk: int = 1 << 20):
    h = h or hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h


def tidy_sidecar(path: str) -> None:
    """exFAT/FAT volumes on macOS get a '._name' sidecar for every file we write (extended attributes):
    remove the one for this file (the project's SSD rule: no '._*' litter)."""
    if sys.platform != "darwin":
        return
    side = os.path.join(os.path.dirname(path), "._" + os.path.basename(path))
    try:
        if os.path.isfile(side):
            os.remove(side)
    except OSError:
        pass


def ensure_dir(path: str) -> str:
    """os.makedirs(path, exist_ok=True), then remove the '._' sidecar of every folder it had to create
    (macOS writes one per new folder on exFAT/FAT drives such as the project SSD)."""
    path = os.path.abspath(path)
    missing, p = [], path
    while not os.path.isdir(p):
        missing.append(p)
        parent = os.path.dirname(p)
        if parent == p:
            break
        p = parent
    os.makedirs(path, exist_ok=True)
    for d in missing:
        tidy_sidecar(d)
    return path


def _network_error(e: BaseException, url: str, key: str, dest: str) -> FetchError:
    reason = getattr(e, "reason", None) or e
    host = url.split("/")[2] if "://" in url else url
    files = " + ".join(f.path for f in MODELS[key].files) if key in MODELS else "the files"
    return FetchError(f"no network: could not reach {host} ({reason}). when online, type: {fetch_hint(key)}. "
                      f"or copy {files} into {os.path.join(dest, key)}")


def _interrupted(e: BaseException, name: str, done: int, key: str) -> FetchError:
    why = (str(e).strip().splitlines() or [type(e).__name__])[0][:80] or type(e).__name__
    return FetchError(f"download of {name} was interrupted after {done / 1e6:.1f} MB ({why}). "
                      f"the part is kept: type again to resume: {fetch_hint(key)}")


def _download(url: str, final: str, f: ModelFile, key: str, dest: str, progress, done_before: int, total: int,
              timeout: float) -> int:
    """Download one file to final+'.part' (resuming a partial one), check size + sha256, then rename."""
    part = final + ".part"
    ensure_dir(os.path.dirname(final))
    h = hashlib.sha256()
    have = 0
    if os.path.exists(part):
        have = os.path.getsize(part)
        if have > f.size:
            os.remove(part)
            have = 0
        elif have:
            _sha256_file(part, h)
    headers = {"User-Agent": USER_AGENT}
    if have:
        headers["Range"] = f"bytes={have}-"
    req = urllib.request.Request(url, headers=headers)
    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        if e.code == 416 and have == f.size:      # the part is already complete
            resp = None
        else:
            raise FetchError(f"download failed: HTTP {e.code} for {url}. try again later: {fetch_hint(key)}")
    except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError, OSError,
            http.client.HTTPException) as e:
        raise _network_error(e, url, key, dest)
    got = 0
    if resp is not None:
        status = getattr(resp, "status", None) or getattr(resp, "code", 200)
        mode = "ab"
        if have and status != 206:                # server ignored the range: start over
            h = hashlib.sha256()
            have = 0
            mode = "wb"
        elif not have:
            mode = "wb"
        last = time.time()
        try:
            with resp, open(part, mode) as out:
                while True:
                    try:
                        b = resp.read(1 << 20)
                    except (OSError, http.client.HTTPException) as e:   # dropped connection, timeout, TLS
                        out.flush()
                        raise _interrupted(e, os.path.basename(final), have + got, key)
                    if not b:
                        break
                    out.write(b)
                    h.update(b)
                    got += len(b)
                    if have + got > f.size:
                        break
                    if progress and time.time() - last > 0.25:
                        progress(done_before + have + got, total, os.path.basename(final))
                        last = time.time()
        except FetchError:
            raise
        except OSError as e:                                  # opening or writing the .part file
            raise FetchError(f"could not write {part}: {e.strerror or e}. free some space or choose another "
                             f"models folder (env {ENV_MODELS})")
    size = os.path.getsize(part) if os.path.exists(part) else 0
    if size != f.size:
        if size > f.size:
            os.remove(part)
        tidy_sidecar(part)
        raise FetchError(f"download of {os.path.basename(final)} stopped at {size:,} of {f.size:,} bytes. "
                         f"type again to resume: {fetch_hint(key)}")
    digest = h.hexdigest()
    if digest != f.sha256:
        os.remove(part)
        tidy_sidecar(part)
        raise FetchError(f"checksum mismatch for {os.path.basename(final)} (got {digest[:12]}.., want "
                         f"{f.sha256[:12]}..): the download was damaged and was deleted. type again: {fetch_hint(key)}")
    os.replace(part, final)
    tidy_sidecar(part)
    tidy_sidecar(final)
    if progress:
        progress(done_before + f.size, total, os.path.basename(final))
    return got


def fetch(key: str, dest: Optional[str] = None, progress: Optional[Callable[[int, int, str], None]] = None,
          timeout: float = 60.0, verify_existing: bool = True) -> dict:
    """Download one model's files into <dest>/<key>/ with size + sha256 checks and atomic renames.

    The ONLY function that uses the network. Resumes a partial '.part' file. Files already present with
    the right size (and sha256 when verify_existing) are skipped. progress(done_bytes, total_bytes, name).
    Returns {"key", "dir", "files", "downloaded", "skipped", "bytes", "seconds"}."""
    key = resolve_key(key)
    spec = MODELS[key]
    dest = resolve_dir(dest)
    t0 = time.time()
    finals = file_paths(key, dest)
    todo = []
    skipped = 0
    for f, final in zip(spec.files, finals):
        if os.path.exists(final) and os.path.getsize(final) == f.size:
            if not verify_existing or _sha256_file(final).hexdigest() == f.sha256:
                skipped += 1
                continue
            try:
                os.remove(final)                  # wrong content: fetch again
            except OSError as e:
                raise FetchError(f"{final} is damaged (sha256 mismatch) and cannot be deleted ({e.strerror or e}). "
                                 "delete it, then fetch again")
        todo.append((f, final))
    need = sum(f.size - (os.path.getsize(p + ".part") if os.path.exists(p + ".part") else 0) for f, p in todo)
    if todo:
        try:
            for _, final in todo:
                ensure_dir(os.path.dirname(final))
        except OSError as e:
            raise FetchError(f"cannot write to {os.path.join(dest, key)} ({e.strerror or e}). choose a models "
                             f"folder you can write: env {ENV_MODELS}")
        try:
            free = shutil.disk_usage(os.path.join(dest, key)).free
        except OSError:
            free = None
        if free is not None and free < need + (50 << 20):
            raise FetchError(f"not enough free space in {dest}: need {_mb(need)}, have {_mb(free)}")
    total = sum(f.size for f, _ in todo)
    done = 0
    got = 0
    for f, final in todo:
        got += _download(spec.url(f), final, f, key, dest, progress, done, total, timeout)
        done += f.size
    return {"key": key, "dir": os.path.join(dest, key), "files": finals, "downloaded": len(todo),
            "skipped": skipped, "bytes": got, "seconds": round(time.time() - t0, 2)}
