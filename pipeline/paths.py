"""Media path <-> file URI conversion for FCP 7 XML, Windows and POSIX.

Pure path logic. It must stay dependency-free: fix_paths.py embeds this file's source verbatim,
so the script that runs on the user's machine uses exactly the code the tests exercise.
"""
import re
from pathlib import PurePosixPath, PureWindowsPath
from urllib.parse import quote, unquote, urlparse

BUNDLE_MARKER = "project_bundle"
_WIN_DRIVE_PATH = re.compile(r"^[A-Za-z]:[\\/]")
_URI_WIN_DRIVE = re.compile(r"^/([A-Za-z]):(/.*)?$")


def is_windows_path(s) -> bool:
    return bool(_WIN_DRIVE_PATH.match(str(s)))


def flavour(s):
    return PureWindowsPath if is_windows_path(s) else PurePosixPath


def to_uri(path) -> str:
    """Build a file URI. Windows drive letters become C%3A, the form Premiere writes."""
    s = str(path)
    if is_windows_path(s):
        p = PureWindowsPath(s)
        segs = [quote(part, safe="") for part in p.parts[1:]]
        return "file://localhost/" + p.drive.replace(":", "%3A") + "/" + "/".join(segs)
    p = PurePosixPath(s)
    return "file://localhost" + "/".join([""] + [quote(part, safe="") for part in p.parts[1:]])


def from_uri(uri: str) -> str:
    """Decode a file URI to a native path string. Windows drive URIs keep their drive letter."""
    u = urlparse(uri)
    if u.scheme != "file":
        raise ValueError(f"not a file URI: {uri!r}")
    raw = unquote(u.path)
    m = _URI_WIN_DRIVE.match(raw)
    if m:
        rest = (m.group(2) or "/").replace("/", "\\")
        return f"{m.group(1).upper()}:{rest}"
    return raw


def _same(a, b, windows):
    return a.casefold() == b.casefold() if windows else a == b


def relative_parts(path: str, root: str):
    """Parts of `path` below `root`, or None when it is not inside `root`.

    Falls back to the part after the bundle folder name, so a bundle moved without updating
    built_root still resolves.
    """
    pcls, rcls = flavour(path), flavour(root)
    if pcls is rcls:
        windows = pcls is PureWindowsPath
        pp, rp = pcls(path).parts, rcls(root).parts
        if len(pp) >= len(rp) and all(_same(a, b, windows) for a, b in zip(rp, pp)):
            return tuple(pp[len(rp):])
    parts = pcls(path).parts
    for i, part in enumerate(parts):
        if _same(part, BUNDLE_MARKER, pcls is PureWindowsPath):
            return tuple(parts[i + 1:])
    return None


def remap_uri(uri: str, old_root: str, new_root: str):
    """Return the URI of the same media file under new_root, or None if it is not in the bundle."""
    rel = relative_parts(from_uri(uri), old_root)
    if rel is None:
        return None
    base = flavour(new_root)(new_root)
    return to_uri(base.joinpath(*rel))
