"""Path resolution and write protection.

All writes must land inside ``runs/<object>/<session>/`` or ``data/objects/<object>/<session>/``
and must not touch any file listed in the frozen baseline manifest. Rejects traversal,
absolute paths, Windows-unsafe names, symlinks/junctions (reparse points) and paths that
resolve outside the project root.
"""
import os
import re
import stat
from pathlib import Path, PurePosixPath

from .baseline import load_manifest
from .config import RESERVED_NAMES, validate_identifier
from .errors import PathSafetyError, ProtectedPathError

_BAD_CHARS = re.compile(r'[<>:"|?*\x00-\x1f]')
FILE_ATTRIBUTE_REPARSE_POINT = 0x400


def is_reparse(path):
    """True for symlinks and Windows junctions/other reparse points."""
    try:
        st = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISLNK(st.st_mode) or bool(getattr(st, "st_file_attributes", 0)
                                            & FILE_ATTRIBUTE_REPARSE_POINT)


def check_component(part):
    if part in ("", ".", ".."):
        raise PathSafetyError(f"unsafe path component {part!r}")
    if _BAD_CHARS.search(part) or "\\" in part:
        raise PathSafetyError(f"unsafe characters in path component {part!r}")
    if part != part.rstrip(" ."):
        raise PathSafetyError(f"path component ends with space or dot: {part!r}")
    if part.split(".")[0].lower() in RESERVED_NAMES:
        raise PathSafetyError(f"reserved device name in path: {part!r}")


class PathGuard:
    def __init__(self, root, protected_manifest_dir=None):
        self.root = Path(os.path.realpath(root))
        self._root_norm = os.path.normcase(str(self.root))
        self.protected = set()
        if protected_manifest_dir is not None:
            rows, _ = load_manifest(protected_manifest_dir)
            self.protected = {p.casefold() for p in rows}

    # -- resolution -------------------------------------------------------------------
    def to_rel(self, path):
        """Project-relative posix path of ``path``; rejects anything outside the root."""
        raw = str(path)
        if ".." in re.split(r"[\\/]", raw):
            raise PathSafetyError(f"path traversal rejected: {raw!r}")
        for seg in re.split(r"[\\/]", raw):  # abspath() silently strips trailing dots/spaces
            if seg not in ("", ".") and not re.fullmatch(r"[A-Za-z]:", seg):
                check_component(seg)
        p = Path(os.path.abspath(raw if os.path.isabs(raw) else self.root / raw))
        norm = os.path.normcase(str(p))
        if norm != self._root_norm and not norm.startswith(self._root_norm + os.sep):
            raise PathSafetyError(f"path outside project root: {raw!r}")
        rel = PurePosixPath(*p.relative_to(self.root).parts) if norm != self._root_norm else PurePosixPath()
        for part in rel.parts:
            check_component(part)
        return rel.as_posix()

    def resolve(self, path):
        """Absolute path for a project path; no reparse points on the way (existing parts)."""
        rel = self.to_rel(path)
        cur = self.root
        for part in PurePosixPath(rel).parts:
            cur = cur / part
            if is_reparse(cur):
                raise PathSafetyError(f"symlink/junction in path rejected: {cur}")
        real = os.path.normcase(os.path.realpath(cur))
        if real != self._root_norm and not real.startswith(self._root_norm + os.sep):
            raise PathSafetyError(f"path resolves outside project root: {path!r}")
        return self.root / rel

    # -- namespaces -------------------------------------------------------------------
    def run_root(self, object_id, session_id):
        validate_identifier(object_id, "object")
        validate_identifier(session_id, "session")
        return self.root / "runs" / object_id / session_id

    def data_root(self, object_id, session_id):
        validate_identifier(object_id, "object")
        validate_identifier(session_id, "session")
        return self.root / "data" / "objects" / object_id / session_id

    def ensure_namespace(self, object_id, session_id):
        """Create (idempotently) the session directories; refuse case-variant collisions."""
        for base, new in ((self.root / "runs", self.run_root(object_id, session_id)),
                          (self.root / "data" / "objects", self.data_root(object_id, session_id))):
            for level, name in enumerate((object_id, session_id)):
                parent = base if level == 0 else base / object_id
                if parent.is_dir():
                    clash = [e for e in os.listdir(parent) if e.casefold() == name.casefold() and e != name]
                    if clash:
                        raise PathSafetyError(f"case-insensitive name collision in {parent}: {clash}")
            self.resolve(new)
            new.mkdir(parents=True, exist_ok=True)
            self.resolve(new)  # re-check after creation
        return self.run_root(object_id, session_id), self.data_root(object_id, session_id)

    # -- write protection -------------------------------------------------------------
    def is_protected(self, rel):
        return rel.casefold() in self.protected

    def check_write(self, path, object_id, session_id, overwrite=False):
        """Validate a write target; returns the absolute path or raises."""
        target = self.resolve(path)
        rel = self.to_rel(target)
        if self.is_protected(rel):
            raise ProtectedPathError(f"write to protected baseline file rejected: {rel}")
        parts = PurePosixPath(rel).parts
        ns = (("runs", object_id, session_id), ("data", "objects", object_id, session_id))
        if not any(parts[:len(n)] == n and len(parts) > len(n) for n in ns):
            raise ProtectedPathError(
                f"write outside the {object_id}/{session_id} namespace rejected: {rel}")
        if target.exists() and (target.is_dir() or not overwrite):
            raise PathSafetyError(f"refusing to overwrite existing path: {rel}")
        return target

    # -- consolidated research results -----------------------------------------------
    def results_root(self, experiment_id, object_id, session_id):
        for value, kind in ((experiment_id, "experiment_id"), (object_id, "object"),
                            (session_id, "session")):
            validate_identifier(value, kind)
        return self.root / "results" / experiment_id / object_id / session_id

    def check_results_write(self, path, experiment_id, object_id, session_id):
        """Write guard for immutable result records: results/<experiment>/<object>/<session>/ only,
        never a protected baseline file, never an existing path."""
        target = self.resolve(path)
        rel = self.to_rel(target)
        if self.is_protected(rel):
            raise ProtectedPathError(f"write to protected baseline file rejected: {rel}")
        base = ("results", experiment_id, object_id, session_id)
        parts = PurePosixPath(rel).parts
        if parts[:4] != base or len(parts) <= 4:
            raise ProtectedPathError(f"results write outside {'/'.join(base)}/ rejected: {rel}")
        if target.exists():
            raise PathSafetyError(f"refusing to overwrite existing result record: {rel}")
        return target
