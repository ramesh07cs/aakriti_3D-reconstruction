"""Per-object/session lock file with stale-lock (dead process) detection."""
import json
import os
import socket
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .errors import LockError


def pid_alive(pid):
    """True if a process with this pid exists. Never signals the process."""
    if not isinstance(pid, int) or pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenProcess.restype = wintypes.HANDLE
        handle = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return ctypes.get_last_error() == 5  # access denied => exists
        try:
            code = wintypes.DWORD()
            if not k32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return True
            return code.value == 259  # STILL_ACTIVE
        finally:
            k32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class SessionLock:
    def __init__(self, path):
        self.path = Path(path)
        self.token = None
        self.broke_stale = None

    @property
    def held(self):
        return self.token is not None

    def _read_holder(self):
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def acquire(self):
        if self.held:
            raise LockError(f"lock already held by this object: {self.path}")
        for _ in range(2):
            token = uuid.uuid4().hex
            info = {"pid": os.getpid(), "host": socket.gethostname(), "token": token,
                    "acquired": datetime.now(timezone.utc).isoformat(timespec="seconds")}
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                holder = self._read_holder()
                same_host = holder and holder.get("host") == socket.gethostname()
                if holder and same_host and not pid_alive(holder.get("pid")):
                    # Holder died without releasing: move the stale lock aside, then retry once.
                    os.replace(self.path, self.path.with_name(self.path.name + "." + token + ".stale"))
                    self.broke_stale = holder
                    continue
                raise LockError(f"session is locked by {holder or 'unknown holder'}: {self.path}") from None
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(info, f)
                f.flush()
                os.fsync(f.fileno())
            self.token = token
            return self
        raise LockError(f"could not acquire lock after clearing a stale lock: {self.path}")

    def release(self):
        if not self.held:
            return
        holder = self._read_holder()
        if holder and holder.get("token") == self.token:
            os.unlink(self.path)
        self.token = None

    def __enter__(self):
        return self.acquire()

    def __exit__(self, *exc):
        self.release()
        return False
