import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from aakriti_pipeline.errors import LockError
from aakriti_pipeline.locking import SessionLock, pid_alive


def dead_pid():
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    return p.pid


class LockTests(unittest.TestCase):
    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.addCleanup(self._t.cleanup)
        self.path = Path(self._t.name) / "session.lock"

    def test_acquire_and_release(self):
        lock = SessionLock(self.path)
        with lock:
            self.assertTrue(lock.held and self.path.exists())
            self.assertEqual(json.loads(self.path.read_text())["pid"], os.getpid())
        self.assertFalse(lock.held or self.path.exists())

    def test_exclusive(self):
        a, b = SessionLock(self.path), SessionLock(self.path)
        a.acquire()
        with self.assertRaises(LockError):
            b.acquire()
        with self.assertRaises(LockError):
            a.acquire()  # not re-entrant
        a.release()
        b.acquire()
        b.release()

    def test_release_is_idempotent_and_ownership_checked(self):
        a = SessionLock(self.path)
        a.release()  # never acquired: no-op
        a.acquire()
        self.path.write_text(json.dumps({"token": "someone-else", "pid": os.getpid(), "host": "x"}))
        a.release()  # does not delete another holder's lock
        self.assertTrue(self.path.exists())

    def test_stale_lock_from_dead_process_is_broken(self):
        import socket
        self.path.write_text(json.dumps({"pid": dead_pid(), "host": socket.gethostname(), "token": "t"}))
        lock = SessionLock(self.path)
        lock.acquire()
        self.assertEqual(lock.broke_stale["token"], "t")
        self.assertEqual(len(list(self.path.parent.glob("session.lock.*.stale"))), 1)  # preserved
        lock.release()

    def test_lock_from_live_process_or_other_host_is_respected(self):
        import socket
        self.path.write_text(json.dumps({"pid": os.getpid(), "host": socket.gethostname(), "token": "t"}))
        with self.assertRaises(LockError):
            SessionLock(self.path).acquire()
        self.path.write_text(json.dumps({"pid": dead_pid(), "host": "another-host", "token": "t"}))
        with self.assertRaises(LockError):
            SessionLock(self.path).acquire()
        self.path.write_text("garbage")
        with self.assertRaises(LockError):
            SessionLock(self.path).acquire()

    def test_pid_alive(self):
        self.assertTrue(pid_alive(os.getpid()))
        self.assertFalse(pid_alive(dead_pid()))
        self.assertFalse(pid_alive(0))
        self.assertFalse(pid_alive("x"))


if __name__ == "__main__":
    unittest.main()
