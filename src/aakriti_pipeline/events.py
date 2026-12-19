"""Structured JSON-lines event log (append-only)."""
import json
import os
from datetime import datetime, timezone
from pathlib import Path


class EventLog:
    def __init__(self, path, object_id, session_id):
        self.path = Path(path)
        self.object_id = object_id
        self.session_id = session_id

    def emit(self, event, stage=None, attempt=None, **details):
        record = {"ts": datetime.now(timezone.utc).isoformat(timespec="microseconds"),
                  "event": event, "object": self.object_id, "session": self.session_id,
                  "stage": stage, "attempt": attempt, "pid": os.getpid(), "details": details}
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())
        return record

    def read(self):
        if not self.path.exists():
            return []
        with open(self.path, "r", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
