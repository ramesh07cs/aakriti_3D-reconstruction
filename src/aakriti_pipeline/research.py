"""Research record contract: every Level 1-3 stage attempt preserves identity, methodology,
parameters, environment, provenance hashes, measurements, runtime/resources, artifacts,
warnings, validation results, review status, failures, observations and limitations.

Unavailable information is recorded explicitly (``unavailable``); nothing is fabricated.
"""
import ctypes
import importlib.metadata
import importlib.util
import os
import platform
import shutil
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone

from .errors import ConfigError, PipelineError
from .fileio import sha256_file
from .methodology import METHODOLOGY_VERSION, REUSED_MODULES

SCHEMA = "aakriti.research_record/1"
EXECUTION_CLASSES = ("real", "synthetic")
INFERENCE_KINDS = ("actual", "mock", "not_applicable")
PACKAGES = ("numpy", "Pillow", "opencv-python", "networkx", "scipy", "rembg", "onnxruntime")


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def package_versions():
    out = {}
    for name in PACKAGES:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None  # not installed in this interpreter
    return out


def _memory_status():
    """(total_bytes, available_bytes) or (None, None)."""
    try:
        if os.name == "nt":
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(stat)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            return int(stat.ullTotalPhys), int(stat.ullAvailPhys)
        pages, avail = os.sysconf("SC_PHYS_PAGES"), os.sysconf("SC_AVPHYS_PAGES")
        size = os.sysconf("SC_PAGE_SIZE")
        return pages * size, avail * size
    except (OSError, ValueError, AttributeError):
        return None, None


def _peak_memory_bytes():
    try:
        if os.name == "nt":
            from ctypes import wintypes

            class COUNTERS(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                            ("PeakPagefileUsage", ctypes.c_size_t)]
            counters = COUNTERS()
            counters.cb = ctypes.sizeof(counters)
            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel.GetCurrentProcess.restype = wintypes.HANDLE
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(COUNTERS), wintypes.DWORD]
            if psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
                return int(counters.PeakWorkingSetSize)
            return None
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(peak) * (1 if sys.platform == "darwin" else 1024)
    except Exception:
        return None


def environment():
    total, available = _memory_status()
    return {"python": sys.version.split()[0], "python_executable": sys.executable,
            "platform": platform.platform(), "machine": platform.machine(),
            "cpu_count": os.cpu_count(), "total_memory_bytes": total,
            "available_memory_bytes_at_start": available, "packages": package_versions()}


def reused_module_hashes():
    out = {}
    for name in REUSED_MODULES:
        spec = importlib.util.find_spec(f"aakriti.{name}")
        out[f"aakriti/{name}.py"] = sha256_file(spec.origin) if spec and spec.origin else None
    return out


class ResearchRecord:
    def __init__(self, session, stage, execution_class, inference, parameters, human_review_required):
        if execution_class not in EXECUTION_CLASSES:
            raise ConfigError(f"execution_class must be one of {EXECUTION_CLASSES}")
        if inference not in INFERENCE_KINDS:
            raise ConfigError(f"inference must be one of {INFERENCE_KINDS}")
        if inference == "mock" and execution_class != "synthetic":
            raise ConfigError("mock inference is only allowed in synthetic execution")
        self.session, self.stage = session, stage
        self.execution_class, self.inference = execution_class, inference
        self.parameters = parameters or {}
        self.human_review_required = human_review_required
        self.measurements, self.warnings, self.validation = {}, [], []
        self.observations, self.limitations, self.unavailable = [], [], {}
        self.failure = None
        self.started_at = _now()
        self._t0 = time.perf_counter()
        self.environment = environment()
        self.methodology_version = METHODOLOGY_VERSION

    # -- content ----------------------------------------------------------------------
    def measure(self, name, value, unit=None):
        self.measurements[name] = {"value": value, "unit": unit}

    def warn(self, message):
        self.warnings.append(str(message))

    def validate(self, check, passed, detail=""):
        self.validation.append({"check": check, "passed": bool(passed), "detail": str(detail)})
        return bool(passed)

    def observe(self, text):
        self.observations.append(str(text))

    def limit(self, text):
        self.limitations.append(str(text))

    def mark_unavailable(self, field, reason):
        self.unavailable[field] = reason

    def mark_failed(self, failure_type, message, detail=None):
        """End the stage FAILED without raising (outputs are preserved)."""
        if self.failure is None:
            self.failure = {"type": failure_type, "message": str(message), "detail": detail}

    @property
    def validation_passed(self):
        return all(v["passed"] for v in self.validation)

    # -- output -----------------------------------------------------------------------
    def document(self, run, status):
        s, cfg = self.session, self.session.config
        attempt = s.state.attempt(self.stage, run.attempt)
        total, available = _memory_status()
        end = _now()
        return {
            "schema": SCHEMA,
            "identity": {"experiment_id": cfg.experiment_id, "object": cfg.object_id,
                         "session": cfg.session_id, "stage": self.stage, "attempt": run.attempt,
                         "run_dir": s.guard.to_rel(run.run_dir)},
            "methodology_version": self.methodology_version,
            "execution_class": self.execution_class,
            "inference": self.inference,
            "parameters": self.parameters,
            "environment": self.environment,
            "provenance": {"config_sha256": attempt["config_sha256"], "script": attempt["script"],
                           "reused_modules": reused_module_hashes(),
                           "inputs": [{k: i.get(k) for k in ("kind", "path", "sha256", "size_bytes",
                                                             "stage", "attempt", "role", "from_stage")}
                                      for i in attempt["inputs"]]},
            "measurements": self.measurements,
            "runtime": {"started_at": self.started_at, "ended_at": end,
                        "seconds": time.perf_counter() - self._t0},
            "resources": {"available_memory_bytes_at_end": available,
                          "peak_working_set_bytes": _peak_memory_bytes(),
                          "disk_free_bytes_project_drive": shutil.disk_usage(s.guard.root).free,
                          "gpu": self._gpu_resources()},
            "artifacts": [{k: r[k] for k in ("path", "sha256", "size_bytes", "role")}
                          for r in run._outputs.values()],
            "warnings": self.warnings,
            "validation": self.validation,
            "human_review": {"required": self.human_review_required,
                             "status": "PENDING" if self.human_review_required else "NOT_REQUIRED",
                             "note": "Approval is recorded only in pipeline_state.json by a named human."
                             if self.human_review_required else None},
            "outcome": {"status": status, "failure": self.failure},
            "observations": self.observations,
            "limitations": self.limitations,
            "unavailable": self.unavailable,
        }

    def _gpu_resources(self):
        if self.methodology_version == METHODOLOGY_VERSION:
            return {"available": False, "reason": "not measured; Levels 1-3 use CPU only"}
        peak = self.measurements.get("peak_gpu_mib", {}).get("value")
        return {"available": peak is not None, "peak_allocated_mib": peak,
                "reason": None if peak is not None else "No device allocation measurement recorded"}


@contextmanager
def stage_run(session, stage, *, script, upstream=(), external_inputs=(), parameters=None,
              execution_class, inference="not_applicable", requires_approval=False,
              methodology_version=METHODOLOGY_VERSION):
    """Run one stage attempt with a complete research record, preserving failures.

    ``requires_approval`` stages must be listed in ``config.approval_stages``; they then end in
    NEEDS_APPROVAL and can only pass through ``Session.approve``. A PipelineError raised inside the
    block (and ``rec.mark_failed``) ends the attempt FAILED with everything preserved; the caller reads the
    resulting status. Inputs that cannot be accepted (missing/stale/unapproved upstream) are rejected by
    ``start_stage`` before any attempt exists and raise.
    """
    if requires_approval and stage not in session.config.approval_stages:
        raise ConfigError(f"stage {stage} requires human approval: add it to approval_stages")
    review = stage in session.config.approval_stages
    rec = ResearchRecord(session, stage, execution_class, inference, parameters, review)  # validates labels
    rec.methodology_version = methodology_version
    labels = {"execution_class": execution_class, "inference": inference,
              "experiment_id": session.config.experiment_id}
    run = session.start_stage(stage, script, upstream=upstream, external_inputs=external_inputs, labels=labels)
    error = None
    try:
        yield run, rec
    except BaseException as exc:  # preserve the failure, then re-raise
        error = exc
        rec.mark_failed(type(exc).__name__, str(exc))
    status = "FAILED" if rec.failure else ("NEEDS_APPROVAL" if review else "PASSED")
    try:
        run.write_json("research_record.json", rec.document(run, status), role="research_record")
    except BaseException as exc:
        if error is None:
            error = exc
        rec.mark_failed(type(exc).__name__, f"research record could not be written: {exc}")
    if rec.failure:
        run.fail(rec.failure["message"], rec.failure["type"], rec.failure["detail"])
        # Expected research/infrastructure failures are recorded as a FAILED attempt and reported through
        # the returned status; unexpected errors (bugs, interrupts) are re-raised after being recorded.
        if error is not None and not isinstance(error, PipelineError):
            raise error
    else:
        run.succeed()
