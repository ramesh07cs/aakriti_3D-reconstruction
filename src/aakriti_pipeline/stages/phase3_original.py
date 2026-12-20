"""Load pin-verified algorithm functions from the frozen runners."""
import hashlib
import importlib.util
import platform
from contextlib import contextmanager

from .common import require
from ..research import stage_run as _stage_run
from ..results import export_attempt


RUNNERS = {
    "sift_features": "495d9ac5e999899c551f4b4ca578d4d2299f3c01a80a404b269f36a645cc09fb",
    "superpoint_features": "ba8959dc552ca03222d57117e8225ce11fc8b71ace972bc2a86785cceccc9787",
    "level6_matching": "e01fd0716fe7c2428e93357bca7dabb0c76c1a5e39d4a3353479f75cd816ca6f",
    "level7_geometry": "cc602a5740f29582d6a57a47d1c9e932e4bf73ab362c24fe7ada2e1dbde471da",
    "level8_pair_quality": "836b968e4e8768534d0c7302ce5328ca8df4484ce95018e97cbbec384da366c0",
}


def load_original(root, name, record):
    return load_source(root, f"scripts/run_{name}.py", RUNNERS[name], record)


def load_source(root, relative, expected, record):
    path = root / relative
    source = path.read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    require(digest == expected, f"Frozen source hash mismatch: {path}")
    record.parameters.setdefault("frozen_sources", {})[relative] = digest
    name = path.stem
    spec = importlib.util.spec_from_file_location(f"_aakriti_frozen_{name}", path)
    module = importlib.util.module_from_spec(spec)
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module


def inference_environment(*, numpy, opencv, torch=None, device=None):
    environment = dict(python=platform.python_version(), platform=platform.system(),
                       numpy=numpy, opencv=opencv)
    if torch is not None:
        environment.update(
            torch=str(torch.__version__), cuda=torch.version.cuda,
            device=device, gpu=torch.cuda.get_device_name(device),
            compute_capability=list(torch.cuda.get_device_capability(device)),
            cudnn=torch.backends.cudnn.version(), cudnn_enabled=torch.backends.cudnn.enabled,
            cudnn_benchmark=torch.backends.cudnn.benchmark,
            cudnn_deterministic=torch.backends.cudnn.deterministic,
            cuda_matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
            cudnn_tf32=torch.backends.cudnn.allow_tf32,
            deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
            float32_matmul_precision=torch.get_float32_matmul_precision(),
        )
    return environment


def check_pilot_provenance(model, current, pilot):
    fields = ("inference", "configuration", "checkpoint_sha256", "source_revision",
              "source_sha256", "environment")
    require(isinstance(current, dict) and isinstance(pilot, dict)
            and all(field in current and field in pilot for field in fields),
            f"{model} pilot/full learned provenance is incomplete")
    changed = [field for field in fields if current[field] != pilot[field]]
    require(not changed, f"{model} pilot/full provenance mismatch: {', '.join(changed)}")


@contextmanager
def stage_run(session, stage, *, methodology_version="aakriti-levels-4-8/v1", **kwargs):
    attempt = None
    try:
        with _stage_run(session, stage, methodology_version=methodology_version, **kwargs) as (run, rec):
            attempt = run.attempt
            yield run, rec
    finally:
        if attempt is not None and session.state.status(stage) != "RUNNING":
            export_attempt(session, stage, attempt)
