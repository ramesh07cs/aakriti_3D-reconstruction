"""Object/session configuration: strict validation, no dataset-specific counts."""
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from .errors import ConfigError
from .fileio import read_json, sha256_json

SUPPORTED_CONFIG_VERSIONS = ("1",)
ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")
STAGE_RE = re.compile(r"^[a-z][a-z0-9_]{0,47}$")
LEGACY_RUN_RE = re.compile(r"-\d{8}-\d{6}")
RESERVED_NAMES = ({"con", "prn", "aux", "nul", "clock$"}
                  | {f"com{i}" for i in range(1, 10)} | {f"lpt{i}" for i in range(1, 10)})
CAPTURE_ORDERS = ("ring_then_angle", "angle_then_ring")
_TOP_KEYS = {"config_version", "object", "session", "display_name", "raw_inputs", "image_extensions",
             "rings", "capture_order", "rotation_step_deg", "tools", "approval_stages",
             "protected_manifest"}
_REQUIRED = {"config_version", "object", "session", "raw_inputs", "rings"}
_RING_KEYS = {"name", "order", "expected_images", "min_images"}


def validate_identifier(value, kind="identifier"):
    if not isinstance(value, str) or not ID_RE.match(value):
        raise ConfigError(f"invalid {kind} {value!r}: must match {ID_RE.pattern}")
    if value in RESERVED_NAMES:
        raise ConfigError(f"invalid {kind} {value!r}: reserved Windows device name")
    if LEGACY_RUN_RE.search(value):
        raise ConfigError(f"invalid {kind} {value!r}: looks like a legacy timestamped run directory")
    return value


def validate_stage_id(value):
    if not isinstance(value, str) or not STAGE_RE.match(value):
        raise ConfigError(f"invalid stage id {value!r}: must match {STAGE_RE.pattern}")
    return value


def _rel_path(value, what):
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{what} must be a non-empty string")
    norm = value.replace("\\", "/")
    if norm.startswith("/") or re.match(r"^[A-Za-z]:", norm):
        raise ConfigError(f"{what} must be relative to the project root: {value!r}")
    if ".." in norm.split("/"):
        raise ConfigError(f"{what} must not contain '..': {value!r}")
    return PurePosixPath(norm).as_posix()


def _opt_count(value, what):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ConfigError(f"{what} must be null or a non-negative integer")
    return value


@dataclass(frozen=True)
class RingSpec:
    name: str
    order: int
    expected_images: object = None
    min_images: object = None


@dataclass(frozen=True)
class PipelineConfig:
    config_version: str
    object_id: str
    session_id: str
    display_name: str
    raw_inputs: tuple
    image_extensions: tuple
    rings: tuple
    capture_order: str
    rotation_step_deg: object
    tools: dict
    approval_stages: tuple
    protected_manifest: object

    def to_dict(self):
        return {
            "config_version": self.config_version, "object": self.object_id,
            "session": self.session_id, "display_name": self.display_name,
            "raw_inputs": list(self.raw_inputs), "image_extensions": list(self.image_extensions),
            "rings": [{"name": r.name, "order": r.order, "expected_images": r.expected_images,
                       "min_images": r.min_images} for r in self.rings],
            "capture_order": self.capture_order, "rotation_step_deg": self.rotation_step_deg,
            "tools": dict(self.tools), "approval_stages": list(self.approval_stages),
            "protected_manifest": self.protected_manifest,
        }

    @property
    def sha256(self):
        return sha256_json(self.to_dict())

    def ring_names_ordered(self):
        return [r.name for r in sorted(self.rings, key=lambda r: r.order)]


def parse_config(data):
    if not isinstance(data, dict):
        raise ConfigError("configuration must be a JSON object")
    unknown = set(data) - _TOP_KEYS
    if unknown:
        raise ConfigError(f"unknown configuration keys: {sorted(unknown)}")
    missing = _REQUIRED - set(data)
    if missing:
        raise ConfigError(f"missing configuration keys: {sorted(missing)}")
    version = data["config_version"]
    if version not in SUPPORTED_CONFIG_VERSIONS:
        raise ConfigError(f"unsupported config_version {version!r}; supported {SUPPORTED_CONFIG_VERSIONS}")
    obj = validate_identifier(data["object"], "object")
    sess = validate_identifier(data["session"], "session")

    raw = data["raw_inputs"]
    if not isinstance(raw, list) or not raw:
        raise ConfigError("raw_inputs must be a non-empty list of relative paths")
    raw_inputs = tuple(_rel_path(p, "raw_inputs entry") for p in raw)

    exts = data.get("image_extensions", [".jpg", ".jpeg", ".png"])
    if (not isinstance(exts, list) or not exts
            or not all(isinstance(e, str) and re.match(r"^\.[a-z0-9]{1,8}$", e) for e in exts)):
        raise ConfigError("image_extensions must be a non-empty list of lowercase extensions like '.jpg'")

    rings_raw = data["rings"]
    if not isinstance(rings_raw, list) or not rings_raw:
        raise ConfigError("rings must be a non-empty list")
    rings, names, orders = [], set(), set()
    for r in rings_raw:
        if not isinstance(r, dict) or set(r) - _RING_KEYS or not {"name", "order"} <= set(r):
            raise ConfigError(f"invalid ring entry {r!r}: needs name, order; optional "
                              f"expected_images, min_images")
        name = validate_identifier(r["name"], "ring name")
        order = r["order"]
        if isinstance(order, bool) or not isinstance(order, int) or order < 0:
            raise ConfigError(f"ring {name!r}: order must be a non-negative integer")
        if name in names or order in orders:
            raise ConfigError(f"duplicate ring name or order: {name!r}/{order}")
        names.add(name)
        orders.add(order)
        exp = _opt_count(r.get("expected_images"), f"ring {name!r} expected_images")
        mn = _opt_count(r.get("min_images"), f"ring {name!r} min_images")
        if exp is not None and mn is not None and mn > exp:
            raise ConfigError(f"ring {name!r}: min_images exceeds expected_images")
        rings.append(RingSpec(name, order, exp, mn))

    order_kind = data.get("capture_order", "ring_then_angle")
    if order_kind not in CAPTURE_ORDERS:
        raise ConfigError(f"capture_order must be one of {CAPTURE_ORDERS}")
    step = data.get("rotation_step_deg")
    if step is not None and (isinstance(step, bool) or not isinstance(step, (int, float))
                             or not 0 < step <= 180):
        raise ConfigError("rotation_step_deg must be null or a number in (0, 180]")

    tools = data.get("tools", {})
    if not isinstance(tools, dict) or not all(
            isinstance(k, str) and (v is None or (isinstance(v, str) and v.strip()))
            for k, v in tools.items()):
        raise ConfigError("tools must map names to a path string or null")

    approvals = data.get("approval_stages", [])
    if not isinstance(approvals, list):
        raise ConfigError("approval_stages must be a list of stage ids")
    approvals = tuple(validate_stage_id(s) for s in approvals)

    pm = data.get("protected_manifest")
    if pm is not None:
        pm = _rel_path(pm, "protected_manifest")
    display = data.get("display_name", obj)
    if not isinstance(display, str) or not display.strip():
        raise ConfigError("display_name must be a non-empty string")
    return PipelineConfig(version, obj, sess, display, raw_inputs, tuple(exts), tuple(rings),
                          order_kind, step, dict(tools), approvals, pm)


def load_config(path):
    return parse_config(read_json(Path(path)))
