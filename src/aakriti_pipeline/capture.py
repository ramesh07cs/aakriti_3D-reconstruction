"""Ring model and capture-order handling for the generalized pipeline.

Image order within a ring is only used where the object configuration *declares* how it was
established (``within_ring_order``). Nothing here invents capture angles, and filename order is
never silently treated as physical pose: it is a label unless the configuration says otherwise.
"""
import re
from datetime import datetime

from .errors import UnsupportedCaptureStructure
from .methodology import PAIRING


def ring_levels(config):
    """ring name -> integer level (the configured ``order``); adjacency = level difference of 1."""
    return {r.name: r.order for r in config.rings}


def ring_for_folder(config, folder_name):
    """Case-insensitive match of an ingestion folder name to a configured ring name."""
    for r in config.rings:
        if r.name.casefold() == folder_name.casefold():
            return r.name
    return None


def preview_id(ring, index):
    return f"{ring.upper()}-{index:03d}"


def parse_capture_time(text, subseconds=""):
    text = (text or "").strip()
    if not text:
        return None
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            value = datetime.strptime(text, fmt)
            break
        except ValueError:
            value = None
    if value is None:
        return None
    sub = (subseconds or "").strip()
    return (value, int(sub) if sub.isdigit() else 0)


def sequence_orders(config, records):
    """Map record key -> 1-based within-ring sequence index under the declared basis.

    ``records``: dicts with key, ring, filename, capture_time, capture_subseconds.
    Raises UnsupportedCaptureStructure when the order is undeclared, unavailable or ambiguous.
    """
    declared = config.within_ring_order
    if declared is None:
        raise UnsupportedCaptureStructure(
            "within_ring_order is not declared in the object configuration: image order within a ring "
            "cannot be assumed from filenames. Declare basis 'filename_sequence' or 'exif_capture_time'.")
    result = {}
    for ring in sorted({r["ring"] for r in records}):
        group = [r for r in records if r["ring"] == ring]
        if declared["basis"] == "filename_sequence":
            ordered = sorted(group, key=lambda r: r["filename"])
        else:
            stamps = []
            for r in group:
                t = parse_capture_time(r.get("capture_time"), r.get("capture_subseconds"))
                if t is None:
                    raise UnsupportedCaptureStructure(
                        f"exif_capture_time order requested but {r['filename']} (ring {ring}) has no "
                        f"parseable capture time")
                stamps.append((t, r))
            if len({t for t, _ in stamps}) != len(stamps):
                raise UnsupportedCaptureStructure(
                    f"exif_capture_time order is ambiguous in ring {ring}: identical capture times")
            ordered = [r for _, r in sorted(stamps, key=lambda x: x[0])]
        for index, r in enumerate(ordered, 1):
            result[r["key"]] = index
    return result


def loop_closure_by_ring(config):
    """Actual per-group loop-closure setting: group override, else the global ``closed_loop``."""
    declared = config.within_ring_order
    if declared is None:
        raise UnsupportedCaptureStructure("within_ring_order is undeclared; loop closure is not defined")
    groups = declared.get("groups", {})
    return {r.name: bool(groups.get(r.name, {}).get("closed_loop", declared["closed_loop"]))
            for r in config.rings}


def supplementary_groups(config):
    declared = config.within_ring_order or {}
    return sorted(r for r, g in declared.get("groups", {}).items() if g.get("supplementary"))


def require_supplementary_approval(config, what):
    """Supplementary groups (e.g. an overhead 'extra' folder) change the pairing/pilot design of the
    original three-ring method, so they need a documented methodological approval reference."""
    groups = supplementary_groups(config)
    if groups and not (config.within_ring_order or {}).get("methodology_approval"):
        raise UnsupportedCaptureStructure(
            f"supplementary group(s) {groups} need a documented methodological approval for {what}: set "
            f"within_ring_order.methodology_approval to the approval reference")
    return groups


def check_pairing_support(config, ring_counts):
    """Raise UnsupportedCaptureStructure unless the preserved pairing method applies as designed."""
    declared = config.within_ring_order
    if declared is None:
        raise UnsupportedCaptureStructure(
            "within_ring_order is undeclared; sequential-neighbour pairing is not defined")
    unknown = set(ring_counts) - {r.name for r in config.rings}
    if unknown:
        raise UnsupportedCaptureStructure(f"images in unconfigured rings: {sorted(unknown)}")
    if sum(ring_counts.values()) < 2:
        raise UnsupportedCaptureStructure("pairing needs at least two images")
    window = PAIRING["sequence_window"]
    require_supplementary_approval(config, "pairing")
    loops = loop_closure_by_ring(config)
    small = {r: n for r, n in ring_counts.items() if loops[r] and n <= window}
    if small:
        raise UnsupportedCaptureStructure(
            f"closed-loop sequential pairing (window {window}) needs more than {window} images per "
            f"ring; unsupported ring sizes: {small}. Declare closed_loop false for that group or capture more.")
    levels = ring_levels(config)
    if len(set(levels.values())) != len(levels):
        raise UnsupportedCaptureStructure("ring orders must be unique")
    return True


def valid_preview_id(ring, pid):
    m = re.fullmatch(rf"{re.escape(ring.upper())}-(\d{{3,}})", pid)
    return int(m.group(1)) if m else None
