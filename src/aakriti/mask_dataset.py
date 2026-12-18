"""Read verified image identities and assess provisional masks."""
from __future__ import annotations

import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

from aakriti.catalog import sha


def load_catalog_images(root: Path, catalog: Path, processed_root: Path,
                        object_name: str, expected_sha256: str | None = None,
                        expected_count: int | None = None) -> list[dict]:
    root, catalog, processed_root = root.resolve(), catalog.resolve(), processed_root.resolve()
    if not catalog.is_file() or not catalog.is_relative_to(root):
        raise ValueError("Catalog is missing or outside project root.")
    if expected_sha256 and sha(catalog).lower()!=expected_sha256.lower():
        raise ValueError("Catalog digest differs from the verified snapshot.")
    if not processed_root.is_relative_to(root):
        raise ValueError("Invalid processed root.")
    with closing(sqlite3.connect(catalog.as_uri()+"?mode=ro",uri=True)) as db:
        db.row_factory=sqlite3.Row
        db.execute("PRAGMA query_only=ON")
        if db.execute("PRAGMA integrity_check").fetchone()[0]!="ok" or db.execute("PRAGMA foreign_key_check").fetchall():
            raise ValueError("Catalog integrity check failed.")
        rows=[dict(r) for r in db.execute("""
            SELECT w.image_id, w.preview_id, w.ring, w.raw_path, w.png_path,
                   w.width,w.height,w.sharpness,w.brightness,w.contrast,w.saturation_pct,
                   p.sha256,i.session_id,o.name AS object_name
            FROM working_images w
            JOIN processed p ON p.image_id=w.image_id
            JOIN images i ON i.image_id=w.image_id
            JOIN sessions s ON s.session_id=i.session_id
            JOIN objects o ON o.object_id=s.object_id
            WHERE o.object_id=?
            ORDER BY w.ring,w.preview_id
        """,(object_name,))]
    if not rows or expected_count is not None and len(rows)!=expected_count:
        raise ValueError(f"Unexpected image count: {len(rows)}")
    if len({r["image_id"] for r in rows})!=len(rows) or len({r["preview_id"] for r in rows})!=len(rows):
        raise ValueError("Duplicate image identities.")
    seen=set()
    for r in rows:
        path=(root/r["png_path"]).resolve()
        if Path(r["png_path"]).is_absolute() or not path.is_relative_to(processed_root) or path in seen or not path.is_file():
            raise ValueError(f"Invalid/duplicate processed path: {r['png_path']}")
        if sha(path)!=r["sha256"]:
            raise ValueError(f"Working image hash changed: {r['preview_id']}")
        if int(r["width"])<=0 or int(r["height"])<=0:
            raise ValueError("Invalid catalog image dimensions.")
        for k in ("preview_id","ring"):
            value=r[k]
            if not value or not all(c.isascii() and (c.isalnum() or c in "-_") for c in value):
                raise ValueError(f"Unsafe {k}: {value}")
        seen.add(path)
    return rows


def mask_quality_metrics(image_path, mask, scores, pilot_coverage_bounds):
    """Report diagnostics; never approve/reject an image automatically."""
    import numpy as np
    from aakriti.segmentation_grabcut import describe_mask
    from aakriti.image_quality import assess_image_quality

    if mask.shape!=scores.shape or scores.dtype!=np.uint8 or scores.ndim!=2:
        raise ValueError("Score image and binary mask grid differ.")
    info=describe_mask(mask)
    fg=mask!=0
    flags=[]
    if info["degenerate"]:
        flags.append("degenerate")
    if info["components"]>1:
        flags.append("multiple_components")
    if info["components"]>1 and info["largest_component_percent_of_foreground"]<99.0:
        flags.append("secondary_components_over_1pct")
    if any(info[k] for k in ("touches_top","touches_bottom","touches_left","touches_right")):
        flags.append("foreground_touches_image_border")
    if not pilot_coverage_bounds[0]<=info["foreground_percent"]<=pilot_coverage_bounds[1]:
        flags.append("coverage_outside_observed_pilot_range")
    # The band is a diagnostic grayscale score range only. Not a probability.
    uncertain=(scores>=96)&(scores<=160)
    info["near_threshold_pixels_percent"]=100.0*float(uncertain.mean())
    if fg.any():
        yy,xx=np.where(fg)
        info["foreground_bbox_xyxy"]=str([int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)])
    else:
        info["foreground_bbox_xyxy"]=""
    quality=None
    if not info["degenerate"]:
        try:
            quality=assess_image_quality(image_path,mask)
        except ValueError as exc:
            if "No valid pixels" not in str(exc):
                raise
            flags.append("foreground_quality_unavailable")
    info["foreground_sharpness"]=quality["sharpness"]["laplacian_variance"] if quality else None
    info["foreground_sharpness_pixels"]=quality["sharpness"]["evaluated_pixels"] if quality else None
    info["foreground_brightness"]=quality["exposure"]["mean_intensity"] if quality else None
    info["foreground_saturation_pct"]=quality["exposure"]["any_channel_saturation_percent"] if quality else None
    info["foreground_near_black_pct"]=quality["exposure"]["near_black_percent"] if quality else None
    info["foreground_near_white_pct"]=quality["exposure"]["near_white_percent"] if quality else None
    info["foreground_rms_contrast"]=quality["contrast"]["rms_contrast"] if quality else None
    info["foreground_percentile_contrast"]=quality["contrast"]["percentile_contrast_95_05"] if quality else None
    info["review_flags"]=";".join(flags)
    info["review_status"]="PENDING"
    return info,quality


def flag_counts(rows):
    return dict(sorted(Counter(flag for row in rows for flag in row["review_flags"].split(";") if flag).items()))
