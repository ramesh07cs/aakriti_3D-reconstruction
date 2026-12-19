"""Level 1 - dataset management (generalized). Algorithms are reused from the frozen ``aakriti``
package; stages only add object/session awareness, derived counts and research records.

Stages (each a Session stage; roles name the artifacts later stages consume):
  l01_ingestion, l01_inspection, l01_previews, l01_preprocessing, l01_quality,
  l01_similarity, l01_catalog, l01_catalog_verification
"""
import json
import math
import time
import warnings
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
import PIL

from ..capture import preview_id as make_preview_id, ring_for_folder, sequence_orders
from ..errors import IntegrityError, PathSafetyError, UnsupportedCaptureStructure
from ..fileio import sha256_file
from ..methodology import DHASH_SIDE, PREPROCESSING, REVIEW_PAIRS_PER_RING
from ..paths import is_reparse
from ..research import stage_run
from .common import (Inputs, exhaustive_pairs, rel, require, ring_counts, script_path,
                     to_bool)

S_INGEST, S_INSPECT, S_PREVIEWS = "l01_ingestion", "l01_inspection", "l01_previews"
S_PREPROC, S_QUALITY, S_SIMILARITY = "l01_preprocessing", "l01_quality", "l01_similarity"
S_CATALOG, S_CATALOG_VERIFY = "l01_catalog", "l01_catalog_verification"
SCRIPT = script_path(__file__)

INGEST_FIELDS = ["object", "ring", "filename", "source_input", "source_relative_path",
                 "destination_relative_path", "source_bytes", "destination_bytes", "source_sha256",
                 "destination_sha256", "verified", "action", "error"]


def _scalar(value):
    return json.dumps(value) if isinstance(value, (list, dict, tuple)) else value


# --------------------------------------------------------------------------------------
# Stage 1: ingestion
# --------------------------------------------------------------------------------------
def plan_ingestion(session):
    """Preflight (no copying): derive the plan and counts from the configured raw inputs."""
    cfg, guard = session.config, session.guard
    plan, unsupported, keys = [], [], set()
    extensions = set(cfg.image_extensions)
    for raw in cfg.raw_inputs:
        source = guard.resolve(raw)
        if not source.is_dir():
            raise PathSafetyError(f"configured raw input folder is missing: {raw}")
        for path in sorted(source.rglob("*")):
            if is_reparse(path):
                raise PathSafetyError(f"symbolic link or junction in raw input: {path}")
            if not path.is_file():
                continue
            relative = path.relative_to(source)
            if path.suffix.lower() not in extensions:
                unsupported.append(f"{raw}/{relative.as_posix()}")
                continue
            if len(relative.parts) != 2:
                raise IntegrityError(f"unexpected source structure (need <ring>/<file>): {relative}")
            ring = ring_for_folder(cfg, relative.parts[0])
            if ring is None:
                raise IntegrityError(f"folder is not a configured ring: {relative}")
            key = (ring, path.name.casefold())
            if key in keys:
                raise IntegrityError(f"duplicate destination for {ring}/{path.name}")
            keys.add(key)
            plan.append((path, raw, relative, ring))
    return plan, unsupported


def run_ingestion(session, *, execution_class):
    cfg = session.config
    with stage_run(session, S_INGEST, script=SCRIPT, execution_class=execution_class,
                   parameters={"raw_inputs": list(cfg.raw_inputs), "image_extensions": list(cfg.image_extensions),
                               "hash_algorithm": "SHA-256", "copy": "aakriti.ingestion.copy_and_verify"}
                   ) as (run, rec):
        plan, unsupported = plan_ingestion(session)
        counts = dict(sorted(Counter(r for *_, r in plan).items()))
        rec.measure("images_discovered", len(plan), "images")
        rec.measure("images_by_ring", counts, "images")
        rec.measure("unsupported_entries", len(unsupported), "files")
        if unsupported:
            rec.mark_failed("UnsupportedFiles", f"review unsupported files before ingestion: {unsupported[:10]}")
        ok = rec.validate("at least one image discovered", len(plan) > 0)
        for ring in cfg.rings:
            n = counts.get(ring.name, 0)
            ok &= rec.validate(f"ring '{ring.name}' has images", n > 0, f"{n} images")
            if ring.expected_images is None:
                rec.mark_unavailable(f"expected_images[{ring.name}]", "not configured; count derived from data")
            else:
                ok &= rec.validate(f"ring '{ring.name}' matches configured expected_images",
                                   n == ring.expected_images, f"{n} vs {ring.expected_images}")
            if ring.min_images is not None:
                ok &= rec.validate(f"ring '{ring.name}' meets configured min_images", n >= ring.min_images,
                                   f"{n} vs {ring.min_images}")
        if unsupported or not ok:
            raise IntegrityError("ingestion preflight failed; no files were copied (see validation)")
        from aakriti.ingestion import copy_and_verify  # frozen algorithm
        rows, failure, total_bytes, started = [], None, 0, time.perf_counter()
        for source, raw, relative, ring in plan:
            dest = run.data_path(f"raw/{ring}/{source.name}")
            row = {"object": cfg.object_id, "ring": ring, "filename": source.name, "source_input": raw,
                   "source_relative_path": relative.as_posix(),
                   "destination_relative_path": rel(session, dest), "error": ""}
            try:
                row.update(copy_and_verify(source, dest))
                run.register_output(dest, "raw_original")
                total_bytes += row["source_bytes"]
            except Exception as exc:
                failure = f"{source}: {type(exc).__name__}: {exc}"
                row.update(verified=False, action="failed", error=failure)
            rows.append(row)
            if failure:
                break
        run.write_rows("ingestion_manifest.csv", rows, "ingestion_manifest", columns=INGEST_FIELDS)
        verified = sum(bool(r.get("verified")) for r in rows)
        rec.measure("images_verified", verified, "images")
        rec.measure("verified_bytes", total_bytes, "bytes")
        rec.measure("copy_seconds", time.perf_counter() - started, "s")
        summary = {"object": cfg.object_id, "session": cfg.session_id, "planned_images": len(plan),
                   "verified_images": verified, "verified_by_ring": ring_counts(rows),
                   "status": "PASS" if failure is None and verified == len(plan) else "FAIL", "error": failure}
        run.write_json("ingestion_summary.json", summary, "ingestion_summary")
        if summary["status"] != "PASS":
            raise IntegrityError(failure or "ingestion incomplete")
        rec.limit("Counts and hashes establish transfer integrity only, not image validity or coverage.")
    return run.attempt, session.state.status(S_INGEST)


# --------------------------------------------------------------------------------------
# Stage 2: metadata + integrity inspection
# --------------------------------------------------------------------------------------
METADATA_AVAILABILITY_FIELDS = ("exif_available", "capture_time", "orientation", "camera_model",
                                "focal_length_mm")


def run_inspection(session, *, execution_class):
    from aakriti.image_integrity import verify_image_integrity
    from aakriti.image_metadata import extract_image_metadata
    cfg = session.config
    with stage_run(session, S_INSPECT, script=SCRIPT, upstream=[S_INGEST], execution_class=execution_class,
                   parameters={"integrity": "aakriti.image_integrity.verify_image_integrity",
                               "metadata": "aakriti.image_metadata.extract_image_metadata"}) as (run, rec):
        manifest = Inputs(session, run).rows(S_INGEST, "ingestion_manifest")
        started = time.perf_counter()
        integrity_rows, metadata_rows = [], []
        for m in manifest:
            path = session.guard.resolve(m["destination_relative_path"])
            row = {"object": m["object"], "ring": m["ring"], "filename": m["filename"],
                   "relative_path": m["destination_relative_path"], "expected_bytes": int(m["destination_bytes"]),
                   "actual_bytes": None, "expected_sha256": m["destination_sha256"], "actual_sha256": None,
                   "hash_match": False, "size_match": False, "integrity_pass": False}
            if not path.is_file():
                row.update(status="file_missing", error_type="FileNotFoundError", error_message=str(path))
            else:
                row["actual_bytes"] = path.stat().st_size
                row["actual_sha256"] = sha256_file(path)
                row["size_match"] = row["actual_bytes"] == row["expected_bytes"]
                row["hash_match"] = row["actual_sha256"] == row["expected_sha256"]
                decoding = verify_image_integrity(path)
                row.update({k: _scalar(v) for k, v in decoding.items()})
                row["integrity_pass"] = bool(decoding["decode_success"] and row["hash_match"]
                                             and row["size_match"])
                meta = extract_image_metadata(path)
                metadata_rows.append({"ring": m["ring"], "relative_path": m["destination_relative_path"],
                                      **{k: _scalar(v) for k, v in meta.items()}})
            integrity_rows.append(row)
        columns = list(dict.fromkeys(k for r in integrity_rows for k in r))
        for r in integrity_rows:
            for k in columns:
                r.setdefault(k, None)
        run.write_rows("image_integrity.csv", integrity_rows, "image_integrity", columns=columns)
        if metadata_rows:
            mcols = list(dict.fromkeys(k for r in metadata_rows for k in r))
            run.write_rows("image_metadata.csv", metadata_rows, "image_metadata", columns=mcols)
        failed = [r["relative_path"] for r in integrity_rows if not r["integrity_pass"]]
        availability = {f: sum(1 for r in metadata_rows if r.get(f) not in (None, "", "None"))
                        for f in METADATA_AVAILABILITY_FIELDS}
        digests = Counter(r["actual_sha256"] for r in integrity_rows if r["actual_sha256"])
        duplicates = sorted(h for h, n in digests.items() if n > 1)
        by_ring = {}
        for ring in sorted({r["ring"] for r in integrity_rows}):
            group = [r for r in integrity_rows if r["ring"] == ring]
            by_ring[ring] = {"total": len(group), "passed": sum(bool(r["integrity_pass"]) for r in group)}
        summary = {"object": cfg.object_id, "session": cfg.session_id, "total_images": len(integrity_rows),
                   "integrity_passed": len(integrity_rows) - len(failed), "failed_images": failed,
                   "ring_analysis": by_ring, "metadata_available_counts": availability,
                   "byte_duplicate_hashes": duplicates,
                   "overall_status": "PASS" if not failed else "FAIL"}
        run.write_json("inspection_summary.json", summary, "inspection_summary")
        rec.measure("images_inspected", len(integrity_rows), "images")
        rec.measure("integrity_failures", len(failed), "images")
        rec.measure("metadata_available_counts", availability, "images")
        rec.measure("inspection_seconds", time.perf_counter() - started, "s")
        rec.validate("all images decode with matching size and SHA-256", not failed, failed[:10])
        if duplicates:
            rec.warn(f"{len(duplicates)} byte-identical image group(s) present")
        for f, n in availability.items():
            if n < len(metadata_rows):
                rec.mark_unavailable(f"metadata.{f}", f"missing for {len(metadata_rows) - n} image(s)")
        if failed:
            rec.mark_failed("IntegrityFailure", f"{len(failed)} corrupted or changed image(s); progression blocked",
                            failed)
        rec.limit("Metadata availability and decodability do not establish image quality or coverage.")
    return run.attempt, session.state.status(S_INSPECT)


# --------------------------------------------------------------------------------------
# Stage 3: preview index + contact sheets
# --------------------------------------------------------------------------------------
COLUMNS, PREVIEW_W, PREVIEW_H, PAD, LABEL_H, HEADER_H = 5, 320, 400, 12, 76, 100


def _thumbnail(path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", Image.DecompressionBombWarning)
        with Image.open(path) as image:
            image.draft("RGB", (PREVIEW_W, PREVIEW_H))
            oriented = ImageOps.exif_transpose(image)
            try:
                oriented.thumbnail((PREVIEW_W, PREVIEW_H), Image.Resampling.LANCZOS)
                return oriented.convert("RGB")
            finally:
                oriented.close()


def _contact_sheet(rows, ring, object_name, out_path, session):
    card_w, card_h = PREVIEW_W + 2 * PAD, PREVIEW_H + LABEL_H + 2 * PAD
    n_rows = math.ceil(len(rows) / COLUMNS)
    sheet = Image.new("RGB", (COLUMNS * card_w + PAD, HEADER_H + n_rows * card_h + PAD), (25, 29, 36))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=18)
    draw.text((PAD, PAD), f"{object_name} | ring {ring} | {len(rows)} images | label order only",
              font=font, fill=(240, 243, 248))
    for i, row in enumerate(rows):
        x, y = PAD + (i % COLUMNS) * card_w, HEADER_H + (i // COLUMNS) * card_h
        draw.rectangle([x, y, x + card_w - PAD, y + card_h - PAD], fill=(42, 48, 58))
        thumb = _thumbnail(session.guard.resolve(row["relative_path"]))
        sheet.paste(thumb, (x + (card_w - thumb.width) // 2, y + PAD + (PREVIEW_H - thumb.height) // 2))
        draw.text((x + PAD, y + PAD + PREVIEW_H + 6), row["preview_id"], font=font, fill=(93, 210, 173))
        draw.text((x + PAD, y + PAD + PREVIEW_H + 30), row["filename"][:34], font=font, fill=(240, 243, 248))
    sheet.save(out_path, format="JPEG", quality=92)
    sheet.close()


def run_previews(session, *, execution_class):
    cfg = session.config
    with stage_run(session, S_PREVIEWS, script=SCRIPT, upstream=[S_INGEST, S_INSPECT],
                   execution_class=execution_class,
                   parameters={"label_order": "filename order within ring (label only)",
                               "within_ring_order": cfg.within_ring_order, "columns": COLUMNS,
                               "preview_size": [PREVIEW_W, PREVIEW_H]}) as (run, rec):
        inputs = Inputs(session, run)
        integrity = inputs.rows(S_INSPECT, "image_integrity")
        metadata = {r["relative_path"]: r for r in inputs.rows(S_INSPECT, "image_metadata")}
        require(integrity and all(to_bool(r["integrity_pass"]) for r in integrity), "unverified photograph present")
        index_rows = []
        for ring in sorted({r["ring"] for r in integrity}):
            group = sorted((r for r in integrity if r["ring"] == ring), key=lambda r: r["filename"])
            for i, r in enumerate(group, 1):
                index_rows.append({"preview_id": make_preview_id(ring, i), "object": cfg.object_id, "ring": ring,
                                   "filename_order": i, "filename": r["filename"],
                                   "relative_path": r["relative_path"], "original_width": r["width"],
                                   "original_height": r["height"], "sha256": r["actual_sha256"]})
        keyed = [{"key": r["relative_path"], "ring": r["ring"], "filename": r["filename"],
                  "capture_time": metadata.get(r["relative_path"], {}).get("capture_time"),
                  "capture_subseconds": metadata.get(r["relative_path"], {}).get("capture_subseconds")}
                 for r in index_rows]
        try:
            orders = sequence_orders(cfg, keyed)
            basis = cfg.within_ring_order["basis"]
        except UnsupportedCaptureStructure as exc:
            orders, basis = {}, "undeclared_or_unavailable"
            rec.warn(f"sequence order unavailable: {exc}")
            rec.mark_unavailable("sequence_order", str(exc))
        for r in index_rows:
            r["sequence_order"] = orders.get(r["relative_path"], "")
            r["sequence_basis"] = basis
        run.write_rows("preview_index.csv", index_rows, "preview_index")
        for ring in sorted({r["ring"] for r in index_rows}):
            out = run.path(f"{cfg.object_id}_{ring}.jpg")
            _contact_sheet([r for r in index_rows if r["ring"] == ring], ring, cfg.display_name, out, session)
            run.register_output(out, "contact_sheet")
        rec.measure("images_indexed", len(index_rows), "images")
        rec.measure("images_by_ring", ring_counts(index_rows), "images")
        rec.measure("contact_sheets", len(set(r["ring"] for r in index_rows)), "files")
        rec.validate("preview ids unique", len({r["preview_id"] for r in index_rows}) == len(index_rows))
        run.write_json("previews_summary.json", {"images": len(index_rows), "ring_counts": ring_counts(index_rows),
                                                 "ordering_basis": basis, "automatic_exclusions": 0}, "previews_summary")
        rec.limit("Preview ids are labels sorted by filename; they are not verified camera poses unless "
                  "within_ring_order is declared and consistent with the capture protocol.")
    return run.attempt, session.state.status(S_PREVIEWS)


# --------------------------------------------------------------------------------------
# Stage 4: preprocessing
# --------------------------------------------------------------------------------------
PREPROC_FIELDS = ("object ring source_relative_path output_relative_path source_sha256 output_sha256 "
                  "original_width original_height exif_orientation oriented_width oriented_height "
                  "processed_width processed_height scale_x scale_y resized pixel_verification "
                  "output_bytes").split()


def run_preprocessing(session, *, execution_class):
    from aakriti.preprocessing import calculate_target_size, preprocess_image
    cfg = session.config
    settings = dict(PREPROCESSING)
    with stage_run(session, S_PREPROC, script=SCRIPT, upstream=[S_INGEST, S_INSPECT, S_PREVIEWS],
                   execution_class=execution_class,
                   parameters={"settings": settings, "pillow": PIL.__version__}) as (run, rec):
        rows = Inputs(session, run).rows(S_INSPECT, "image_integrity")
        require(rows and all(to_bool(r["integrity_pass"]) for r in rows), "preprocessing needs passing integrity")
        limit = settings["max_long_edge"]
        manifest, transformations, targets, warning_counts = [], [], set(), Counter()
        total_bytes = resized = 0
        started = time.perf_counter()
        for row in rows:
            ring, name = row["ring"], row["filename"]
            target = f"processed/{ring}/{Path(name).stem}.png"
            key = target.casefold()
            require(key not in targets, f"two rows would create {target}")
            targets.add(key)
            source = session.guard.resolve(row["relative_path"])
            require(source.is_file() and source.stat().st_size == int(row["actual_bytes"]), "source size changed")
            require(sha256_file(source) == row["actual_sha256"], "source hash changed")
            dest = run.data_path(target)
            dest.parent.mkdir(parents=True, exist_ok=True)
            result = preprocess_image(source, dest, settings)
            require(result["status"] == "PASS" and result["pixel_verification"], "PNG check failed")
            require(result["source_sha256"] == row["actual_sha256"], "source changed during processing")
            require((result["original_width"], result["original_height"]) == (int(row["width"]), int(row["height"])),
                    "input dimensions changed")
            expected = calculate_target_size(result["oriented_width"], result["oriented_height"], limit, False)
            require((result["processed_width"], result["processed_height"]) == expected, "unexpected output size")
            require(dest.stat().st_size == result["output_bytes"], "incomplete output")
            run.register_output(dest, "working_image")
            result.update(object=cfg.object_id, ring=ring, source_relative_path=row["relative_path"],
                          output_relative_path=rel(session, dest))
            transformations.append(result)
            flat = {**result, **result["coordinate_transform"]}
            manifest.append({k: flat[k] for k in PREPROC_FIELDS})
            total_bytes += result["output_bytes"]
            resized += int(result["resized"])
            warning_counts.update(w["category"] for w in result["warnings"])
        run.write_rows("preprocessing_manifest.csv", manifest, "preprocessing_manifest")
        run.write_text("transformations.jsonl",
                       "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in transformations), "transformations")
        predicted = sum(max(int(r["width"]), int(r["height"])) > limit for r in rows)
        require(resized == predicted, "unexpected resize count")
        summary = {"object": cfg.object_id, "session": cfg.session_id, "settings": settings,
                   "pillow": PIL.__version__, "planned": len(rows), "processed": len(manifest), "resized": resized,
                   "native_size": len(manifest) - resized, "verified_pngs": sum(bool(m["pixel_verification"]) for m in manifest),
                   "output_bytes": total_bytes, "by_ring": ring_counts(manifest),
                   "warning_counts": dict(warning_counts), "status": "PASS"}
        run.write_json("preprocessing_summary.json", summary, "preprocessing_summary")
        rec.measure("images_processed", len(manifest), "images")
        rec.measure("images_resized", resized, "images")
        rec.measure("output_bytes", total_bytes, "bytes")
        rec.measure("seconds", time.perf_counter() - started, "s")
        rec.validate("every PNG pixel-verified", summary["verified_pngs"] == len(rows))
        rec.limit("Resizing preserves aspect ratio; coordinate transforms are recorded per image, "
                  "original photographs are never modified.")
    return run.attempt, session.state.status(S_PREPROC)


# --------------------------------------------------------------------------------------
# Stage 5: image quality (measurements only; no automatic rejection)
# --------------------------------------------------------------------------------------
QUALITY_METRICS = ("laplacian_variance", "mean_intensity", "rms_contrast", "any_channel_saturation_percent",
                   "near_black_percent", "near_white_percent")


def _statistics(rows):
    out = {}
    for name in QUALITY_METRICS:
        values = [r[name] for r in rows]
        if not np.isfinite(values).all():
            raise IntegrityError(f"invalid measurement: {name}")
        out[name] = dict(zip(("min", "p25", "median", "p75", "max"),
                             np.percentile(values, [0, 25, 50, 75, 100]).tolist()))
    return out


def run_quality(session, *, execution_class):
    from aakriti.image_quality import assess_image_quality
    import cv2
    cfg = session.config
    with stage_run(session, S_QUALITY, script=SCRIPT, upstream=[S_PREPROC], execution_class=execution_class,
                   parameters={"region": "global", "automatic_rejection": False,
                               "opencv": cv2.__version__, "numpy": np.__version__}) as (run, rec):
        rows = Inputs(session, run).rows(S_PREPROC, "preprocessing_manifest")
        results, started = [], time.perf_counter()
        for row in rows:
            path = session.guard.resolve(row["output_relative_path"])
            require(sha256_file(path) == row["output_sha256"], f"processed image changed: {path}")
            q = assess_image_quality(path)
            require((q["width"], q["height"]) == (int(row["processed_width"]), int(row["processed_height"])),
                    f"dimension mismatch: {path}")
            record = {k: row[k] for k in ("object", "ring", "source_relative_path", "output_relative_path",
                                          "output_sha256", "resized")}
            record.update(width=q["width"], height=q["height"], region="global")
            for section in ("sharpness", "exposure", "contrast"):
                measures = q[section]
                require(measures["measurement_region"] == "global"
                        and measures["evaluated_pixels"] == q["width"] * q["height"],
                        f"unexpected pixel coverage: {path}")
                record.update(measures)
            results.append(record)
        review = []
        for ring in sorted({r["ring"] for r in results}):
            group = [r for r in results if r["ring"] == ring]
            for metric, high in [("laplacian_variance", False), ("mean_intensity", False),
                                 ("mean_intensity", True), ("any_channel_saturation_percent", True)]:
                for rank, r in enumerate(sorted(group, key=lambda x: x[metric], reverse=high)[:3], 1):
                    review.append(dict(ring=ring, metric=metric, direction="high" if high else "low", rank=rank,
                                       value=r[metric], path=r["output_relative_path"]))
        run.write_rows("image_quality.csv", results, "image_quality")
        run.write_rows("review_candidates.csv", review, "review_candidates",
                       columns=["ring", "metric", "direction", "rank", "value", "path"])
        summary = {"object": cfg.object_id, "session": cfg.session_id, "count": len(results),
                   "global_statistics": _statistics(results),
                   "rings": {ring: {"count": sum(r["ring"] == ring for r in results),
                                    "statistics": _statistics([r for r in results if r["ring"] == ring])}
                             for ring in sorted({r["ring"] for r in results})},
                   "automatic_rejection": False, "status": "MEASUREMENTS_COMPLETE"}
        run.write_json("quality_summary.json", summary, "quality_summary")
        rec.measure("images_measured", len(results), "images")
        rec.measure("seconds", time.perf_counter() - started, "s")
        rec.measure("global_statistics", summary["global_statistics"], "see metric names")
        rec.limit("Quality scores are descriptive measurements; no image is rejected automatically and "
                  "no score threshold is applied.")
    return run.attempt, session.state.status(S_QUALITY)


# --------------------------------------------------------------------------------------
# Stage 6: exhaustive whole-image dHash similarity
# --------------------------------------------------------------------------------------
def _preview_by_raw(inputs):
    return {r["relative_path"]: r for r in inputs.rows(S_PREVIEWS, "preview_index")}


def run_similarity(session, *, execution_class):
    from aakriti.similarity import difference_hash, hamming_distance
    cfg = session.config
    with stage_run(session, S_SIMILARITY, script=SCRIPT, upstream=[S_PREVIEWS, S_PREPROC],
                   execution_class=execution_class,
                   parameters={"method": "horizontal dHash, whole image", "hash_side": DHASH_SIDE,
                               "hash_bits": DHASH_SIDE * DHASH_SIDE}) as (run, rec):
        inputs = Inputs(session, run)
        previews = _preview_by_raw(inputs)
        proc = inputs.rows(S_PREPROC, "preprocessing_manifest")
        require(len(proc) >= 2, "similarity needs at least two images")
        items, codes, started = [], {}, time.perf_counter()
        for r in sorted(proc, key=lambda x: previews[x["source_relative_path"]]["preview_id"]):
            pid = previews[r["source_relative_path"]]["preview_id"]
            path = session.guard.resolve(r["output_relative_path"])
            require(sha256_file(path) == r["output_sha256"], f"processed image changed: {path}")
            with Image.open(path) as im:
                codes[pid] = difference_hash(im, DHASH_SIDE)
            items.append(dict(preview_id=pid, ring=r["ring"], path=r["output_relative_path"],
                              sha256=r["output_sha256"], dhash_hex=format(codes[pid], "x")))
        pairs = []
        for a, b in combinations(items, 2):
            d = hamming_distance(codes[a["preview_id"]], codes[b["preview_id"]])
            pairs.append(dict(left=a["preview_id"], right=b["preview_id"], ring_a=a["ring"], ring_b=b["ring"],
                              hamming_bits=d, differing_fraction=d / (DHASH_SIDE * DHASH_SIDE)))
        pairs.sort(key=lambda p: (p["hamming_bits"], p["left"], p["right"]))
        require(len(pairs) == exhaustive_pairs(len(items)), "pair count mismatch")
        chosen = []
        for ring in sorted({i["ring"] for i in items}):
            chosen.extend([p for p in pairs if p["ring_a"] == p["ring_b"] == ring][:REVIEW_PAIRS_PER_RING])
        run.write_rows("hashes.csv", items, "similarity_hashes")
        run.write_rows("all_pairs.csv", pairs, "similarity_all_pairs")
        run.write_rows("review_pairs.csv", chosen, "similarity_review_pairs",
                       columns=["left", "right", "ring_a", "ring_b", "hamming_bits", "differing_fraction"])
        within = sum(math.comb(n, 2) for n in ring_counts(items).values())
        summary = {"object": cfg.object_id, "session": cfg.session_id, "images": len(items),
                   "rings": ring_counts(items), "pairs": len(pairs), "within_ring": within,
                   "method": "horizontal dHash, whole image", "hash_bits": DHASH_SIDE * DHASH_SIDE,
                   "examples_per_ring": REVIEW_PAIRS_PER_RING, "review_pairs": len(chosen),
                   "automatic_exclusions": 0, "pillow": PIL.__version__, "numpy": np.__version__}
        run.write_json("similarity_summary.json", summary, "similarity_summary")
        rec.measure("images", len(items), "images")
        rec.measure("pairs_compared", len(pairs), "pairs")
        rec.measure("seconds", time.perf_counter() - started, "s")
        rec.validate("pairs == N(N-1)/2", len(pairs) == exhaustive_pairs(len(items)),
                     f"{len(pairs)} vs {exhaustive_pairs(len(items))}")
        rec.limit("Whole-image dHash is for visual review only and never excludes an image.")
    return run.attempt, session.state.status(S_SIMILARITY)
