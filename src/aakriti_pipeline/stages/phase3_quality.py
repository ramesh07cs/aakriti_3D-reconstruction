"""Level 8 evidence extraction with the frozen branch and paired column layouts."""
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.ndimage import distance_transform_edt

from aakriti import pair_quality
from .common import Inputs, require
from .level1 import S_CATALOG
from .level2 import S_FULL
from .level3 import S_CANDIDATES, S_PAIR_INPUTS
from .phase3_features import archive, load_view, pinned, unique
from .phase3_geometry import FULL as GEOMETRY, matching_data
from .phase3_matching import FEATURE_STAGES, FULL as MATCH, UPSTREAM, features, pair, pid
from .phase3_original import load_original, load_source, stage_run
from ..errors import IntegrityError
from ..fileio import sha256_file

PILOT = "l08_pair_quality_pilot"
FULL = "l08_pair_quality"
PARENTS = (*UPSTREAM, S_CATALOG, MATCH, GEOMETRY, GEOMETRY + "_verify")
QUALITY = ("sharpness", "brightness", "contrast", "saturation_pct")
VERIFIER_SHA = "b0c01b74be458096a6c6cdf186c215e7b5b8dffa036cca341f98d8a2621d3188"
MODULE_SHA = "cf9fd113ebc042b1e23232929a6b1c75e1f3129449ad59d3abe3b4499618e516"


def legacy_logic(session, rec):
    root = session.guard.root
    require(sha256_file(pair_quality.__file__) == MODULE_SHA, "Frozen pair-quality module changed")
    rec.parameters.setdefault("frozen_sources", {})["src/aakriti/pair_quality.py"] = MODULE_SHA
    verifier = load_source(root, "scripts/verify_level8_inputs.py", VERIFIER_SHA, rec)
    # The runner imports its sibling audit by name. Bind the exact verified module.
    with patch.dict("sys.modules", {"verify_level8_inputs": verifier}):
        runner = load_original(root, "level8_pair_quality", rec)
    return verifier.schema(), runner


def _attempt_dir(inputs, stage):
    attempt = inputs.session.state.attempt(stage, inputs.attempt(stage))
    return attempt["run_dir"]


def _read_context(inputs, selected, manifest, load):
    views = unique(inputs.rows(S_PAIR_INPUTS, "input_manifest"), lambda r: r["image_id"])
    catalog = inputs.path(S_CATALOG, "catalog_db")
    sql = "SELECT image_id,sharpness,brightness,contrast,saturation_pct FROM quality"
    with closing(sqlite3.connect(catalog.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        quality = {r[0]: dict(zip(QUALITY, r[1:])) for r in db.execute(sql)}
    require(set(quality) == set(views), "Catalog and input manifest differ")
    context, provenance = {}, {}
    for uid in sorted({uid for key in selected for uid in key}):
        view = views[uid]
        _, mask = load_view(inputs, view)
        edt = distance_transform_edt(np.pad(mask == 255, 1))[1:-1, 1:-1]
        for branch in FEATURE_STAGES:
            data = load(branch, uid)
            source = manifest[branch][uid]
            ctx = pair_quality.endpoint_context(mask, data["xy"], data["boundary_risk"], edt)
            require(ctx["fg"].all(), "Feature outside the approved mask")
            context[branch, uid] = ctx
            provenance[branch, uid] = dict(**quality[uid], feature_path=source["feature_path"],
                                           feature_sha256=source["feature_sha256"], mask_path=view["mask_path"],
                                           mask_sha256=view["mask_sha256"], png_path=view["png_path"],
                                           png_sha256=view["sha256"])
    return context, provenance


def _extract(inputs, pilot, rec):
    session = inputs.session
    schema, runner = legacy_logic(session, rec)
    c = unique(inputs.rows(MATCH, "selected_pairs"), pair)
    matches = unique(inputs.rows(MATCH, "match_manifest"), lambda r: (r["branch"], pair(r)))
    geom = unique(inputs.rows(GEOMETRY, "geometry_manifest"), lambda r: (r["branch"], r["pair_id"]))
    for r in geom.values():
        require(r["method"] == "USAC_MAGSAC" and float(r["threshold_px"]) == 2., "Invalid Level 8 source settings")
    cases = {key: dict(row, raw=row.get("raw") or -1, unique_inliers=row.get("unique_inliers") or -1,
                       median_px=row.get("median_px") or "") for key, row in geom.items()}
    selected = runner.choose(c, cases) if pilot else dict.fromkeys(sorted(c), "full")
    require(selected, "No Level 8 candidates")
    missing = {key for key, row in geom.items() if row["status"] == "MATCH_FAILED"}
    manifest, load = features(inputs)
    context, provenance = _read_context(inputs, selected, manifest, load)
    stage_paths = {stage: _attempt_dir(inputs, stage)
                   for stage in (MATCH, GEOMETRY, S_CANDIDATES, S_FULL, *FEATURE_STAGES.values())}
    fields = schema["fields"]
    # A failed match with no archive supplies endpoint/source context but no numerical support evidence.
    legacy_nullable = {key for key, spec in fields.items() if spec["nullable"]}
    extra_nullable = set()
    rows, paired, selection = [], [], []
    for key, reason in selected.items():
        candidate, pair_id = c[key], pid(key)
        selection.append(dict(pair_id=pair_id, image_id_a=key[0], image_id_b=key[1], reason=reason,
                              preview_id_a=candidate["preview_id_a"], preview_id_b=candidate["preview_id_b"]))
        by_branch = {}
        for branch, feature_stage in FEATURE_STAGES.items():
            m, g = matches[branch, key], geom[branch, pair_id]
            left, right = (context[branch, uid] for uid in key)
            no_evidence = (branch, pair_id) in missing
            values = {}
            if not no_evidence:
                ma = matching_data(inputs, m)
                ga = archive(pinned(inputs, GEOMETRY, "geometry_archive", g["archive"], g["archive_sha256"]))
                values = pair_quality.extract(branch, ma, ga, left, right, g["status"],
                                              runner.boolean(g["homography_error"]))
                require(all(values[field] == int(g[source]) for field, source in (
                    ("raw_matches", "raw"), ("unique_matches", "unique"), ("raw_inliers", "inliers"),
                    ("unique_inliers", "unique_inliers"), ("homography_unique_inliers", "homography_unique_inliers"))),
                    "Quality support differs from verified geometry")
            values.update(pair_id=pair_id, branch=branch, image_id_a=key[0], image_id_b=key[1],
                          ring_pair=candidate["ring_pair"], preview_id_a=candidate["preview_id_a"],
                          preview_id_b=candidate["preview_id_b"], combined_similarity=float(candidate["combined_similarity"]),
                          matching_status=m["status"], estimation_status=g["status"], matching_archive=m["archive"] or None,
                          geometry_archive=g["archive"] or None, matching_archive_sha256=m["archive_sha256"] or None,
                          geometry_archive_sha256=g["archive_sha256"] or None, matching_run=stage_paths[MATCH],
                          geometry_run=stage_paths[GEOMETRY], feature_run=stage_paths[feature_stage],
                          candidate_run=stage_paths[S_CANDIDATES], mask_run=stage_paths[S_FULL],
                          catalog_sha256=inputs.record(S_CATALOG, "catalog_db")["sha256"],
                          matching_seconds=float(m["seconds"]), geometry_seconds=float(g["seconds"]) if not no_evidence else None)
            for side, uid, ctx in zip("ab", key, (left, right)):
                values[f"features_{side}"] = len(ctx["xy"])
                values.update({f"{name}_{side}": val for name, val in provenance[branch, uid].items()})
            require(no_evidence or set(values) == set(fields), "Unexpected Level 8 column names")
            if no_evidence:
                extra_nullable.update(name for name in fields if values.get(name) is None and name not in legacy_nullable)
            row = {name: values.get(name) for name in fields}
            rows.append(row)
            by_branch[branch] = row
        paired.append(runner.pair_row(by_branch["sift"], by_branch["lightglue"], schema))
    for name in extra_nullable:
        fields[name]["nullable"] = True
    for row in rows:
        try:
            pair_quality.validate(row, schema)
        except ValueError as exc:
            raise IntegrityError(str(exc)) from exc
    require(len(fields) == 215 and all(len(r) == 410 for r in paired), "Wrong Level 8 field coverage")
    schema.update(branch_records=len(rows), paired_records=len(paired),
                  missing_match_nullable_fields=sorted(extra_nullable))
    return schema, rows, paired, selection


def _compare_pilot(inputs, rows, paired):
    for role, key, actual in (("branch_features", lambda r: (r["branch"], r["pair_id"]), rows),
                              ("paired_features", lambda r: r["pair_id"], paired)):
        full = unique(actual, key)
        subset = inputs.json(PILOT, role)
        require(all(key(row) in full and row == full[key(row)] for row in subset),
                f"Pilot/full numerical or provenance mismatch: {role}")


def run_pair_quality(session, *, execution_class, pilot=True):
    stage = PILOT if pilot else FULL
    parents = PARENTS if pilot else (*PARENTS, PILOT, PILOT + "_verify")
    with stage_run(session, stage, script=Path(__file__), upstream=parents,
                   execution_class=execution_class) as (run, rec):
        inputs = Inputs(session, run)
        schema, rows, paired, selection = _extract(inputs, pilot, rec)
        if not pilot:
            _compare_pilot(inputs, rows, paired)
        for role, values in (("branch_features", rows), ("paired_features", paired)):
            run.write_json(role + ".json", values, role)
            run.write_rows(role + ".csv", values, role + "_csv")
        run.write_json("feature_schema.json", schema, "feature_schema")
        run.write_rows("selected_pairs.csv", selection, "selected_pairs")
        recovery = inputs.rows(MATCH, "recovery_pairs")
        run.write_rows("recovery_pairs.csv", recovery, "recovery_pairs",
                       columns=list(inputs.rows(MATCH, "selected_pairs")[0]))
        rec.measure("branch_records", len(rows), "rows")
        rec.measure("paired_records", len(paired), "rows")
        rec.measure("recovery_pairs", len(recovery), "pairs")
        rec.measure("estimation_statuses", dict(Counter(r["estimation_status"] for r in rows)), "branch pairs")
        rec.limit("Pair-quality fields are diagnostic evidence and contain no acceptance or ML labels.")
    return run.attempt, session.state.status(stage)


def verify_pair_quality(session, *, execution_class, pilot=True):
    source = PILOT if pilot else FULL
    stage = source + "_verify"
    parents = (*PARENTS, source) if pilot else (*PARENTS, PILOT, source)
    with stage_run(session, stage, script=Path(__file__), upstream=parents, execution_class=execution_class,
                   requires_approval=pilot) as (run, rec):
        inputs = Inputs(session, run)
        schema, rows, paired, selection = _extract(inputs, pilot, rec)
        require(inputs.json(source, "feature_schema") == schema
                and inputs.json(source, "branch_features") == rows
                and inputs.json(source, "paired_features") == paired
                and inputs.rows(source, "selected_pairs") == selection
                and inputs.rows(source, "recovery_pairs") == inputs.rows(MATCH, "recovery_pairs"),
                "Level 8 output differs from independently reconstructed source evidence")
        for role, expected in (("branch_features_csv", rows), ("paired_features_csv", paired)):
            require(inputs.rows(source, role) == [{k: "" if v is None else str(v) for k, v in r.items()}
                                                for r in expected], "CSV and JSON values differ")
        if not pilot:
            _compare_pilot(inputs, rows, paired)
        run.write_json("quality_audit.json", {"branch_fields": 215, "paired_fields": 410,
                       "branch_rows": len(rows), "paired_rows": len(paired)}, "quality_audit")
    return run.attempt, session.state.status(stage)
