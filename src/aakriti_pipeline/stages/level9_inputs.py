"""Resolve and audit the immutable Level 3–8 evidence used by Level 9."""
import json
from pathlib import Path

import numpy as np

from aakriti import pair_quality, selector
from ..fileio import sha256_bytes, sha256_file, sha256_json
from .common import require
from .level2 import S_MASKVERIFY, S_PILOT as MASK_PILOT
from .level3 import S_CANDIDATES, S_GRAPH
from .phase3_features import archive, load_view, pinned, unique
from .phase3_geometry import FULL as GEOM, PILOT as GEOM_PILOT, audit_geometry
from .phase3_matching import (FULL as MATCH, PILOT as MATCH_PILOT, FEATURE_STAGES,
                              audit_matches, candidates, features, pair, pid, require_successful_matching)
from .phase3_quality import (FULL as QUALITY, PILOT as QUALITY_PILOT, PARENTS as QUALITY_PARENTS, legacy_logic)

PILOT_GATE = "l09_selector_pilot_verify"
APPROVALS = (MASK_PILOT, S_MASKVERIFY, "l05_superpoint_pilot_verify", MATCH_PILOT + "_verify",
             GEOM_PILOT + "_verify", QUALITY_PILOT + "_verify")
UPSTREAM = tuple(dict.fromkeys((*QUALITY_PARENTS, *APPROVALS, MATCH + "_verify",
                               QUALITY_PILOT, QUALITY, QUALITY + "_verify")))
POLICY_PATH = "configs/pipeline/level9_policy_v1.json"
ORIGINAL_POLICY = "configs/level9_selector_v1.json"
PROFILE = "aakriti-generalized-level9/v1"
POLICY_SHA = "0faa902dabcfd4fa45a1e9fac7a488d4a6cfee866b1effc94a0876d7a30291b7"
SELECTOR_SHA = "9806f28a343420b205c79d109d1b09ab9b8245f38c86263ce54c300e0f1c1f52"


def policy(session):
    guard = session.guard
    original = guard.resolve(ORIGINAL_POLICY).read_bytes()
    require(sha256_bytes(original) == POLICY_SHA and sha256_file(Path(selector.__file__)) == SELECTOR_SHA,
            "Frozen selector source or numerical policy changed")
    raw = guard.resolve(POLICY_PATH).read_bytes()
    new = json.loads(raw)
    keys = ("policy_version", "enabled_strategies", "deferred_strategies", "gates", "scoring", "warnings")
    inherited = json.loads(original)
    require(new == {"profile": PROFILE, **{key: inherited[key] for key in keys}},
            "Generalized selector policy differs from the inherited protocol")
    selector.validate_config(new)
    return new, sha256_bytes(raw)


def check_approval(inputs, stage):
    attempt = inputs.session.state.attempt(stage, inputs.attempt(stage))
    approval = attempt["approval"]
    require(approval and approval["decision"] == "approved" and approval["by"].strip()
            and approval["note"].strip() and approval["outputs_sha256"] ==
            sha256_json(sorted((r["path"], r["sha256"]) for r in attempt["outputs"])),
            f"Missing or invalid human approval for {stage}")


class Evidence:
    def __init__(self, inputs, record):
        self.inputs = inputs
        cfg = inputs.session.config
        quality_attempt = inputs.session.state.attempt(QUALITY, inputs.attempt(QUALITY))
        prior_config = cfg.to_dict()
        prior_config["approval_stages"] = [s for s in cfg.approval_stages if s != PILOT_GATE]
        require(quality_attempt["config_sha256"] in {cfg.sha256, sha256_json(prior_config)},
                "Operator configuration differs from Level 8 beyond the Level 9 approval gate")
        for stage in APPROVALS:
            check_approval(inputs, stage)
        self.views, pool, self.recovery = candidates(inputs)
        self.pool = unique(pool, pair)
        require(all(r["session_id"] == cfg.session_id for r in self.views.values()), "Working image session mismatch")
        self.by_preview = unique(list(self.views.values()), lambda row: row["preview_id"])
        require(inputs.rows(MATCH, "selected_pairs") == pool
                and set(unique(inputs.rows(GEOM, "selected_pairs"), pair)) == self.pool.keys(),
                "Match or geometry candidate coverage differs")
        for stage in (MATCH, QUALITY):
            require(inputs.rows(stage, "recovery_pairs") == self.recovery, "Recovery pool differs")
        recovery_record = inputs.record(S_CANDIDATES, "recovery_pairs")
        self.recovery_sha = recovery_record["sha256"]
        self.recovery_path = inputs.path(S_CANDIDATES, "recovery_pairs")
        graph = inputs.json(S_GRAPH, "graph_summary")
        require(graph["nodes"] == len(self.views) and graph["edges"] == len(self.pool),
                "Candidate graph counts differ")
        self.match = unique(inputs.rows(MATCH, "match_manifest"), lambda r: (r["branch"], pair(r)))
        require_successful_matching(self.match.values())
        self.geom = unique(inputs.rows(GEOM, "geometry_manifest"), lambda r: (r["branch"], pair(r)))
        self.quality = unique(inputs.json(QUALITY, "branch_features"), lambda r: (r["branch"], pair(r)))
        expected = {(branch, key) for key in self.pool for branch in FEATURE_STAGES}
        require(self.match.keys() == self.geom.keys() == self.quality.keys() == expected,
                "Branch/pair coverage differs")
        self.schema = inputs.json(QUALITY, "feature_schema")
        schema_ref, legacy = legacy_logic(inputs.session, record)
        require(self.schema["fields"] == schema_ref["fields"] and
                self.schema["paired_diagnostics"] == schema_ref["paired_diagnostics"], "Unexpected Level 8 schema")
        qa = inputs.json(QUALITY + "_verify", "quality_audit")
        paired = unique(inputs.json(QUALITY, "paired_features"), pair)
        require(paired.keys() == self.pool.keys() and len(self.quality) == self.schema["branch_records"] ==
                qa["branch_rows"] and len(paired) == self.schema["paired_records"] == qa["paired_rows"]
                and qa["branch_fields"] == len(self.schema["fields"]), "Level 8 audit or row counts differ")
        for key, candidate in self.pool.items():
            rows = [self.quality[b, key] for b in FEATURE_STAGES]
            for row in rows:
                pair_quality.validate(row, self.schema)
                require(row["pair_id"] == pid(key) and
                        all(row[k] == candidate[k] for k in ("ring_pair", "preview_id_a", "preview_id_b")) and
                        row["combined_similarity"] == float(candidate["combined_similarity"]),
                        "Level 8 pair identity differs")
            require(len(paired[key]) == qa["paired_fields"] and paired[key] == legacy.pair_row(*rows, self.schema),
                    "Level 8 paired data differs from branch data")
        self.feature_manifest, load_features = features(inputs)
        self.xy = {}
        require(all(m.keys() == self.views.keys() for m in self.feature_manifest.values()),
                "Feature manifest image coverage differs")
        for uid, view in self.views.items():
            load_view(inputs, view)
            wh = [int(view["width"]), int(view["height"])]
            for b in FEATURE_STAGES:
                row = self.feature_manifest[b][uid]
                d = load_features(b, uid)
                xy = d["xy"]
                require(row["status"] == "PASS" and all(row[k] == view[k] for k in
                        ("image_id", "preview_id", "ring", "png_path", "sha256", "mask_path", "mask_sha256"))
                        and xy.shape == (int(row["retained"]), 2) and np.isfinite(xy).all()
                        and ((xy >= 0) & (xy < wh)).all() and np.array_equal(d["image_size_wh"], wh),
                        "Feature identity, count or dimensions differ")
                self.xy[b, uid] = xy

    def pilot_selection(self, diagnostics):
        cases = {}
        for row in self.inputs.rows(QUALITY_PILOT, "selected_pairs"):
            key = pair(row)
            require(key in self.pool and row["pair_id"] == pid(key) and row["reason"], "Invalid Level 8 pilot case")
            cases[key] = row["reason"]
        for a, b in diagnostics:
            require(a in self.by_preview and b in self.by_preview, "Unknown diagnostic preview ID")
            key = tuple(sorted(self.by_preview[v]["image_id"] for v in (a, b)))
            require(key in self.pool, "Diagnostic pair must be an existing candidate")
            cases.setdefault(key, "operator_diagnostic")
        require(bool(cases), "Empty selector pilot")
        return dict(sorted(cases.items()))

    def geometry(self, branch, key):
        m, g, row = (table[branch, key] for table in (self.match, self.geom, self.quality))
        require(g["method"] == "USAC_MAGSAC" and float(g["threshold_px"]) == 2.
                and m["pair_id"] == g["pair_id"] == row["pair_id"]
                and g["source_sha256"] == m["archive_sha256"] == row["matching_archive_sha256"]
                and g["archive_sha256"] == row["geometry_archive_sha256"]
                and m["archive"] == row["matching_archive"] and g["archive"] == row["geometry_archive"]
                and m["status"] == row["matching_status"] and g["status"] == row["estimation_status"],
                "Geometry and quality ancestry differ")
        ma = archive(pinned(self.inputs, MATCH, "match_archive", m["archive"], m["archive_sha256"]))
        ga = archive(pinned(self.inputs, GEOM, "geometry_archive", g["archive"], g["archive_sha256"]))
        ends, dims = [], []
        for side, uid in zip("ab", key):
            f = self.feature_manifest[branch][uid]
            v = self.views[uid]
            xy = self.xy[branch, uid]
            require(row[f"features_{side}"] == len(xy) and
                    all(row[f"{name}_{side}"] == source for name, source in {
                        "feature_path": f["feature_path"], "feature_sha256": f["feature_sha256"],
                        "png_path": v["png_path"], "png_sha256": v["sha256"],
                        "mask_path": v["mask_path"], "mask_sha256": v["mask_sha256"],
                    }.items()), "Branch endpoint evidence differs")
            ends.append({"xy": xy})
            dims.append([int(v["width"]), int(v["height"])])
        audit_matches(ma, branch, key, *ends)
        audit_geometry(ga, ma, g, 2., dims)
        k, mask, residual = (ga[name] for name in ("estimation_indices", "inlier_mask", "sampson_px"))
        good = k[mask[k]]
        require(int(m["match_count"]) == len(ma["matches"]) and
                all(row[name] == int(g[source]) for name, source in
                    (("raw_matches", "raw"), ("unique_matches", "unique"), ("raw_inliers", "inliers"),
                     ("unique_inliers", "unique_inliers"))) and len(good) == row["unique_inliers"],
                "Inlier counts differ")
        require(row["f_valid"] == (g["status"] == "ESTIMATED"), "Fundamental validity differs")
        for name, expected in (("median", np.median(residual[good]) if len(good) else None),
                               ("p90", np.percentile(residual[good], 90) if len(good) else None)):
            value = row["sampson_px_unique_inlier_" + name]
            require(value is None if expected is None else value is not None and
                    np.isclose(value, expected, rtol=1e-8, atol=1e-10), "Quality residual quantile differs")
        if row["f_valid"]:
            sv = np.linalg.svd(ga["F"], compute_uv=False)
            require(all(np.isclose(row[name], ratio, rtol=1e-8, atol=1e-10) for name, ratio in
                        (("f_sv3_over_sv2", sv[2]/sv[1]), ("f_sv2_over_sv1", sv[1]/sv[0]))),
                    "Quality F rank ratios differ")
        return ga, good
