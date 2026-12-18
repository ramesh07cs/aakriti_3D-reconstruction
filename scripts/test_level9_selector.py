"""Level 9.2 synthetic policy/mapping tests and pinned analysis verification.

Default: verify Level 9.1 files and configuration, execute synthetic tests,
then save a new design checkpoint. --self-test: synthetic tests only.
Never performs real-pair decisions, feature export or database writes.
"""
import argparse
import copy
import hashlib
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aakriti.selector import (build_layout, evaluate_branch, load_config, map_native_indices,
                              select_pair, selected_geometry, validate_config)

CONFIG = ROOT / "configs/level9_selector_v1.json"
ANALYSIS = "runs/selector-analysis-20261218-202854-281052"
ANALYSIS_SHA = "db780dda2781dc07523c76d021f7ec9dfb90c5714313456e273c0a07f9354784"
FULL = "runs/pair-quality-full-20261218-195809-989940"
FULL_SHA = "688aceb711fc83cfc137586c0ace352f79f86ca95920f6e46fd69b13f81ce0b3"
ANALYSIS_SCRIPT_SHA = "ce8da5a4b12aaceb79efc85bf0ab1ee5b5b34c44fb940062439335e364e22eb6"


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verified(relative, expected):
    p = (ROOT / relative).resolve()
    check(p.is_relative_to(ROOT.resolve()) and p.is_file(), "Missing or unsafe: " + str(p))
    check(digest(p) == expected, "Hash mismatch: " + str(p))
    return p


def verify_analysis(config):
    check(config["analysis_run"] == ANALYSIS and config["analysis_summary_sha256"] == ANALYSIS_SHA
          and config["source_full_run"] == FULL and config["source_full_summary_sha256"] == FULL_SHA,
          "Config provenance does not match approved inputs")
    p = verified(ANALYSIS + "/summary.json", ANALYSIS_SHA)
    s = json.loads(p.read_text(encoding="utf-8-sig"))
    check(s["status"] == "PASS" and s["stage"] == "9.1" and s["source_run"] == FULL
          and s["script_sha256"] == ANALYSIS_SCRIPT_SHA and s["candidate_pairs"] == 934
          and s["images"] == 96 and s["recovery_pairs_preserved"] == 3626
          and s["branch_records"] == 1868 and s["paired_records"] == 934
          and s["verified_data_files"] == 4155 and s["selector_rules"] == "NOT_DESIGNED"
          and s["pair_acceptance"] == "NOT_ASSESSED", "Level 9.1 summary contract mismatch")
    names = {"distributions.csv", "graph_sensitivity.csv", "graph_sensitivity.json", "missingness.csv",
             "paired_delta_distributions.csv", "ring_pair_distributions.csv", "source_hashes.json",
             "spearman_correlations.csv"}
    check(set(s["output_sha256"]) == names, "Incomplete analysis outputs")
    for name, sha in s["output_sha256"].items():
        verified(ANALYSIS + "/" + name, sha)
    verified(FULL + "/summary.json", FULL_SHA)
    return s


def fixture(branch, n=40, total=60, coverage=0.5, p90=1.0):
    return dict(branch=branch, pair_id="synthetic-pair", image_id_a="synthetic-a", image_id_b="synthetic-b",
        matching_status="PASS", estimation_status="ESTIMATED", f_valid=True,
        f_sv3_over_sv2=1e-10, f_sv2_over_sv1=0.5, unique_inliers=n, unique_matches=total,
        unique_inlier_ratio=n/total if total else None,
        sampson_px_unique_inlier_median=p90/2, sampson_px_unique_inlier_p90=p90,
        fg_grid_occupancy_a=coverage, fg_grid_occupancy_b=coverage, hull_coverage_a=0.2, hull_coverage_b=0.2,
        boundary_risk_fraction_a=0.02, boundary_risk_fraction_b=0.03,
        near_duplicate_fraction_a=0.0, near_duplicate_fraction_b=0.0, near_zero_unique_flag=False,
        h_available=True, homography_dominant_legacy=False, homography_error=False,
        native_common_disagreement_count=0, nonfinite_residual_count=0)


def must_raise(call, label):
    try:
        call()
    except ValueError:
        return
    raise AssertionError("Expected failure: " + label)


def tests(config):
    results = []
    def tested(name, condition):
        check(bool(condition), "Test failed: " + name)
        results.append(name)

    good_s = fixture("sift", 60, 90, .60, .6)
    good_l = fixture("lightglue", 400, 600, .80, 1.65)
    failed_s = dict(good_s, estimation_status="NO_MODEL", f_valid=False)
    failed_l = dict(good_l, estimation_status="INSUFFICIENT", f_valid=False)
    for name, s, l, expect in [
            ("only_sift", good_s, failed_l, "SIFT"),
            ("only_learned", failed_s, good_l, "LEARNED"),
            ("both_failed", failed_s, failed_l, "REJECT"),
            ("both_valid_sift_wins", fixture("sift", 200, 250, .8, .2), good_l, "SIFT"),
            ("both_valid_learned_wins", fixture("sift", 16, 28, .15, .9), good_l, "LEARNED")]:
        decision = select_pair(s, l, config)
        tested(name, decision["strategy"] == expect)
        tested(name + "_determinism", decision == select_pair(s, l, config))
        tested(name + "_baseline_consistency", decision["sift"] == evaluate_branch(s, config)
               and decision["lightglue"] == evaluate_branch(l, config))

    small = fixture("lightglue", 8, 10, .3, 0)
    small["near_zero_unique_flag"] = True
    r = evaluate_branch(small, config)
    tested("near_zero_with_weak_support_rejected", not r["eligible"]
           and "INSUFFICIENT_UNIQUE_INLIERS" in r["rejection_reasons"]
           and "NEAR_ZERO_RESIDUAL_DIAGNOSTIC" in r["diagnostic_warnings"])
    for name, updates, reason in [
            ("low_ratio", {"unique_matches": 1000, "unique_inlier_ratio": .06}, "LOW_UNIQUE_INLIER_RATIO"),
            ("inconsistent_ratio", {"unique_inlier_ratio": .9}, "INLIER_RATIO_INCONSISTENT"),
            ("weak_endpoint_coverage", {"fg_grid_occupancy_b": .04}, "LOW_FOREGROUND_GRID_OCCUPANCY"),
            ("missing_endpoint", {"fg_grid_occupancy_b": None}, "FOREGROUND_COVERAGE_UNDEFINED_OR_INVALID"),
            ("zero_hull", {"hull_coverage_a": 0.0}, "ZERO_OR_TOO_SMALL_HULL_COVERAGE"),
            ("missing_residual", {"sampson_px_unique_inlier_p90": None}, "INLIER_RESIDUAL_UNDEFINED_OR_INVALID"),
            ("nan_residual", {"sampson_px_unique_inlier_p90": float("nan")}, "INLIER_RESIDUAL_UNDEFINED_OR_INVALID"),
            ("residual_out_of_range", {"sampson_px_unique_inlier_p90": 2.1}, "INLIER_RESIDUAL_INCONSISTENT"),
            ("rank_failure", {"f_sv3_over_sv2": .01}, "F_RANK_DIAGNOSTIC_INVALID"),
            ("count_failure", {"unique_inliers": -1}, "INVALID_SUPPORT_COUNTS"),
            ("matching_failure", {"matching_status": "ERROR"}, "MATCHING_NOT_PASS")]:
        r = evaluate_branch(dict(good_s, **updates), config)
        tested(name, not r["eligible"] and reason in r["rejection_reasons"] and r["quality_score"] is None)

    exact = evaluate_branch(fixture("sift", 15, 60, .10, 2.0), config)
    tested("inclusive_provisional_gate_boundaries", exact["eligible"] and exact["score_components"]["support"] == 0)
    x = evaluate_branch(fixture("sift", 200, 250, .6, 1), config)
    y = evaluate_branch(fixture("sift", 1000, 1250, .6, 1), config)
    tested("support_saturates", x["quality_score"] == y["quality_score"])
    expected = .35 + .25*.6 + .40*.5
    tested("manual_score", math.isclose(x["quality_score"], expected))
    warning = evaluate_branch(dict(good_s, boundary_risk_fraction_b=.20, near_duplicate_fraction_b=.03,
                                  homography_dominant_legacy=True, h_available=False), config)
    tested("warnings_not_gates", warning["eligible"] and len(warning["diagnostic_warnings"]) == 4
           and warning["quality_score"] == evaluate_branch(good_s, config)["quality_score"])
    missing = evaluate_branch(dict(good_s, boundary_risk_fraction_a=None), config)
    tested("optional_missing_diagnostic", missing["eligible"] and
           "BOUNDARY_DIAGNOSTIC_UNAVAILABLE" in missing["diagnostic_warnings"])
    tie = select_pair(fixture("sift"), fixture("lightglue"), config)
    tested("deterministic_numerical_tie", tie["reason"] == "NUMERICAL_TIE" and tie["strategy"] == "LEARNED")
    must_raise(lambda: select_pair(good_s, dict(good_l, pair_id="different"), config), "mismatched pair")
    results.append("mismatched_pair_guard")
    invalid = copy.deepcopy(config); invalid["scoring"]["weights"]["support"] = .9
    must_raise(lambda: validate_config(invalid), "invalid weights")
    results.append("invalid_weights_guard")
    sensitivity = copy.deepcopy(config)
    sensitivity["gates"]["minimum_unique_inlier_ratio"] = .75
    validate_config(sensitivity)
    tested("configurable_ratio_gate", not evaluate_branch(good_s, sensitivity)["eligible"])
    sensitivity = copy.deepcopy(config)
    sensitivity["scoring"]["weights"] = {"support": .5, "coverage": .3, "residual": .2}
    validate_config(sensitivity)
    tested("configurable_score_weights", math.isclose(evaluate_branch(fixture("sift", 200, 250, .6, 1),
          sensitivity)["quality_score"], .5 + .3*.6 + .2*.5))
    invalid = copy.deepcopy(config); invalid["enabled_strategies"].append("UNION")
    must_raise(lambda: validate_config(invalid), "unsupported fusion")
    results.append("unsupported_fusion_guard")

    a = build_layout("A", [[1.,1.],[2.,2.],[3.,3.]], [[10.,1.],[11.,2.],[12.,3.]])
    b = build_layout("B", [[4.,1.],[5.,2.]], [[20.,1.],[21.,2.],[22.,3.]])
    c = build_layout("C", [[1.,1.]], [[30.,1.],[31.,2.]])
    raw = np.array([[0,0],[1,1],[2,2]], dtype=np.int64)
    tested("detector_offsets", np.array_equal(map_native_indices(raw, "lightglue", a, b),
                                               [[3,2],[4,3],[5,4]]))
    tested("sift_identity", np.array_equal(map_native_indices(raw[:2], "sift", a,b), raw[:2]))
    tested("same_image_same_index_across_pairs",
           map_native_indices(np.array([[1,1]]), "lightglue", a,b)[0,0] ==
           map_native_indices(np.array([[1,1]]), "lightglue", a,c)[0,0] == 4)
    must_raise(lambda: map_native_indices(np.array([[3,0]]), "lightglue", a,b), "out of range")
    must_raise(lambda: map_native_indices(np.array([[-1,0]]), "sift", a,b), "negative index")
    results += ["out_of_range_guard", "negative_index_guard"]
    # Horizontal epipolar model. Synthetic mapping fixture only; not a geometry estimator test.
    F = np.array([[0.,0.,0.],[0.,0.,-1.],[0.,1.,0.]])/np.sqrt(2.)
    geom = dict(image_id_a=np.array("A"), image_id_b=np.array("B"), matches=raw,
                xy_a=a.xy[3:], xy_b=b.xy[2:], estimation_indices=np.array([2,0]),
                inlier_mask=np.array([True,True,True]), sampson_px=np.zeros(3), F=F)
    exported = selected_geometry("lightglue", geom, a,b)
    tested("unique_common_inliers_only", np.array_equal(exported["original_rows"], [2,0])
           and np.array_equal(exported["unified_matches"], [[5,4],[3,2]]))
    tested("geometry_coordinates_preserved", np.array_equal(exported["xy_a"], geom["xy_a"][[2,0]])
           and np.array_equal(exported["F"], F) and np.array_equal(exported["native_matches"], raw[[2,0]]))
    geom_mask = dict(geom, inlier_mask=np.array([True,True,False]), sampson_px=np.array([0.,0.,3.]))
    tested("common_mask_intersection", np.array_equal(selected_geometry("lightglue",geom_mask,a,b)["original_rows"],[0]))
    bad = dict(geom, xy_a=geom["xy_a"]+.5)
    must_raise(lambda: selected_geometry("lightglue",bad,a,b), "coordinate mismatch")
    results.append("coordinate_mismatch_guard")
    bad = dict(geom, estimation_indices=np.array([0,0]))
    must_raise(lambda: selected_geometry("lightglue",bad,a,b), "duplicate estimation index")
    results.append("duplicate_estimation_index_guard")
    bad = dict(geom, image_id_a=np.array("C"))
    must_raise(lambda: selected_geometry("lightglue",bad,a,b), "image order")
    results.append("image_order_guard")
    conflicts = np.array([[0,0],[0,1]], dtype=np.int64)
    bad = dict(geom, matches=conflicts, estimation_indices=np.array([0,1]), inlier_mask=np.ones(2,bool),
               sampson_px=np.zeros(2), xy_a=a.xy[[3,3]], xy_b=b.xy[[2,3]])
    must_raise(lambda: selected_geometry("lightglue",bad,a,b), "one-to-one conflict")
    results.append("one_to_one_conflict_guard")
    return results


def main(self_test):
    cfg = load_config(CONFIG)
    cases = tests(cfg)
    print(f"Level 9.2 synthetic policy and mapping checks: PASS ({len(cases)})")
    if self_test:
        return
    analysis = verify_analysis(cfg)
    print("Pinned Level 9.1 summary, eight analysis outputs and Level 8 summary: PASS")
    out = ROOT / "runs" / ("selector-design-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    out.mkdir(exist_ok=False)
    # Preserve exact input policy bytes.
    (out / "selector_config.json").write_bytes(CONFIG.read_bytes())
    module = ROOT / "src/aakriti/selector.py"
    report = dict(status="PASS", stage="9.2", analysis_run=ANALYSIS, analysis_summary_sha256=ANALYSIS_SHA,
                  source_full_run=FULL, source_full_summary_sha256=FULL_SHA,
                  policy_version=cfg["policy_version"], config_sha256=digest(CONFIG),
                  selector_module_sha256=digest(module), test_script_sha256=digest(Path(__file__)),
                  analysis_output_sha256=analysis["output_sha256"], synthetic_checks_passed=len(cases),
                  synthetic_checks=cases, supported_strategies=cfg["enabled_strategies"],
                  deferred_strategies=cfg["deferred_strategies"], acceptance_gates=cfg["gates"],
                  scoring=cfg["scoring"], calibration="PROVISIONAL_SINGLE_OBJECT_NOT_VALIDATED",
                  index_mapping="Stable per-image concatenation; original detector-specific tracks; no merging",
                  real_data_decisions="NOT_RUN", real_correspondence_exports="NOT_RUN",
                  source_archive_modifications=0, camera_poses="NOT_ESTIMATED",
                  recovery_pairs_preserved=3626,
                  output_sha256={"selector_config.json":digest(out/"selector_config.json")})
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print("\n===== LEVEL 9.2 RULE DESIGN AND SYNTHETIC TESTS: PASS =====")
    print("Policy:", cfg["policy_version"])
    print("Synthetic checks:", len(cases))
    print("Enabled:", ", ".join(cfg["enabled_strategies"]))
    print("Deferred:", ", ".join(cfg["deferred_strategies"]))
    print("Provisional gates:", json.dumps(cfg["gates"]))
    print("Scoring:", json.dumps(cfg["scoring"]))
    print("No real image-pair decisions or correspondence exports performed.")
    print("Run:", out.relative_to(ROOT).as_posix())
    print("Summary SHA256:", digest(out/"summary.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    main(args.self_test)
