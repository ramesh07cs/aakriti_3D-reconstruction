"""Aakriti 9.2: deterministic provisional branch-selection policy and index mapping.

No model fitting, database writes, real-dataset execution or cross-detector fusion.
Scores are heuristic utility scores, not calibrated probabilities.
"""
from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np

BRANCHES = ("sift", "lightglue")
STRATEGIES = {"sift": "SIFT", "lightglue": "LEARNED"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def numeric(value):
    return type(value) in (int, float) and math.isfinite(value)


def fraction(value):
    return numeric(value) and 0 <= value <= 1


def validate_config(config):
    require(config["policy_version"] == "9.2-branch-selection-v1", "Unexpected policy version")
    require(config["enabled_strategies"] == ["SIFT", "LEARNED", "REJECT"]
            and config["deferred_strategies"] == ["UNION", "INTERSECTION"],
            "Only branch selection and rejection are implemented")
    g, s, w = config["gates"], config["scoring"], config["warnings"]
    require(set(g) == {"minimum_unique_inliers", "minimum_unique_inlier_ratio",
            "minimum_foreground_grid_occupancy", "minimum_hull_coverage_exclusive",
            "maximum_common_residual_px", "maximum_f_sv3_over_sv2_exclusive",
            "minimum_f_sv2_over_sv1_exclusive"}, "Unknown or missing gate")
    require(type(g["minimum_unique_inliers"]) is int and g["minimum_unique_inliers"] >= 8,
            "Minimum support must be >=8")
    for key in ("minimum_unique_inlier_ratio", "minimum_foreground_grid_occupancy",
                "minimum_hull_coverage_exclusive"):
        require(fraction(g[key]) and g[key] < 1, "Invalid " + key)
    # These are inherited archive-model criteria rather than tuning knobs.
    require(g["maximum_common_residual_px"] == 2.0
            and g["maximum_f_sv3_over_sv2_exclusive"] == 1e-6
            and g["minimum_f_sv2_over_sv1_exclusive"] == 1e-12, "Level 7 geometry contract changed")
    require(set(s) == {"support_saturation_count", "weights", "tie_epsilon"}, "Invalid score config")
    require(type(s["support_saturation_count"]) is int
            and s["support_saturation_count"] > g["minimum_unique_inliers"], "Invalid saturation")
    weights = s["weights"]
    require(set(weights) == {"support", "coverage", "residual"}
            and all(fraction(x) for x in weights.values())
            and math.isclose(sum(weights.values()), 1, rel_tol=0, abs_tol=1e-12), "Weights must sum to 1")
    require(numeric(s["tie_epsilon"]) and 0 <= s["tie_epsilon"] <= 1e-6, "Invalid tie epsilon")
    require(set(w) == {"boundary_risk_fraction", "near_duplicate_fraction"}
            and all(fraction(x) for x in w.values()), "Invalid warning thresholds")
    return config


def load_config(path):
    return validate_config(json.loads(Path(path).read_text(encoding="utf-8-sig")))


def endpoint_reduce(row, key, reducer):
    values = [row.get(key + "_" + side) for side in "ab"]
    return float(reducer(values)) if all(fraction(x) for x in values) else None


def evaluate_branch(row, config):
    """Mandatory validity checks, provisional adequacy gates, bounded utility."""
    branch = row.get("branch")
    require(branch in BRANCHES, "Unknown matching branch")
    g, s, w = config["gates"], config["scoring"], config["warnings"]
    fail, warnings = [], []
    n, total = row.get("unique_inliers"), row.get("unique_matches")
    ratio = row.get("unique_inlier_ratio")
    med, p90 = (row.get("sampson_px_unique_inlier_" + x) for x in ("median", "p90"))
    coverage = endpoint_reduce(row, "fg_grid_occupancy", min)
    hull = endpoint_reduce(row, "hull_coverage", min)
    boundary = endpoint_reduce(row, "boundary_risk_fraction", max)
    duplicate = endpoint_reduce(row, "near_duplicate_fraction", max)
    valid_counts = type(n) is int and type(total) is int and 0 <= n <= total
    f_ratio3, f_ratio2 = row.get("f_sv3_over_sv2"), row.get("f_sv2_over_sv1")

    if row.get("matching_status") != "PASS":
        fail.append("MATCHING_NOT_PASS")
    if row.get("estimation_status") != "ESTIMATED" or row.get("f_valid") is not True:
        fail.append("NO_VALID_F")
    else:
        if not (fraction(f_ratio3) and fraction(f_ratio2) and
                f_ratio3 < g["maximum_f_sv3_over_sv2_exclusive"] and
                f_ratio2 > g["minimum_f_sv2_over_sv1_exclusive"]):
            fail.append("F_RANK_DIAGNOSTIC_INVALID")
    if not valid_counts:
        fail.append("INVALID_SUPPORT_COUNTS")
    elif n < g["minimum_unique_inliers"]:
        fail.append("INSUFFICIENT_UNIQUE_INLIERS")
    if not fraction(ratio) or not valid_counts or total == 0:
        fail.append("INLIER_RATIO_UNDEFINED_OR_INVALID")
    elif not math.isclose(ratio, n / total, rel_tol=1e-9, abs_tol=1e-10):
        fail.append("INLIER_RATIO_INCONSISTENT")
    elif ratio < g["minimum_unique_inlier_ratio"]:
        fail.append("LOW_UNIQUE_INLIER_RATIO")
    if coverage is None:
        fail.append("FOREGROUND_COVERAGE_UNDEFINED_OR_INVALID")
    elif coverage < g["minimum_foreground_grid_occupancy"]:
        fail.append("LOW_FOREGROUND_GRID_OCCUPANCY")
    if hull is None:
        fail.append("HULL_COVERAGE_UNDEFINED_OR_INVALID")
    elif hull <= g["minimum_hull_coverage_exclusive"]:
        fail.append("ZERO_OR_TOO_SMALL_HULL_COVERAGE")
    if not (numeric(med) and numeric(p90)):
        fail.append("INLIER_RESIDUAL_UNDEFINED_OR_INVALID")
    elif not 0 <= med <= p90 <= g["maximum_common_residual_px"]:
        fail.append("INLIER_RESIDUAL_INCONSISTENT")

    # Diagnostic indicators do not independently justify rejection or acceptance.
    if row.get("near_zero_unique_flag") is True:
        warnings.append("NEAR_ZERO_RESIDUAL_DIAGNOSTIC")
    if row.get("homography_dominant_legacy") is True:
        warnings.append("HOMOGRAPHY_DOMINANT_LEGACY_WARNING")
    if row.get("h_available") is not True:
        warnings.append("HOMOGRAPHY_UNAVAILABLE")
    if row.get("homography_error") is True:
        warnings.append("HOMOGRAPHY_ESTIMATION_ERROR")
    if boundary is None:
        warnings.append("BOUNDARY_DIAGNOSTIC_UNAVAILABLE")
    elif boundary > w["boundary_risk_fraction"]:
        warnings.append("HIGH_BOUNDARY_RISK")
    if duplicate is None:
        warnings.append("NEAR_DUPLICATE_DIAGNOSTIC_UNAVAILABLE")
    elif duplicate > w["near_duplicate_fraction"]:
        warnings.append("NEAR_DUPLICATE_COORDINATES")
    nonfinite = row.get("nonfinite_residual_count")
    if type(nonfinite) is int and nonfinite > 0:
        warnings.append("NONFINITE_RAW_RESIDUAL_ENTRIES")
    disagree = row.get("native_common_disagreement_count")
    if type(disagree) is int and disagree > 0:
        warnings.append("NATIVE_COMMON_MASK_DISAGREEMENT")

    inputs = dict(unique_inliers=n if type(n) is int else None,
                  unique_matches=total if type(total) is int else None,
                  unique_inlier_ratio=ratio if fraction(ratio) else None,
                  residual_median_px=med if numeric(med) else None,
                  residual_p90_px=p90 if numeric(p90) else None,
                  fg_grid_occupancy_min=coverage, hull_coverage_min=hull,
                  boundary_risk_fraction_max=boundary, near_duplicate_fraction_max=duplicate)
    result = dict(branch=branch, eligible=not fail, rejection_reasons=fail, diagnostic_warnings=warnings,
                  inputs=inputs, score_components=None, quality_score=None)
    if fail:
        return result

    minimum, cap = g["minimum_unique_inliers"], s["support_saturation_count"]
    support = min(1.0, max(0.0, math.log(n / minimum) / math.log(cap / minimum)))
    residual = 1.0 - p90 / g["maximum_common_residual_px"]
    components = dict(support=support, coverage=coverage, residual=residual)
    score = sum(s["weights"][k] * components[k] for k in ("support", "coverage", "residual"))
    result.update(score_components=components, quality_score=float(score))
    return result


def select_pair(sift, learned, config):
    """Same policy for baselines, then choose only among eligible branches."""
    require(sift.get("branch") == "sift" and learned.get("branch") == "lightglue",
            "Incorrect branch order")
    for k in ("pair_id", "image_id_a", "image_id_b"):
        require(type(sift.get(k)) is str and sift[k] and sift[k] == learned.get(k), "Pair context mismatch " + k)
    require(sift["image_id_a"] != sift["image_id_b"], "Self pair")
    a, b = evaluate_branch(sift, config), evaluate_branch(learned, config)
    result = dict(pair_id=sift["pair_id"], image_id_a=sift["image_id_a"], image_id_b=sift["image_id_b"],
                  policy_version=config["policy_version"], sift=a, lightglue=b,
                  strategy="REJECT", selected_branch=None, reason="NEITHER_BRANCH_ELIGIBLE",
                  score_gap=None, tie_breaker=None)
    valid = [r for r in (a, b) if r["eligible"]]
    if not valid:
        return result
    if len(valid) == 1:
        chosen, reason, tie = valid[0], "ONLY_ELIGIBLE_BRANCH", None
    else:
        difference = a["quality_score"] - b["quality_score"]
        result["score_gap"] = float(abs(difference))
        if abs(difference) > config["scoring"]["tie_epsilon"]:
            chosen, reason, tie = (a if difference > 0 else b), "HIGHER_QUALITY_SCORE", None
        else:
            # Exact/numerical tie only, not a cost-derived preference.
            chosen = min(valid, key=lambda r: (-r["inputs"]["unique_inliers"],
                         -r["inputs"]["fg_grid_occupancy_min"], r["inputs"]["residual_p90_px"], r["branch"]))
            reason, tie = "NUMERICAL_TIE", "support_desc,coverage_desc,residual_p90_asc,branch_name_asc"
    result.update(strategy=STRATEGIES[chosen["branch"]], selected_branch=chosen["branch"], reason=reason, tie_breaker=tie)
    return result


@dataclass(frozen=True)
class ImageFeatureLayout:
    """Per-image immutable coordinates and native branch sizes; no merging."""
    image_id: str
    sift_count: int
    learned_count: int
    xy: np.ndarray

    def bounds(self, branch):
        require(branch in BRANCHES, "Unknown feature branch")
        return (0, self.sift_count) if branch == "sift" else (self.sift_count, self.learned_count)


def build_layout(image_id, sift_xy, learned_xy):
    require(type(image_id) is str and image_id, "Missing image identity")
    arrays = [np.asarray(a) for a in (sift_xy, learned_xy)]
    for a in arrays:
        require(a.ndim == 2 and a.shape[1] == 2 and a.dtype.kind in "fiu"
                and np.isfinite(a).all(), "Invalid feature coordinates")
    require(sum(len(a) for a in arrays) <= np.iinfo(np.uint32).max, "Too many keypoints")
    xy = np.concatenate(arrays, axis=0)
    xy.setflags(write=False)
    return ImageFeatureLayout(image_id, len(arrays[0]), len(arrays[1]), xy)


def map_native_indices(matches, branch, layout_a, layout_b):
    """One stable index map per image; branch offsets can differ per endpoint."""
    require(layout_a.image_id != layout_b.image_id, "Self pair")
    m = np.asarray(matches)
    require(m.ndim == 2 and m.shape[1] == 2 and m.dtype.kind in "iu", "Invalid match index array")
    a_off, a_n = layout_a.bounds(branch)
    b_off, b_n = layout_b.bounds(branch)
    require(np.all(m >= 0) and np.all(m[:, 0] < a_n) and np.all(m[:, 1] < b_n),
            "Native keypoint index out of bounds")
    out = m.astype(np.uint64) + np.array([a_off, b_off], dtype=np.uint64)
    return out.astype(np.uint32)


def selected_geometry(branch, geometry, layout_a, layout_b):
    """Map common geometric inliers from Level 7 uniqueness subset, not raw rows.

    Archive F and coordinates remain in working-image convention. No fusion,
    coordinate shifts, or COLMAP geometry configuration is attempted here.
    """
    def scalar_string(name):
        val = np.asarray(geometry[name])
        require(val.size == 1, "Non-scalar image id")
        return str(val.item())

    require(scalar_string("image_id_a") == layout_a.image_id
            and scalar_string("image_id_b") == layout_b.image_id, "Geometry image order mismatch")
    matches = np.asarray(geometry["matches"])
    mapped = map_native_indices(matches, branch, layout_a, layout_b)
    n = len(matches)
    unique = np.asarray(geometry["estimation_indices"])
    mask = np.asarray(geometry["inlier_mask"])
    residual = np.asarray(geometry["sampson_px"])
    require(unique.ndim == 1 and unique.dtype.kind in "iu" and len(np.unique(unique)) == len(unique)
            and np.all(unique >= 0) and np.all(unique < n), "Invalid estimation_indices")
    require(mask.shape == (n,) and mask.dtype == np.bool_, "Invalid common inlier mask")
    require(residual.shape == (n,) and residual.dtype.kind == "f", "Invalid residual array")
    require(np.array_equal(mask, np.isfinite(residual) & (residual <= 2.0) & (residual >= 0)),
            "Stored common mask inconsistent")
    good = unique[mask[unique]]
    require(len(good) > 0, "No verified unique inliers to map")
    selected = mapped[good]
    require(len(np.unique(selected[:, 0])) == len(selected)
            and len(np.unique(selected[:, 1])) == len(selected), "One-to-one conflicts")
    xy_a, xy_b = layout_a.xy[selected[:, 0]], layout_b.xy[selected[:, 1]]
    for side, xy in (("a", xy_a), ("b", xy_b)):
        archive_xy = np.asarray(geometry["xy_" + side])
        require(archive_xy.shape == (n, 2) and np.array_equal(archive_xy[good], xy),
                "Mapped coordinates differ from verified original " + side)
        require(len(np.unique(xy, axis=0)) == len(xy), "Exact coordinate duplicate")
    F = np.asarray(geometry["F"], dtype=float)
    require(F.shape == (3, 3) and np.isfinite(F).all() and
            np.isclose(np.linalg.norm(F), 1, rtol=1e-6, atol=1e-8), "Invalid F")
    sv = np.linalg.svd(F, compute_uv=False)
    require(sv[1] > 0 and sv[2] / sv[1] < 1e-6 and sv[1] / sv[0] > 1e-12, "Invalid F rank")
    return dict(original_rows=good.copy(), native_matches=matches[good].copy(), unified_matches=selected,
                xy_a=xy_a.copy(), xy_b=xy_b.copy(), sampson_px=residual[good].copy(), F=F.copy())
