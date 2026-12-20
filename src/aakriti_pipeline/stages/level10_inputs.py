"""Registered Level 9 evidence and deterministic Level 10 database scope."""
import json
from itertools import combinations

import numpy as np

from ..fileio import sha256_bytes, sha256_json
from .common import require
from .level1 import S_PREPROC
from .level2 import S_FULL, S_MASKVERIFY
from .level3 import S_CANDIDATES, S_PAIR_INPUTS
from .level9 import BASELINES, COORDINATES, GROUPS, FULL as L9, PILOT as L9_PILOT
from .level9_inputs import PILOT_GATE as L9_GATE, check_approval
from .phase3_features import archive, load_view, pinned, unique
from .phase3_matching import pair, pid

L9_VERIFY = L9 + "_verify"
PILOT = "l10_database_pilot"
GATE = PILOT + "_verify"
FULL = "l10_database"
TOOLS = ("colmap_executable", "level10_profile")
PARENTS = (L9_PILOT, L9_GATE, L9, L9_VERIFY, S_PAIR_INPUTS, S_CANDIDATES,
           S_PREPROC, S_FULL, S_MASKVERIFY)
PIN_ROLES = ("selector_basis", "selector_summary", "selector_decisions", "selector_policy",
             "selector_layout_manifest", "selector_correspondence_manifest", "selector_audit", "selector_recovery")


def check_identity(actual, expected):
    require(actual == expected, "Wrong experiment, object, session or execution class")


def _selector_groups(row):
    groups = {g: b for b, g in BASELINES.items() if row[b]["eligible"]}
    b = row["selected_branch"]
    require((b is None and row["strategy"] == "REJECT" and not groups) or
            (b in BASELINES and row[b]["eligible"] and
             row["strategy"] == {"sift": "SIFT", "lightglue": "LEARNED"}[b]), "Invalid selector decision")
    if b is not None:
        groups["hybrid"] = b
    return groups


class Evidence:
    def __init__(self, inputs, execution_class):
        self.inputs = inputs
        self.session = session = inputs.session
        cfg = session.config
        config = cfg.to_dict()
        config["approval_stages"] = [s for s in cfg.approval_stages if s != GATE]
        for key in TOOLS:
            config["tools"].pop(key, None)
        selector_attempt = session.state.attempt(L9, inputs.attempt(L9))
        require(selector_attempt["config_sha256"] == sha256_json(config),
                "Operator configuration changed beyond Level 10 tools and approval gate")
        check_approval(inputs, L9_GATE)
        check_approval(inputs, S_MASKVERIFY)
        approved = session.state.attempt(L9_GATE, inputs.attempt(L9_GATE))["approval"]
        identity = [cfg.experiment_id, cfg.object_id, cfg.session_id, execution_class]
        check_identity([selector_attempt[k] for k in ("experiment_id", "object", "session", "execution_class")],
                       identity)
        profile_path = cfg.tools.get("level10_profile")
        self.profile, self.profile_sha256 = {}, None
        if profile_path:
            raw = session.guard.resolve(profile_path).read_bytes()
            self.profile, self.profile_sha256 = json.loads(raw), sha256_bytes(raw)
            check_identity(self.profile["identity"], identity)
            require(set(self.profile["pins"]) == set(PIN_ROLES), "Incomplete selector approval profile")
            for role, digest in self.profile["pins"].items():
                stage = L9_VERIFY if role == "selector_audit" else L9
                require(inputs.record(stage, role)["sha256"] == digest, f"Closed Level 9 pin differs: {role}")
            require(inputs.attempt(L9_GATE) == self.profile["selector_pilot_attempt"] and
                    approved["outputs_sha256"] == self.profile["selector_pilot_approval_sha256"],
                    "Level 9 pilot approval does not match closure")
        elif execution_class == "real":
            require(False, "Real import requires an operator-pinned Level 9 profile")

        basis = inputs.json(L9, "selector_basis")
        self.summary = inputs.json(L9, "selector_summary")
        self.audit = inputs.json(L9_VERIFY, "selector_audit")
        require(basis == inputs.json(L9_PILOT, "selector_basis") == self.audit["basis"] ==
                inputs.json(L9_GATE, "selector_audit")["basis"], "Level 9 basis or audit differs")
        require(inputs.json(L9, "selector_policy") == inputs.json(L9_PILOT, "selector_policy"),
                "Level 9 pilot/full policy differs")
        self.views = unique(inputs.rows(S_PAIR_INPUTS, "input_manifest"), lambda row: row["image_id"])
        self.ids = {uid: n for n, uid in enumerate(sorted(self.views), 1)}
        require(self.ids and len(self.ids) < 2147483647, "Invalid image count")
        require(len({r["png_path"].casefold() for r in self.views.values()}) == len(self.views),
                "Duplicate working image names")
        self.candidates = unique(inputs.rows(S_CANDIDATES, "candidate_pairs"), pair)
        recovery = unique(inputs.rows(S_CANDIDATES, "recovery_pairs"), pair)
        self.recovery = inputs.path(L9, "selector_recovery")
        self.recovery_sha = inputs.record(L9, "selector_recovery")["sha256"]
        require(self.recovery_sha == inputs.record(S_CANDIDATES, "recovery_pairs")["sha256"] ==
                self.summary["recovery_sha256"] == self.audit["recovery_sha256"] and
                self.summary["recovery_activated"] == 0 and len(recovery) == self.summary["recovery_pairs"] and
                not self.candidates.keys() & recovery.keys() and
                self.candidates.keys() | recovery.keys() == set(combinations(self.ids, 2)),
                "Candidate/recovery partition differs")
        self.layout_rows = unique(inputs.rows(L9, "selector_layout_manifest"), lambda r: r["image_id"])
        require(self.layout_rows.keys() == self.views.keys() and
                self.audit["layouts"] == len(self.views) == self.summary["images"], "Layout coverage differs")
        self.decisions = unique(inputs.json(L9, "selector_decisions"), pair)
        require(self.decisions.keys() == self.candidates.keys() and
                len(self.decisions) == self.audit["decisions"] == self.summary["decisions"],
                "Candidate decision coverage differs")
        wanted = {}
        for k, d in self.decisions.items():
            require(d["pair_id"] == pid(k) and all(d[field] == self.candidates[k][field]
                    for field in ("preview_id_a", "preview_id_b", "ring_pair")), "Decision identity differs")
            wanted.update({(g, k): b for g, b in _selector_groups(d).items()})
        self.exports = unique(inputs.rows(L9, "selector_correspondence_manifest"), lambda r: (r["group"], pair(r)))
        require(self.exports.keys() == wanted.keys() and len(self.exports) == self.audit["archives"],
                "Unexpected, missing, rejected or recovery correspondence export")
        for (g, k), r in self.exports.items():
            b = wanted[g, k]
            d = self.decisions[k][b]
            require(r["pair_id"] == pid(k) and r["branch"] == b and
                    r["source_geometry_sha256"] == d["source_geometry_sha256"] and
                    int(r["unique_inliers"]) == d["inputs"]["unique_inliers"],
                    "Correspondence manifest provenance differs")
            pinned(inputs, L9, "selector_correspondence", r["archive"], r["archive_sha256"])

    def layouts(self):
        result = {}
        for uid, view in self.views.items():
            row = self.layout_rows[uid]
            require(all(row[k] == view[k] for k in ("png_path", "width", "height", "preview_id", "ring")) and
                    row["png_sha256"] == view["sha256"] and view["session_id"] == self.session.config.session_id,
                    "Layout working image identity differs")
            load_view(self.inputs, view)
            data = archive(pinned(self.inputs, L9, "selector_layout", row["archive"], row["archive_sha256"]))
            w, h = int(view["width"]), int(view["height"])
            require(data["image_id"].item() == uid and
                    np.array_equal(data["xy"], np.concatenate((data["sift_xy"], data["learned_xy"]))),
                    "Unified layout differs")
            for tag, field in (("sift", "sift_xy"), ("lightglue", "learned_xy")):
                xy = data[field]
                require(xy.shape == (int(row[tag + "_count"]), 2) and xy.dtype.kind == "f" and
                        np.isfinite(xy).all() and ((xy >= 0) & (xy + .5 < [w, h])).all(),
                        "Invalid coordinates, dimensions or native layout count")
            result[uid] = {"sift_baseline": data["sift_xy"], "learned_baseline": data["learned_xy"],
                           "hybrid": data["xy"]}
        return result

    def correspondence(self, group, key):
        row = self.exports[group, key]
        return archive(pinned(self.inputs, L9, "selector_correspondence", row["archive"], row["archive_sha256"]))

    def plan(self, pilot):
        reasons = {}
        if pilot:
            for g in GROUPS:
                eligible = [k for gg, k in self.exports if gg == g]
                if eligible:
                    k = min(eligible, key=lambda k: (-int(self.exports[g, k]["unique_inliers"]), k))
                    reasons.setdefault(k, []).append("strongest_" + g)
            # Include an ordinary rejection if no operator rejection diagnostic is present.
            reject = next((k for k in sorted(self.decisions) if self.decisions[k]["strategy"] == "REJECT"), None)
            if reject:
                reasons.setdefault(reject, []).append("rejected_control")
        diagnostics = []
        for case in self.profile.get("diagnostics", []):
            keys = [k for k, d in self.decisions.items()
                    if {d["preview_id_a"], d["preview_id_b"]} == set(case["previews"])]
            require(len(keys) == 1, "Missing or ambiguous operator diagnostic")
            k = keys[0]
            d = self.decisions[k]
            counts = {g: int(self.exports.get((g, k), {}).get("unique_inliers", 0)) for g in GROUPS}
            require(counts == case["counts"] and d["strategy"] == case["strategy"] and
                    ("lightglue_warning" not in case or case["lightglue_warning"] in d["lightglue"]["diagnostic_warnings"])
                    and ("lightglue_status" not in case or case["lightglue_status"] == d["lightglue"]["estimation_status"]),
                    "Diagnostic outcome differs from verified operator reference")
            diagnostics.append(dict(case, image_ids=list(k), pair_id=pid(k), observed_counts=counts))
            reasons.setdefault(k, []).append(case["reason"])
        scope = set(reasons) if pilot else set(self.candidates)
        images = sorted({uid for k in scope for uid in k}) if pilot else sorted(self.views)
        require(images, "Empty database scope")
        return dict(mode="pilot" if pilot else "full", image_ids=self.ids, images=images,
                    pairs={g: [list(k) for k in sorted(scope) if (g, k) in self.exports] for g in GROUPS},
                    cases=[dict(image_ids=list(k), pair_id=pid(k), reasons=reasons[k]) for k in sorted(reasons)],
                    diagnostics=diagnostics, recovery_pairs=int(self.summary["recovery_pairs"]),
                    recovery_sha256=self.recovery_sha, recovery_activated=0)


def validate_correspondence(evidence, layouts, group, key, z):
    row = evidence.exports[group, key]
    branch = row["branch"]
    space = "unified" if group == "hybrid" else "native"
    require((z["image_id_a"].item(), z["image_id_b"].item()) == key and z["pair_id"].item() == pid(key)
            and z["branch"].item() == branch and z["coordinate_convention"].item() == COORDINATES
            and z["index_space"].item() == row["index_space"] == space, "Archive identity or index space differs")
    native = z["native_matches"]
    require(native.dtype.kind in "iu" and native.shape == (int(row["unique_inliers"]), 2) and
            len(native) >= 15 and (native >= 0).all(), "Invalid native match indices")
    unified = []
    for j, (side, uid) in enumerate(zip("ab", key)):
        base = layouts[uid][BASELINES[branch]]
        col = native[:, j]
        require((col < len(base)).all() and len(np.unique(col)) == len(col) and
                np.array_equal(base[col], z["xy_" + side]), "Native index outside layout or coordinate mismatch")
        unified.append(col.astype(np.int64) + (len(layouts[uid]["sift_baseline"]) if branch == "lightglue" else 0))
    unified = np.column_stack(unified)
    active = unified if group == "hybrid" else native
    require(np.array_equal(z["unified_matches"], unified) and np.array_equal(z["matches"], active),
            "Active correspondence indices differ")
    require(z["F"].shape == (3, 3) and np.isfinite(z["F"]).all() and np.linalg.norm(z["F"]) > 0,
            "Invalid source fundamental matrix")
    return active
