"""Generalized Level 9 selector, source-derived audit and command-line entry points."""
import argparse
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import networkx as nx
import numpy as np

from aakriti import selector
from ..config import load_config
from ..errors import IntegrityError
from ..fileio import sha256_bytes, sha256_file, sha256_json
from ..session import Session
from .common import Inputs, require
from .level9_inputs import (Evidence, PILOT_GATE, POLICY_PATH, POLICY_SHA, SELECTOR_SHA, UPSTREAM,
                            check_approval, policy)
from .phase3_features import archive, pinned, save_archive, unique
from .phase3_matching import pair, pid
from .phase3_original import load_source, stage_run
from .phase3_quality import VERIFIER_SHA

PILOT = "l09_selector_pilot"
FULL = "l09_selector"
METHODOLOGY = "aakriti-level-9/v1"
COORDINATES = "working_image_xy"
BASELINES = {"sift": "sift_baseline", "lightglue": "learned_baseline"}
GROUPS = (*BASELINES.values(), "hybrid")
ARCHIVE_COLUMNS = ("group", "pair_id", "image_id_a", "image_id_b", "branch", "index_space", "unique_inliers",
                   "source_geometry_sha256", "archive", "archive_sha256")
AUDIT_SHA = "d9d43e8309ab7e9ff610193f59c9d366f1b4ce98e7661df39331b3e472f78738"


def _upstream(pilot):
    return UPSTREAM if pilot else (*UPSTREAM, PILOT, PILOT_GATE)


def _basis(inputs, digest):
    records = sorted((r["from_stage"], r["attempt"], r["role"], r["path"], r["sha256"])
                     for r in inputs.records if r.get("from_stage") in UPSTREAM)
    return dict(policy_sha256=digest, inherited_policy_sha256=POLICY_SHA, selector_sha256=SELECTOR_SHA,
                evidence_sha256=sha256_json(records), stage_source_sha256=sha256_file(__file__),
                evidence_adapter_sha256=sha256_file(Path(__file__).with_name("level9_inputs.py")),
                configuration_sha256=inputs.session.config.sha256)


def _setup(session, run, rec, pilot):
    inputs = Inputs(session, run)
    cfg, digest = policy(session)
    basis = _basis(inputs, digest)
    if not pilot:
        check_approval(inputs, PILOT_GATE)
        require(inputs.json(PILOT, "selector_basis") == basis
                and inputs.json(PILOT_GATE, "selector_audit")["basis"] == basis,
                "Approved selector pilot uses different policy, inputs, configuration or implementation")
    rec.parameters.update(policy=cfg, policy_path=POLICY_PATH, basis=basis)
    return inputs, cfg, basis, Evidence(inputs, rec)


def _design(evidence, pilot, requested):
    if pilot:
        cases = evidence.pilot_selection(requested)
    else:
        cases = dict.fromkeys(sorted(evidence.pool), "full")
    return [dict(pair_id=pid(key), image_id_a=key[0], image_id_b=key[1], reason=reason)
            for key, reason in cases.items()]


def _layout_arrays(uid, xy, layout=None):
    sift, learned = (xy[b, uid] for b in selector.BRANCHES)
    return dict(image_id=np.array(uid), sift_xy=sift, learned_xy=learned,
                xy=layout.xy if layout is not None else np.concatenate((sift, learned)),
                sift_count=np.array(len(sift), dtype=np.int64), lightglue_count=np.array(len(learned), dtype=np.int64))


def _layout_metadata(evidence, uid):
    view = evidence.views[uid]
    result = {k: view[k] for k in ("image_id", "preview_id", "ring", "png_path", "width", "height")}
    result["png_sha256"] = view["sha256"]
    for branch in selector.BRANCHES:
        row = evidence.feature_manifest[branch][uid]
        for field in ("feature_path", "feature_sha256", "retained"):
            result[branch + "_" + field] = row[field]
    return result


def _archive_arrays(data, good, native, unified, key, branch, group):
    space = "unified" if group == "hybrid" else "native"
    return dict(original_rows=good, native_matches=native, unified_matches=unified,
                matches=unified if space == "unified" else native, xy_a=data["xy_a"][good],
                xy_b=data["xy_b"][good], sampson_px=data["sampson_px"][good], F=data["F"],
                pair_id=np.array(pid(key)), image_id_a=np.array(key[0]), image_id_b=np.array(key[1]),
                branch=np.array(branch), index_space=np.array(space), coordinate_convention=np.array(COORDINATES))


def _groups(decision):
    selected = decision["selected_branch"]
    groups = {group: b for b, group in BASELINES.items() if decision[b]["eligible"]}
    if selected is not None:
        groups["hybrid"] = selected
    return groups


def _edges(evidence, decisions):
    edges = dict(candidate=list(evidence.pool), **{g: [] for g in GROUPS})
    for d in decisions:
        for group in _groups(d):
            edges[group].append(pair(d))
    return edges


def graph_metrics(nodes, edges, rings):
    graph = nx.Graph()
    graph.add_nodes_from(sorted(nodes))
    graph.add_edges_from(edges)
    sizes = sorted((len(c) for c in nx.connected_components(graph)), reverse=True)
    bridges = sorted([*sorted(e)] for e in nx.bridges(graph))
    arts = sorted(nx.articulation_points(graph))
    isolated = sorted(nx.isolates(graph))
    groups = Counter("|".join(sorted((rings[a], rings[b]))) for a, b in edges)
    return dict(edges=graph.number_of_edges(), components=len(sizes), component_sizes=sizes,
                largest_component=max(sizes), isolated_images=len(isolated), isolated_ids=isolated,
                bridges=len(bridges), bridge_edges=bridges, articulation_points=len(arts), articulation_ids=arts,
                cross_ring_edges=sum(rings[a] != rings[b] for a, b in edges), ring_pair_edges=dict(sorted(groups.items())))


def _report(evidence, decisions, exports, requested, graphs, pilot):
    diag_ids = {tuple(sorted(evidence.by_preview[x]["image_id"] for x in p)) for p in requested}
    for graph in graphs.values():
        diag_ids.update(tuple(e) for e in graph["bridge_edges"])
    diagnostics = []
    for d in decisions:
        key = pair(d)
        if key in diag_ids or any(d[b]["estimation_status"] == "F_ESTIMATION_ERROR" for b in selector.BRANCHES):
            diagnostics.append(d)
    groups = {}
    for group in GROUPS:
        values = [int(r["unique_inliers"]) for r in exports if r["group"] == group]
        groups[group] = dict(pairs=len(values), unique_inliers=sum(values))
    return dict(scope="pilot_subset" if pilot else "all_candidates", images=len(evidence.views),
                candidates=len(evidence.pool), decisions=len(decisions), recovery_pairs=len(evidence.recovery),
                recovery_sha256=evidence.recovery_sha, recovery_activated=0,
                strategy_counts={s: sum(d["strategy"] == s for d in decisions) for s in ("SIFT", "LEARNED", "REJECT")},
                groups=groups, graphs=graphs, diagnostics=diagnostics)


def _decorate(d, evidence, key):
    candidate = evidence.pool[key]
    for b in selector.BRANCHES:
        row = evidence.quality[b, key]
        d[b].update(estimation_status=row["estimation_status"], matching_status=row["matching_status"],
                    source_geometry_sha256=row["geometry_archive_sha256"])
    return dict(d, preview_id_a=candidate["preview_id_a"], preview_id_b=candidate["preview_id_b"],
                ring_pair=candidate["ring_pair"])


def _check_pilot_subset(inputs, decisions, layouts, exports):
    decisions = unique(decisions, pair)
    require(all(decisions.get(pair(row)) == row for row in inputs.json(PILOT, "selector_decisions")),
            "Pilot/full decisions differ")
    for role, key, rows, archive_role in (
        ("selector_layout_manifest", lambda r: r["image_id"], layouts, "selector_layout"),
        ("selector_correspondence_manifest", lambda r: (r["group"], pair(r)), exports, "selector_correspondence"),
    ):
        indexed = unique(rows, key)
        for old in inputs.rows(PILOT, role):
            current = indexed.get(key(old))
            require(current is not None and all(str(current[k]) == v for k, v in old.items()
                    if k not in {"archive", "archive_sha256"}), f"Pilot/full {role} metadata differs")
            previous = pinned(inputs, PILOT, archive_role, old["archive"], old["archive_sha256"])
            _equal_arrays(archive(inputs.session.guard.resolve(current["archive"])), archive(previous))


def _write_recovery(run, evidence):
    raw = evidence.recovery_path.read_bytes()
    require(sha256_bytes(raw) == evidence.recovery_sha, "Recovery pool hash changed")
    dest = run.path("recovery_pairs.csv")
    with dest.open("xb") as stream:
        stream.write(raw)
    run.register_output(dest, "selector_recovery")


def run_selection(session, *, execution_class, pilot=True, diagnostics=()):
    stage = PILOT if pilot else FULL
    require(pilot or not diagnostics, "Full selection inherits approved pilot diagnostics")
    with stage_run(session, stage, script=Path(__file__), upstream=_upstream(pilot),
                   execution_class=execution_class, methodology_version=METHODOLOGY) as (run, rec):
        inputs, cfg, basis, evidence = _setup(session, run, rec, pilot)
        requested = [list(p) for p in diagnostics] if pilot else inputs.json(PILOT, "selector_design")["diagnostics"]
        design = _design(evidence, pilot, requested)
        run.write_json("policy.json", cfg, "selector_policy")
        run.write_json("basis.json", basis, "selector_basis")
        run.write_json("design.json", dict(diagnostics=requested, cases=design), "selector_design")
        _write_recovery(run, evidence)
        for folder in ("layouts", *GROUPS):
            run.makedirs(folder)
        layouts, layout_rows = {}, []
        for index, uid in enumerate(sorted(evidence.views)):
            layout = selector.build_layout(uid, *(evidence.xy[b, uid] for b in selector.BRANCHES))
            layouts[uid] = layout
            ref, digest = save_archive(run, f"layouts/{index}.npz", _layout_arrays(uid, evidence.xy, layout),
                                       "selector_layout")
            layout_rows.append(dict(_layout_metadata(evidence, uid),
                                    sift_count=layout.sift_count, lightglue_count=layout.learned_count,
                                    archive=ref, archive_sha256=digest))
        decisions, exports = [], []
        for entry in design:
            key = pair(entry)
            d = _decorate(selector.select_pair(*(evidence.quality[b, key] for b in selector.BRANCHES), cfg),
                          evidence, key)
            decisions.append(d)
            sources = {b: evidence.geometry(b, key) for b in selector.BRANCHES}
            payloads = {}
            for group, b in _groups(d).items():
                data, good = sources[b]
                if b not in payloads:
                    payloads[b] = selector.selected_geometry(b, data, *(layouts[i] for i in key))
                result = payloads[b]
                require(np.array_equal(result["original_rows"], good), "Selector changed unique inlier rows")
                arrays = _archive_arrays(data, good, result["native_matches"], result["unified_matches"], key, b, group)
                ref, digest = save_archive(run, f"{group}/{d['pair_id']}.npz", arrays, "selector_correspondence")
                exports.append(dict(group=group, pair_id=pid(key), image_id_a=key[0], image_id_b=key[1],
                                    branch=b, index_space=arrays["index_space"].item(), unique_inliers=len(good),
                                    archive=ref, archive_sha256=digest,
                                    source_geometry_sha256=d[b]["source_geometry_sha256"]))
        run.write_json("decisions.json", decisions, "selector_decisions")
        run.write_rows("layout_manifest.csv", layout_rows, "selector_layout_manifest")
        run.write_rows("correspondence_manifest.csv", exports, "selector_correspondence_manifest",
                       columns=ARCHIVE_COLUMNS)
        edges = _edges(evidence, decisions)
        rings = {k: v["ring"] for k, v in evidence.views.items()}
        graphs = {group: graph_metrics(rings, ee, rings) for group, ee in edges.items()}
        report = _report(evidence, decisions, exports, requested, graphs, pilot)
        run.write_json("summary.json", report, "selector_summary")
        if not pilot:
            _check_pilot_subset(inputs, decisions, layout_rows, exports)
        for field in ("decisions", "recovery_pairs", "strategy_counts", "groups"):
            rec.measure(field, report[field])
        rec.limit("Heuristic scores and graph connectivity do not validate poses or reconstruction accuracy.")
    return run.attempt, session.state.status(stage)


def _equal_arrays(actual, expected):
    require(actual.keys() == expected.keys() and all(actual[k].dtype == expected[k].dtype
            and np.array_equal(actual[k], expected[k]) for k in expected), "Selector output archive differs")


def _audit_logic(session, rec):
    root = session.guard.root
    dependency = load_source(root, "scripts/verify_level8_inputs.py", VERIFIER_SHA, rec)
    with patch.dict("sys.modules", {"verify_level8_inputs": dependency}):
        return load_source(root, "scripts/verify_level9_checkpoint.py", AUDIT_SHA, rec)


def verify_selection(session, *, execution_class, pilot=True):
    source = PILOT if pilot else FULL
    stage = source + "_verify"
    with stage_run(session, stage, script=Path(__file__), upstream=(*_upstream(pilot), source),
                   execution_class=execution_class, requires_approval=pilot,
                   methodology_version=METHODOLOGY) as (run, rec):
        inputs, cfg, basis, evidence = _setup(session, run, rec, pilot)
        audit = _audit_logic(session, rec)
        require(inputs.json(source, "selector_policy") == cfg and inputs.json(source, "selector_basis") == basis,
                "Selection policy or provenance differs")
        require(sha256_file(inputs.path(source, "selector_recovery")) == evidence.recovery_sha,
                "Selection recovery pool bytes differ")
        design = inputs.json(source, "selector_design")
        if not pilot:
            require(design["diagnostics"] == inputs.json(PILOT, "selector_design")["diagnostics"],
                    "Full diagnostic cases differ from the approved pilot")
        require(design["cases"] == _design(evidence, pilot, design["diagnostics"]), "Selector pair membership differs")
        decision_rows = inputs.json(source, "selector_decisions")
        decisions = unique(decision_rows, pair)
        require(list(decisions) == [pair(r) for r in design["cases"]], "Selector decision coverage or order differs")
        layout_rows = inputs.rows(source, "selector_layout_manifest")
        layouts = unique(layout_rows, lambda r: r["image_id"])
        require(layouts.keys() == evidence.views.keys(), "Incomplete feature layouts")
        used_layouts = set()
        for uid, row in layouts.items():
            expected = _layout_arrays(uid, evidence.xy)
            require(all(row[k] == v for k, v in _layout_metadata(evidence, uid).items())
                    and all(int(row[k]) == int(expected[k]) for k in ("sift_count", "lightglue_count")),
                    "Layout manifest counts differ")
            path = pinned(inputs, source, "selector_layout", row["archive"], row["archive_sha256"])
            _equal_arrays(archive(path), expected)
            used_layouts.add(path)
        exports = inputs.rows(source, "selector_correspondence_manifest")
        correspondence = unique(exports, lambda r: (r["group"], pair(r)))
        expected_exports, used_exports = set(), set()
        for key, actual in decisions.items():
            values = {b: audit.branch_policy(evidence.quality[b, key], cfg) for b in selector.BRANCHES}
            expected = _decorate(dict(pair_id=pid(key), image_id_a=key[0], image_id_b=key[1],
                                      policy_version=cfg["policy_version"], **values,
                                      **audit.choice(*values.values(), cfg)), evidence, key)
            try:
                audit.compare(actual, expected, f"selector decision {pid(key)}")
            except RuntimeError as exc:
                raise IntegrityError(str(exc)) from exc
            sources = {b: evidence.geometry(b, key) for b in selector.BRANCHES}
            for group, b in _groups(expected).items():
                expected_exports.add((group, key))
                require((group, key) in correspondence, "Selector export missing")
                row = correspondence[group, key]
                data, good = sources[b]
                native = data["matches"][good]
                offsets = [len(evidence.xy["sift", uid]) if b == "lightglue" else 0 for uid in key]
                unified = (native.astype(np.uint64) + np.array(offsets, dtype=np.uint64)).astype(np.uint32)
                arrays = _archive_arrays(data, good, native, unified, key, b, group)
                require(row["pair_id"] == pid(key) and row["branch"] == b and
                        row["index_space"] == arrays["index_space"].item() and int(row["unique_inliers"]) == len(good)
                        and row["source_geometry_sha256"] == expected[b]["source_geometry_sha256"],
                        "Selector correspondence manifest differs")
                for j, side in enumerate("ab"):
                    require(len(np.unique(native[:, j])) == len(native)
                            and len(np.unique(arrays["xy_" + side], axis=0)) == len(native),
                            "One-to-one correspondence conflict")
                path = pinned(inputs, source, "selector_correspondence", row["archive"], row["archive_sha256"])
                _equal_arrays(archive(path), arrays)
                used_exports.add(path)
        require(correspondence.keys() == expected_exports and len(used_layouts) == len(layouts)
                and len(used_exports) == len(exports)
                and used_layouts == set(inputs.paths(source, "selector_layout"))
                and used_exports == set(inputs.paths(source, "selector_correspondence")),
                "Unexpected or repeated selector archives")
        if not pilot:
            _check_pilot_subset(inputs, decision_rows, layout_rows, exports)
        # The original verifier uses BFS and explicit removal, independent of NetworkX.
        rings = {k: v["ring"] for k, v in evidence.views.items()}
        edges = _edges(evidence, decision_rows)
        stored = inputs.json(source, "selector_summary")
        require(stored["graphs"].keys() == edges.keys(), "Selector graph coverage differs")
        for group, ee in edges.items():
            graph = stored["graphs"][group]
            expected = audit.graph_audit(rings, ee, rings)
            require(graph.keys() == graph_metrics(rings, [], rings).keys() and
                    all(expected[k] == graph[k] for k in graph), "Independent graph audit differs")
        require(stored == _report(evidence, decision_rows, exports, design["diagnostics"], stored["graphs"], pilot),
                "Selector summary differs")
        run.write_json("selector_audit.json", dict(basis=basis, decisions=len(decisions), archives=len(exports),
                       layouts=len(layouts), recovery_sha256=evidence.recovery_sha, graphs=stored["graphs"]),
                       "selector_audit")
    return run.attempt, session.state.status(stage)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    parser.add_argument("--config", required=True)
    parser.add_argument("--execution-class", choices=("real", "synthetic"), required=True)
    parser.add_argument("--diagnostic", action="append", default=[], metavar="PREVIEW_A/PREVIEW_B")
    parser.add_argument("action", choices=("pilot", "verify-pilot", "full", "verify-full"))
    args = parser.parse_args(argv)
    selected = [value.split("/") for value in args.diagnostic]
    if selected and (args.action != "pilot" or any(len(p) != 2 or not all(p) for p in selected)):
        parser.error("Use --diagnostic PREVIEW_A/PREVIEW_B with pilot only")
    with Session(args.root, load_config(args.config)) as session:
        kwargs = {"execution_class": args.execution_class, "pilot": args.action.endswith("pilot")}
        if args.action.startswith("verify-"):
            attempt, status = verify_selection(session, **kwargs)
        else:
            attempt, status = run_selection(session, diagnostics=selected, **kwargs)
    print(f"Level 9 {args.action}, attempt {attempt}: {status}")
    return 0 if status in {"PASSED", "NEEDS_APPROVAL"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
