"""Regression tests for the independent-review corrections (capture groups, identity/lineage,
failure preservation, Rembg safeguards)."""
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from itertools import combinations
from pathlib import Path
from unittest import mock

from _fixtures import GENERIC_CONFIG, ProjectCase
from _synthetic import (APPROVER, INCOMING, ChainCase, PipelineCase, make_incoming, pipeline_config,
                        write_pilot_manifest)
from aakriti_pipeline import capture, state as st
from aakriti_pipeline.config import parse_config
from aakriti_pipeline.errors import (ConfigError, CrossObjectError, IntegrityError, UnsupportedCaptureStructure,
                                     UpstreamError)
from aakriti_pipeline.fileio import read_json, sha256_file
from aakriti_pipeline.methodology import PAIRING, SEGMENTATION
from aakriti_pipeline.pairing import generate_candidates, pair_key
from aakriti_pipeline.results import current_results, current_status, export_attempt, export_session
from aakriti_pipeline.session import Session
from aakriti_pipeline.stages import level1 as L1, level1_catalog as C1, level2 as L2, level3 as L3

SYN = {"execution_class": "synthetic"}
PARAMS = {k: v for k, v in PAIRING.items() if k != "minimum_similarity_threshold"}
FOUR_RINGS = [{"name": "bottom", "order": 0}, {"name": "mid", "order": 1}, {"name": "top", "order": 2},
              {"name": "extra", "order": 3}]
GROUPS = {"extra": {"closed_loop": False, "supplementary": True}}


def karuwa_like(approval="APPROVAL-REF-001", **extra):
    order = {"basis": "filename_sequence", "closed_loop": True, "groups": GROUPS}
    if approval:
        order["methodology_approval"] = approval
    return pipeline_config(rings=FOUR_RINGS, within_ring_order=order, **extra)


def fake(counts, seed=2):
    import random
    rng = random.Random(seed)
    images = [{"image_id": f"{r}-{i:03d}", "ring": r, "sequence_order": i}
              for r, n in counts.items() for i in range(1, n + 1)]
    sims = {pair_key(a["image_id"], b["image_id"]): {"combined_similarity": rng.random()}
            for a, b in combinations(images, 2)}
    return images, sims


def dead_pid():
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    return p.pid


# ---------------------------------------------------------------------------------------
# 1. Capture groups
# ---------------------------------------------------------------------------------------
class CaptureGroupConfigTests(unittest.TestCase):
    def cfg(self, order, rings=FOUR_RINGS):
        d = json.loads(json.dumps(GENERIC_CONFIG))
        d["rings"] = rings
        d["within_ring_order"] = order
        return d

    def test_backward_compatible_and_round_trips(self):
        old = parse_config(self.cfg({"basis": "filename_sequence", "closed_loop": True}))
        self.assertEqual(old.to_dict()["within_ring_order"], {"basis": "filename_sequence", "closed_loop": True})
        new = karuwa_like()
        self.assertEqual(parse_config(new.to_dict()), new)
        self.assertEqual(new.within_ring_order["groups"], GROUPS)

    def test_invalid_group_settings_are_rejected(self):
        base = {"basis": "filename_sequence", "closed_loop": True}
        bad = [dict(base, groups={"nope": {"closed_loop": False}}),
               dict(base, groups={"extra": {"closed_loop": "no"}}),
               dict(base, groups={"extra": {"angle": 90}}),
               dict(base, groups={"extra": {}}), dict(base, groups={}),
               dict(base, groups={"extra": {"supplementary": True}}),  # inherits closed_loop=True: not allowed
               dict(base, groups={"extra": {"supplementary": True, "closed_loop": True}}),
               dict(base, methodology_approval=" ")]
        for order in bad:
            with self.assertRaises(ConfigError, msg=str(order)):
                parse_config(self.cfg(order))

    def test_actual_per_group_loop_closure(self):
        self.assertEqual(capture.loop_closure_by_ring(karuwa_like()),
                         {"bottom": True, "mid": True, "top": True, "extra": False})
        open_global = pipeline_config(rings=FOUR_RINGS, within_ring_order={
            "basis": "filename_sequence", "closed_loop": False, "groups": {"mid": {"closed_loop": True}}})
        self.assertEqual(capture.loop_closure_by_ring(open_global),
                         {"bottom": False, "mid": True, "top": False, "extra": False})
        self.assertEqual(capture.supplementary_groups(karuwa_like()), ["extra"])
        with self.assertRaises(UnsupportedCaptureStructure):
            capture.loop_closure_by_ring(pipeline_config(within_ring_order=None))


class MixedGroupPairingTests(unittest.TestCase):
    LEVELS = {"bottom": 0, "mid": 1, "top": 2, "extra": 3}
    COUNTS = {"bottom": 7, "mid": 6, "top": 8, "extra": 3}

    def run_pairs(self, by_ring):
        images, sims = fake(self.COUNTS)
        params = {k: v for k, v in PARAMS.items() if k != "loop_closure"}
        params["loop_closure_by_ring"] = by_ring
        selected, evidence = generate_candidates(images, sims, self.LEVELS, params)
        return images, selected, evidence

    def test_extra_is_not_a_closed_ring_and_is_never_excluded(self):
        by_ring = capture.loop_closure_by_ring(karuwa_like())
        images, selected, evidence = self.run_pairs(by_ring)
        extra = {i["image_id"] for i in images if i["ring"] == "extra"}
        within_extra = {k: v for k, v in selected.items() if set(k) <= extra}
        self.assertEqual(len(within_extra), 3)  # all three pairs, open sequence only
        self.assertTrue(all(v == {"sequential_neighbor"} for v in within_extra.values()))
        self.assertFalse(any("proposed_loop_closure" in v for k, v in selected.items() if set(k) & extra))
        covered = {u for k in selected for u in k}
        self.assertTrue(extra <= covered and covered == {i["image_id"] for i in images})  # nothing dropped
        closed = {i["image_id"] for i in images if i["ring"] == "bottom"}
        self.assertTrue(any("proposed_loop_closure" in v for k, v in selected.items() if set(k) <= closed))
        reasons = {r for v in selected.values() for r in v}
        self.assertTrue({"adjacent_ring_retrieval", "nonadjacent_ring_retrieval"} <= reasons)
        # extra (level 3) is adjacent to top (2) and non-adjacent to bottom (0)
        self.assertTrue(any(e["query_id"] in extra and e["target_ring"] == "top" for ev in evidence.values() for e in ev))

    def test_single_global_value_matches_per_group_dictionary(self):
        images, sims = fake({"bottom": 7, "mid": 6, "top": 8})
        levels = {"bottom": 0, "mid": 1, "top": 2}
        a = generate_candidates([dict(i) for i in images], sims, levels, PARAMS)
        by_ring = dict(PARAMS, loop_closure_by_ring={"bottom": True, "mid": True, "top": True})
        b = generate_candidates([dict(i) for i in images], sims, levels, by_ring)
        self.assertEqual((dict(a[0]), dict(a[1])), (dict(b[0]), dict(b[1])))  # Buddha behaviour preserved

    def test_closed_loop_on_the_small_group_is_still_unsupported(self):
        with self.assertRaises(UnsupportedCaptureStructure):
            self.run_pairs({"bottom": True, "mid": True, "top": True, "extra": True})

    def test_supplementary_pairing_needs_documented_approval(self):
        counts = {"bottom": 5, "mid": 5, "top": 5, "extra": 3}
        with self.assertRaises(UnsupportedCaptureStructure) as ctx:
            capture.check_pairing_support(karuwa_like(approval=None), counts)
        self.assertIn("methodological approval", str(ctx.exception))
        self.assertTrue(capture.check_pairing_support(karuwa_like(), counts))
        with self.assertRaises(UnsupportedCaptureStructure):  # a closed group still needs more than 3 images
            capture.check_pairing_support(karuwa_like(), {"bottom": 5, "mid": 3, "top": 5, "extra": 3})


class MixedGroupPipelineTests(PipelineCase):
    COUNTS = {"bottom": 5, "mid": 5, "top": 5, "extra": 3}

    def test_pilot_and_pairing_with_a_supplementary_group(self):
        with Session(self.root, karuwa_like(approval=None)) as s:
            for fn in (L1.run_ingestion, L1.run_inspection, L1.run_previews, L1.run_preprocessing, L1.run_quality,
                       L1.run_similarity, C1.run_catalog, C1.run_catalog_verification):
                self.assertEqual(fn(s, **SYN)[1], "PASSED")
            write_pilot_manifest(s)
            self.assertEqual(L2.run_pilot(s, mock=True, **SYN)[1], "FAILED")  # approval reference missing
            a = s.state.latest(s.state.load(), "l02_pilot")
            self.assertEqual(a["failure"]["type"], "UnsupportedCaptureStructure")
            self.assertIn("pilot sampling", a["failure"]["message"])
        with Session(self.root, karuwa_like()) as s:
            self.assertEqual(L2.run_pilot(s, mock=True, **SYN)[1], "NEEDS_APPROVAL")
            rec = self.record_of(s, "l02_pilot")
            self.assertEqual(rec["measurements"]["pilot_images_per_ring"]["value"],
                             {"bottom": 4, "extra": 3, "mid": 4, "top": 4})  # all 3 extra images, none dropped
            s.approve("l02_pilot", 2, APPROVER, "pilot reviewed")
            L2.run_full_masks(s, mock=True, **SYN)
            L2.run_mask_verification(s, **SYN)
            s.approve("l02_mask_verification", 1, APPROVER, "masks reviewed")
            for fn in (L3.run_pairing_inputs, L3.run_foreground_similarity, L3.run_candidates, L3.run_graph):
                self.assertEqual(fn(s, **SYN)[1], "PASSED", fn.__name__)
            inputs = self.read(s, "l03_inputs", "input_manifest")
            self.assertEqual(len(inputs), 18)  # nothing excluded
            executed = {"bottom": True, "mid": True, "top": True, "extra": False}
            for stage in ("l03_inputs", "l03_candidates"):
                rec = self.record_of(s, stage)
                shown = rec["parameters"].get("loop_closure_by_ring") or rec["measurements"]["loop_closure_by_ring"]["value"]
                self.assertEqual(shown, executed)
                self.assertNotIn("loop_closure", rec["parameters"].get("pairing", {}))  # no contradictory default
            summary = json.loads(self.out_path(s, "l03_candidates", "candidate_summary").read_text())
            self.assertEqual(summary["parameters"]["loop_closure_by_ring"], executed)
            self.assertNotIn("loop_closure", summary["parameters"])
            self.assertEqual(summary["covered_images"], 18)
            cand = self.read(s, "l03_candidates", "candidate_pairs")
            extra_ids = {r["image_id"] for r in inputs if r["ring"] == "extra"}
            self.assertFalse([c for c in cand if {c["image_id_a"], c["image_id_b"]} <= extra_ids
                              and "proposed_loop_closure" in c["selection_reasons"]])
            summary_in = json.loads(self.out_path(s, "l03_inputs", "pairing_inputs_summary").read_text())
            self.assertEqual(summary_in["supplementary_groups"], ["extra"])
            self.assertEqual(summary_in["methodology_approval"], "APPROVAL-REF-001")

    def record_of(self, s, stage):
        return json.loads(self.out_path(s, stage, "research_record").read_text())


# ---------------------------------------------------------------------------------------
# 2. Identity and lineage
# ---------------------------------------------------------------------------------------
class IdentityTests(ChainCase):
    LEVEL = "l1"

    def test_synthetic_derived_results_cannot_feed_real_stages(self):
        with self.session() as s:
            self.assertEqual(s.state.load()["execution_class"], "synthetic")
            from aakriti_pipeline.research import stage_run
            with self.assertRaises(CrossObjectError):  # a new real attempt in a synthetic-bound session
                with stage_run(s, "l09_probe", script=self.script, execution_class="real"):
                    pass
            self.assertEqual(s.state.status("l09_probe"), "PENDING")
            labels = {"execution_class": "real", "inference": "actual", "experiment_id": "multi_object_v1"}
            with self.assertRaises(UpstreamError) as ctx:  # synthetic upstream cannot enter a real stage
                s.start_stage("l09_probe", self.script, upstream=["l01_quality"], labels=labels)
            self.assertIn("never mix", str(ctx.exception))
            with self.assertRaises(UpstreamError):
                L2.run_pilot(s, mock=False, execution_class="real")  # real pilot on a synthetic catalog

    def test_tampered_state_cannot_launder_the_label(self):
        with self.session() as s:
            pass
        path = self.root / "runs/pot/s01/pipeline_state.json"
        state = read_json(path)
        state["execution_class"] = None  # attacker clears the session binding...
        path.write_text(json.dumps(state))
        with self.session() as s:
            labels = {"execution_class": "real", "inference": "actual", "experiment_id": "multi_object_v1"}
            with self.assertRaises(UpstreamError):  # ...but the per-attempt labels still block lineage
                s.start_stage("l09_probe", self.script, upstream=["l01_quality"], labels=labels)

    def test_experiment_identity_cannot_be_relabelled(self):
        with self.session() as s:
            export_attempt(s, "l01_ingestion", 1)
        other = pipeline_config(experiment_id="other_experiment")
        with self.assertRaises(CrossObjectError):
            with Session(self.root, other):
                pass
        unentered = Session(self.root, other)
        with self.assertRaises(CrossObjectError):
            export_attempt(unentered, "l01_quality", 1)
        self.assertFalse((self.root / "results" / "other_experiment").exists())
        self.assertTrue((self.root / "results/multi_object_v1/pot/s01/synthetic/l01_ingestion-a01-passed.json").exists())
        with self.session() as s:
            doc = read_json(export_attempt(s, "l01_quality", 1))
            self.assertEqual(doc["identity"]["experiment_id"], "multi_object_v1")

    def test_exported_identity_is_the_recorded_one(self):
        with self.session() as s:
            path = export_attempt(s, "l01_quality", 1)
            self.assertEqual(read_json(path)["identity"]["experiment_id"], s.state.load()["experiment_id"])
            a = s.state.attempt("l01_quality", 1)
            self.assertEqual((a["experiment_id"], a["execution_class"], a["inference"]),
                             ("multi_object_v1", "synthetic", "not_applicable"))


class StaleResultTests(ChainCase):
    LEVEL = "l1"

    def test_superseded_results_become_historical_without_rewriting_their_records(self):
        with self.session() as s:
            ok = export_attempt(s, "l01_catalog", 1)
            self.assertEqual(read_json(ok)["currency_at_export"]["classification"], "current")
            self.assertEqual(current_status(s, ok)["classification"], "current")
            before = ok.read_bytes()
            s.supersede("l01_catalog_verification", "re-run")
            s.supersede("l01_catalog", "re-run")
            self.assertEqual(current_status(s, ok)["classification"], "superseded")
            self.assertEqual(ok.read_bytes(), before)  # the exported record itself is never rewritten
            self.assertNotIn(ok, current_results(s))

    def test_passed_attempt_built_from_a_replaced_upstream_is_stale(self):
        with self.session() as s:
            earlier = export_attempt(s, "l01_catalog", 1)
            self.assertEqual(current_status(s, earlier)["classification"], "current")
            snapshot = earlier.read_bytes()
            s.supersede("l01_quality", "re-measure quality")
            self.assertEqual(L1.run_quality(s, **SYN)[1], "PASSED")  # quality attempt 2
            # catalog#1 is still PASSED but was built from quality#1: stale, not current.
            cur = s.attempt_currency("l01_catalog", 1)
            self.assertEqual(cur["classification"], "stale")
            self.assertIn("l01_quality#1", cur["reasons"][0])
            self.assertEqual(current_status(s, earlier)["classification"], "stale")
            self.assertEqual(earlier.read_bytes(), snapshot)
            later = read_json(export_attempt(s, "l01_catalog_verification", 1))
            self.assertEqual(later["identity"]["status"], "PASSED")  # historical status kept
            self.assertEqual(later["currency_at_export"]["classification"], "stale")
            current = {p.name for p in current_results(s)}
            self.assertNotIn("l01_catalog-a01-passed.json", current)
            self.assertNotIn("l01_catalog_verification-a01-passed.json", current)
            self.assertEqual(s.attempt_currency("l01_quality", 2)["classification"], "current")
            with self.assertRaises(UpstreamError):  # and it cannot be used as a new upstream
                s.check_lineage(["l01_catalog"])


class LineageStaleExportTests(ChainCase):
    LEVEL = "l2"

    def test_stale_downstream_exports_as_stale_not_current(self):
        with self.session() as s:
            # l02_mask_verification#1 PASSED (approved) from l02_full_masks#1.
            s.supersede("l02_full_masks", "regenerate masks")
            self.assertEqual(L2.run_full_masks(s, mock=True, **SYN)[1], "PASSED")  # attempt 2
            cur = s.attempt_currency("l02_mask_verification", 1)
            self.assertEqual(cur["classification"], "stale")
            self.assertIn("stale lineage", cur["reasons"][0])
            path = export_attempt(s, "l02_mask_verification", 1)
            doc = read_json(path)
            self.assertEqual(doc["identity"]["status"], "PASSED")  # historical status preserved...
            self.assertEqual(doc["currency_at_export"]["classification"], "stale")  # ...but flagged stale
            self.assertEqual(current_status(s, path)["classification"], "stale")
            self.assertNotIn(path, current_results(s))
            self.assertEqual(s.attempt_currency("l02_full_masks", 2)["classification"], "current")


# ---------------------------------------------------------------------------------------
# 3. Failure preservation
# ---------------------------------------------------------------------------------------
class InterruptedAttemptTests(ProjectCase):
    def crash(self, labels):
        s = self.session()
        s.__enter__()
        run = s.start_stage("l09_probe", self.script, labels=labels)
        (run.run_dir / "partial.json").write_text('{"half": true}')
        run.data_dir.mkdir(parents=True)
        (run.data_dir / "half.bin").write_bytes(b"partial-bytes")
        held = json.loads(s.lock.path.read_text())
        s.lock.release()
        held["pid"] = dead_pid()
        s.lock.path.write_text(json.dumps(held))
        s.lock.token = None
        return run

    LABELS = {"execution_class": "synthetic", "inference": "not_applicable", "experiment_id": "multi_object_v1"}

    def complete(self, s):
        from aakriti_pipeline.research import stage_run
        with stage_run(s, "l01_done", script=self.script, execution_class="synthetic") as (run, rec):
            run.write_json("o.json", {"x": 1})

    def test_partial_artifacts_are_registered_as_incomplete(self):
        run = self.crash(self.LABELS)
        with self.session() as s:
            self.assertEqual(s.recovered, [("l09_probe", 1)])
            a = s.state.latest(s.state.load(), "l09_probe")
            self.assertEqual((a["status"], a["failure"]["type"]), ("FAILED", "Interrupted"))
            self.assertEqual(a["failure"]["detail"]["status"], "INCOMPLETE")
            partial = [o for o in a["outputs"] if o["role"] == "partial_artifact"]
            self.assertEqual(sorted(Path(o["path"]).name for o in partial), ["half.bin", "partial.json"])
            self.assertTrue(all(o["incomplete"] and len(o["sha256"]) == 64 for o in partial))
            self.assertEqual({o["role"] for o in a["outputs"]}, {"partial_artifact", "failure_summary"})
            summary = read_json(s.guard.resolve(next(o["path"] for o in a["outputs"] if o["role"] == "failure_summary")))
            self.assertEqual(summary["status"], "INCOMPLETE")
            self.assertFalse(summary["measurements"]["available"])  # nothing fabricated
            self.assertFalse(summary["research_record"]["available"])
            self.assertEqual(s.verify_all(), [])
            self.assertEqual(sha256_file(run.run_dir / "partial.json"),
                             next(o["sha256"] for o in partial if o["path"].endswith("partial.json")))

    def test_interrupted_attempt_does_not_block_exporting_others(self):
        self.crash(self.LABELS)
        with self.session() as s:
            self.complete(s)
            result = export_session(s)
            self.assertEqual(result.errors, [])
            names = sorted(p.name for p in result)
            self.assertEqual(names, ["l01_done-a01-passed.json", "l09_probe-a01-failed.json"])
            doc = read_json(next(p for p in result if p.name.startswith("l09_probe")))
            self.assertEqual(doc["record_kind"], "failure_summary")
            self.assertEqual(doc["research_record"]["available"], False)
            self.assertEqual(doc["failure_summary"]["status"], "INCOMPLETE")
            self.assertTrue(all(a["incomplete"] for a in doc["artifacts"] if a["role"] == "partial_artifact"))
            self.assertEqual(doc["currency_at_export"]["classification"], "failed")

    def test_unlabelled_interrupted_attempt_is_reported_but_not_fatal(self):
        self.crash(None)  # pre-correction style attempt without recorded labels
        with self.session() as s:
            self.complete(s)
            result = export_session(s)
            self.assertEqual([p.name for p in result], ["l01_done-a01-passed.json"])
            self.assertEqual([(e[0], e[1]) for e in result.errors], [("l09_probe", 1)])
            self.assertIn("no recorded experiment", result.errors[0][2])


class WorkerFailureTests(ChainCase):
    LEVEL = "l1"

    def failing_worker(self, truncate_third=False):
        src = Path(L2.WORKER).read_text(encoding="utf-8")
        marker = '            print(f"[{i}/{len(job[\'images\'])}] {r[\'preview_id\']} | {elapsed:.3f}s", flush=True)\n'
        self.assertIn(marker, src)
        extra = ("            if i == 3:\n"
                 + ("                outputs['masks'].write_bytes(b'not a png')\n" if truncate_third else "")
                 + "                sys.exit(3)\n")
        path = Path(self._tmp.name) / "failing_worker.py"
        path.write_text(src.replace(marker, marker + extra), encoding="utf-8")
        return path

    def test_validated_partial_outputs_and_logs_are_preserved_on_worker_failure(self):
        with self.session() as s:
            write_pilot_manifest(s)
            with mock.patch.object(L2, "WORKER", self.failing_worker()):
                self.assertEqual(L2.run_pilot(s, mock=True, **SYN)[1], "FAILED")
            a = s.state.latest(s.state.load(), "l02_pilot")
            self.assertIn("exit code 3", a["failure"]["message"])
            roles = [o["role"] for o in a["outputs"]]
            self.assertEqual((roles.count("partial_mask"), roles.count("partial_score_map")), (3, 3))
            self.assertEqual(roles.count("worker_log"), 2)
            self.assertTrue({"worker_request", "worker_run", "worker_results_partial", "research_record"} <= set(roles))
            self.assertEqual(s.verify_all(), [])
            rec = self.record(s, "l02_pilot")
            self.assertEqual(rec["outcome"]["status"], "FAILED")
            self.assertTrue(any("worker failed after 3" in o for o in rec["observations"]))
            self.assertEqual(json.loads(self.out_path(s, "l02_pilot", "worker_run").read_text())["status"], "failed")

    def test_corrupt_partial_output_is_not_registered_but_is_reported(self):
        with self.session() as s:
            write_pilot_manifest(s)
            with mock.patch.object(L2, "WORKER", self.failing_worker(truncate_third=True)):
                self.assertEqual(L2.run_pilot(s, mock=True, **SYN)[1], "FAILED")
            a = s.state.latest(s.state.load(), "l02_pilot")
            roles = [o["role"] for o in a["outputs"]]
            self.assertEqual(roles.count("partial_mask"), 2)  # the third mask is corrupt: not trusted
            self.assertEqual(roles.count("partial_score_map"), 3)
            rec = self.record(s, "l02_pilot")
            self.assertTrue(any("unvalidated partial worker files" in w for w in rec["warnings"]))


# ---------------------------------------------------------------------------------------
# 4. Rembg safeguards
# ---------------------------------------------------------------------------------------
class RembgSafeguardTests(ChainCase):
    LEVEL = "l2"

    def test_full_run_rejects_a_changed_worker_script(self):
        modified = Path(self._tmp.name) / "worker_modified.py"
        modified.write_text(Path(L2.WORKER).read_text(encoding="utf-8") + "\n# changed after the pilot\n",
                            encoding="utf-8")
        with self.session() as s:
            s.supersede("l02_mask_verification", "x")
            s.supersede("l02_full_masks", "x")
            with mock.patch.object(L2, "WORKER", modified):
                self.assertEqual(L2.run_full_masks(s, mock=True, **SYN)[1], "FAILED")
            self.assertIn("worker_sha256", s.state.latest(s.state.load(), "l02_full_masks")["failure"]["message"])

    def good_state(self, mock_mode=True):
        state = {"model": "u2net", "threshold": 128, "inference": "mock" if mock_mode else "actual",
                 "worker_sha256": sha256_file(L2.WORKER)}
        if not mock_mode:
            state.update(providers=["CPUExecutionProvider"],
                         checkpoint_sha256={"u2net.onnx": SEGMENTATION["checkpoint_sha256"]},
                         checkpoint_verified_before_init=True, weights_unchanged=True,
                         module_sha256=sha256_file(L2.SRC_ROOT / "aakriti" / "segmentation_rembg.py"))
        return state

    def test_provenance_gates(self):
        L2.check_worker_provenance(self.good_state(True), True)
        L2.check_worker_provenance(self.good_state(False), False)
        tampered = [({"worker_sha256": "0" * 64}, "worker script hash"), ({"threshold": 100}, "model/threshold"),
                    ({"model": "isnet-general-use"}, "model/threshold"), ({"inference": "mock"}, "inference kind")]
        for change, text in tampered:
            with self.assertRaises(IntegrityError, msg=text) as ctx:
                L2.check_worker_provenance(dict(self.good_state(False), **change), False)
            self.assertIn(text, str(ctx.exception))
        real = self.good_state(False)
        for change, text in [({"providers": ["CUDAExecutionProvider"]}, "providers"),
                             ({"checkpoint_sha256": {"u2net.onnx": "f" * 64}}, "checkpoint differs"),
                             ({"checkpoint_verified_before_init": False}, "before initialisation"),
                             ({"weights_unchanged": False}, "modified or supplemented"),
                             ({"module_sha256": "0" * 64}, "frozen module")]:
            with self.assertRaises(IntegrityError, msg=text) as ctx:
                L2.check_worker_provenance(dict(real, **change), False)
            self.assertIn(text, str(ctx.exception))

    def test_checkpoint_is_verified_before_initialisation_without_writes(self):
        from aakriti_pipeline.rembg_worker import verify_checkpoint
        weights = Path(self._tmp.name) / "weights"
        weights.mkdir()
        with self.assertRaises(FileNotFoundError):  # missing: no download is attempted
            verify_checkpoint(weights, "u2net", SEGMENTATION["checkpoint_sha256"])
        (weights / "u2net.onnx").write_bytes(b"not the real model")
        with self.assertRaises(ValueError) as ctx:
            verify_checkpoint(weights, "u2net", SEGMENTATION["checkpoint_sha256"])
        self.assertIn("refusing to initialise", str(ctx.exception))
        digest = hashlib.sha256(b"not the real model").hexdigest()
        self.assertEqual(verify_checkpoint(weights, "u2net", digest)[0], digest)
        self.assertEqual([p.name for p in weights.iterdir()], ["u2net.onnx"])  # nothing written

    def test_real_mode_worker_refuses_a_wrong_checkpoint_before_loading_anything(self):
        weights = Path(self._tmp.name) / "weights"
        weights.mkdir()
        (weights / "u2net.onnx").write_bytes(b"tampered checkpoint")
        before = [(p.name, p.stat().st_size, sha256_file(p)) for p in weights.iterdir()]
        out = Path(self._tmp.name) / "worker_out"
        out.mkdir()
        job = {"model": "u2net", "threshold": 128, "cpu_threads": 1, "mock": False, "src_root": str(L2.SRC_ROOT),
               "weights_dir": str(weights), "expected_checkpoint_sha256": SEGMENTATION["checkpoint_sha256"],
               "output_dir": str(out), "images": []}
        (out / "worker_request.json").write_text(json.dumps(job))
        proc = subprocess.run([sys.executable, str(L2.WORKER), "--request", str(out / "worker_request.json")],
                              capture_output=True, text=True)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("checkpoint sha256 mismatch", proc.stderr)  # raised before rembg/onnxruntime were imported
        self.assertEqual(before, [(p.name, p.stat().st_size, sha256_file(p)) for p in weights.iterdir()])
        self.assertFalse((out / "scores").exists())

    def test_locked_values_are_unchanged(self):
        self.assertEqual((SEGMENTATION["model"], SEGMENTATION["threshold"]), ("u2net", 128))
        with self.session() as s:
            request = json.loads(self.out_path(s, "l02_full_masks", "worker_request").read_text())
            self.assertEqual(request["expected_checkpoint_sha256"], SEGMENTATION["checkpoint_sha256"])
            self.assertEqual((request["model"], request["threshold"]), ("u2net", 128))



class ApprovalSnapshotTests(ProjectCase):
    def test_pending_snapshot_becomes_historical(self):
        from dataclasses import replace
        from aakriti_pipeline.research import stage_run

        cfg = replace(
            self.config,
            approval_stages=("probe_approve",)
        )

        with self.session(cfg) as s:
            with stage_run(
                s, "probe_approve",
                script=self.script,
                execution_class="synthetic",
                requires_approval=True
            ) as (run, rec):
                run.write_json("output.json", {"test": True})

            pending = export_attempt(s, "probe_approve", 1)
            before = pending.read_bytes()

            s.approve(
                "probe_approve", 1,
                approver="Test Reviewer",
                note="Synthetic regression test"
            )

            approved = export_attempt(s, "probe_approve", 1)

            self.assertEqual(
                current_status(s, pending)["classification"],
                "historical"
            )
            self.assertEqual(current_results(s), [approved])
            self.assertEqual(pending.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
