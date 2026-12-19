import json
import sqlite3
import sys
import unittest
from contextlib import closing
from unittest import mock

import numpy as np
from PIL import Image

from _synthetic import APPROVER, ChainCase, pipeline_config, write_pilot_manifest
from aakriti_pipeline.errors import (ApprovalError, ConfigError, IntegrityError, UnsupportedPilotDesign,
                                     UpstreamError)
from aakriti_pipeline.methodology import SEGMENTATION
from aakriti_pipeline.session import Session
from aakriti_pipeline.stages import level2 as L2

SYN = {"execution_class": "synthetic"}


class PilotTests(ChainCase):
    LEVEL = "l1"

    def test_pilot_requires_explicit_manifest(self):
        with self.session() as s:
            with self.assertRaises(UpstreamError):  # missing operator input: rejected, no attempt created
                L2.run_pilot(s, mock=True, **SYN)
            self.assertEqual(s.state.status("l02_pilot"), "PENDING")

    def test_pilot_is_never_auto_approved_and_gates_full_run(self):
        with self.session() as s:
            write_pilot_manifest(s)
            self.assertEqual(L2.run_pilot(s, mock=True, **SYN)[1], "NEEDS_APPROVAL")
            with self.assertRaises(UpstreamError):
                L2.run_full_masks(s, mock=True, **SYN)
            for who in ("auto", "System", ""):
                with self.assertRaises(ApprovalError):
                    s.approve("l02_pilot", 1, who, "ok")
            self.assertEqual(s.state.status("l02_pilot"), "NEEDS_APPROVAL")
            rec = self.record(s, "l02_pilot")
            self.assertEqual(rec["human_review"], {"required": True, "status": "PENDING",
                                                   "note": rec["human_review"]["note"]})
            self.assertEqual(s.approve("l02_pilot", 1, APPROVER, "reviewed overlays"), "PASSED")

    def test_original_pilot_design_is_four_per_ring(self):
        with self.session() as s:
            write_pilot_manifest(s)
            L2.run_pilot(s, mock=True, **SYN)
            rec = self.record(s, "l02_pilot")
            self.assertEqual(rec["measurements"]["pilot_images_per_ring"]["value"],
                             {"bottom": 4, "mid": 4, "top": 4})
            rows = self.read(s, "l02_pilot", "pilot_manifest_used")
            self.assertEqual(len(rows), 12)

    def test_deviating_pilot_design_blocks_without_approval(self):
        with self.session() as s:
            write_pilot_manifest(s, per_ring=3)
            self.assertEqual(L2.run_pilot(s, mock=True, **SYN)[1], "FAILED")
            a = s.state.latest(s.state.load(), "l02_pilot")
            self.assertEqual(a["failure"]["type"], UnsupportedPilotDesign.__name__)
            self.assertIn("needs explicit approval", a["failure"]["message"])
        approved = pipeline_config(segmentation={"cpu_threads": 1, "pilot_deviation_approval": "approval-ref-001"})
        with Session(self.root, approved) as s:
            write_pilot_manifest(s, per_ring=3)
            self.assertEqual(L2.run_pilot(s, mock=True, **SYN)[1], "NEEDS_APPROVAL")
            self.assertTrue(any("approval-ref-001" in w for w in self.record(s, "l02_pilot")["warnings"]))

    def test_pilot_manifest_must_match_catalog(self):
        with self.session() as s:
            path = write_pilot_manifest(s)
            text = path.read_text().splitlines()
            text[1] = "IMG-unknown," + text[1].split(",", 1)[1]
            path.write_text("\n".join(text) + "\n")
            self.assertEqual(L2.run_pilot(s, mock=True, **SYN)[1], "FAILED")
            self.assertIn("not in catalog", s.state.latest(s.state.load(), "l02_pilot")["failure"]["message"])

    def test_pilot_records_coverage_bounds_from_its_own_masks(self):
        with self.session() as s:
            write_pilot_manifest(s)
            L2.run_pilot(s, mock=True, **SYN)
            rows = self.read(s, "l02_pilot", "pilot_results")
            cover = [float(r["foreground_percent"]) for r in rows]
            summary = json.loads(self.out_path(s, "l02_pilot", "pilot_summary").read_text())
            self.assertEqual(summary["coverage_bounds_percent"], [min(cover), max(cover)])
            self.assertEqual((summary["model"], summary["threshold"]), ("u2net", 128))
            self.assertTrue(all(r["review_status"] == "PENDING" for r in rows))
            a = s.state.latest(s.state.load(), "l02_pilot")
            roles = {o["role"] for o in a["outputs"]}
            self.assertTrue({"mask", "score_map", "overlay", "worker_run", "worker_results"} <= roles)

    def test_mock_inference_is_labelled_and_cannot_be_real(self):
        with self.session() as s:
            write_pilot_manifest(s)
            with self.assertRaises(ConfigError):
                L2.run_pilot(s, mock=True, execution_class="real")
            self.assertEqual(s.state.status("l02_pilot"), "PENDING")  # no attempt left dangling
            L2.run_pilot(s, mock=True, **SYN)
            rec = self.record(s, "l02_pilot")
            self.assertEqual((rec["execution_class"], rec["inference"]), ("synthetic", "mock"))
            self.assertTrue(any("MOCK" in w for w in rec["warnings"]))
            worker = json.loads(self.out_path(s, "l02_pilot", "worker_run").read_text())
            self.assertEqual((worker["inference"], worker["providers"]), ("mock", ["MockScoreGenerator"]))
            self.assertEqual(worker["threshold"], 128)

    def test_real_inference_needs_the_separate_environment(self):
        with self.session() as s:
            write_pilot_manifest(s)
            self.assertEqual(L2.run_pilot(s, **SYN)[1], "FAILED")  # no worker_python configured
            self.assertEqual(s.state.latest(s.state.load(), "l02_pilot")["failure"]["type"], "ConfigError")
        same = pipeline_config(segmentation={"cpu_threads": 1, "worker_python": sys.executable})
        with Session(self.root, same) as s:
            self.assertEqual(L2.run_pilot(s, **SYN)[1], "FAILED")  # must differ from this interpreter
            self.assertEqual(len(s.state.load()["stages"]["l02_pilot"]["attempts"]), 2)


class MaskFileChecks(ChainCase):
    LEVEL = "l1"

    def png(self, name, array, mode="L"):
        path = self.root / name
        Image.fromarray(array, mode).save(path)
        from aakriti_pipeline.fileio import sha256_file
        return path, sha256_file(path)

    def test_invalid_masks_are_rejected(self):
        ok = np.zeros((20, 10), dtype=np.uint8)
        ok[5:10] = 255
        path, digest = self.png("ok.png", ok)
        self.assertEqual(L2.read_mask(path, (10, 20), digest).shape, (20, 10))
        with self.assertRaises(IntegrityError):  # wrong hash
            L2.read_mask(path, (10, 20), "0" * 64)
        with self.assertRaises(IntegrityError):  # wrong grid
            L2.read_mask(path, (20, 10), digest)
        gray = ok.copy()
        gray[0, 0] = 77
        p2, d2 = self.png("gray.png", gray)
        with self.assertRaises(IntegrityError):  # non-binary
            L2.read_mask(p2, (10, 20), d2)
        p3, d3 = self.png("rgb.png", np.zeros((20, 10, 3), dtype=np.uint8), "RGB")
        with self.assertRaises(IntegrityError):  # wrong mode
            L2.read_mask(p3, (10, 20), d3)

    def test_score_threshold_consistency_is_enforced(self):
        score = np.zeros((20, 10), dtype=np.uint8)
        score[5:10] = 200
        score[10:12] = 127  # just below the locked threshold of 128
        mask = ((score >= 128) * 255).astype(np.uint8)
        (self.root / "masks" / "ring").mkdir(parents=True)
        (self.root / "scores" / "ring").mkdir(parents=True)
        mp, md = self.png("masks/ring/a.png.png", mask)
        sp, sd = self.png("scores/ring/a.png.png", score)
        row = {"width": 10, "height": 20, "png_path": "x/ring/a.png", "sha256": "h", "preview_id": "RING-001"}
        worker = {"source_sha256": "h", "mask_path": "masks/ring/a.png.png", "score_path": "scores/ring/a.png.png",
                  "mask_sha256": md, "score_sha256": sd}

        class Run:
            def register_output(self, *a):
                pass
        m, sc, _, _ = L2._check_output(Run(), self.root, worker, row, 128)
        self.assertTrue(np.array_equal(m, mask))
        bad_mask = mask.copy()
        bad_mask[10:12] = 255  # claims foreground where score < 128
        from aakriti_pipeline.fileio import sha256_file
        Image.fromarray(bad_mask).save(self.root / "masks" / "ring" / "b.png.png")
        (self.root / "scores" / "ring" / "b.png.png").write_bytes(sp.read_bytes())
        worker2 = dict(worker, mask_path="masks/ring/b.png.png", score_path="scores/ring/b.png.png",
                       mask_sha256=sha256_file(self.root / "masks/ring/b.png.png"))
        row2 = dict(row, png_path="x/ring/b.png")
        with self.assertRaises(IntegrityError) as ctx:
            L2._check_output(Run(), self.root, worker2, row2, 128)
        self.assertIn("does not match stored score threshold", str(ctx.exception))


class FullMaskAndVerificationTests(ChainCase):
    LEVEL = "l2"

    def test_approval_gates_are_recorded_by_named_reviewer(self):
        with self.session() as s:
            state = s.state.load()["stages"]
            for stage in ("l02_pilot", "l02_mask_verification"):
                ap = state[stage]["attempts"][0]["approval"]
                self.assertEqual((ap["decision"], ap["by"]), ("approved", APPROVER))
            self.assertIsNone(state["l02_full_masks"]["attempts"][0]["approval"])  # machine step, no approval

    def test_full_run_preserves_everything(self):
        with self.session() as s:
            rows = self.read(s, "l02_full_masks", "mask_manifest")
            self.assertEqual(len(rows), 15)
            summary = json.loads(self.out_path(s, "l02_full_masks", "mask_summary").read_text())
            self.assertEqual((summary["generated"], summary["automatically_rejected"]), (15, 0))
            self.assertEqual(summary["pilot_retested"], 12)
            self.assertEqual(summary["pilot_pixel_identical"], 12)  # repeated-pilot agreement
            self.assertEqual(summary["pilot_min_agreement_iou"], 1.0)
            pilot = self.read(s, "l02_pilot", "pilot_results")
            cover = [float(r["foreground_percent"]) for r in pilot]
            self.assertEqual(summary["pilot_coverage_bounds_percent"], [min(cover), max(cover)])
            a = s.state.latest(s.state.load(), "l02_full_masks")
            roles = [o["role"] for o in a["outputs"]]
            self.assertEqual((roles.count("mask"), roles.count("score_map"), roles.count("overlay")), (15, 15, 15))
            self.assertTrue({"foreground_quality", "review_queue", "mask_manifest"} <= set(roles))
            self.assertTrue(all("near_threshold_pixels_percent" in r and "touches_top" in r for r in rows))
            self.assertTrue(all(r["threshold"] == "128" for r in rows))
            flagged = self.read(s, "l02_full_masks", "review_queue")
            self.assertEqual(len(flagged), summary["flagged_images"])
            self.assertEqual(len(rows), 15)  # flagged images stay in the manifest: nothing silently discarded

    def test_score_maps_are_not_described_as_probabilities(self):
        with self.session() as s:
            rec = self.record(s, "l02_full_masks")
            self.assertTrue(any("not calibrated probabilities" in x for x in rec["limitations"]))

    def test_independent_verification_checks(self):
        with self.session() as s:
            rec = self.record(s, "l02_mask_verification")
            self.assertEqual(rec["outcome"]["status"], "NEEDS_APPROVAL")
            checks = {v["check"] for v in rec["validation"]}
            for needed in ("no identity problems", "no hash problems", "no grid problems", "no binary problems",
                           "no threshold problems", "no degenerate problems", "no flags problems"):
                self.assertIn(needed, checks)
            self.assertTrue(all(v["passed"] for v in rec["validation"]))
            self.assertEqual(len(self.read(s, "l02_mask_verification", "mask_verification")), 15)

    def test_degenerate_masks_are_kept_flagged_and_fail_verification(self):
        with self.session() as s:
            s.supersede("l02_mask_verification", "re-run with injected degenerate mask")
            s.supersede("l02_full_masks", "re-run with injected degenerate mask")
            self.assertEqual(L2.run_full_masks(s, mock=True, mock_overrides={"MID-002": "empty", "TOP-003": "full"},
                                               **SYN)[1], "PASSED")
            rows = {r["preview_id"]: r for r in self.read(s, "l02_full_masks", "mask_manifest")}
            self.assertEqual(len(rows), 15)  # not silently discarded
            self.assertIn("degenerate", rows["MID-002"]["review_flags"])
            self.assertIn("degenerate", rows["TOP-003"]["review_flags"])
            queue = {r["preview_id"] for r in self.read(s, "l02_full_masks", "review_queue")}
            self.assertTrue({"MID-002", "TOP-003"} <= queue)
            self.assertEqual(L2.run_mask_verification(s, **SYN)[1], "FAILED")
            a = s.state.latest(s.state.load(), "l02_mask_verification")
            self.assertEqual(a["failure"]["type"], "MaskVerificationFailed")
            self.assertIn("no degenerate problems", a["failure"]["detail"])
            with self.assertRaises(UpstreamError):  # nothing downstream may use unverified masks
                from aakriti_pipeline.stages import level3 as L3
                L3.run_pairing_inputs(s, **SYN)

    def test_environment_drift_between_pilot_and_full_run_is_rejected(self):
        with self.session() as s:
            s.supersede("l02_mask_verification", "x")
            s.supersede("l02_full_masks", "x")
            original = L2._run_worker

            def drifted(*a, **k):
                state, produced, cwd = original(*a, **k)
                state = dict(state, cpu_threads=state["cpu_threads"] + 1)
                return state, produced, cwd
            with mock.patch.object(L2, "_run_worker", drifted):
                self.assertEqual(L2.run_full_masks(s, mock=True, **SYN)[1], "FAILED")
            self.assertIn("differs from the approved pilot",
                          s.state.latest(s.state.load(), "l02_full_masks")["failure"]["message"])

    def test_modified_mask_is_detected_before_verification(self):
        with self.session() as s:
            s.supersede("l02_mask_verification", "x")
            mask = self.out_path(s, "l02_full_masks", "mask")
            arr = np.array(Image.open(mask))
            arr[0, 0] = 255 - arr[0, 0]
            Image.fromarray(arr).save(mask)
            with self.assertRaises(IntegrityError):
                L2.run_mask_verification(s, **SYN)

    def test_locked_segmentation_settings_are_recorded(self):
        with self.session() as s:
            request = json.loads(self.out_path(s, "l02_full_masks", "worker_request").read_text())
            self.assertEqual((request["model"], request["threshold"]), (SEGMENTATION["model"], 128))
            self.assertTrue(request["mock"])


if __name__ == "__main__":
    unittest.main()
