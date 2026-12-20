"""Synthetic Phase 3 integration using the frozen classical and geometry algorithms."""
import csv
import shutil
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from _synthetic import ChainCase, pipeline_config
from _level9_fixture import exercise_level9, prepare_level9
from aakriti_pipeline.errors import IntegrityError, UpstreamError
from aakriti_pipeline.fileio import read_json, sha256_file
from aakriti_pipeline.results import export_attempt
from aakriti_pipeline.session import Session
from aakriti_pipeline.stages import phase3_features as f, phase3_matching as m
from aakriti_pipeline.stages import phase3_geometry as g, phase3_quality as q
from aakriti_pipeline.stages.level3 import S_PAIR_INPUTS
from aakriti_pipeline.stages.level9_inputs import PILOT_GATE as SELECTOR_PILOT_GATE
from aakriti_pipeline.stages.phase3_original import check_pilot_provenance, load_original

ROOT = Path(__file__).resolve().parents[2]
APPROVALS = ["l02_pilot", "l02_mask_verification", f.SUPERPOINT_PILOT + "_verify",
             m.PILOT + "_verify", g.PILOT + "_verify", q.PILOT + "_verify", SELECTOR_PILOT_GATE]
SYNTHETIC = {"execution_class": "synthetic"}


class Phase3Integration(ChainCase):
    LEVEL = "l3"

    def setUp(self):
        super().setUp()
        self.config = pipeline_config(approval_stages=APPROVALS)
        for name in ("sift_features", "level6_matching", "level7_geometry", "level8_pair_quality"):
            shutil.copyfile(ROOT / "scripts" / f"run_{name}.py", self.root / "scripts" / f"run_{name}.py")
        shutil.copyfile(ROOT / "scripts/verify_level8_inputs.py", self.root / "scripts/verify_level8_inputs.py")

    def assert_passed(self, result):
        if result[1] != "PASSED":
            root = self.root / "runs" / self.config.object_id / self.config.session_id
            latest = max(root.glob("*/research_record.json"), key=lambda p: p.stat().st_mtime_ns)
            self.fail(read_json(latest)["outcome"])

    def approve(self, session, stage, result):
        self.assertEqual(result[1], "NEEDS_APPROVAL", self.record(session, stage))
        session.approve(stage, result[0], "Synthetic Test Reviewer", "Reviewed synthetic evidence")
        self.assertTrue(export_attempt(session, stage, result[0]).exists())

    def make_manifest(self, session, name, rows):
        path = session.data_root / "operator_inputs" / name
        with path.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        return path

    def check_matching_failure_paths(self, session):
        write_overlay = m.overlay
        pick_pairs = m.choose_pairs
        only_two = lambda rows: pick_pairs(rows)[:2]

        def fail_first_overlay(path, *args, **kwargs):
            write_overlay(path, *args, **kwargs)
            if path.parent.name == "sift" and not getattr(fail_first_overlay, "failed", False):
                fail_first_overlay.failed = True
                raise OSError("injected failure after generating overlay")

        with patch.object(m, "choose_pairs", only_two), patch.object(m, "overlay", fail_first_overlay):
            attempt, status = m.run_matching(session, mock=True, **SYNTHETIC)
        self.assertEqual(status, "FAILED")
        rows = self.read(session, m.PILOT, "match_manifest")
        failed, = (row for row in rows if row["status"] == "FAILED")
        self.assertEqual(failed["failure_step"], "overlay_write")
        self.assertEqual(failed["error_type"], "OSError")
        self.assertEqual((failed["match_count"], failed["archive"]), ("", ""))
        for role in ("archive", "overlay"):
            path = session.guard.resolve(failed["partial_" + role])
            self.assertEqual(sha256_file(path), failed["partial_" + role + "_sha256"])
        self.assertEqual(read_json(export_attempt(session, m.PILOT, attempt))["identity"]["status"], "FAILED")
        self.assertEqual(m.branch_counts(rows)["sift"]["failure"], 1)
        with self.assertRaises(UpstreamError):
            m.verify_matching(session, **SYNTHETIC)
        with self.assertRaises(UpstreamError):
            m.run_matching(session, pilot=False, mock=True, **SYNTHETIC)

        with patch.object(m, "choose_pairs", only_two), patch.object(
                m, "empty_lightglue", side_effect=RuntimeError("injected learned branch failure")):
            self.assertEqual(m.run_matching(session, mock=True, **SYNTHETIC)[1], "FAILED")
        rows = self.read(session, m.PILOT, "match_manifest")
        self.assertEqual(m.branch_counts(rows)["lightglue"], {"success": 0, "empty": 0, "failure": 2})
        self.assertTrue(all(row["failure_step"] == "match_execution" for row in rows
                            if row["branch"] == "lightglue"))

    def check_provenance_mismatch(self, session, module, stage, run):
        capture = module.inference_environment
        with patch.object(module, "inference_environment",
                          side_effect=lambda **kw: {**capture(**kw), "python": "changed-for-test"}):
            self.assertEqual(run()[1], "FAILED")
        record = self.record(session, stage)
        self.assertIn("pilot/full provenance mismatch: environment", record["outcome"]["failure"]["message"])

    def test_synthetic_chain(self):
        with Session(self.root, self.config) as session:
            identity = {"object": self.config.object_id, "session": self.config.session_id}
            views = self.read(session, S_PAIR_INPUTS, "input_manifest")
            one_per_group = {r["ring"]: r for r in views}
            manifest = self.make_manifest(session, "superpoint.csv", [
                {**identity, **{k: row[k] for k in ("ring", "image_id", "preview_id")}}
                for row in one_per_group.values()])
            self.assert_passed(f.run_sift(session, **SYNTHETIC))
            self.assert_passed(f.verify_features(session, source=f.SIFT, **SYNTHETIC))
            self.assert_passed(f.run_superpoint(session, pilot_manifest=manifest, mock=True, **SYNTHETIC))
            with self.assertRaises(UpstreamError):
                f.run_superpoint(session, mock=True, **SYNTHETIC)
            self.approve(session, f.SUPERPOINT_PILOT + "_verify",
                         f.verify_features(session, source=f.SUPERPOINT_PILOT, **SYNTHETIC))
            self.check_provenance_mismatch(session, f, f.SUPERPOINT,
                                           lambda: f.run_superpoint(session, mock=True, **SYNTHETIC))
            self.assert_passed(f.run_superpoint(session, mock=True, **SYNTHETIC))
            self.assert_passed(f.verify_features(session, source=f.SUPERPOINT, **SYNTHETIC))
            with self.assertRaises(UpstreamError):
                m.run_matching(session, execution_class="real")
            self.check_matching_failure_paths(session)
            empty = m.empty_lightglue
            with patch.object(m, "empty_lightglue", side_effect=lambda a, b, **kw: empty(a, b)):
                self.assert_passed(m.run_matching(session, mock=True, **SYNTHETIC))
            pilot_rows = self.read(session, m.PILOT, "match_manifest")
            good_empty = [r for r in pilot_rows if r["branch"] == "lightglue"]
            self.assertTrue(good_empty)
            self.assertTrue(all(r["status"] == "PASS" and r["match_count"] == "0" and r["archive"]
                                for r in good_empty))
            self.approve(session, m.PILOT + "_verify", m.verify_matching(session, **SYNTHETIC))
            self.check_provenance_mismatch(session, m, m.FULL,
                                           lambda: m.run_matching(session, pilot=False, mock=True, **SYNTHETIC))
            key = m.pair(self.read(session, m.PILOT, "selected_pairs")[-1])
            diagnostic = self.make_manifest(session, "diagnostic.csv", [dict(
                **identity, image_id_a=key[0], image_id_b=key[1], reason="Synthetic diagnostic fixture")])
            with patch.object(m, "empty_lightglue", side_effect=RuntimeError("injected full branch failure")):
                self.assertEqual(m.run_matching(session, pilot=False, mock=True, **SYNTHETIC)[1], "FAILED")
            with self.assertRaises(UpstreamError):
                m.verify_matching(session, pilot=False, **SYNTHETIC)
            with self.assertRaises(UpstreamError):
                g.run_geometry(session, diagnostic_manifest=diagnostic, **SYNTHETIC)
            self.assert_passed(m.run_matching(session, pilot=False, mock=True, **SYNTHETIC))
            self.assert_passed(m.verify_matching(session, pilot=False, **SYNTHETIC))
            audit = read_json(self.out_path(session, m.FULL + "_verify", "matching_audit"))
            self.assertTrue(any(not row["exact_indices"] for row in audit["pilot_comparison"]
                                if row["branch"] == "lightglue"))
            pairs = self.read(session, m.FULL, "selected_pairs")
            self.assert_passed(g.run_geometry(session, diagnostic_manifest=diagnostic, **SYNTHETIC))
            self.approve(session, g.PILOT + "_verify", g.verify_geometry(session, **SYNTHETIC))
            self.assert_passed(g.run_geometry(session, **SYNTHETIC))
            self.assert_passed(g.verify_geometry(session, pilot=False, **SYNTHETIC))
            self.assert_passed(q.run_pair_quality(session, **SYNTHETIC))
            self.approve(session, q.PILOT + "_verify", q.verify_pair_quality(session, **SYNTHETIC))
            self.assert_passed(q.run_pair_quality(session, pilot=False, **SYNTHETIC))
            self.assert_passed(q.verify_pair_quality(session, pilot=False, **SYNTHETIC))
            self.assertEqual(len(self.read(session, q.FULL, "paired_features_csv")), len(pairs))
            self.assertEqual(self.record(session, m.FULL)["inference"], "mock")
            prepare_level9(self)
            exercise_level9(self, session)
            session.supersede(m.FULL, "Synthetic lineage test")
            with self.assertRaises(UpstreamError):
                session.check_lineage([q.FULL])


class Phase3Contracts(unittest.TestCase):
    def test_pilot_provenance_rejects_each_changed_component(self):
        pilot = dict(inference="actual", configuration={"threshold": .1}, checkpoint_sha256="original",
                     source_revision="revision", source_sha256="implementation", environment={"torch": "original"})
        check_pilot_provenance("fixture", deepcopy(pilot), pilot)
        for field in pilot:
            with self.subTest(field=field), self.assertRaisesRegex(IntegrityError, field):
                check_pilot_provenance("fixture", {**pilot, field: "changed"}, pilot)
        with self.assertRaisesRegex(IntegrityError, "incomplete"):
            check_pilot_provenance("fixture", pilot, None)

    def test_matching_gate_rejects_failed_rows_even_with_archive(self):
        row = dict(status="PASS", error="", archive="archive.npz", archive_sha256="digest", match_count="0")
        m.require_successful_matching([row])
        with self.assertRaises(IntegrityError):
            m.require_successful_matching([dict(row, status="FAILED", error="overlay failed")])

    def test_expected_no_model_is_valid_geometry_evidence(self):
        original = load_original(ROOT, "level7_geometry", SimpleNamespace(parameters={}))
        xy = np.column_stack(np.unravel_index(np.arange(9), (3, 3))).astype(np.float32)
        data = dict(xy_a=xy, xy_b=xy + 1, scores=np.ones(len(xy), np.float32),
                    image_id_a=np.array("a"), image_id_b=np.array("b"),
                    matches=np.column_stack((np.arange(len(xy)), np.arange(len(xy)))))
        with patch.object(cv2, "findFundamentalMat", return_value=(None, None)):
            geometry, stats = g._estimate(original, data, "USAC_MAGSAC", 2.,
                                          [dict(width=32, height=32)] * 2)
        self.assertEqual(stats["status"], "NO_MODEL")
        g.audit_geometry(geometry, data, stats, 2.)

    def test_original_sift_fixture_and_provenance(self):
        record = SimpleNamespace(parameters={})
        original = load_original(ROOT, "sift_features", record)
        self.assertEqual(original.PARAMS, f.SIFT_SETTINGS)
        self.assertIn("scripts/run_sift_features.py", record.parameters["frozen_sources"])
        rng = np.random.default_rng(101)
        image = rng.integers(0, 256, (128, 191, 3), dtype=np.uint8)
        mask = np.zeros(image.shape[:2], np.uint8)
        mask[8:-8, 8:-8] = 255
        data, detected, eligible = original.extract_features(image, mask, cv2.SIFT_create(**f.SIFT_SETTINGS))
        n, risk, coverage = f.audit_arrays(data, mask, sift=True)
        self.assertGreater(n, 0)
        self.assertEqual(n, min(eligible, 4096))
        self.assertGreaterEqual(detected, eligible)
        self.assertEqual(coverage, original.grid_coverage(data["xy"], mask))
        self.assertEqual(risk, data["boundary_risk"].sum())

    def test_insufficient_geometry_matches_frozen_arrays(self):
        record = SimpleNamespace(parameters={})
        original = load_original(ROOT, "level7_geometry", record)
        xy = np.array([[1., 2.], [3., 4.], [5., 6.]], dtype=np.float32)
        scores = np.array([.8, .9, .3], dtype=np.float32)
        mdata = dict(xy_a=xy, xy_b=xy + 2, scores=scores, image_id_a=np.array("a"),
                     image_id_b=np.array("b"), matches=np.column_stack((np.arange(3), np.arange(3))))
        wh = {"width": 32, "height": 32}
        data, stats = g._estimate(original, mdata, "USAC_MAGSAC", 2., [wh, wh])
        reference, _ = original.fit(xy.astype(float), (xy + 2).astype(float), scores, "USAC_MAGSAC", 2.)
        for field, value in reference.items():
            np.testing.assert_array_equal(data[field], value)
        self.assertEqual(stats["status"], "INSUFFICIENT")
        g.audit_geometry(data, mdata, stats, 2.)
        data["native_inlier_mask"][0] = True
        with self.assertRaises(IntegrityError):
            g.audit_geometry(data, mdata, stats, 2.)

    def test_singleton_capture_category(self):
        pairs = [dict(image_id_a="a", image_id_b=b, ring_pair=group, combined_similarity=score)
                 for b, group, score in (("b", "extra-top", .3), ("c", "mid-top", .2), ("d", "mid-top", .9))]
        self.assertEqual(m.choose_pairs(pairs), pairs)

    def test_empty_and_invalid_match_index(self):
        a = {"xy": np.array([[2, 3]], dtype=np.float32)}
        b = {"xy": np.empty((0, 2), dtype=np.float32)}
        data = m.empty_lightglue(a, b, mock=True)
        data.update(xy_a=b["xy"], xy_b=b["xy"], image_id_a=np.array("a"), image_id_b=np.array("b"))
        m.audit_matches(data, "lightglue", ("a", "b"), a, b)
        data.update(matches=np.array([[0, 0]]), scores=np.array([.5]))
        with self.assertRaises(IntegrityError):
            m.audit_matches(data, "lightglue", ("a", "b"), a, b)

    def test_corrupt_archive(self):
        with self.assertRaises(IntegrityError):
            f.archive(ROOT / "scripts/run_sift_features.py")
