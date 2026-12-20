"""Temporary Level 10 database and approval checks, with synthetic coordinates."""
import sqlite3
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from _fixtures import ProjectCase, make_config
from aakriti_pipeline.artifacts import verify_record
from aakriti_pipeline.errors import CrossObjectError, IntegrityError, UpstreamError
from aakriti_pipeline.fileio import sha256_file
from aakriti_pipeline.stages import level10 as l10
from aakriti_pipeline.stages.common import Inputs
from aakriti_pipeline.stages.level10_audit import compare_subset, readback, schema
from aakriti_pipeline.stages.level9 import graph_metrics
from aakriti_pipeline.stages.level10_inputs import check_identity, validate_correspondence
from aakriti_pipeline.stages.phase3_matching import pid


def fixture():
    key = ("a", "b")
    ids = {"a": 2, "b": 1, "c": 3, "d": 4}
    xy = np.column_stack((np.arange(15) + 12., np.arange(15) + 24.)).astype(np.float32)
    # Different endpoint layout counts exercise nonzero, unequal learned offsets.
    layouts, views = {}, {}
    for i, uid in enumerate(ids):
        sift = xy + [i, 0.]
        if uid == "b":
            sift = np.vstack((sift, [[30, 40]]))
        learned = xy + [i + 12, 0.]
        layouts[uid] = {"sift_baseline": sift, "learned_baseline": learned, "hybrid": np.vstack((sift, learned))}
        views[uid] = dict(ring="side" if uid == "a" else "upper", width="128", height="128", png_path=uid+".png")
    F = np.array([[0., 0., 0.], [0., 0., -.5], [0., .5, 0.]]) / np.sqrt(.5)
    native = np.column_stack((np.arange(15), np.arange(15))).astype(np.int32)
    z, exports = {}, {}
    for g in l10.GROUPS:
        branch = "sift" if g == "sift_baseline" else "lightglue"
        base = "sift_baseline" if branch == "sift" else "learned_baseline"
        unified = native + ([0, 0] if branch == "sift" else [15, 16])
        space = "unified" if g == "hybrid" else "native"
        z[g, key] = dict(image_id_a=np.array("a"), image_id_b=np.array("b"), pair_id=np.array(pid(key)),
                         F=F, branch=np.array(branch), index_space=np.array(space),
                         coordinate_convention=np.array("working_image_xy"), native_matches=native,
                         unified_matches=unified, matches=unified if space == "unified" else native,
                         xy_a=layouts["a"][base][:15], xy_b=layouts["b"][base][:15], sampson_px=np.zeros(15),
                         original_rows=np.arange(15))
        exports[g, key] = dict(unique_inliers="15", branch=branch, index_space=space,
                               source_geometry_sha256="synthetic")
    evidence = SimpleNamespace(ids=ids, views=views, exports=exports, correspondence=lambda g, k: z[g,k])
    plan = dict(images=["a", "b", "c"], pairs={g: [list(key)] for g in l10.GROUPS})
    return evidence, layouts, plan, z


class Level10Tests(ProjectCase):
    def test_sql_and_cache_roundtrip_with_reversed_endpoints(self):
        ev, layouts, pilot, _ = fixture()
        full = dict(pilot, images=["a", "b", "c", "d"])
        for group in l10.GROUPS:
            with self.subTest(group=group):
                pp, fp = (self.root / (group+x+".sqlite") for x in ("-pilot","-full"))
                l10.write_database(pp, ev, layouts, pilot, group, 3)
                l10.write_database(fp, ev, layouts, full, group, 3)
                summary = readback(fp, sha256_file(fp), ev, layouts, full, group)
                compare_subset(pp, fp)
                self.assertEqual(summary["images"], 4)
                self.assertEqual(summary["isolated"], 2)
                self.assertEqual(summary["pairs"], 1)  # Rejected and recovery edges remain absent.
                self.assertEqual(summary["inliers"], 15)
                self.assertEqual(summary["cache_image_ids"], [1, 2])
                if group == "hybrid":
                    with self.assertRaisesRegex(IntegrityError, "digest"):
                        readback(fp, "0"*64, ev, layouts, full, group)
                    with closing(sqlite3.connect(fp)) as db:
                        db.execute("UPDATE two_view_geometries SET config=2")
                        db.commit()
                    with self.assertRaisesRegex(IntegrityError, "matches/configuration"):
                        readback(fp, sha256_file(fp), ev, layouts, full, group)

    def test_reject_wrong_index_space_and_bounds(self):
        ev, lays, _, z = fixture()
        key = ("a", "b")
        for g in l10.GROUPS:
            data = z[g,key]
            active = validate_correspondence(ev, lays, g, key, data)
            np.testing.assert_array_equal(active, data["matches"])
            with self.assertRaisesRegex(IntegrityError, "index space"):
                validate_correspondence(ev, lays, g, key, dict(data, index_space=np.array("wrong")))
            bad = data["native_matches"].copy()
            bad[0, 0] = 100
            with self.assertRaisesRegex(IntegrityError, "outside"):
                validate_correspondence(ev, lays, g, key, dict(data, native_matches=bad))

    def test_f_transform_and_flip_is_order_sensitive(self):
        mat = np.array([[0., 1., 2.], [3., .3, 4.], [.5, 1., 0.]])
        matches = np.array([[4, 2], [8, 6]])
        (a, b), cols, F = l10.canonical_geometry((5, 1), matches, mat)
        self.assertEqual((a, b), (1, 5))
        np.testing.assert_array_equal(cols, matches[:, ::-1])
        T = np.array([[1., 0., .5], [0., 1., .5], [0., 0., 1.]])
        np.testing.assert_allclose(T.T @ F.T @ T, mat, atol=1e-14)

    def test_basis_and_approval_gates(self):
        self.config = make_config(approval_stages=[l10.GATE])
        with self.session() as s:
            labels = dict(execution_class="synthetic", inference="not_applicable", experiment_id=s.config.experiment_id)
            for k in l10.PARENTS:
                run = s.start_stage(k, self.script, labels=labels)
                run.write_json("input.json", {})
                run.succeed()
            p = s.start_stage(l10.PILOT, self.script, labels=labels)
            p.write_json("basis.json", {"id": 1}, "database_basis")
            p.succeed()
            with self.assertRaises(UpstreamError):
                l10.run_database(s, pilot=False, execution_class="synthetic")
            v = s.start_stage(l10.GATE, self.script, upstream=[l10.PILOT], labels=labels)
            v.write_json("audit.json", {"basis": {"id": 1}}, "database_audit")
            v.succeed()
            with self.assertRaises(UpstreamError):
                l10.run_database(s, pilot=False, execution_class="synthetic")
            with self.assertRaisesRegex(IntegrityError, "human approval"):
                l10.check_approval(Inputs(s, v), l10.PILOT)
            s.approve(l10.GATE, v.attempt, "Fixture Reviewer", "Reviewed synthetic compatibility fixture")
            with self.assertRaises(UpstreamError):
                l10.run_database(s, pilot=False, execution_class="real")
            child = s.start_stage("test_child", self.script, upstream=[l10.PILOT, l10.GATE], labels=labels)
            inputs = Inputs(s, child)
            l10.check_pilot_basis(inputs, {"id": 1})
            with self.assertRaisesRegex(IntegrityError, "basis differs"):
                l10.check_pilot_basis(inputs, {"id": 2})
            record = inputs.record(l10.PILOT, "database_basis")
            with self.assertRaises(CrossObjectError):
                verify_record(s.guard, record, s.config.object_id, "wrong")
            with self.assertRaises(IntegrityError):
                verify_record(s.guard, dict(record, sha256="0"*64), s.config.object_id, s.config.session_id)
            child.fail("End fixture")

    def test_cross_experiment_and_execution_class(self):
        with self.assertRaises(IntegrityError):
            check_identity(["x", "obj", "s02", "synthetic"], ["x", "obj", "s01", "real"])

    def test_complete_synthetic_stage_workflow(self):
        self.config = make_config(approval_stages=[l10.GATE])
        ev, layouts, pilot, _ = fixture()
        recovery = self.root / "fixture_recovery.csv"
        recovery.write_text("image_id_a,image_id_b\na,d\n", encoding="utf-8")
        common = dict(diagnostics=[], recovery_sha256=sha256_file(recovery), recovery_pairs=1, recovery_activated=0)
        pilot = dict(pilot, **common, mode="pilot")
        full = dict(pilot, images=sorted(ev.ids), mode="full")
        ev.profile_sha256 = None
        ev.recovery_sha = common["recovery_sha256"]
        ev.recovery = recovery
        ev.profile = {}
        ev.layouts = lambda: layouts
        ev.plan = lambda is_pilot: pilot if is_pilot else full
        for row in ev.views.values():
            row["sha256"] = "synthetic"
        rings = {u: r["ring"] for u, r in ev.views.items()}
        ev.summary = dict(groups={g: {"pairs": 1, "unique_inliers": 15} for g in l10.GROUPS},
                          graphs={g: graph_metrics(ev.ids, [("a","b")], rings) for g in l10.GROUPS})
        probe = self.root / "probe.sqlite"
        l10.pc.Database.open(str(probe)).close()
        env = {"uncalibrated_enum": 3}
        with self.session() as s, patch.object(l10, "Evidence", return_value=ev), \
                patch.object(l10, "environment", return_value=env), \
                patch.object(l10, "compatibility", return_value={"schema": schema(probe)}):
            labels = dict(execution_class="synthetic", inference="not_applicable", experiment_id=s.config.experiment_id)
            for k in l10.PARENTS:
                run = s.start_stage(k, self.script, labels=labels)
                run.write_json("input.json", {})
                run.succeed()
            self.assertEqual(l10.run_database(s, execution_class="synthetic")[1], "PASSED")
            attempt, status = l10.verify_database(s, execution_class="synthetic")
            self.assertEqual(status, "NEEDS_APPROVAL")
            with self.assertRaises(UpstreamError):
                l10.run_database(s, pilot=False, execution_class="synthetic")
            s.approve(l10.GATE, attempt, "Fixture Reviewer", "Synthetic SQLite and cache evidence")
            self.assertEqual(l10.run_database(s, pilot=False, execution_class="synthetic")[1], "PASSED")
            self.assertEqual(l10.verify_database(s, pilot=False, execution_class="synthetic")[1], "PASSED")
