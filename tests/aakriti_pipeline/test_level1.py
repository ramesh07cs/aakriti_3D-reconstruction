import json
import sqlite3
import unittest
from contextlib import closing
from math import comb
from unittest import mock

from PIL import Image

from _synthetic import (ChainCase, INCOMING, PipelineCase, make_incoming, pipeline_config, template)
from aakriti_pipeline import state as st
from aakriti_pipeline.errors import UpstreamError
from aakriti_pipeline.fileio import sha256_file
from aakriti_pipeline.methodology import PREPROCESSING
from aakriti_pipeline.session import Session
from aakriti_pipeline.stages import level1 as L1, level1_catalog as C1

SYN = {"execution_class": "synthetic"}


def run_chain(s, upto=None):
    fns = [L1.run_ingestion, L1.run_inspection, L1.run_previews, L1.run_preprocessing, L1.run_quality,
           L1.run_similarity, C1.run_catalog, C1.run_catalog_verification]
    out = []
    for fn in fns[:upto]:
        out.append(fn(s, **SYN)[1])
    return out


class IngestionTests(PipelineCase):
    COUNTS = {"bottom": 5, "mid": 4, "top": 6}

    def test_counts_are_derived_from_the_data(self):
        with self.session() as s:
            self.assertEqual(L1.run_ingestion(s, **SYN)[1], "PASSED")
            rows = self.read(s, "l01_ingestion", "ingestion_manifest")
            self.assertEqual(len(rows), 15)
            self.assertTrue(all(r["verified"] == "True" for r in rows))
            rec = self.record_of(s, "l01_ingestion")
            self.assertEqual(rec["measurements"]["images_by_ring"]["value"], self.COUNTS)
            self.assertIn("expected_images[top]", rec["unavailable"])  # not configured: stated, not invented

    record_of = lambda self, s, stage: json.loads(self.out_path(s, stage, "research_record").read_text())

    def test_ring_structure_is_configurable(self):
        two = pipeline_config(rings=[{"name": "mid", "order": 0}, {"name": "top", "order": 1}],
                              within_ring_order={"basis": "filename_sequence", "closed_loop": False})
        with Session(self.root, two) as s:
            self.assertEqual(L1.run_ingestion(s, **SYN)[1], "FAILED")
            a = s.state.latest(s.state.load(), "l01_ingestion")
            self.assertEqual(a["failure"]["type"], "IntegrityError")
            self.assertIn("not a configured ring", a["failure"]["message"])

    def test_originals_preserved_and_hash_verified(self):
        sources = {p.name: sha256_file(p) for p in (self.root / INCOMING).rglob("*.jpg")}
        with self.session() as s:
            L1.run_ingestion(s, **SYN)
            for r in self.read(s, "l01_ingestion", "ingestion_manifest"):
                self.assertEqual(sources[r["filename"]], r["source_sha256"])
                self.assertEqual(r["source_sha256"], r["destination_sha256"])
                self.assertEqual(sha256_file(self.root / r["destination_relative_path"]), r["source_sha256"])
        self.assertEqual(sources, {p.name: sha256_file(p) for p in (self.root / INCOMING).rglob("*.jpg")})

    def test_configured_expected_counts_are_enforced(self):
        bad = pipeline_config(rings=[{"name": "bottom", "order": 0, "expected_images": 9},
                                     {"name": "mid", "order": 1, "min_images": 4},
                                     {"name": "top", "order": 2}])
        with Session(self.root, bad) as s:
            self.assertEqual(L1.run_ingestion(s, **SYN)[1], "FAILED")
            rec = self.record_of(s, "l01_ingestion")
            failed = [v["check"] for v in rec["validation"] if not v["passed"]]
            self.assertEqual(failed, ["ring 'bottom' matches configured expected_images"])
        self.assertFalse((s.data_root / "x").exists())

    def test_preflight_blocks_unsupported_or_misplaced_files(self):
        (self.root / INCOMING / "Top" / "notes.txt").write_text("x")
        with self.session() as s:
            self.assertEqual(L1.run_ingestion(s, **SYN)[1], "FAILED")
            self.assertEqual(s.state.latest(s.state.load(), "l01_ingestion")["failure"]["type"], "UnsupportedFiles")
            self.assertEqual(list(s.data_root.glob("*/raw/*")), [])  # nothing copied
        (self.root / INCOMING / "Top" / "notes.txt").unlink()
        (self.root / INCOMING / "Top" / "sub").mkdir()
        (self.root / INCOMING / "Top" / "sub" / "x.jpg").write_bytes(b"x")
        with self.session() as s:
            self.assertEqual(L1.run_ingestion(s, **SYN)[1], "FAILED")  # unexpected structure
            self.assertEqual(len(s.state.load()["stages"]["l01_ingestion"]["attempts"]), 2)  # both kept

    def test_unknown_ring_folder_blocks(self):
        (self.root / INCOMING / "Sideways").mkdir()
        (self.root / INCOMING / "Sideways" / "a.jpg").write_bytes(b"x")
        with self.session() as s:
            self.assertEqual(L1.run_ingestion(s, **SYN)[1], "FAILED")


class InspectionTests(PipelineCase):
    def test_corrupted_image_is_recorded_and_blocks_progression(self):
        bad = self.root / INCOMING / "Mid" / "IMG_m003.jpg"
        bad.write_bytes(bad.read_bytes()[:200])  # truncated JPEG
        with self.session() as s:
            self.assertEqual(L1.run_ingestion(s, **SYN)[1], "PASSED")  # copy integrity only
            self.assertEqual(L1.run_inspection(s, **SYN)[1], "FAILED")
            a = s.state.latest(s.state.load(), "l01_inspection")
            self.assertEqual(a["failure"]["type"], "IntegrityFailure")
            self.assertTrue(any("IMG_m003" in f for f in a["failure"]["detail"]))
            rows = {r["filename"]: r for r in self.read(s, "l01_inspection", "image_integrity")}
            self.assertEqual(len(rows), 15)  # the complete record is preserved
            self.assertEqual(rows["IMG_m003.jpg"]["integrity_pass"], "False")
            self.assertEqual(rows["IMG_m001.jpg"]["integrity_pass"], "True")
            with self.assertRaises(UpstreamError):  # progression blocked
                L1.run_previews(s, **SYN)
        self.assertEqual(sha256_file(bad), rows["IMG_m003.jpg"]["actual_sha256"])  # original untouched

    def test_metadata_availability_is_recorded_not_invented(self):
        with self.session() as s:
            run_chain(s, 2)
            rec = json.loads(self.out_path(s, "l01_inspection", "research_record").read_text())
            self.assertEqual(rec["measurements"]["metadata_available_counts"]["value"]["capture_time"], 0)
            self.assertIn("metadata.capture_time", rec["unavailable"])
            summary = json.loads(self.out_path(s, "l01_inspection", "inspection_summary").read_text())
            self.assertEqual(summary["total_images"], 15)


class PreviewAndOrderTests(PipelineCase):
    def test_labels_and_declared_order(self):
        with self.session() as s:
            run_chain(s, 3)
            rows = self.read(s, "l01_previews", "preview_index")
            self.assertEqual([r["preview_id"] for r in rows if r["ring"] == "mid"],
                             [f"MID-{i:03d}" for i in range(1, 6)])
            self.assertTrue(all(r["sequence_order"] == r["filename_order"] for r in rows))
            self.assertEqual({r["sequence_basis"] for r in rows}, {"filename_sequence"})
            a = s.state.latest(s.state.load(), "l01_previews")
            self.assertEqual(sorted(o["role"] for o in a["outputs"]).count("contact_sheet"), 3)

    def test_undeclared_order_is_not_assumed(self):
        undeclared = pipeline_config(within_ring_order=None)
        with Session(self.root, undeclared) as s:
            L1.run_ingestion(s, **SYN)
            L1.run_inspection(s, **SYN)
            self.assertEqual(L1.run_previews(s, **SYN)[1], "PASSED")
            rows = self.read(s, "l01_previews", "preview_index")
            self.assertTrue(all(r["sequence_order"] == "" for r in rows))
            rec = json.loads(self.out_path(s, "l01_previews", "research_record").read_text())
            self.assertIn("sequence_order", rec["unavailable"])
            self.assertTrue(rec["warnings"])

    def test_exif_basis_without_capture_times_is_unavailable(self):
        exif = pipeline_config(within_ring_order={"basis": "exif_capture_time", "closed_loop": True})
        with Session(self.root, exif) as s:
            L1.run_ingestion(s, **SYN)
            L1.run_inspection(s, **SYN)
            L1.run_previews(s, **SYN)
            self.assertTrue(all(r["sequence_order"] == "" for r in self.read(s, "l01_previews", "preview_index")))


class PreprocessingTests(PipelineCase):
    def test_original_methodology_is_preserved(self):
        with self.session() as s:
            run_chain(s, 4)
            rows = {r["source_relative_path"].split("/")[-1]: r for r in
                    self.read(s, "l01_preprocessing", "preprocessing_manifest")}
            big = rows["IMG_m001.jpg"]  # 2400x1800 fixture: long edge capped at 2048, aspect preserved
            self.assertEqual((big["processed_width"], big["processed_height"]), ("2048", "1536"))
            self.assertEqual(big["resized"], "True")
            small = rows["IMG_b001.jpg"]  # never upscaled
            self.assertEqual((small["processed_width"], small["processed_height"]), ("240", "320"))
            self.assertEqual(small["resized"], "False")
            for r in rows.values():
                self.assertEqual(r["pixel_verification"], "True")
                with Image.open(self.root / r["output_relative_path"]) as im:
                    self.assertEqual((im.format, im.mode), ("PNG", "RGB"))
                    self.assertLessEqual(max(im.size), PREPROCESSING["max_long_edge"])
            summary = json.loads(self.out_path(s, "l01_preprocessing", "preprocessing_summary").read_text())
            self.assertEqual(summary["settings"], PREPROCESSING)
            self.assertEqual((summary["resized"], summary["native_size"], summary["planned"]), (1, 14, 15))
            lines = self.out_path(s, "l01_preprocessing", "transformations").read_text().splitlines()
            first = json.loads(lines[0])
            self.assertIn("coordinate_transform", first)
            self.assertEqual(len(lines), 15)

    def test_outputs_live_in_attempt_specific_data_directory(self):
        with self.session() as s:
            run_chain(s, 4)
            a = s.state.latest(s.state.load(), "l01_preprocessing")
            name = a["run_dir"].split("/")[-1]
            pngs = [o["path"] for o in a["outputs"] if o["role"] == "working_image"]
            self.assertEqual(len(pngs), 15)
            self.assertTrue(all(p.startswith(f"data/objects/pot/s01/{name}/processed/") for p in pngs))

    def test_quality_measurements_never_reject(self):
        with self.session() as s:
            run_chain(s, 5)
            rows = self.read(s, "l01_quality", "image_quality")
            self.assertEqual(len(rows), 15)
            self.assertTrue(all(float(r["laplacian_variance"]) >= 0 for r in rows))
            summary = json.loads(self.out_path(s, "l01_quality", "quality_summary").read_text())
            self.assertFalse(summary["automatic_rejection"])
            self.assertEqual(sorted(summary["rings"]), ["bottom", "mid", "top"])


class SimilarityAndCatalogTests(ChainCase):
    LEVEL = "l1"

    def test_exhaustive_pairs_and_hamming(self):
        with self.session() as s:
            pairs = self.read(s, "l01_similarity", "similarity_all_pairs")
            self.assertEqual(len(pairs), comb(15, 2))
            self.assertEqual(len({(p["left"], p["right"]) for p in pairs}), comb(15, 2))
            self.assertTrue(all(p["left"] != p["right"] for p in pairs))
            hashes = {h["preview_id"]: int(h["dhash_hex"], 16) for h in self.read(s, "l01_similarity", "similarity_hashes")}
            self.assertTrue(all((hashes[p["left"]] ^ hashes[p["right"]]).bit_count() == int(p["hamming_bits"]) for p in pairs))

    def test_catalog_is_consistent_and_independently_verified(self):
        with self.session() as s:
            db = self.out_path(s, "l01_catalog", "catalog_db")
            with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as con:
                self.assertEqual(con.execute("PRAGMA integrity_check").fetchone()[0], "ok")
                self.assertEqual(con.execute("SELECT count(*) FROM pairs").fetchone()[0], comb(15, 2))
                self.assertEqual(dict(con.execute("SELECT ring,count(*) FROM images GROUP BY ring")),
                                 {"bottom": 5, "mid": 5, "top": 5})
                self.assertEqual(con.execute("SELECT session_id FROM sessions").fetchall(), [("s01",)])
                self.assertEqual(con.execute("SELECT object_id FROM objects").fetchall(), [("pot",)])
            rec = self.record(s, "l01_catalog_verification")
            self.assertTrue(all(v["passed"] for v in rec["validation"]))
            self.assertGreaterEqual(len(rec["validation"]), 12)

    def test_independent_verification_detects_a_bad_catalog(self):
        with self.session() as s:
            s.supersede("l01_catalog_verification", "re-verify")
            s.supersede("l01_catalog", "inject defect")
            original = C1.build_catalog_db

            def defective(db, session, inputs):
                result = original(db, session, inputs)
                db.execute("UPDATE pairs SET hamming = (hamming + 1) % 257 WHERE rowid = 1")
                return result
            with mock.patch.object(C1, "build_catalog_db", defective):
                self.assertEqual(C1.run_catalog(s, **SYN)[1], "PASSED")  # builder checks ran before the defect
            self.assertEqual(C1.run_catalog_verification(s, **SYN)[1], "FAILED")
            a = s.state.latest(s.state.load(), "l01_catalog_verification")
            self.assertEqual(a["failure"]["type"], "CatalogVerificationFailed")
            self.assertIn("stored Hamming distances recomputed", a["failure"]["detail"])
            self.assertEqual(len(s.state.load()["stages"]["l01_catalog_verification"]["attempts"]), 2)  # history kept

    def test_research_records_are_complete(self):
        required = {"schema", "identity", "methodology_version", "execution_class", "inference", "parameters",
                    "environment", "provenance", "measurements", "runtime", "resources", "artifacts", "warnings",
                    "validation", "human_review", "outcome", "observations", "limitations", "unavailable"}
        with self.session() as s:
            for stage in s.state.load()["stages"]:
                rec = self.record(s, stage)
                self.assertTrue(required <= set(rec), (stage, required - set(rec)))
                self.assertEqual(rec["identity"]["object"], "pot")
                self.assertEqual(rec["identity"]["experiment_id"], "multi_object_v1")
                self.assertEqual(rec["execution_class"], "synthetic")
                self.assertEqual(rec["outcome"]["status"], "PASSED")
                self.assertTrue(rec["provenance"]["script"]["sha256"] and rec["provenance"]["config_sha256"])
                self.assertIn("aakriti/preprocessing.py", rec["provenance"]["reused_modules"])
                self.assertGreater(rec["runtime"]["seconds"], 0)
                self.assertFalse(rec["resources"]["gpu"]["available"])
                self.assertTrue(rec["artifacts"])
                self.assertIn("numpy", rec["environment"]["packages"])
                self.assertFalse(rec["human_review"]["required"])


class LineageAndIsolationTests(ChainCase):
    LEVEL = "l1"

    def test_second_session_is_isolated_from_the_first(self):
        other = pipeline_config(session="s02", raw_inputs=["data/objects/pot/s02/incoming"])
        with Session(self.root, other) as s:
            with self.assertRaises(UpstreamError):  # nothing of s01 is visible
                L1.run_inspection(s, **SYN)
            self.assertEqual(s.state.status("l01_ingestion"), "PENDING")

    def test_modified_upstream_artifact_is_rejected(self):
        with self.session() as s:
            rows = self.read(s, "l01_quality", "image_quality")
            path = self.out_path(s, "l01_quality", "image_quality")
            path.write_text(path.read_text().replace(rows[0]["output_sha256"], "0" * 64))
            s.supersede("l01_catalog_verification", "r")
            s.supersede("l01_catalog", "r")
            from aakriti_pipeline.errors import IntegrityError
            with self.assertRaises(IntegrityError):
                C1.run_catalog(s, **SYN)

    def test_stale_lineage_is_rejected(self):
        with self.session() as s:
            s.supersede("l01_catalog_verification", "rebuild")
            s.supersede("l01_catalog", "rebuild")
            self.assertEqual(C1.run_catalog(s, **SYN)[1], "PASSED")  # catalog attempt 2
            # l01_catalog_verification#1 (superseded) -> must re-run; its older inputs are stale
            self.assertEqual(C1.run_catalog_verification(s, **SYN)[1], "PASSED")
            s.supersede("l01_similarity", "re-run similarity")
            from aakriti_pipeline.stages import level1 as L
            self.assertEqual(L.run_similarity(s, **SYN)[1], "PASSED")  # similarity attempt 2
            with self.assertRaises(UpstreamError) as ctx:  # catalog#2 was built from similarity#1
                s.check_lineage(["l01_catalog_verification"])
            self.assertIn("stale lineage", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
