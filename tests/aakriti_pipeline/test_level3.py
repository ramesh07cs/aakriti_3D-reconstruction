import json
import random
import shutil
import unittest
from itertools import combinations
from math import comb
from unittest import mock

from _synthetic import ChainCase, PipelineCase, pipeline_config, write_pilot_manifest
from aakriti import candidate_pairs as original
from aakriti_pipeline import capture
from aakriti_pipeline.errors import CrossObjectError, UnsupportedCaptureStructure, UpstreamError
from aakriti_pipeline.methodology import FOREGROUND_WEIGHTS, PAIRING
from aakriti_pipeline.pairing import generate_candidates, pair_key
from aakriti_pipeline.session import Session
from aakriti_pipeline.stages import level1 as L1, level1_catalog as C1, level2 as L2, level3 as L3

SYN = {"execution_class": "synthetic"}
ORIGINAL_LEVELS = {"bottom": 0, "mid": 1, "top": 2}
PARAMS = {k: v for k, v in PAIRING.items() if k != "minimum_similarity_threshold"}


def fake_inputs(counts, seed=1):
    rng = random.Random(seed)
    images = []
    for ring, n in counts.items():
        for i in range(1, n + 1):
            images.append({"image_id": f"{ring}-{i:03d}", "ring": ring, "filename_order": i, "sequence_order": i})
    sims = {pair_key(a["image_id"], b["image_id"]): {"combined_similarity": rng.random()}
            for a, b in combinations(images, 2)}
    return images, sims


class AlgorithmEquivalenceTests(unittest.TestCase):
    def test_matches_original_implementation_on_the_original_ring_structure(self):
        for seed, counts in enumerate([{"bottom": 35, "mid": 33, "top": 28}, {"bottom": 6, "mid": 7, "top": 8},
                                       {"bottom": 5, "mid": 9, "top": 4}], 1):
            images, sims = fake_inputs(counts, seed)
            expected = original.generate_candidates([dict(i) for i in images], sims)
            actual = generate_candidates([dict(i) for i in images], sims, ORIGINAL_LEVELS, PARAMS,
                                         order_field="filename_order")
            self.assertEqual(dict(expected[0]), dict(actual[0]))
            self.assertEqual(dict(expected[1]), dict(actual[1]))

    def test_preserved_parameters_match_original_module(self):
        self.assertEqual(original.PARAMETERS, PARAMS)
        self.assertEqual(original.RING_LEVEL, ORIGINAL_LEVELS)

    def test_exhaustive_pair_count_is_dynamic(self):
        images, sims = fake_inputs({"bottom": 35, "mid": 33, "top": 28}, 3)
        self.assertEqual(len(sims), comb(96, 2))  # 4560 for the 96-image Buddha structure
        selected, _ = generate_candidates(images, sims, ORIGINAL_LEVELS, PARAMS)
        self.assertTrue(set(selected) <= set(sims))
        for n in (2, 7, 50):
            self.assertEqual(len(fake_inputs({"a": n})[1]), n * (n - 1) // 2)

    def test_other_ring_structures(self):
        for counts, levels, loop in [({"a": 9}, {"a": 0}, True), ({"a": 8, "b": 8}, {"a": 0, "b": 1}, False),
                                     ({"a": 6, "b": 6, "c": 6, "d": 6}, {"a": 0, "b": 1, "c": 2, "d": 3}, True)]:
            images, sims = fake_inputs(counts)
            selected, _ = generate_candidates(images, sims, levels, dict(PARAMS, loop_closure=loop))
            self.assertTrue(all(a != b and a < b for a, b in selected))
            reasons = {r for rs in selected.values() for r in rs}
            self.assertIn("sequential_neighbor", reasons)
            if len(counts) == 1:
                self.assertEqual(reasons, {"sequential_neighbor", "proposed_loop_closure"})
            else:
                self.assertIn("adjacent_ring_retrieval", reasons)
            if len(counts) == 4:
                self.assertIn("nonadjacent_ring_retrieval", reasons)

    def test_unsupported_small_ring_is_reported_not_changed(self):
        images, sims = fake_inputs({"a": 3, "b": 5})
        with self.assertRaises(UnsupportedCaptureStructure):
            generate_candidates(images, sims, {"a": 0, "b": 1}, PARAMS)  # closed loop, window 3, ring of 3
        selected, _ = generate_candidates(images, sims, {"a": 0, "b": 1}, dict(PARAMS, loop_closure=False))
        self.assertTrue(selected)
        with self.assertRaises(ValueError):
            pair_key("x", "x")

    def test_capture_order_helpers(self):
        cfg = pipeline_config()
        recs = [{"key": f"k{i}", "ring": "mid", "filename": f"f{i}.jpg", "capture_time": None} for i in (2, 1, 3)]
        self.assertEqual(capture.sequence_orders(cfg, recs), {"k1": 1, "k2": 2, "k3": 3})
        exif = pipeline_config(within_ring_order={"basis": "exif_capture_time", "closed_loop": False})
        stamped = [{"key": "a", "ring": "mid", "filename": "z.jpg", "capture_time": "2026:12:01 10:00:02"},
                   {"key": "b", "ring": "mid", "filename": "a.jpg", "capture_time": "2026:12:01 10:00:01"}]
        self.assertEqual(capture.sequence_orders(exif, stamped), {"b": 1, "a": 2})  # by time, not by name
        with self.assertRaises(UnsupportedCaptureStructure):
            capture.sequence_orders(exif, [dict(stamped[0]), dict(stamped[1], capture_time="2026:12:01 10:00:02")])
        with self.assertRaises(UnsupportedCaptureStructure):
            capture.sequence_orders(exif, [dict(stamped[0], capture_time="")])
        with self.assertRaises(UnsupportedCaptureStructure):
            capture.sequence_orders(pipeline_config(within_ring_order=None), recs)
        self.assertEqual(capture.ring_for_folder(cfg, "TOP"), "top")
        self.assertIsNone(capture.ring_for_folder(cfg, "side"))

    def test_check_pairing_support(self):
        cfg = pipeline_config()
        self.assertTrue(capture.check_pairing_support(cfg, {"bottom": 5, "mid": 5, "top": 5}))
        for counts in ({"bottom": 3, "mid": 5}, {"bottom": 5, "ghost": 5}, {"bottom": 1}):
            with self.assertRaises(UnsupportedCaptureStructure, msg=str(counts)):
                capture.check_pairing_support(cfg, counts)
        with self.assertRaises(UnsupportedCaptureStructure):
            capture.check_pairing_support(pipeline_config(within_ring_order=None), {"bottom": 5})
        open_loop = pipeline_config(within_ring_order={"basis": "filename_sequence", "closed_loop": False})
        self.assertTrue(capture.check_pairing_support(open_loop, {"bottom": 3}))


class Level3Tests(ChainCase):
    LEVEL = "l3"

    def test_inputs_are_derived_from_verified_artifacts(self):
        with self.session() as s:
            rows = self.read(s, "l03_inputs", "input_manifest")
            self.assertEqual(len(rows), 15)
            self.assertEqual({r["session_id"] for r in rows}, {"s01"})
            self.assertEqual([int(r["filename_order"]) for r in rows if r["ring"] == "top"], [1, 2, 3, 4, 5])
            summary = json.loads(self.out_path(s, "l03_inputs", "pairing_inputs_summary").read_text())
            self.assertEqual(summary["exhaustive_pairs_verified"], comb(15, 2))
            self.assertEqual(summary["automatic_exclusions"], 0)
            self.assertEqual(summary["mask_approval"]["by"], "Test Reviewer")
            self.assertIn("Not verified camera poses", summary["ordering_basis"])

    def test_foreground_similarity(self):
        with self.session() as s:
            rows = self.read(s, "l03_similarity", "foreground_similarity")
            self.assertEqual(len(rows), comb(15, 2))
            for r in rows:
                for f in ("hsv_similarity", "dhash_similarity", "hog_similarity", "aspect_similarity",
                          "combined_similarity"):
                    self.assertTrue(0 <= float(r[f]) <= 1)
                combined = sum(FOREGROUND_WEIGHTS[k] * float(r[f"{k}_similarity"]) for k in FOREGROUND_WEIGHTS)
                self.assertAlmostEqual(combined, float(r["combined_similarity"]), places=9)
            values = [float(r["combined_similarity"]) for r in rows]
            self.assertEqual(values, sorted(values, reverse=True))
            rec = self.record(s, "l03_similarity")
            self.assertEqual(rec["parameters"]["weights"], FOREGROUND_WEIGHTS)
            self.assertTrue(any("not calibrated" in x for x in rec["limitations"]))

    def test_candidates_partition_the_exhaustive_set(self):
        with self.session() as s:
            cand = self.read(s, "l03_candidates", "candidate_pairs")
            rec_pairs = self.read(s, "l03_candidates", "recovery_pairs")

            def keys(rows):
                return {(r["image_id_a"], r["image_id_b"]) for r in rows}
            ck, rk = keys(cand), keys(rec_pairs)
            self.assertEqual((len(ck), len(rk)), (len(cand), len(rec_pairs)))  # unique unordered pairs
            self.assertFalse(ck & rk)
            self.assertEqual(len(ck | rk), comb(15, 2))
            self.assertTrue(all(a < b for a, b in ck | rk))  # canonical, no self pairs
            ids = {r["image_id"] for r in self.read(s, "l03_inputs", "input_manifest")}
            self.assertEqual({u for k in ck for u in k}, ids)
            self.assertTrue(all(r["selection_reasons"] != "exhaustive_fallback" and r["selected"] == "True" for r in cand))
            self.assertTrue(all(r["selection_reasons"] == "exhaustive_fallback" for r in rec_pairs))
            self.assertTrue(all(json.loads(r["retrieval_evidence_json"]) is not None for r in cand))
            summary = json.loads(self.out_path(s, "l03_candidates", "candidate_summary").read_text())
            self.assertEqual(summary["exhaustive_pairs"], comb(15, 2))
            self.assertAlmostEqual(summary["pair_count_reduction_percent"], (1 - len(cand) / comb(15, 2)) * 100)
            executed = {k: v for k, v in PARAMS.items() if k != "loop_closure"}
            executed["loop_closure_by_ring"] = {"bottom": True, "mid": True, "top": True}  # actual per-group values
            self.assertEqual(summary["parameters"], executed)
            self.assertEqual(summary["within_ring_candidates"] + summary["cross_ring_candidates"], len(cand))
            self.assertFalse(summary["geometry_verified"])
            self.assertIsNone(self.record(s, "l03_candidates")["parameters"]["minimum_similarity_threshold"])

    def test_candidates_follow_the_original_selection_rules(self):
        with self.session() as s:
            images = self.read(s, "l03_inputs", "input_manifest")
            sims = {pair_key(r["image_id_a"], r["image_id_b"]): r
                    for r in self.read(s, "l03_similarity", "foreground_similarity")}
            expected, _ = generate_candidates(images, sims, ORIGINAL_LEVELS, PARAMS)
            cand = self.read(s, "l03_candidates", "candidate_pairs")
            self.assertEqual({(r["image_id_a"], r["image_id_b"]) for r in cand}, set(expected))

    def test_graph_diagnostics(self):
        with self.session() as s:
            summary = json.loads(self.out_path(s, "l03_graph", "graph_summary").read_text())
            cand = self.read(s, "l03_candidates", "candidate_pairs")
            self.assertEqual((summary["status"], summary["nodes"], summary["edges"]), ("PASS", 15, len(cand)))
            self.assertTrue(summary["connected"] and summary["isolated_images"] == 0)
            for key in ("bridges", "articulation_points", "minimum_degree", "median_degree", "mean_degree",
                        "maximum_degree", "graph_density", "diameter", "ring_diagnostics", "candidate_ring_counts"):
                self.assertIn(key, summary)
            nodes = self.read(s, "l03_graph", "node_diagnostics")
            self.assertEqual(len(nodes), 15)
            self.assertEqual(sum(int(n["degree"]) for n in nodes), 2 * len(cand))  # handshaking
            self.assertTrue(all(int(n["within_ring_degree"]) + int(n["cross_ring_degree"]) == int(n["degree"])
                                for n in nodes))
            self.assertTrue({"bottom_neighbors", "mid_neighbors", "top_neighbors"} <= set(nodes[0]))
            within = sum(d["within_ring_edges"] for d in summary["ring_diagnostics"].values())
            cross = sum(v for k, v in summary["candidate_ring_counts"].items() if len(set(k.split("-"))) == 2)
            self.assertEqual(within + cross, summary["edges"])
            self.assertIn("not verified geometric connectivity", summary["note"])

    def test_graph_failure_is_recorded_with_diagnostics(self):
        with self.session() as s:
            s.supersede("l03_graph", "inject disconnected candidates")
            s.supersede("l03_candidates", "inject disconnected candidates")
            real = L3.generate_candidates

            def within_ring_only(images, sims, levels, params, order_field="sequence_order"):
                selected, evidence = real(images, sims, levels, params, order_field)
                ring = {i["image_id"]: i["ring"] for i in images}
                kept = {k: v for k, v in selected.items() if ring[k[0]] == ring[k[1]]}
                return kept, {k: v for k, v in evidence.items() if k in kept}
            with mock.patch.object(L3, "generate_candidates", within_ring_only):
                self.assertEqual(L3.run_candidates(s, **SYN)[1], "PASSED")
            self.assertEqual(L3.run_graph(s, **SYN)[1], "FAILED")
            a = s.state.latest(s.state.load(), "l03_graph")
            self.assertEqual(a["failure"]["type"], "GraphCriteriaNotMet")
            summary = json.loads(self.out_path(s, "l03_graph", "graph_summary").read_text())
            self.assertEqual((summary["status"], summary["connected_components"]), ("FAIL", 3))
            self.assertTrue(summary["images_without_cross_ring_links"])
            self.assertEqual(len(self.read(s, "l03_graph", "node_diagnostics")), 15)  # diagnostics preserved

    def test_research_records_for_level3(self):
        with self.session() as s:
            for stage in ("l03_inputs", "l03_similarity", "l03_candidates", "l03_graph"):
                rec = self.record(s, stage)
                self.assertEqual(rec["outcome"]["status"], "PASSED")
                self.assertTrue(rec["measurements"] and rec["limitations"])
                self.assertTrue(rec["provenance"]["inputs"])
            self.assertTrue(any("geometric" in x for x in self.record(s, "l03_graph")["limitations"]))

    def test_stale_lineage_blocks_level3(self):
        with self.session() as s:
            for stage in ("l03_graph", "l03_candidates", "l03_similarity", "l03_inputs"):
                s.supersede(stage, "rerun")
            s.supersede("l02_full_masks", "regenerate masks")
            self.assertEqual(L2.run_full_masks(s, mock=True, **SYN)[1], "PASSED")  # attempt 2
            # l02_mask_verification#1 is still PASSED but was built from l02_full_masks#1: stale
            with self.assertRaises(UpstreamError) as ctx:
                L3.run_pairing_inputs(s, **SYN)
            self.assertIn("stale lineage", str(ctx.exception))
            self.assertEqual(s.state.status("l03_inputs"), "SUPERSEDED")  # no new attempt was started

    def test_cross_session_state_is_rejected(self):
        shutil.copytree(self.root / "runs" / "pot" / "s01", self.root / "runs" / "pot" / "s02")
        with self.assertRaises(CrossObjectError):
            with Session(self.root, pipeline_config(session="s02")):
                pass


class UnsupportedStructureStageTests(PipelineCase):
    def test_undeclared_order_blocks_pairing_stage(self):
        cfg = pipeline_config(within_ring_order=None)
        with Session(self.root, cfg) as s:
            for fn in (L1.run_ingestion, L1.run_inspection, L1.run_previews, L1.run_preprocessing, L1.run_quality,
                       L1.run_similarity, C1.run_catalog, C1.run_catalog_verification):
                self.assertEqual(fn(s, **SYN)[1], "PASSED")
            write_pilot_manifest(s)
            L2.run_pilot(s, mock=True, **SYN)
            s.approve("l02_pilot", 1, "Test Reviewer", "ok")
            L2.run_full_masks(s, mock=True, **SYN)
            L2.run_mask_verification(s, **SYN)
            s.approve("l02_mask_verification", 1, "Test Reviewer", "ok")
            self.assertEqual(L3.run_pairing_inputs(s, **SYN)[1], "FAILED")
            a = s.state.latest(s.state.load(), "l03_inputs")
            self.assertEqual(a["failure"]["type"], "UnsupportedCaptureStructure")
            self.assertIn("within_ring_order is undeclared", a["failure"]["message"])


if __name__ == "__main__":
    unittest.main()
