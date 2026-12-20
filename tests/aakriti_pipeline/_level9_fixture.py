"""Exercise Level 9 on the verified synthetic Phase 3 session."""
import shutil
from pathlib import Path
from unittest.mock import patch

from aakriti_pipeline.artifacts import verify_record
from aakriti_pipeline.errors import CrossObjectError, IntegrityError, UpstreamError
from aakriti_pipeline.fileio import read_json
from aakriti_pipeline.stages import level9
from aakriti_pipeline.stages.level9_inputs import PILOT_GATE

ROOT = Path(__file__).resolve().parents[2]
SYNTHETIC = {"execution_class": "synthetic"}


def prepare_level9(case):
    for relative in ("configs/level9_selector_v1.json", "configs/pipeline/level9_policy_v1.json",
                     "scripts/verify_level9_checkpoint.py"):
        dest = case.root / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, dest)


def exercise_level9(case, session):
    select = level9.selector.select_pair

    def fabricated_reason(*args):
        return dict(select(*args), reason="synthetic fabricated output")

    # Hash-registered bad output must fail the independent numerical audit.
    with patch.object(level9.selector, "select_pair", side_effect=fabricated_reason):
        case.assert_passed(level9.run_selection(session, **SYNTHETIC))
    case.assertEqual(level9.verify_selection(session, **SYNTHETIC)[1], "FAILED")
    session.supersede(level9.PILOT, "Replace intentionally corrupted synthetic output")
    case.assert_passed(level9.run_selection(session, **SYNTHETIC))
    with case.assertRaises(UpstreamError):
        level9.run_selection(session, pilot=False, **SYNTHETIC)
    pilot_audit = level9.verify_selection(session, **SYNTHETIC)
    case.approve(session, PILOT_GATE, pilot_audit)
    real_policy = level9.policy

    def incorrect_digest(s):
        cfg, _ = real_policy(s)
        return cfg, "bad-provenance"

    with patch.object(level9, "policy", side_effect=incorrect_digest):
        case.assertEqual(level9.run_selection(session, pilot=False, **SYNTHETIC)[1], "FAILED")
    case.assert_passed(level9.run_selection(session, pilot=False, **SYNTHETIC))
    case.assert_passed(level9.verify_selection(session, pilot=False, **SYNTHETIC))
    summary = read_json(case.out_path(session, level9.FULL, "selector_summary"))
    state = session.state.latest(session.state.load(), level9.FULL)
    recovery = next(r for r in state["outputs"] if r["role"] == "selector_recovery")
    layouts = case.read(session, level9.FULL, "selector_layout_manifest")
    case.assertEqual(summary["images"], len(layouts))
    case.assertEqual(summary["decisions"], summary["candidates"])
    case.assertEqual(summary["recovery_activated"], 0)
    case.assertEqual(recovery["sha256"], summary["recovery_sha256"])
    cfg = session.config
    with case.assertRaises(CrossObjectError):
        verify_record(session.guard, recovery, cfg.object_id, "other")
    with case.assertRaises(IntegrityError):
        verify_record(session.guard, dict(recovery, sha256="0"*64), cfg.object_id, cfg.session_id)
