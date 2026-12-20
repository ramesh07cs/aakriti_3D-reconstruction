"""Generalized Level 10 database integration with a human-gated full import."""
import argparse
import platform
import sqlite3
import subprocess
import tempfile
from contextlib import closing
from pathlib import Path

import numpy as np
import pycolmap as pc

from ..config import load_config
from ..fileio import sha256_bytes, sha256_file, sha256_json
from ..session import Session
from .common import Inputs, require
from .level9 import GROUPS
from .level9_inputs import check_approval
from .level10_audit import (EMPTY, TABLE_IDS, MIN_CACHE_MATCHES, PAIR_LIMIT,
                            compare_subset, no_sidecars, readback, schema)
from .level10_inputs import Evidence, FULL, GATE, PARENTS, PILOT, validate_correspondence
from .phase3_original import stage_run

METHODOLOGY = "aakriti-level-10/v1"
CONVENTIONS = dict(camera="SIMPLE_RADIAL", focal_scale=1.2, prior_focal_length=False, pixel_shift=[.5, .5],
                   geometry="UNCALIBRATED", mapper_cache_min_inliers=MIN_CACHE_MATCHES,
                   image_name_basis="project-root-relative working PNG", raw_matches=False, descriptors=False)


def environment(session):
    configured = session.config.tools.get("colmap_executable")
    require(bool(configured), "Set tools.colmap_executable to the local COLMAP executable")
    executable = Path(configured)
    if not executable.is_absolute():
        executable = session.guard.resolve(configured)
    require(executable.is_file(), "Configured COLMAP executable does not exist")
    help_text = subprocess.run([str(executable), "-h"], check=True, capture_output=True,
                               text=True, timeout=30).stdout
    banner = next((line.strip() for line in help_text.splitlines() if line.startswith("COLMAP ")), "")
    require(bool(banner), "Cannot establish COLMAP version")
    require(all(hasattr(pc.Database, m) for m in ("open", "close", "write_camera", "write_rig", "write_frame",
                "write_image", "write_keypoints", "write_two_view_geometry", "read_two_view_geometry")) and
            hasattr(pc.DatabaseCache, "create") and hasattr(pc.CorrespondenceGraph, "num_matches_between_images")
            and hasattr(pc.CorrespondenceGraph, "num_matches_between_all_images"),
            "Installed PyCOLMAP database or cache API is incomplete")
    core = Path(pc._core.__file__)
    config = int(pc.TwoViewGeometryConfiguration.UNCALIBRATED.value)
    require(config == 3 and pc.image_pair_to_pair_id(2, 1) == PAIR_LIMIT + 2,
            "Installed geometry enum or pair-ID convention differs")
    return dict(executable=str(executable.resolve()), executable_sha256=sha256_file(executable), banner=banner,
                python=platform.python_version(), sqlite=sqlite3.sqlite_version, numpy=np.__version__,
                pycolmap=pc.__version__, pycolmap_core_sha256=sha256_file(core), pycolmap_cuda=bool(pc.has_cuda),
                uncalibrated_enum=config, camera_model_id=int(pc.CameraModelId.SIMPLE_RADIAL.value),
                camera_sensor_type=int(pc.SensorType.CAMERA.value))


def compatibility(env):
    """Compare the installed CLI-created and PyCOLMAP-created empty DB schemas."""
    with tempfile.TemporaryDirectory(prefix="aakriti-colmap-schema-") as tmp:
        a, b = (Path(tmp) / filename for filename in ("cli.sqlite", "python.sqlite"))
        subprocess.run([env["executable"], "database_creator", "--database_path", str(a)], check=True,
                       capture_output=True, text=True, timeout=30)
        with closing(pc.Database.open(str(b))) as db:
            require(not db.read_all_images() and not db.read_all_cameras(), "Compatibility database is not empty")
        s = schema(a)
        require(s == schema(b) and (set(TABLE_IDS) | set(EMPTY)) <=
                {r[1] for r in s["objects"] if r[0] == "table"}, "CLI/PyCOLMAP schema compatibility differs")
        no_sidecars(a)
        no_sidecars(b)
    return {"environment": env, "schema": s, "empty_integrity": "PASS", "pair_id_api": "PASS"}


def canonical_geometry(ids, matches, F):
    a, b = ids
    require(a != b and 0 < a < PAIR_LIMIT and 0 < b < PAIR_LIMIT, "Invalid database pair endpoint")
    inverse = np.array([[1., 0., -.5], [0., 1., -.5], [0., 0., 1.]])
    transformed = inverse.T @ F @ inverse
    if a > b:
        a, b = b, a
        matches = matches[:, ::-1]
        transformed = transformed.T
    return (a, b), np.ascontiguousarray(matches, dtype=np.uint32), np.ascontiguousarray(transformed)


def write_database(path, evidence, layouts, plan, group, config):
    require(not path.exists(), "Refusing to overwrite a database")
    with closing(pc.Database.open(str(path))) as db:
        for uid in plan["images"]:
            i = evidence.ids[uid]
            row = evidence.views[uid]
            w, h = int(row["width"]), int(row["height"])
            camera = pc.Camera.create_from_model_id(i, pc.CameraModelId.SIMPLE_RADIAL, 1.2 * max(w, h), w, h)
            camera.has_prior_focal_length = False
            require(db.write_camera(camera, True) == i, "Camera ID changed")
            sensor = pc.sensor_t(pc.SensorType.CAMERA, i)
            rig = pc.Rig()
            rig.rig_id = i
            rig.add_ref_sensor(sensor)
            require(db.write_rig(rig, True) == i, "Rig ID changed")
            image = pc.Image()
            image.image_id, image.camera_id, image.name = i, i, row["png_path"]
            require(db.write_image(image, True) == i, "Image ID changed")
            frame = pc.Frame()
            frame.frame_id, frame.rig_id = i, i
            frame.add_data_id(pc.data_t(sensor, i))
            require(db.write_frame(frame, True) == i, "Frame ID changed")
            db.write_keypoints(i, np.ascontiguousarray(layouts[uid][group] + .5, dtype=np.float32))
        for key in map(tuple, plan["pairs"][group]):
            z = evidence.correspondence(group, key)
            active = validate_correspondence(evidence, layouts, group, key, z)
            (a, b), matches, F = canonical_geometry(tuple(evidence.ids[i] for i in key), active, z["F"])
            geometry = pc.TwoViewGeometry()
            geometry.config, geometry.F, geometry.inlier_matches = config, F, matches
            db.write_two_view_geometry(a, b, geometry)
    no_sidecars(path)


def _upstream(pilot):
    return PARENTS if pilot else (*PARENTS, PILOT, GATE)


def check_pilot_basis(inputs, basis):
    check_approval(inputs, GATE)
    require(inputs.json(PILOT, "database_basis") == basis ==
            inputs.json(GATE, "database_audit")["basis"],
            "Approved pilot basis differs from current source, settings, code or environment")


def _setup(session, run, rec, pilot, execution_class):
    inputs = Inputs(session, run)
    evidence = Evidence(inputs, execution_class)
    env = environment(session)
    refs = sorted((r["from_stage"], r["attempt"], r["role"], r["path"], r["sha256"]) for r in inputs.records
                  if r.get("from_stage") in PARENTS)
    basis = dict(config_sha256=session.config.sha256, evidence_sha256=sha256_json(refs),
                 profile_sha256=evidence.profile_sha256, environment=env, conventions=CONVENTIONS,
                 implementation={name: sha256_file(Path(__file__).with_name(name))
                                 for name in ("level10.py", "level10_inputs.py", "level10_audit.py")})
    if not pilot:
        check_pilot_basis(inputs, basis)
        require(inputs.json(PILOT, "database_plan") == evidence.plan(True), "Approved pilot scope differs")
    rec.parameters.update(basis=basis)
    return inputs, evidence, basis, evidence.plan(pilot)


def _check_counts(evidence, reports, plan):
    for group, report in reports.items():
        if plan["mode"] == "full":
            want = evidence.summary["groups"][group]
            require(report["pairs"] == want["pairs"] and report["inliers"] == want["unique_inliers"] and
                    report["graph"] == evidence.summary["graphs"][group], "Full database graph differs from Level 9")
            if evidence.profile.get("full_counts"):
                expected = evidence.profile["full_counts"][group]
                require(all(report[k] == v for k, v in expected.items()), "Full operator regression counts differ")
    for diagnostic in plan["diagnostics"]:
        k = tuple(diagnostic["image_ids"])
        require(all((list(k) in plan["pairs"][g]) == (diagnostic["counts"][g] > 0) for g in GROUPS),
                "Pilot diagnostic outcome differs")


def _verify_common(evidence, plan):
    common = {tuple(k) for k in plan["pairs"]["learned_baseline"]} & {tuple(k) for k in plan["pairs"]["hybrid"]}
    for key in common:
        if evidence.exports["hybrid", key]["branch"] == "lightglue":
            a, b = (evidence.correspondence(g, key) for g in ("learned_baseline", "hybrid"))
            require(all(np.array_equal(a[k], b[k]) for k in
                        ("native_matches", "original_rows", "xy_a", "xy_b", "F", "sampson_px")) and
                    evidence.exports["learned_baseline", key]["source_geometry_sha256"] ==
                    evidence.exports["hybrid", key]["source_geometry_sha256"],
                    "Learned and hybrid share a branch but not its source geometry")


def _copy_recovery(run, evidence):
    raw = evidence.recovery.read_bytes()
    require(sha256_bytes(raw) == evidence.recovery_sha, "Recovery pool changed")
    dest = run.path("recovery_pairs.csv")
    with dest.open("xb") as stream:
        stream.write(raw)
    run.register_output(dest, "database_recovery")


def _readback(inputs, evidence, layouts, plan, source):
    reports = {}
    for g in GROUPS:
        db_role = "database_" + g
        path = inputs.path(source, db_role)
        reports[g] = readback(path, inputs.record(source, db_role)["sha256"], evidence, layouts, plan, g)
        if plan["mode"] == "full":
            compare_subset(inputs.path(PILOT, db_role), path)
    _check_counts(evidence, reports, plan)
    _verify_common(evidence, plan)
    return reports


def run_database(session, *, execution_class, pilot=True):
    stage = PILOT if pilot else FULL
    require(GATE in session.config.approval_stages, "Configure the mandatory Level 10 approval gate")
    with stage_run(session, stage, script=Path(__file__), upstream=_upstream(pilot),
                   methodology_version=METHODOLOGY, execution_class=execution_class) as (run, rec):
        inputs, evidence, basis, plan = _setup(session, run, rec, pilot, execution_class)
        compat = compatibility(basis["environment"])
        layouts = evidence.layouts()
        run.write_json("basis.json", basis, "database_basis")
        run.write_json("import_plan.json", plan, "database_plan")
        run.write_json("compatibility.json", compat, "database_compatibility")
        run.write_json("diagnostics.json", plan["diagnostics"], "database_diagnostics")
        run.write_rows("image_manifest.csv", [dict(image_id=u, database_id=evidence.ids[u],
                       name=evidence.views[u]["png_path"], width=evidence.views[u]["width"],
                       height=evidence.views[u]["height"], sha256=evidence.views[u]["sha256"]) for u in plan["images"]],
                       "database_images")
        _copy_recovery(run, evidence)
        reports = {}
        for g in GROUPS:
            dest = run.path(g + ".sqlite")
            write_database(dest, evidence, layouts, plan, g, basis["environment"]["uncalibrated_enum"])
            registered = run.register_output(dest, "database_" + g)
            require(schema(dest) == compat["schema"], "Actual database schema differs")
            reports[g] = readback(dest, registered["sha256"], evidence, layouts, plan, g)
            if not pilot:
                compare_subset(inputs.path(PILOT, "database_" + g), dest)
        _check_counts(evidence, reports, plan)
        _verify_common(evidence, plan)
        run.write_json("summary.json", dict(groups=reports, pilot_subset=None if pilot else "PASS"), "database_summary")
        rec.measure("groups", reports)
        rec.limit("Provisional intrinsics and database/cache compatibility do not establish camera registration or accuracy.")
    return run.attempt, session.state.status(stage)


def verify_database(session, *, execution_class, pilot=True):
    source = PILOT if pilot else FULL
    stage = source + "_verify"
    with stage_run(session, stage, script=Path(__file__), upstream=(*_upstream(pilot), source),
                   methodology_version=METHODOLOGY, execution_class=execution_class,
                   requires_approval=pilot) as (run, rec):
        inputs, evidence, basis, plan = _setup(session, run, rec, pilot, execution_class)
        require(inputs.json(source, "database_basis") == basis and inputs.json(source, "database_plan") == plan
                and inputs.json(source, "database_diagnostics") == plan["diagnostics"] and
                inputs.record(source, "database_recovery")["sha256"] == evidence.recovery_sha,
                "Import plan, basis, diagnostics or inactive recovery pool differs")
        images = [dict(image_id=u, database_id=str(evidence.ids[u]), name=evidence.views[u]["png_path"],
                       width=evidence.views[u]["width"], height=evidence.views[u]["height"],
                       sha256=evidence.views[u]["sha256"]) for u in plan["images"]]
        require(inputs.rows(source, "database_images") == images, "Persisted image manifest differs")
        compat = inputs.json(source, "database_compatibility")
        require(compat == compatibility(basis["environment"]), "Recorded compatibility differs from local probe")
        for g in GROUPS:
            require(schema(inputs.path(source, "database_" + g)) == compat["schema"], "Readback schema differs")
        reports = _readback(inputs, evidence, evidence.layouts(), plan, source)
        result = dict(groups=reports, pilot_subset=None if pilot else "PASS")
        require(inputs.json(source, "database_summary") == result, "Importer summary differs from independent SQL audit")
        run.write_json("database_audit.json", dict(result, basis=basis, diagnostics=plan["diagnostics"],
                       recovery_sha256=evidence.recovery_sha, recovery_activated=0), "database_audit")
        rec.measure("groups", reports)
    return run.attempt, session.state.status(stage)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("pilot", "verify-pilot", "full", "verify-full"))
    parser.add_argument("--root", default=".")
    parser.add_argument("--config", required=True)
    parser.add_argument("--execution-class", required=True, choices=("real", "synthetic"))
    args = parser.parse_args(argv)
    action = verify_database if args.action.startswith("verify-") else run_database
    with Session(args.root, load_config(args.config)) as session:
        attempt, status = action(session, execution_class=args.execution_class, pilot=args.action.endswith("pilot"))
        print(f"Level 10 {args.action}, attempt {attempt}: {status}")
        print(session.state.attempt((PILOT if args.action.endswith("pilot") else FULL) +
              ("_verify" if args.action.startswith("verify-") else ""), attempt)["run_dir"])
    return 0 if status in ("PASSED", "NEEDS_APPROVAL") else 1


if __name__ == "__main__":
    raise SystemExit(main())
