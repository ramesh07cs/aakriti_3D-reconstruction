# Pipeline Phase 1B — Shared Pipeline Infrastructure (checkpoint)

Date: 2026-12-20. Scope: reusable, object/session-aware infrastructure only. The frozen Buddha implementation (`src/aakriti/`, `scripts/`, `configs/*.json`, `config.json`, `STATUS.md`, `data/`, `runs/`, `defense/`, `project_audit.md`) was not modified. No reconstruction experiment was run, no dependency installed, nothing committed, tagged or pushed. Levels 1–16 are not generalized yet and there is no pipeline orchestrator yet.

## Files created
| Path | Purpose |
|---|---|
| `src/aakriti_pipeline/__init__.py` | Package marker/version |
| `src/aakriti_pipeline/errors.py` | Exception hierarchy (`PipelineError` → `ConfigError`, `PathSafetyError`/`ProtectedPathError`, `IntegrityError`/`CrossObjectError`, `UpstreamError`, `StateError`/`TransitionError`/`ApprovalError`, `LockError`) |
| `src/aakriti_pipeline/fileio.py` | Streaming SHA-256, canonical-JSON hash, atomic JSON write (temp + fsync + `os.replace`), write-once JSON/CSV writers, JSON/CSV readers |
| `src/aakriti_pipeline/config.py` | Strict object/session configuration parsing, identifier validation, config hash |
| `src/aakriti_pipeline/paths.py` | `PathGuard`: root-relative resolution, traversal/unsafe-name/symlink/junction rejection, namespace creation, write guard incl. baseline-manifest protection |
| `src/aakriti_pipeline/locking.py` | Per-object/session lock file, stale-lock detection (dead pid, same host) without signalling processes |
| `src/aakriti_pipeline/events.py` | Append-only JSON-lines event log |
| `src/aakriti_pipeline/artifacts.py` | Artifact records, ownership (object/session) and hash verification |
| `src/aakriti_pipeline/state.py` | `pipeline_state.json` store: attempts, transition table, approval records |
| `src/aakriti_pipeline/session.py` | `Session` / `StageRun`: lock + namespace + attempts + upstream verification + approvals + interrupted-run recovery |
| `src/aakriti_pipeline/baseline.py` | Separate baseline verifier (authorized vs unauthorized additions) and additions-inventory builder; CLI |
| `configs/pipeline/object_config.example.json` | Template configuration (no real dataset; all counts null) |
| `tests/aakriti_pipeline/_fixtures.py`, `test_config.py`, `test_paths.py`, `test_session.py`, `test_locking.py`, `test_fileio.py`, `test_baseline.py` | Tests on temporary synthetic projects |
| `baseline_protection/authorized_additions/phase1b-*.json` (pre-doc, final, final-r2, final-r3) | Explicit hashed inventories of every file added after the frozen manifest |
| `baseline_protection/reports/baseline-verification-*.json` | Verification reports |
| `docs/PIPELINE_PHASE_1B.md` | This document |

The Phase 1A scripts and the frozen manifest `baseline_protection/manifests/buddha-baseline-20261220-023303/` are unchanged.

## Architecture and directory structure
```
runs/<object>/<session>/
    pipeline_state.json          # atomic, lock-protected
    events.jsonl                 # append-only structured log
    session.lock                 # present only while a Session is open
    <stage>-<YYYYMMDD-HHMMSS-ffffff>/   # one directory per attempt, write-once
data/objects/<object>/<session>/        # object/session-specific processed data
```
Legacy Buddha output stays flat under `runs/<stage>-<timestamp>/` and `data/{raw,processed,...}`. Identifiers are lowercase `[a-z0-9][a-z0-9_-]{0,47}`, not Windows device names and not timestamp-like, so a new namespace can never coincide with a legacy directory and case-variants cannot collide.

Layers: `fileio` → `config`/`artifacts`/`events`/`locking` → `paths` (needs `baseline`) → `state` → `session`. Typical use is `Session` only.

Write protection (`PathGuard.check_write`, wrapped by `Session.check_write`): a write is allowed only if it (1) has no `..`, unsafe characters, trailing dot/space or reserved device name, (2) stays inside the project root with no symlink/junction/reparse point on the path and with `realpath` still inside the root, (3) is not a file listed in the frozen manifest (case-insensitive), (4) is inside `runs/<object>/<session>/` or `data/objects/<object>/<session>/` of the *current* object/session, (5) does not overwrite an existing file (unless explicitly asked), and, for `runs/`, (6) lies in a run directory whose attempt is currently `RUNNING` (finished attempts are sealed) and is not an infrastructure file.

## Configuration schema (`config_version` "1")
| Key | Type | Notes |
|---|---|---|
| `config_version` | `"1"` | required |
| `object`, `session` | identifier | required |
| `display_name` | string | default = object |
| `raw_inputs` | list of project-relative paths | required, no absolute paths, no `..` |
| `image_extensions` | list like `".jpg"` | default jpg/jpeg/png |
| `rings` | list of `{name, order, expected_images?, min_images?}` | required, ≥1, unique names and orders, counts null or ≥0 (never hardcoded) |
| `capture_order` | `ring_then_angle` \| `angle_then_ring` | default `ring_then_angle` |
| `rotation_step_deg` | null or number in (0,180] | |
| `tools` | name → path string or null | existence not checked at load time |
| `approval_stages` | list of stage ids | stages that stop at `NEEDS_APPROVAL` |
| `protected_manifest` | project-relative dir or null | frozen baseline used by the write guard |
Unknown keys are rejected. `PipelineConfig.sha256` hashes the canonical form; it is recorded on every attempt. Stage ids: `[a-z][a-z0-9_]{0,47}`.

## Pipeline state schema (`schema_version` 1)
```
{schema_version, object, session, created_at, updated_at,
 stages: { <stage>: { attempts: [ {
     attempt (1..n), stage, object, session,
     status: PENDING|RUNNING|PASSED|FAILED|NEEDS_APPROVAL|SUPERSEDED,
     run_dir, started_at, ended_at,
     script: {path, sha256}, config_sha256,
     inputs:  [artifact records: kind artifact|external, path, sha256, size_bytes, object, session, stage, attempt, role, from_stage],
     outputs: [artifact records],
     failure: null | {type, message, detail},
     approval: null | {decision approved|rejected, by, note, at, outputs_sha256},
     superseded: null | {at, reason},
     history: [{status, at}] } ] } } }
```
A stage with no attempts is `PENDING`. Transitions: `PENDING→RUNNING`; `RUNNING→PASSED|FAILED|NEEDS_APPROVAL`; `NEEDS_APPROVAL→PASSED|FAILED|SUPERSEDED`; `PASSED|FAILED→SUPERSEDED`; `SUPERSEDED` is terminal. Attempts are only appended; earlier attempts and their directories are never altered. A new attempt is allowed only after `FAILED` or `SUPERSEDED`; `RUNNING`, `PASSED` and `NEEDS_APPROVAL` block it (duplicate-run prevention). Stages listed in `approval_stages` cannot reach `PASSED` from `RUNNING`; only `Session.approve()` with a named human, a non-empty note, and still-matching output hashes moves them on. Automated identities (`auto`, `system`, `pipeline`, …) are refused. Downstream stages accept an upstream only if its latest attempt is `PASSED`.

## Example usage
```python
from aakriti_pipeline.config import load_config
from aakriti_pipeline.session import Session

cfg = load_config("configs/pipeline/<your_object>.json")      # copy of the example template
with Session(".", cfg) as s:                                   # lock + namespace + interrupted-run recovery
    with s.start_stage("l01_ingest", script="scripts/<stage_script>.py",
                       external_inputs=["data/raw/<Object>/img_001.jpg"]) as run:
        run.write_json("summary.json", {"images": 96})          # write-once, hashed, registered
        run.succeed()                                           # PASSED, or NEEDS_APPROVAL if configured
with Session(".", cfg) as s:
    s.start_stage("l03_pairs", script="scripts/<other>.py", upstream=["l01_ingest"])  # verifies upstream hashes
    # human decision, recorded explicitly:
    # s.approve("l02_masks", 1, approver="<name>", note="what was reviewed")
```
Baseline: `python -m aakriti_pipeline.baseline verify <manifest_dir> --inventory <inv.json> --report-dir baseline_protection/reports`; `... inventory <manifest_dir> --out <inv.json>` records additions.

## Tests
Command (from the project root; stdlib `unittest`, pytest is not installed):
```
PYTHONPATH="src;tests/aakriti_pipeline" .venv/Scripts/python.exe -B -m unittest discover -s tests/aakriti_pipeline -v
```
Result: **Ran 72 tests — 71 passed, 0 failed, 1 skipped** (`test_symlink_rejected`: this Windows account may not create symlinks; the junction test, which exercises the same reparse-point rule, ran and passed). Coverage: valid/invalid configurations; traversal, absolute, unsafe and reserved names; protected-file write rejection (incl. case variants and legacy runs); object/session isolation; cross-object artifacts and state; missing upstream (never run, deleted file, superseded); hash mismatch; atomic persistence (injected `os.replace` failure, corrupt state); invalid transitions; failed and interrupted execution; duplicate-run prevention; lock acquire/release/stale/foreign; preservation of previous attempts; explicit approval enforcement; baseline classification of missing/modified/added files.

## Baseline integrity verification
Frozen manifest `baseline_protection/manifests/buddha-baseline-20261220-023303/` (not modified). Verification with the new verifier and `phase1b-pre-doc.json` (all Phase 1B files except this document):
- Status **PASS**: 8,941 recorded / 8,941 expected / 8,941 re-hashed; missing 0; modified 0; size changes 0; manifest-file problems 0.
- Authorized additions 20 (incl. `docs/PIPELINE_PHASE_1A.md`); unauthorized additions 0.
- Report: `baseline_protection/reports/baseline-verification-20261220-031412-007735.json`.
**Incident — protected file `project_audit.md` was deleted by the project owner.** After the PASS above, runs at 03:16 and 03:18 reported 1 missing file (`project_audit.md`, 20,277 bytes, manifest sha256 `a28c26c4…2b4e`; reports `baseline-verification-20261220-031610-888889.json` and `…031809-730947.json`, both FAIL). The user then stated in the session that they deleted it intentionally because a similar file already exists (`defense/PROJECT_AUDIT.md`, a different file). The frozen manifest is not edited; instead the final inventory `phase1b-final-r3.json` records an explicit `authorized_deletions` entry (path, manifest hash, size, reason, authorizer). The verifier accepts a missing protected file only if such an entry matches the manifest hash exactly; any other missing file still fails. The deleted content is not recoverable from Git (the file was untracked) and the manifest hash is the only remaining record. Earlier inventories (`phase1b-pre-doc.json`, `phase1b-final.json`, `phase1b-final-r2.json`) are kept as history.

## Architectural decisions and limitations
- **Lowercase identifiers** (`pot`, `s01`) make case-insensitive filesystems safe; the human-readable name goes in `display_name`. Buddha's legacy layout is never reused; a future Buddha regression would use `runs/buddha/<session>/` (needs user approval per the audit).
- **Positive allow-list for writes** (current namespace only) plus the manifest check; the manifest check matters mainly for the legacy `runs/`/`data/` trees, which the allow-list already excludes.
- **Guard scope.** The guard validates writes requested through `Session`/`StageRun`; arbitrary code (subprocess, COLMAP, numpy) can still write anywhere. Detection of such writes is the job of the baseline verifier, run before and after each phase.
- **Locking** is a lock file with dead-pid detection on the same host only; two processes racing to break the same stale lock could both succeed (the window is tiny and a lock file is never broken across hosts). Network/synced drives are not supported.
- **Interrupted detection** assumes whoever holds the lock owns every `RUNNING` attempt; on open, dead `RUNNING` attempts become `FAILED(Interrupted)`.
- **Supersession is not propagated**: superseding an upstream blocks new downstream starts but does not mark already-passed downstream attempts; the runner (Phase 6) must do that.
- **Tools** paths are validated as strings only; version/availability checks belong to later preflight.
- Hashes detect change; they are not signatures. Back up `manifest.csv`/`summary.json` and the inventories externally.
- Symlink creation test skipped in this environment (see Tests).
- No research methodology was changed; no decision was taken that needs approval.

## Remaining Phase 2 requirements
1. Decide the open audit items: namespace/versioning policy confirmation, derivation rule for per-object absolute constants, photographs and capture structure (ring names, counts, order) for Karuwa, Pot, Cup, Shivlinga; create their config files then.
2. Generalize Levels 1–3 (catalog, ingestion/preprocessing, masks, candidate pairs, ring model with Buddha-identical defaults) as stage code under `src/aakriti_pipeline/` that uses `Session`; counts derived from manifests, never literals.
3. Define each stage's input/output artifact contract and `approval_stages` (e.g. mask review) and a `--check-pins` literal audit.
4. Re-run the baseline verifier before and after Phase 2.
