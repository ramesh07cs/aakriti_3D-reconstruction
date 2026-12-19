# Pipeline Phase 1A — Buddha Baseline Protection (checkpoint)

Date: 2026-12-20. Scope: baseline protection only. No existing implementation file, config, dataset or experimental output was modified; no experiment was run; nothing was committed, tagged or pushed.

## Files created
| Path | Purpose |
|---|---|
| `baseline_protection/scripts/generate_baseline_manifest.py` | Streaming SHA-256 manifest generator (stdlib only, 8 MiB chunks, deterministic walk, symlinks skipped) |
| `baseline_protection/scripts/verify_baseline_manifest.py` | Independent verifier (does not import the generator): re-hashes every listed file, checks manifest files against `summary.json`, reports missing / modified / size-changed / newly added files |
| `baseline_protection/manifests/buddha-baseline-20261220-023303/` | Manifest output (below) |
| `docs/PIPELINE_PHASE_1A.md` | This report |
Excluded from the protected inventory: `.git`, `.venv`, `__pycache__`, and the whole `baseline_protection/` directory (so the manifest never hashes itself or its tooling). Both scripts must be run with the project `.venv` Python (`-I`, stdlib only).

## Manifest location and contents
`baseline_protection/manifests/buddha-baseline-20261220-023303/`
- `manifest.csv` — `sha256,size_bytes,relative_path` for every protected file
- `summary.json` — counts, sizes per top-level group, git HEAD, hashes of the manifest files and of the generator
- `git_state.txt` — HEAD, branch, last 5 commits, `git status --porcelain` and ignored status
- `tracked_inventory.txt` — `git ls-files` (170 tracked files)
- `verification-20261220-023748.json` — verification report

## Git record
- HEAD `1a184a10ee41016cac6c9d199b1a1d5f7f83a224` (branch `main`, "Complete Level 16 mesh generation and quality-guided optimization").
- Tracked files: 170. **No tracked file is modified** (`git status` shows no `M` entries).
- Untracked at baseline time: `baseline_protection/`, `defense/`, `docs/PIPELINE_GENERALIZATION_AUDIT.md`, `project_audit.md`. `docs/PIPELINE_PHASE_1A.md` is added after verification.

## Protected inventory
Total: **8,941 files, 6,306,284,556 bytes (≈ 5.87 GiB).**
| Group | Files | Bytes |
|---|---:|---:|
| `runs/` | 8,407 | 4,780,737,768 |
| `data/` | 222 | 923,407,876 |
| `weights/` | 2 | 551,040,024 |
| `defense/` | 119 | 49,517,249 |
| `scripts/` | 82 | 1,074,489 |
| `src/` | 18 | 102,712 |
| `reference/` | 18 | 109,202 |
| `docs/` | 59 | 227,643 |
| `configs/` | 4 | 7,198 |
| root files | 10 | 60,395 |
Counts include untracked and Git-ignored files (e.g. `scripts/` also holds untracked leftovers).

## Verification
- Generation: 2 min 41 s. Verification: **PASS** — 8,941 of 8,941 files re-hashed; missing 0; modified 0; size changes 0; added 0; manifest files intact.
- Source, configuration, dataset and run artifacts are therefore unchanged since the manifest was created, and the manifest was generated from an untouched tree (the Git state above shows no tracked modifications).
- Limitation: the baseline protects against *detected* change after 2026-12-20 02:33; it cannot show that files were unchanged before it was taken beyond the Git state and the documented hashes. Hashes are not signatures; store a copy of `summary.json` and `manifest.csv` outside the project.

## Remaining tasks (Phase 1B)
1. Copy `manifest.csv` and `summary.json` to an external backup; optionally commit the two scripts and tag the code commit **(manual, user decision)**.
2. Re-run the verifier before and after every later phase (`verify_baseline_manifest.py <manifest dir>`); expect only new files, never modified or missing ones.
3. Add a protected-path guard for the future runner (refuse writes to legacy Buddha `runs/`, `data/`, `defense/`, `project_audit.md`).
4. Foundation package: shared helpers (SHA-256, `require`, state store), object/session config, `--check-pins` literal audit.
5. Decide the open items from the audit: namespace/versioning policy, derivation rule for per-object constants, photographs and capture structure of the four new objects.
