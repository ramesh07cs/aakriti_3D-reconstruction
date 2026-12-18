# Level 9 - Implementation Handoff

## Current state

Levels 0 through 8 have passed technical verification.

Defense: 21 December 2026.
Prioritize one successful Buddha reconstruction.

Do not repeat completed modules.

## Objective

Implement an interpretable rule-based
confidence-guided hybrid selector.

Postpone learned selector training until sufficient
reliable labelled data is available.

## Required sources

- STATUS.md
- docs/LEVEL_7.md
- docs/LEVEL_7_RUN.md
- docs/LEVEL_8.md
- docs/LEVEL_8_RUN.md
- Latest Level 8 source ZIP
- Mid-term report
- Final project specification

Inspect actual implementation and output schemas.

## Pinned inputs

Input verification:
runs/pair-quality-inputs-20261218-194148-051903

Pilot:
runs/pair-quality-pilot-20261218-195535-736736

Full extraction:
runs/pair-quality-full-20261218-195809-989940

Independent audit:
runs/pair-quality-audit-20261218-200827-198321

Geometry:
runs/geometry-full-20261218-190218-811376

Matching:
runs/matching-full-20261218-181657-630627

## Input contract

- 96 images
- 934 candidate pairs
- 3626 preserved recovery pairs
- 1868 branch records
- 215 fields per branch
- 934 paired records
- 410 fields per paired record

Read branch_features.json, paired_features.json,
feature_schema.json and summary.json.

Verify all pinned hashes before processing.

## Selector requirements

Consider the project-defined candidate strategies:

- SIFT
- Learned
- Union
- Intersection
- Reject

Use deterministic, configurable quality rules.

Evaluate correspondence support, inlier ratio,
geometric residuals, spatial coverage, concentration,
boundary risk and degeneracy diagnostics.

Do not compare raw SIFT and LightGlue confidence
scores as equivalent probabilities.

Do not use unavailable camera-pose measurements.

Handle missing values explicitly.

Preserve rejection reasons and original archives.

## Critical integration constraint

SIFT and SuperPoint have different keypoint index
spaces and different feature locations.

Never concatenate or intersect their match indices
directly.

Union and intersection require explicit coordinate
association, deduplication, conflict resolution,
geometric reverification and consistent feature
identities across all image pairs.

Design these operations with Level 10 COLMAP
database integration in mind.

If full fusion is deferred for the defense prototype,
document the reduced strategy scope explicitly.

## Experimental methodology

Keep SIFT-only, learned-only and hybrid outputs separate.

Use identical candidate pairs and comparable
geometric acceptance rules where applicable.

Report selected strategy counts, support statistics,
rejection reasons, connected components, isolated
images and cross-ring connectivity.

Graph connectivity alone does not establish
successful camera registration.

The previous 15-inlier threshold was exploratory,
not a validated final acceptance rule.

Do not force SIFT selections merely to demonstrate
that the system is hybrid.

## Suggested checkpoints

9.1 Input verification and feature distribution analysis
9.2 Rule design and deterministic synthetic tests
9.3 Diagnostic pilot
9.4 Full selection and graph assessment
9.5 Independent verification and documentation

## Expected outputs

- Versioned selector configuration
- Per-pair strategy decisions and reasons
- Selected correspondence archives
- Baseline and hybrid graph statistics
- Source provenance and run summary
- Independent checkpoint audit
- Level 10 handoff

## Pending limitations

- Visual mask approval
- Visual match overlay approval
- No ground-truth correspondence labels
- No verified camera poses
- No reconstruction accuracy measurements
- ML selector training postponed
