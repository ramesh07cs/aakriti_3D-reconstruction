# Buddha dataset review | 18 December 2026

Buddha session S01 contains 96 JPEGs (35 bottom, 33 mid, 28 top). All decoded and passed hash checks. All 96 working PNGs remain eligible for masking. The local catalog check covered 192 files, 96 quality records, 4,560 unordered pairs, seven runs and 16 source records. SQLite integrity passed with zero foreign key violations.

- Catalog path: `data/metadata/catalog-20261218-111125-674518/aakriti.sqlite`
- SHA-256: `bbe8447b96e3ddd30bf3e1b8d674185103e42080a9ec5edf24b92f3e0eb8a955`

## Implementation map

| src/aakriti | scripts | Purpose |
|---|---|---|
| image_metadata.py | inspect_metadata.py | Record dimensions, orientation and missing camera fields. |
| ingestion.py | ingest_dataset.py | Copy originals by ring and verify each copy by hash. |
| image_integrity.py | verify_dataset.py | Decode JPEGs and distinguish warnings from failures. |
| Visual review | generate_contact_sheets.py | Inspect order, framing and overlap using preview IDs. |
| preprocessing.py | preprocess_dataset.py | Save PNGs and record the coordinate transforms. |
| image_quality.py | assess_quality.py | Measure global sharpness, exposure and contrast. |
| similarity.py | review_pairs.py | Compare 256-bit image hashes across all rings. |
| catalog.py | build_catalog.py | Link images, transforms, scores and source reports. |

## Capture and calibration

The plan assumed 24 views per ring. The actual counts differ and the starting angles vary. All 68 bottom and mid images measure 9000 x 12000 pixels. Top dimensions vary and cropping is possible. All orientation tags read 1. No camera model, focal length or capture time was available. Keep calibration grouping open.

## Preservation and resizing

All 96 JPEGs decoded. The 68 large-image warnings correspond to the 108 MP files. The pipeline capped the long edge at 2048 pixels using Lanczos, reduced 89 images and kept seven at native size. Store masks at each working PNG’s exact dimensions.

## Quality and overlap

A sharpness cutoff of 100 would discard 49 of 96 views. Global scores include the backdrop and highlights, so retain every view and reassess the statue after masking. The closest hash pair was MID-013 and MID-014 at 19 differing bits. Geometric overlap still needs verification.

## Reproducibility

The builder fixes six run IDs and selects the latest compatible similarity run. Pin all seven before repeating this experiment. Counts are specific to this session. Keep this catalog separate from the COLMAP database.

## Source runs under data/reports

- ingestion-20261218-084900-194214
- integrity-20261218-090319-118708
- metadata-20261217-205012-964416
- preprocessing-20261218-100156-108340
- quality-20261218-103946-358191
- visual-20261218-090851-093212
- similarity-20261218-105757-771932

## Validation boundary

Compilation passed. The local database and report checks do not establish camera poses, mask quality or reconstruction success. No raw images, generated outputs or databases belong in the Git checkpoint.
