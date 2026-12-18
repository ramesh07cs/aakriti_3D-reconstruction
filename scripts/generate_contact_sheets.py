"""
Aakriti - Dataset visual inspection.

Generates labeled contact sheets from photographs
that passed dataset integrity verification.

Original photographs are never modified.
"""

import argparse
import csv
import json
import math
import warnings

from datetime import datetime
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps
from tqdm import tqdm


# --------------------------------------------------
# 1. Project location
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------
# 2. Contact sheet settings
# --------------------------------------------------

COLUMNS = 5

PREVIEW_WIDTH = 320
PREVIEW_HEIGHT = 400

PADDING = 12
LABEL_HEIGHT = 76
HEADER_HEIGHT = 100

BACKGROUND_COLOR = (25, 29, 36)
CARD_COLOR = (42, 48, 58)
TEXT_COLOR = (240, 243, 248)
SECONDARY_COLOR = (186, 196, 210)
ACCENT_COLOR = (93, 210, 173)


# --------------------------------------------------
# 3. Font loading
# --------------------------------------------------

def load_font(size: int, bold: bool = False):

    candidates = (
        ["arialbd.ttf", "DejaVuSans-Bold.ttf"]
        if bold
        else ["arial.ttf", "DejaVuSans.ttf"]
    )

    for font_name in candidates:

        try:
            return ImageFont.truetype(
                font_name,
                size=size,
            )

        except OSError:
            continue

    return ImageFont.load_default(size=size)


# --------------------------------------------------
# 4. Read verified photographs
# --------------------------------------------------

def load_verified_records(
    integrity_csv: Path,
    object_name: str,
) -> list[dict]:

    with integrity_csv.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        records = list(csv.DictReader(file))

    selected = [
        record
        for record in records
        if record["object"] == object_name
    ]

    if not selected:
        raise ValueError(
            "No photographs found for the selected object."
        )

    for record in selected:

        if record["integrity_pass"].lower() != "true":

            raise ValueError(
                f"Unverified photograph: "
                f"{record['filename']}"
            )

    paths = [
        record["relative_path"].casefold()
        for record in selected
    ]

    if len(paths) != len(set(paths)):
        raise ValueError(
            "Duplicate relative paths in integrity report."
        )

    return selected


# --------------------------------------------------
# 5. Generate an individual preview
# --------------------------------------------------

def create_preview(
    image_path: Path,
) -> Image.Image:

    with warnings.catch_warnings(record=True) as captured:

        warnings.simplefilter("always")

        with Image.open(image_path) as image:

            # Request reduced JPEG decoding when supported.
            image.draft(
                "RGB",
                (PREVIEW_WIDTH, PREVIEW_HEIGHT),
            )

            # Apply EXIF orientation to the preview.
            oriented = ImageOps.exif_transpose(image)

            try:

                oriented.thumbnail(
                    (PREVIEW_WIDTH, PREVIEW_HEIGHT),
                    Image.Resampling.LANCZOS,
                )

                preview = oriented.convert("RGB")

            finally:

                oriented.close()

        for warning in captured:

            if not issubclass(
                warning.category,
                Image.DecompressionBombWarning,
            ):

                print(
                    f"Warning for {image_path.name}: "
                    f"{warning.message}"
                )

    return preview


# --------------------------------------------------
# 6. Generate one ring contact sheet
# --------------------------------------------------

def create_contact_sheet(
    records: list[dict],
    ring: str,
    object_name: str,
    output_dir: Path,
    raw_root: Path,
) -> list[dict]:

    records = sorted(
        records,
        key=lambda row: row["filename"],
    )

    rows = math.ceil(
        len(records) / COLUMNS
    )

    card_width = PREVIEW_WIDTH + 2 * PADDING

    card_height = (
        PREVIEW_HEIGHT
        + LABEL_HEIGHT
        + 2 * PADDING
    )

    sheet_width = (
        COLUMNS * card_width
        + (COLUMNS + 1) * PADDING
    )

    sheet_height = (
        HEADER_HEIGHT
        + rows * card_height
        + (rows + 1) * PADDING
    )

    sheet = Image.new(
        "RGB",
        (sheet_width, sheet_height),
        BACKGROUND_COLOR,
    )

    draw = ImageDraw.Draw(sheet)

    title_font = load_font(32, bold=True)

    subtitle_font = load_font(20)

    number_font = load_font(21, bold=True)

    filename_font = load_font(18)

    resolution_font = load_font(16)

    draw.text(
        (20, 14),
        f"AAKRITI  |  {object_name}  |  {ring.upper()}",
        font=title_font,
        fill=TEXT_COLOR,
    )

    draw.text(
        (20, 58),
        f"{len(records)} photographs"
        "  |  Filename order"
        "  |  Visual inspection only",
        font=subtitle_font,
        fill=SECONDARY_COLOR,
    )

    index_records = []

    for index, record in enumerate(
        tqdm(
            records,
            desc=f"Generating {ring} previews",
            unit="image",
        ),
        start=1,
    ):

        image_path = (
            ROOT / record["relative_path"]
        ).resolve()

        if not image_path.is_relative_to(raw_root):

            raise ValueError(
                f"Photograph outside raw dataset: {image_path}"
            )

        if not image_path.is_file():

            raise FileNotFoundError(image_path)

        row_index = (index - 1) // COLUMNS

        column_index = (index - 1) % COLUMNS

        x = (
            PADDING
            + column_index * (card_width + PADDING)
        )

        y = (
            HEADER_HEIGHT
            + PADDING
            + row_index * (card_height + PADDING)
        )

        draw.rounded_rectangle(
            (
                x,
                y,
                x + card_width,
                y + card_height,
            ),
            radius=8,
            fill=CARD_COLOR,
        )

        preview = create_preview(image_path)

        try:

            preview_x = (
                x + (card_width - preview.width) // 2
            )

            preview_y = (
                y
                + PADDING
                + (PREVIEW_HEIGHT - preview.height) // 2
            )

            sheet.paste(
                preview,
                (preview_x, preview_y),
            )

        finally:

            preview.close()

        label_y = (
            y + PADDING + PREVIEW_HEIGHT + 6
        )

        preview_id = (
            f"{ring.upper()}-{index:03d}"
        )

        draw.text(
            (x + PADDING, label_y),
            preview_id,
            font=number_font,
            fill=ACCENT_COLOR,
        )

        draw.text(
            (x + PADDING, label_y + 25),
            record["filename"],
            font=filename_font,
            fill=TEXT_COLOR,
        )

        draw.text(
            (x + PADDING, label_y + 47),
            f"{record['width']} x {record['height']}",
            font=resolution_font,
            fill=SECONDARY_COLOR,
        )

        index_records.append({

            "preview_id": preview_id,

            "object": object_name,

            "ring": ring,

            "filename_order": index,

            "filename": record["filename"],

            "relative_path": record["relative_path"],

            "original_width": record["width"],

            "original_height": record["height"],

            "sha256": record["actual_sha256"],
        })

    output_path = (
        output_dir
        / f"{object_name.lower()}_{ring}.jpg"
    )

    try:

        sheet.save(
            output_path,
            format="JPEG",
            quality=92,
            subsampling=0,
            optimize=True,
        )

    finally:

        sheet.close()

    print(f"Saved: {output_path}")

    return index_records


# --------------------------------------------------
# 7. Main execution
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Generate dataset contact sheets."
    )

    parser.add_argument(
        "--integrity",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--object",
        dest="object_name",
        required=True,
    )

    args = parser.parse_args()

    config = json.loads(
        (ROOT / "config.json").read_text(
            encoding="utf-8-sig"
        )
    )

    if args.object_name not in config["objects"]:

        raise SystemExit(
            "Object is not listed in config.json."
        )

    raw_root = (
        ROOT / config["raw_folder"]
    ).resolve()

    report_root = (
        ROOT / config["report_folder"]
    ).resolve()

    if (
        not report_root.is_relative_to(ROOT)
        or report_root.is_relative_to(raw_root)
    ):

        raise SystemExit(
            "Invalid report directory."
        )

    integrity_csv = args.integrity.resolve()

    integrity_summary = json.loads(
        (
            integrity_csv.parent
            / "integrity_summary.json"
        ).read_text(encoding="utf-8-sig")
    )

    if integrity_summary["overall_status"] != "PASS":

        raise SystemExit(
            "Integrity report requires review."
        )

    records = load_verified_records(
        integrity_csv,
        args.object_name,
    )

    if len(records) != integrity_summary["total_images"]:

        raise SystemExit(
            "Selected record count does not match "
            "the single-object integrity report."
        )

    valid_rings = set(config["rings"])

    observed_rings = {
        record["ring"]
        for record in records
    }

    if not observed_rings.issubset(valid_rings):

        raise SystemExit(
            "Unexpected ring found in dataset."
        )

    run_id = datetime.now().strftime(
        "visual-%Y%m%d-%H%M%S-%f"
    )

    output_dir = report_root / run_id

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    print("\n===== VISUAL DATASET INSPECTION =====")

    print("Object:", args.object_name)

    print("Total photographs:", len(records))

    print("Ordering: Filename ascending")

    print("Output:", output_dir)

    all_index_records = []

    ring_counts = {}

    for ring in config["rings"]:

        ring_records = [
            record
            for record in records
            if record["ring"] == ring
        ]

        if not ring_records:
            continue

        ring_counts[ring] = len(ring_records)

        index_records = create_contact_sheet(
            records=ring_records,
            ring=ring,
            object_name=args.object_name,
            output_dir=output_dir,
            raw_root=raw_root,
        )

        all_index_records.extend(index_records)

    index_path = output_dir / "preview_index.csv"

    with index_path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(
                all_index_records[0].keys()
            ),
        )

        writer.writeheader()

        writer.writerows(all_index_records)

    summary = {

        "run_id": run_id,

        "integrity_run_id":
            integrity_summary["run_id"],

        "object": args.object_name,

        "total_previews": len(all_index_records),

        "ring_counts": ring_counts,

        "preview_width": PREVIEW_WIDTH,

        "preview_height": PREVIEW_HEIGHT,

        "columns": COLUMNS,

        "ordering": "filename_ascending",

        "capture_order_verified": False,

        "purpose": "Visual inspection only",
    }

    summary_path = (
        output_dir / "visual_summary.json"
    )

    summary_path.write_text(
        json.dumps(
            summary,
            indent=4,
        ),
        encoding="utf-8",
    )

    print("\n===== VISUAL SUMMARY =====")

    print(json.dumps(summary, indent=4))

    print("\nPreview index:", index_path)

    print("\n===== CONTACT SHEETS COMPLETE =====")


if __name__ == "__main__":
    main()