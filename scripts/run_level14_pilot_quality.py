import argparse
import csv
import json
from pathlib import Path
from datetime import datetime

import numpy as np
from PIL import Image

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_colmap_map(path, expected_channels):

    with path.open("rb") as f:
        header = bytearray()

        while header.count(b"&") < 3:
            byte = f.read(1)

            if not byte or len(header) > 100:
                raise ValueError(f"Invalid header: {path}")

            header.extend(byte)

        width, height, channels = map(
            int, header.decode("ascii").strip("&").split("&")
        )

        if width < 1 or height < 1 or channels != expected_channels:
            raise ValueError(f"Invalid dimensions: {path}")

        data = np.fromfile(f, dtype="<f4")

    expected = width * height * channels

    if data.size != expected:
        raise ValueError(
            f"Invalid payload: {path}. "
            f"Expected {expected}, found {data.size}"
        )

    data = data.reshape(
        (width, height, channels), order="F"
    ).transpose(1, 0, 2)

    return data[:, :, 0] if channels == 1 else data


def depth_statistics(depth):

    valid = np.isfinite(depth) & (depth > 0)
    values = depth[valid]

    return {
        "valid_pixels": int(valid.sum()),
        "total_pixels": int(depth.size),
        "valid_pct": float(valid.mean() * 100),
        "median_depth": (
            float(np.median(values)) if values.size else None
        ),
    }


def normal_statistics(normals, depth):

    valid_depth = np.isfinite(depth) & (depth > 0)

    valid_normals = (
        np.isfinite(normals).all(axis=2) & valid_depth
    )

    lengths = np.linalg.norm(
        normals[valid_normals], axis=1
    )

    return {
        "median_length": (
            float(np.median(lengths)) if lengths.size else None
        ),
        "unit_normal_pct": (
            float(
                np.count_nonzero(np.abs(lengths - 1) <= 0.05)
                / valid_depth.sum() * 100
            )
            if valid_depth.any()
            else None
        ),
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--workspace", required=True, type=Path
    )

    parser.add_argument(
        "--output-root", required=True, type=Path
    )

    args = parser.parse_args()

    workspace = args.workspace.resolve()

    depth_dir = workspace / "stereo" / "depth_maps"
    normal_dir = workspace / "stereo" / "normal_maps"

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")

    output = (
        args.output_root /
        f"dense-pilot-quality-{timestamp}"
    )

    output.mkdir(parents=True, exist_ok=False)

    preview_dir = output / "previews"
    preview_dir.mkdir()

    suffix_photo = ".photometric.bin"
    suffix_geo = ".geometric.bin"

    def inventory(directory, suffix):

        return {
            p.relative_to(directory).as_posix()[:-len(suffix)]
            for p in directory.rglob(f"*{suffix}")
            if p.is_file()
        }

    inventories = {
        "photo_depth": inventory(depth_dir, suffix_photo),
        "geo_depth": inventory(depth_dir, suffix_geo),
        "photo_normal": inventory(normal_dir, suffix_photo),
        "geo_normal": inventory(normal_dir, suffix_geo),
    }

    references = inventories["photo_depth"]

    if len(references) != 12:
        raise RuntimeError(
            f"Expected 12 references, found {len(references)}"
        )

    for name, items in inventories.items():

        if items != references:
            raise RuntimeError(
                f"Reference mismatch in {name}"
            )

    rows = []

    print("\n===== PILOT MAP QUALITY AUDIT =====")
    print("Workspace:", workspace)

    for index, name in enumerate(sorted(references), 1):

        photo = read_colmap_map(
            depth_dir / (name + suffix_photo), 1
        )

        geo = read_colmap_map(
            depth_dir / (name + suffix_geo), 1
        )

        normal_photo = read_colmap_map(
            normal_dir / (name + suffix_photo), 3
        )

        normal_geo = read_colmap_map(
            normal_dir / (name + suffix_geo), 3
        )

        if not (
            photo.shape
            == geo.shape
            == normal_photo.shape[:2]
            == normal_geo.shape[:2]
        ):
            raise ValueError(f"Dimension mismatch: {name}")

        if max(photo.shape) > 1024:
            raise ValueError(f"Unexpected map resolution: {name}")

        ps = depth_statistics(photo)
        gs = depth_statistics(geo)

        pns = normal_statistics(normal_photo, photo)
        gns = normal_statistics(normal_geo, geo)

        row = {
            "image": name,
            "width": photo.shape[1],
            "height": photo.shape[0],
            "photometric_valid_pct": ps["valid_pct"],
            "geometric_valid_pct": gs["valid_pct"],
            "geometric_photo_coverage_ratio": (
                gs["valid_pixels"] / ps["valid_pixels"]
                if ps["valid_pixels"] else None
            ),
            "photometric_median_depth": ps["median_depth"],
            "geometric_median_depth": gs["median_depth"],
            "photometric_normal_median_length": (
                pns["median_length"]
            ),
            "geometric_normal_median_length": (
                gns["median_length"]
            ),
            "photometric_unit_normal_pct": (
                pns["unit_normal_pct"]
            ),
            "geometric_unit_normal_pct": (
                gns["unit_normal_pct"]
            ),
            "geometric_empty": gs["valid_pixels"] == 0,
        }

        rows.append(row)

        valid_photo = np.isfinite(photo) & (photo > 0)
        valid_geo = np.isfinite(geo) & (geo > 0)

        values = np.concatenate([
            photo[valid_photo],
            geo[valid_geo],
        ])

        if values.size:
            vmin, vmax = np.percentile(values, [2, 98])

            if vmax <= vmin:
                vmax = vmin + 1e-6
        else:
            vmin, vmax = 0, 1

        image_path = workspace / "images" / name

        with Image.open(image_path) as img:
            image = img.convert("RGB")

        normals_rgb = (
            np.clip(normal_geo, -1, 1) + 1
        ) / 2

        valid_normal = (
            valid_geo
            & np.isfinite(normal_geo).all(axis=2)
        )

        normals_rgb[~valid_normal] = 0

        fig, axes = plt.subplots(
            1, 4, figsize=(16, 5)
        )

        axes[0].imshow(image)
        axes[0].set_title("Undistorted image")

        cmap = plt.get_cmap("turbo").copy()
        cmap.set_bad("black")

        axes[1].imshow(
            np.ma.masked_where(~valid_photo, photo),
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
        )

        axes[1].set_title(
            f"Photometric: {ps['valid_pct']:.1f}%"
        )

        axes[2].imshow(
            np.ma.masked_where(~valid_geo, geo),
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
        )

        axes[2].set_title(
            f"Geometric: {gs['valid_pct']:.1f}%"
        )

        axes[3].imshow(normals_rgb)
        axes[3].set_title("Geometric normals")

        for ax in axes:
            ax.axis("off")

        fig.suptitle(name)
        fig.tight_layout()

        fig.savefig(
            preview_dir / f"{index:02d}_comparison.png",
            dpi=140,
            bbox_inches="tight",
        )

        plt.close(fig)

        print(
            f"[{index:02d}/12] "
            f"Photo: {ps['valid_pct']:.2f}% | "
            f"Geo: {gs['valid_pct']:.2f}%"
        )

    csv_path = output / "pilot_map_quality.csv"

    with csv_path.open(
        "w", newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)

    photo_values = [
        r["photometric_valid_pct"] for r in rows
    ]

    geo_values = [
        r["geometric_valid_pct"] for r in rows
    ]

    empty_geo = sum(
        r["geometric_empty"] for r in rows
    )

    summary = {
        "workspace": str(workspace),
        "reference_images": len(rows),
        "decoded_maps": len(rows) * 4,
        "mean_photometric_valid_pct": float(
            np.mean(photo_values)
        ),
        "mean_geometric_valid_pct": float(
            np.mean(geo_values)
        ),
        "median_geometric_valid_pct": float(
            np.median(geo_values)
        ),
        "min_geometric_valid_pct": float(
            np.min(geo_values)
        ),
        "max_geometric_valid_pct": float(
            np.max(geo_values)
        ),
        "empty_geometric_maps": empty_geo,
        "technical_integrity": "PASS",
        "quality_status": (
            "REVIEW_EMPTY_MAPS"
            if empty_geo
            else "PENDING_VISUAL_REVIEW"
        ),
    }

    (output / "quality_summary.json").write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8",
    )

    print("\n===== PILOT QUALITY SUMMARY =====")

    print(json.dumps(summary, indent=4))

    print("\n===== OUTPUT =====")
    print(output)

    print("\n===== PILOT MAP AUDIT COMPLETED =====")


if __name__ == "__main__":
    main()
