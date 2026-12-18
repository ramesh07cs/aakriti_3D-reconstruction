"""
Aakriti - Image preprocessing utilities.

Performs orientation normalization, aspect-ratio-preserving
resizing, RGB conversion and lossless PNG storage.

Original photographs are never overwritten.
"""

import os
import tempfile
import warnings

from pathlib import Path

from PIL import Image, ImageOps

from .ingestion import calculate_sha256


def calculate_target_size(
    width: int,
    height: int,
    max_long_edge: int,
    allow_upscale: bool = False,
) -> tuple[int, int]:
    """Calculate output dimensions while preserving aspect ratio."""

    if width <= 0 or height <= 0:
        raise ValueError("Invalid original image dimensions.")

    if max_long_edge <= 0:
        raise ValueError("Maximum dimension must be positive.")

    scale = max_long_edge / max(width, height)

    if not allow_upscale:
        scale = min(1.0, scale)

    target_width = max(1, round(width * scale))

    target_height = max(1, round(height * scale))

    return target_width, target_height


def build_resize_transforms(
    original_size: tuple[int, int],
    target_size: tuple[int, int],
) -> dict:
    """Record coordinate transformations for resized images."""

    original_width, original_height = original_size

    target_width, target_height = target_size

    scale_x = target_width / original_width

    scale_y = target_height / original_height

    return {
        "scale_x": scale_x,
        "scale_y": scale_y,

        "corner_coordinate_matrix": [
            [scale_x, 0.0, 0.0],
            [0.0, scale_y, 0.0],
            [0.0, 0.0, 1.0],
        ],

        "pixel_center_index_matrix": [
            [scale_x, 0.0, (scale_x - 1.0) / 2.0],
            [0.0, scale_y, (scale_y - 1.0) / 2.0],
            [0.0, 0.0, 1.0],
        ],

        "inverse_corner_coordinate_matrix": [
            [1.0 / scale_x, 0.0, 0.0],
            [0.0, 1.0 / scale_y, 0.0],
            [0.0, 0.0, 1.0],
        ],
    }


def save_verified_png(
    image: Image.Image,
    destination: Path,
    compress_level: int,
) -> None:
    """Save and verify a PNG without overwriting existing files."""

    destination = Path(destination)

    if destination.suffix.lower() != ".png":
        raise ValueError("Destination must have a PNG extension.")

    if not 0 <= compress_level <= 9:
        raise ValueError("PNG compression level must be 0 to 9.")

    if destination.exists() or destination.is_symlink():
        raise FileExistsError(
            f"Destination already exists: {destination}"
        )

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = None

    try:

        with tempfile.NamedTemporaryFile(
            dir=destination.parent,
            prefix=".aakriti-",
            suffix=".partial",
            delete=False,
        ) as temporary_file:

            temporary_path = Path(temporary_file.name)

            image.save(
                temporary_file,
                format="PNG",
                compress_level=compress_level,
            )

            temporary_file.flush()

            os.fsync(temporary_file.fileno())

        with Image.open(temporary_path) as saved:

            saved.load()

            if saved.format != "PNG":
                raise IOError("Unexpected saved image format.")

            if saved.size != image.size:
                raise IOError("Saved image dimensions changed.")

            if saved.mode != image.mode:
                raise IOError("Saved image color mode changed.")

            if saved.tobytes() != image.tobytes():
                raise IOError("Saved PNG pixel verification failed.")

        if os.name == "nt":

            os.rename(
                temporary_path,
                destination,
            )

        else:

            os.link(
                temporary_path,
                destination,
            )

    finally:

        if temporary_path is not None:

            temporary_path.unlink(
                missing_ok=True
            )


def preprocess_image(
    source: Path,
    destination: Path,
    settings: dict,
) -> dict:
    """Generate one traceable working image."""

    source = Path(source)

    destination = Path(destination)

    if not source.is_file():
        raise FileNotFoundError(source)

    if source.resolve() == destination.resolve():
        raise ValueError(
            "Source and destination must be different."
        )

    if settings["output_format"].upper() != "PNG":
        raise ValueError("This implementation supports PNG output.")

    if not settings["normalize_exif_orientation"]:
        raise ValueError(
            "Orientation normalization must be enabled."
        )

    resampling_name = settings["resampling"].upper()

    try:

        resampling = Image.Resampling[resampling_name]

    except KeyError as exc:

        raise ValueError(
            f"Unknown resampling method: {resampling_name}"
        ) from exc

    source_hash = calculate_sha256(source)

    source_bytes = source.stat().st_size

    result = {}

    with warnings.catch_warnings(record=True) as captured:

        warnings.simplefilter("always")

        with Image.open(source) as image:

            original_width, original_height = image.size

            orientation = image.getexif().get(274)

            if (
                orientation is not None
                and orientation not in range(1, 9)
            ):
                raise ValueError(
                    f"Invalid EXIF orientation: {orientation}"
                )

            # Applies orientation to the in-memory image only.
            ImageOps.exif_transpose(
                image,
                in_place=True,
            )

            oriented_width, oriented_height = image.size

            target_size = calculate_target_size(
                oriented_width,
                oriented_height,
                settings["max_long_edge"],
                settings["allow_upscale"],
            )

            if image.mode == "RGB":

                resized = image.resize(
                    target_size,
                    resample=resampling,
                )

            else:

                with image.convert("RGB") as rgb:

                    resized = rgb.resize(
                        target_size,
                        resample=resampling,
                    )

            try:

                # Do not carry stale EXIF or orientation metadata.
                resized.info.clear()

                save_verified_png(
                    resized,
                    destination,
                    settings["png_compress_level"],
                )

                target_width, target_height = resized.size

            finally:

                resized.close()

        result["warnings"] = [
            {
                "category": warning.category.__name__,
                "message": str(warning.message),
            }
            for warning in captured
        ]

    transforms = build_resize_transforms(
        (oriented_width, oriented_height),
        (target_width, target_height),
    )

    result.update({

        "source_filename": source.name,

        "output_filename": destination.name,

        "source_sha256": source_hash,

        "output_sha256": calculate_sha256(destination),

        "source_bytes": source_bytes,

        "output_bytes": destination.stat().st_size,

        "original_width": original_width,

        "original_height": original_height,

        "original_megapixels": round(
            original_width * original_height / 1_000_000,
            6,
        ),

        "exif_orientation": orientation,

        "orientation_applied": orientation not in (None, 1),

        "oriented_width": oriented_width,

        "oriented_height": oriented_height,

        "processed_width": target_width,

        "processed_height": target_height,

        "processed_megapixels": round(
            target_width * target_height / 1_000_000,
            6,
        ),

        "aspect_ratio_before": (
            oriented_width / oriented_height
        ),

        "aspect_ratio_after": (
            target_width / target_height
        ),

        "resized": (
            (oriented_width, oriented_height)
            != (target_width, target_height)
        ),

        "resampling": resampling_name,

        "output_format": "PNG",

        "output_color_mode": "RGB",

        "coordinate_transform": transforms,

        "transform_reference": (
            "EXIF-oriented image to processed image"
        ),

        "pixel_verification": True,

        "status": "PASS",
    })

    return result