"""
Aakriti - Image metadata extraction.

Reads image properties and selected EXIF information
without modifying the original photograph.
"""

from pathlib import Path

from PIL import Image, ExifTags


def convert_to_float(value):
    """Convert an EXIF numerical value to a float when possible."""

    if value is None:
        return None

    try:
        return float(value)

    except (TypeError, ValueError, ZeroDivisionError, OverflowError):
        return None


def clean_text(value):
    """Convert EXIF text into a clean string."""

    if value is None:
        return None

    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")

    text = str(value).replace("\x00", "").strip()

    return text or None


def extract_image_metadata(image_path: Path) -> dict:
    """
    Extract metadata from one image.

    The original image is never modified.
    Missing metadata is represented using None.
    """

    image_path = Path(image_path)

    metadata = {
        "filename": image_path.name,
        "file_size_mib": None,
        "format": None,
        "color_mode": None,
        "width": None,
        "height": None,
        "megapixels": None,
        "aspect_ratio": None,
        "orientation": None,
        "display_width": None,
        "display_height": None,
        "exif_available": None,
        "camera_make": None,
        "camera_model": None,
        "lens_model": None,
        "focal_length_mm": None,
        "focal_length_35mm": None,
        "digital_zoom_ratio": None,
        "capture_time": None,
        "capture_subseconds": None,
        "exposure_seconds": None,
        "iso": None,
        "aperture": None,
        "software": None,
        "header_status": "pending",
        "exif_status": "pending",
        "error": None,
    }

    try:
        metadata["file_size_mib"] = round(
            image_path.stat().st_size / (1024 ** 2),
            3,
        )

        with Image.open(image_path) as image:

            width, height = image.size

            metadata["format"] = image.format
            metadata["color_mode"] = image.mode
            metadata["width"] = width
            metadata["height"] = height

            metadata["megapixels"] = round(
                (width * height) / 1_000_000,
                3,
            )

            metadata["aspect_ratio"] = round(
                width / height,
                6,
            )

            metadata["header_status"] = "readable"

            try:
                exif = image.getexif()

                metadata["exif_available"] = bool(exif)

                if exif:

                    nested_exif = exif.get_ifd(
                        ExifTags.IFD.Exif
                    )

                    def get_tag(tag_id):
                        return nested_exif.get(
                            tag_id,
                            exif.get(tag_id),
                        )

                    metadata["camera_make"] = clean_text(
                        exif.get(271)
                    )

                    metadata["camera_model"] = clean_text(
                        exif.get(272)
                    )

                    metadata["orientation"] = exif.get(274)

                    metadata["software"] = clean_text(
                        exif.get(305)
                    )

                    metadata["lens_model"] = clean_text(
                        get_tag(42036)
                    )

                    metadata["focal_length_mm"] = convert_to_float(
                        get_tag(37386)
                    )

                    metadata["focal_length_35mm"] = convert_to_float(
                        get_tag(41989)
                    )

                    metadata["digital_zoom_ratio"] = convert_to_float(
                        get_tag(41988)
                    )

                    metadata["capture_time"] = clean_text(
                        get_tag(36867)
                    )

                    metadata["capture_subseconds"] = clean_text(
                        get_tag(37521)
                    )

                    metadata["exposure_seconds"] = convert_to_float(
                        get_tag(33434)
                    )

                    metadata["iso"] = convert_to_float(
                        get_tag(34855)
                    )

                    metadata["aperture"] = convert_to_float(
                        get_tag(33437)
                    )

                    metadata["exif_status"] = "readable"

                else:
                    metadata["exif_status"] = "absent"

            except Exception as exc:

                metadata["exif_status"] = "read_failed"

                metadata["error"] = (
                    f"{type(exc).__name__}: {exc}"
                )

            orientation = metadata["orientation"]

            if orientation in (5, 6, 7, 8):

                metadata["display_width"] = height
                metadata["display_height"] = width

            elif orientation in (None, 1, 2, 3, 4):

                metadata["display_width"] = width
                metadata["display_height"] = height

    except Exception as exc:

        metadata["header_status"] = "read_failed"

        metadata["error"] = (
            f"{type(exc).__name__}: {exc}"
        )

    return metadata