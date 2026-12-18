"""
Aakriti - Image integrity verification.

Fully decodes original image pixels using Pillow.
Records decoding failures and image warnings.

Original photographs are never modified.
"""

import warnings

from pathlib import Path

from PIL import Image, ImageFile


def verify_image_integrity(image_path: Path) -> dict:
    """
    Verify whether an individual image can be fully decoded.

    Parameters
    ----------
    image_path:
        Path to an image file.

    Returns
    -------
    dict:
        Image integrity results, dimensions,
        warning information and error details.
    """

    image_path = Path(image_path)

    result = {
        "filename": image_path.name,
        "format": None,
        "width": None,
        "height": None,
        "megapixels": None,
        "color_mode": None,
        "decode_success": False,
        "large_image_warning": False,
        "warning_count": 0,
        "warning_messages": [],
        "status": "pending",
        "error_type": None,
        "error_message": None,
    }

    if ImageFile.LOAD_TRUNCATED_IMAGES:

        raise RuntimeError(
            "Strict validation requires "
            "LOAD_TRUNCATED_IMAGES=False."
        )

    with warnings.catch_warnings(record=True) as captured:

        warnings.simplefilter("always")

        try:

            if not image_path.is_file():

                raise FileNotFoundError(
                    f"Image not found: {image_path}"
                )

            with Image.open(image_path) as image:

                width, height = image.size

                result["format"] = image.format

                result["width"] = width

                result["height"] = height

                result["megapixels"] = round(
                    width * height / 1_000_000,
                    3,
                )

                result["color_mode"] = image.mode

                # Decode the entire compressed image.
                image.load()

                result["decode_success"] = True

                result["status"] = "decoded"

        except (
            OSError,
            ValueError,
            SyntaxError,
            Image.DecompressionBombError,
        ) as exc:

            result["status"] = "decode_failed"

            result["error_type"] = type(exc).__name__

            result["error_message"] = str(exc)

        result["warning_count"] = len(captured)

        for warning in captured:

            result["warning_messages"].append(
                f"{warning.category.__name__}: "
                f"{warning.message}"
            )

            if issubclass(
                warning.category,
                Image.DecompressionBombWarning,
            ):

                result["large_image_warning"] = True

        if (
            result["decode_success"]
            and result["warning_count"] > 0
        ):

            result["status"] = "decoded_with_warning"

    return result