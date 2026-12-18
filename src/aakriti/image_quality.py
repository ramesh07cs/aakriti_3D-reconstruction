"""
Aakriti - Image quality assessment.

Provides reusable sharpness measurements using
the variance of Laplacian.

Supports global and foreground-only assessment.
No automatic image rejection is performed.
"""

from pathlib import Path

import cv2
import numpy as np


def load_grayscale(image_path: Path) -> np.ndarray:
    """
    Load an image and convert it to 8-bit grayscale.

    The original file is never modified.
    """

    image_path = Path(image_path)

    if not image_path.is_file():

        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    file_data = np.fromfile(
        image_path,
        dtype=np.uint8,
    )

    image = cv2.imdecode(
        file_data,
        cv2.IMREAD_COLOR,
    )

    if image is None:

        raise ValueError(
            f"Unable to decode image: {image_path}"
        )

    grayscale = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY,
    )

    return grayscale


def calculate_laplacian(
    grayscale: np.ndarray,
) -> np.ndarray:
    """
    Calculate the signed Laplacian response
    using the four-neighbour discrete operator.
    """

    if grayscale.ndim != 2:

        raise ValueError(
            "Expected a two-dimensional grayscale image."
        )

    if grayscale.dtype != np.uint8:

        raise ValueError(
            "Expected an 8-bit grayscale image."
        )

    if grayscale.size == 0:

        raise ValueError(
            "Empty grayscale image."
        )

    laplacian = cv2.Laplacian(
        grayscale,
        cv2.CV_64F,
        ksize=1,
        scale=1,
        delta=0,
        borderType=cv2.BORDER_REFLECT_101,
    )

    return laplacian


def measure_sharpness(
    grayscale: np.ndarray,
    mask: np.ndarray | None = None,
) -> dict:
    """
    Measure sharpness using Laplacian variance.

    If a mask is supplied, only interior foreground
    pixels contribute to the statistics.
    """

    laplacian = calculate_laplacian(grayscale)

    height, width = grayscale.shape

    if mask is None:

        measurement_region = "global"

        responses = laplacian.ravel()

    else:

        if mask.ndim != 2:

            raise ValueError(
                "Expected a two-dimensional mask."
            )

        if mask.shape != grayscale.shape:

            raise ValueError(
                "Mask and image dimensions must match."
            )

        if not np.all(np.isin(mask, [0, 1, 255])):

            raise ValueError(
                "Expected a binary foreground mask."
            )

        binary_mask = (mask > 0).astype(np.uint8)

        kernel = np.ones(
            (3, 3),
            dtype=np.uint8,
        )

        interior_mask = cv2.erode(
            binary_mask,
            kernel,
            iterations=1,
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

        responses = laplacian[interior_mask > 0]

        measurement_region = "foreground_interior"

    if responses.size == 0:

        raise ValueError(
            "No valid pixels available for measurement."
        )

    variance = float(
        np.var(responses, ddof=0)
    )

    standard_deviation = float(
        np.std(responses, ddof=0)
    )

    mean_absolute_response = float(
        np.mean(np.abs(responses))
    )

    result = {

        "method": "variance_of_laplacian",

        "measurement_region": measurement_region,

        "width": int(width),

        "height": int(height),

        "total_pixels": int(grayscale.size),

        "evaluated_pixels": int(responses.size),

        "laplacian_variance": variance,

        "laplacian_std": standard_deviation,

        "mean_absolute_laplacian":
            mean_absolute_response,

        "minimum_response": float(
            np.min(responses)
        ),

        "maximum_response": float(
            np.max(responses)
        ),

        "kernel_size": 1,

        "border_type": "BORDER_REFLECT_101",

        "automatic_rejection": False,
    }

    return result


def assess_image_sharpness(
    image_path: Path,
    mask: np.ndarray | None = None,
) -> dict:
    """
    Load a photograph and calculate its sharpness.
    """

    image_path = Path(image_path)

    grayscale = load_grayscale(image_path)

    result = measure_sharpness(
        grayscale,
        mask,
    )

    return {

        "filename": image_path.name,

        **result,
    }

def load_color_image(image_path: Path) -> np.ndarray:
    """
    Load an image as an 8-bit BGR array.
    """

    image_path = Path(image_path)

    if not image_path.is_file():

        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    file_data = np.fromfile(
        image_path,
        dtype=np.uint8,
    )

    image = cv2.imdecode(
        file_data,
        cv2.IMREAD_COLOR,
    )

    if image is None:

        raise ValueError(
            f"Unable to decode image: {image_path}"
        )

    return image


def measure_exposure(
    image: np.ndarray,
    mask: np.ndarray | None = None,
    near_black: int = 5,
    near_white: int = 250,
) -> dict:
    """
    Measure brightness and pixel clipping.

    Supports global and foreground-only measurement.
    Does not perform automatic rejection.
    """

    if image.ndim != 3 or image.shape[2] != 3:

        raise ValueError(
            "Expected a three-channel BGR image."
        )

    if image.dtype != np.uint8:

        raise ValueError(
            "Expected an 8-bit image."
        )

    if not 0 <= near_black < near_white <= 255:

        raise ValueError(
            "Invalid intensity measurement bands."
        )

    grayscale = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY,
    )

    if mask is None:

        pixels = grayscale.ravel()

        color_pixels = image.reshape(-1, 3)

        region = "global"

    else:

        if mask.shape != grayscale.shape:

            raise ValueError(
                "Mask dimensions do not match image."
            )

        if not np.all(np.isin(mask, [0, 1, 255])):

            raise ValueError(
                "Expected a binary foreground mask."
            )

        selected = mask > 0

        pixels = grayscale[selected]

        color_pixels = image[selected]

        region = "foreground"

    if pixels.size == 0:

        raise ValueError(
            "No valid pixels for exposure measurement."
        )

    histogram = np.bincount(
        pixels,
        minlength=256,
    )

    total = int(pixels.size)

    black_count = int(histogram[0])

    white_count = int(histogram[255])

    near_black_count = int(
        histogram[:near_black + 1].sum()
    )

    near_white_count = int(
        histogram[near_white:].sum()
    )

    percentiles = np.percentile(
        pixels,
        [1, 5, 25, 50, 75, 95, 99],
    )

    blue = color_pixels[:, 0]
    green = color_pixels[:, 1]
    red = color_pixels[:, 2]

    return {

        "measurement_region": region,

        "evaluated_pixels": total,

        "mean_intensity": float(
            np.mean(pixels)
        ),

        "median_intensity": float(
            np.median(pixels)
        ),

        "minimum_intensity": int(
            np.min(pixels)
        ),

        "maximum_intensity": int(
            np.max(pixels)
        ),

        "black_pixel_count": black_count,

        "white_pixel_count": white_count,

        "black_clipping_percent": (
            black_count / total * 100
        ),

        "white_clipping_percent": (
            white_count / total * 100
        ),

        "near_black_limit": near_black,

        "near_white_limit": near_white,

        "near_black_percent": (
            near_black_count / total * 100
        ),

        "near_white_percent": (
            near_white_count / total * 100
        ),

        "red_saturation_percent": float(
            np.mean(red == 255) * 100
        ),

        "green_saturation_percent": float(
            np.mean(green == 255) * 100
        ),

        "blue_saturation_percent": float(
            np.mean(blue == 255) * 100
        ),

        "any_channel_saturation_percent": float(
            np.mean(
                np.any(color_pixels == 255, axis=1)
            ) * 100
        ),

        "p01": float(percentiles[0]),

        "p05": float(percentiles[1]),

        "p25": float(percentiles[2]),

        "p50": float(percentiles[3]),

        "p75": float(percentiles[4]),

        "p95": float(percentiles[5]),

        "p99": float(percentiles[6]),

        "automatic_rejection": False,
    }


def assess_image_exposure(
    image_path: Path,
    mask: np.ndarray | None = None,
) -> dict:
    """
    Load one photograph and assess exposure.
    """

    image_path = Path(image_path)

    image = load_color_image(image_path)

    result = measure_exposure(
        image,
        mask,
    )

    return {
        "filename": image_path.name,
        **result,
    }

def measure_contrast(
    grayscale: np.ndarray,
    mask: np.ndarray | None = None,
) -> dict:
    """
    Calculate global or foreground contrast measurements.

    No automatic rejection is performed.
    """

    if grayscale.ndim != 2:

        raise ValueError(
            "Expected a two-dimensional grayscale image."
        )

    if grayscale.dtype != np.uint8:

        raise ValueError(
            "Expected an 8-bit grayscale image."
        )

    if mask is None:

        pixels = grayscale.ravel()

        region = "global"

    else:

        if mask.shape != grayscale.shape:

            raise ValueError(
                "Mask dimensions do not match image."
            )

        if not np.all(np.isin(mask, [0, 1, 255])):

            raise ValueError(
                "Expected a binary foreground mask."
            )

        pixels = grayscale[mask > 0]

        region = "foreground"

    if pixels.size == 0:

        raise ValueError(
            "No valid pixels for contrast measurement."
        )

    percentiles = np.percentile(
        pixels,
        [1, 5, 25, 75, 95, 99],
    )

    p01, p05, p25, p75, p95, p99 = percentiles

    rms_contrast = float(
        np.std(pixels, dtype=np.float64, ddof=0)
    )

    percentile_contrast = float(
        p95 - p05
    )

    interquartile_range = float(
        p75 - p25
    )

    robust_range = float(
        p99 - p01
    )

    return {

        "measurement_region": region,

        "evaluated_pixels": int(pixels.size),

        "rms_contrast": rms_contrast,

        "normalized_rms_contrast": (
            rms_contrast / 255.0
        ),

        "percentile_contrast_95_05": (
            percentile_contrast
        ),

        "interquartile_range": (
            interquartile_range
        ),

        "robust_range_99_01": robust_range,

        "automatic_rejection": False,
    }


def assess_image_quality(
    image_path: Path,
    mask: np.ndarray | None = None,
) -> dict:
    """
    Calculate sharpness, exposure and contrast
    from a single image decoding operation.
    """

    image_path = Path(image_path)

    image = load_color_image(image_path)

    grayscale = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY,
    )

    sharpness = measure_sharpness(
        grayscale,
        mask,
    )

    exposure = measure_exposure(
        image,
        mask,
    )

    contrast = measure_contrast(
        grayscale,
        mask,
    )

    return {

        "filename": image_path.name,

        "width": int(image.shape[1]),

        "height": int(image.shape[0]),

        "sharpness": sharpness,

        "exposure": exposure,

        "contrast": contrast,

        "automatic_rejection": False,
    }