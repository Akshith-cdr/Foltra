"""Non-diagnostic crop review cues; candidates are never relabeled or removed."""

from typing import Any

import cv2
import numpy as np
from PIL import Image

from plantdisease.data.images import crop_box
from plantdisease.errors import DataError


def review_crops(
    image: Image.Image, rows: list[dict[str, Any]], settings: dict[str, Any], margin: float
) -> list[dict[str, Any]]:
    """Flag tiny boxes, fruit-like color/shape and text-like high-contrast components.

    Fruit and watermark cues are deliberately unconfirmed heuristics, not organ
    detection/OCR. They can miss green fruit or subtle text and flag diseased leaves.
    All crops remain in the manifest, including flagged and duplicate-excluded rows.
    """
    findings: list[dict[str, Any]] = []
    for row in rows:
        if image.size != (row["width"], row["height"]):
            raise DataError(
                f"Oriented dimensions disagree with annotation: {row['image_path']}"
            )
        flags: list[str] = []
        if (
            min(row["right"] - row["left"], row["bottom"] - row["top"])
            < settings["tiny_side_pixels"]
        ):
            flags.append("tiny_box")
        crop = image.crop(crop_box(row, margin))
        crop.thumbnail((192, 192))
        rgb = np.asarray(crop)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        colorful = hsv[:, :, 1] > 90
        fruit_color = colorful & ((hsv[:, :, 0] < 22) | (hsv[:, :, 0] > 170))
        fraction = float(fruit_color.mean())
        if fraction >= settings["fruit_color_fraction"]:
            flags.append("fruit_color_candidate_UNCONFIRMED")
        green = ((hsv[:, :, 0] >= 25) & (hsv[:, :, 0] <= 90) & (hsv[:, :, 1] > 40)).astype(
            np.uint8
        )
        contours, _ = cv2.findContours(green, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        circularity = 0.0
        for contour in contours:
            area = cv2.contourArea(contour)
            perimeter = cv2.arcLength(contour, True)
            if perimeter and area > rgb.shape[0] * rgb.shape[1] * 0.2:
                circularity = max(circularity, float(4 * np.pi * area / perimeter**2))
        if circularity >= settings["green_fruit_circularity"]:
            flags.append("rounded_green_organ_candidate_UNCONFIRMED")
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 100, 220)
        count, _, stats, _ = cv2.connectedComponentsWithStats(edges, connectivity=8)
        # Small stroke components arranged in a horizontal band are text-like.
        centers = []
        for i in range(1, count):
            x, y, width, height, area = map(int, stats[i])
            if 2 <= width <= 30 and 3 <= height <= 22 and area >= 5:
                centers.append(y + height // 2)
        bands = [sum(abs(y - other) <= 5 for other in centers) for y in centers]
        text_count = max(bands, default=0)
        if text_count >= settings["text_component_min"]:
            flags.append("text_or_watermark_candidate_UNCONFIRMED")
        if flags:
            findings.append(
                {
                    **row,
                    "review_flags": ";".join(flags),
                    "fruit_color_fraction": round(fraction, 5),
                    "green_circularity": round(circularity, 5),
                    "text_components_in_band": text_count,
                    "review_status": "UNREVIEWED_KEEP",
                }
            )
    return findings
