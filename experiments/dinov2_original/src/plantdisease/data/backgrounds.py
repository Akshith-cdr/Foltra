"""Training-only background region metadata for a later compositing stage."""

from collections import defaultdict
from typing import Any

from plantdisease.errors import DataError


def background_regions(objects: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return conservative outer strips outside every annotation of a training source.

    The union bounding rectangle leaves some usable gaps unused. No pixels are
    extracted and no segmentation/compositing is implemented in Stage A.
    """
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in objects:
        if row["origin"] == "pd_train" and row["role"] == "train":
            by_source[row["source_id"]].append(row)
    regions = []
    for sid, rows in sorted(by_source.items()):
        first = rows[0]
        width, height = first["width"], first["height"]
        left, top = min(r["left"] for r in rows), min(r["top"] for r in rows)
        right, bottom = max(r["right"] for r in rows), max(r["bottom"] for r in rows)
        boxes = [
            (0, 0, width, top),
            (0, bottom, width, height),
            (0, top, left, bottom),
            (right, top, width, bottom),
        ]
        for i, (x1, y1, x2, y2) in enumerate(boxes):
            if x1 < x2 and y1 < y2:
                regions.append(
                    {
                        "source_id": sid,
                        "image_path": first["image_path"],
                        "region_id": f"{sid}:background:{i}",
                        "role": "train",
                        "left": x1,
                        "top": y1,
                        "right": x2,
                        "bottom": y2,
                    }
                )
    return regions


def require_training_origin(row: dict[str, Any]) -> None:
    """Refuse validation/test/excluded assets at future training-consumer boundaries."""
    if row.get("origin") not in {"pd_train", "pv"} or row.get("role") != "train":
        raise DataError(
            "Training input rejected: source must have train role and development origin."
        )
