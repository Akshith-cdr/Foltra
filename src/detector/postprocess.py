"""Post-processing for leaf detections: containment suppression.

Standard NMS only suppresses pairs with high IoU. A small box fully inside a
much larger one has low IoU, so both survive NMS and the leaf gets counted
twice. Containment suppression drops the lower-confidence box of any pair in
which the smaller box lies (mostly) inside the larger one.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Detection:
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in image pixels
    confidence: float


def _area(b: tuple[float, float, float, float]) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def containment(inner: tuple[float, float, float, float], outer: tuple[float, float, float, float]) -> float:
    """Fraction of `inner`'s area that lies inside `outer` (0..1)."""
    ix1, iy1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    ix2, iy2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    a = _area(inner)
    return _area((ix1, iy1, ix2, iy2)) / a if a > 0 else 0.0


def suppress_contained(
    detections: list[Detection], threshold: float = 0.85
) -> tuple[list[Detection], list[tuple[Detection, Detection]]]:
    """Drop the lower-confidence box of each pair where the smaller box is
    >= `threshold` contained in the larger one.

    Processes boxes in descending confidence, so a box is only ever removed by
    a kept, higher-confidence box. Returns (kept, removed) where `removed`
    holds (dropped, kept_box_that_caused_it) pairs for reporting.
    """
    order = sorted(detections, key=lambda d: d.confidence, reverse=True)
    kept: list[Detection] = []
    removed: list[tuple[Detection, Detection]] = []
    for det in order:
        culprit = None
        for k in kept:
            small, big = (det, k) if _area(det.box) <= _area(k.box) else (k, det)
            if containment(small.box, big.box) >= threshold:
                culprit = k
                break
        if culprit is None:
            kept.append(det)
        else:
            removed.append((det, culprit))
    return kept, removed
