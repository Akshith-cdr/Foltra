"""Aggregate per-leaf classifier results into an image-level summary.

Rules:
- A leaf whose classifier result is flagged `uncertain` (top-1 calibrated
  probability below the classifier's frozen threshold) goes into the
  "unclear" bucket. It is NEVER folded into the healthy or diseased counts.
  Its tentative top-1 label is reported separately, marked as not counted.
- A confident leaf is "healthy" if its label is a `<crop>___healthy` class,
  otherwise "diseased" under the disease name after `___`.
- total_leaves == healthy + diseased + unclear, always.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

HEALTHY_SUFFIX = "___healthy"


def is_healthy(label: str) -> bool:
    return label.endswith(HEALTHY_SUFFIX)


def aggregate(leaves: list[dict[str, Any]], threshold: float) -> dict[str, Any]:
    """`leaves`: dicts with at least `label` (top-1), `probability` (top-1
    calibrated probability) and `uncertain` (the classifier's own flag)."""
    healthy: Counter = Counter()
    diseased: Counter = Counter()
    unclear: Counter = Counter()
    for leaf in leaves:
        flagged = bool(leaf["uncertain"])
        if flagged != (leaf["probability"] < threshold):
            raise ValueError(
                f"leaf {leaf.get('leaf_id')}: classifier 'uncertain' flag disagrees with "
                f"probability {leaf['probability']} vs threshold {threshold}"
            )
        if flagged:
            unclear[leaf["label"]] += 1
        elif is_healthy(leaf["label"]):
            healthy[leaf["label"]] += 1
        else:
            diseased[leaf["label"].split("___", 1)[-1]] += 1

    n, h, d, u = len(leaves), sum(healthy.values()), sum(diseased.values()), sum(unclear.values())
    assert n == h + d + u
    return {
        "total_leaves": n,
        "healthy": h,
        "diseased": d,
        "unclear": u,
        "diseased_by_label": dict(diseased.most_common()),  # disease names only
        "healthy_by_label": dict(healthy.most_common()),
        "unclear_tentative_top1_NOT_COUNTED": dict(unclear.most_common()),
        "disease_share_of_confident_leaves": round(d / (h + d), 4) if h + d else None,
        "disease_share_bounds_over_all_leaves": (
            {"if_all_unclear_healthy": round(d / n, 4), "if_all_unclear_diseased": round((d + u) / n, 4)}
            if n else None
        ),
        "classifier_threshold": threshold,
    }


def format_summary(s: dict[str, Any]) -> str:
    lines = [
        f"Leaves detected: {s['total_leaves']}",
        f"  healthy : {s['healthy']}",
        f"  diseased: {s['diseased']}",
        f"  unclear : {s['unclear']}  (classifier confidence < {s['classifier_threshold']:.4f}; not counted as healthy or diseased)",
    ]
    if s["diseased_by_label"]:
        lines.append("Diseased by disease:")
        lines += [f"  {k}: {v}" for k, v in s["diseased_by_label"].items()]
    if s["healthy_by_label"]:
        lines.append("Healthy by label:")
        lines += [f"  {k}: {v}" for k, v in s["healthy_by_label"].items()]
    if s["unclear_tentative_top1_NOT_COUNTED"]:
        lines.append("Unclear — tentative top-1 (NOT counted):")
        lines += [f"  {k}: {v}" for k, v in s["unclear_tentative_top1_NOT_COUNTED"].items()]
    if s["disease_share_of_confident_leaves"] is not None:
        b = s["disease_share_bounds_over_all_leaves"]
        lines.append(
            f"Diseased share of confident leaves: {s['disease_share_of_confident_leaves']:.1%} "
            f"(over all leaves: {b['if_all_unclear_healthy']:.1%}–{b['if_all_unclear_diseased']:.1%} "
            "depending on the unclear ones)"
        )
    return "\n".join(lines)
