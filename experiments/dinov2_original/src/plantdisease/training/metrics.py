"""Fixed-label metrics and source-clustered percentile bootstrap; no test consumers."""

from collections import defaultdict
from typing import Any

import numpy as np


def metrics(
    truth: list[int],
    predicted: list[int],
    classes: int = 38,
    minimum: int = 10,
    eligible: list[int] | None = None,
) -> dict[str, Any]:
    if not truth or len(truth) != len(predicted):
        raise ValueError("Metrics need nonempty paired truth/prediction arrays.")
    if any(v < 0 or v >= classes for v in truth + predicted):
        raise ValueError("Metric label outside the fixed class map.")
    confusion = np.zeros((classes, classes), np.int64)
    np.add.at(confusion, (truth, predicted), 1)
    support, positives = confusion.sum(1), confusion.sum(0)
    correct = confusion.diagonal()
    denom = support + positives
    f1 = np.divide(2 * correct, denom, out=np.zeros(classes), where=denom > 0)
    eligible = np.flatnonzero(support >= minimum).tolist() if eligible is None else eligible
    return {
        "accuracy": float(correct.sum() / support.sum()),
        "macro_f1_all_classes": float(f1.mean()),
        "macro_f1_support_ge_minimum": float(f1[eligible].mean()) if eligible else None,
        "minimum_support": minimum,
        "eligible_class_ids": eligible,
        "absent_class_f1_convention": "zero; fixed class denominator",
        "per_class": [
            {
                "class_id": i,
                "support": int(support[i]),
                "accuracy": float(correct[i] / support[i]) if support[i] else None,
                "f1": float(f1[i]),
            }
            for i in range(classes)
        ],
        "confusion_matrix": confusion.tolist(),
    }


def bootstrap(
    truth: list[int],
    predicted: list[int],
    sources: list[str],
    *,
    classes: int = 38,
    minimum: int = 10,
    resamples: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    if len(truth) != len(sources) or resamples < 1:
        raise ValueError("Bootstrap needs one source per prediction and positive resamples.")
    point = metrics(truth, predicted, classes, minimum)
    clusters: dict[str, list[int]] = defaultdict(list)
    for i, source in enumerate(sources):
        clusters[source].append(i)
    keys = sorted(clusters)
    rng = np.random.default_rng(seed)
    values: dict[str, list[float]] = defaultdict(list)
    missing = 0
    present = set(truth)
    for _ in range(resamples):
        indices = [
            i for k in rng.integers(len(keys), size=len(keys)) for i in clusters[keys[k]]
        ]
        y, p = [truth[i] for i in indices], [predicted[i] for i in indices]
        missing += set(y) != present
        result = metrics(y, p, classes, minimum, point["eligible_class_ids"])
        for name in ["accuracy", "macro_f1_all_classes", "macro_f1_support_ge_minimum"]:
            if result[name] is not None:
                values[name].append(result[name])
    return {
        "unit": "source_image",
        "sources": len(keys),
        "resamples": resamples,
        "confidence": 0.95,
        "method": "percentile",
        "replicates_missing_originally_present_classes": missing,
        "eligible_class_ids_fixed_from_original_sample": point["eligible_class_ids"],
        "intervals": {
            key: np.quantile(v, [0.025, 0.975]).tolist() for key, v in values.items()
        },
    }
