"""Temperature scaling and validation-selected selective prediction."""

import math
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F


def probabilities(logits: Tensor, temperature: float = 1.0) -> Tensor:
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be finite and positive.")
    if logits.ndim != 2 or not len(logits) or not torch.isfinite(logits).all():
        raise ValueError("Expected nonempty finite [N, classes] logits.")
    return (logits.double() / temperature).softmax(1)


def calibration_metrics(
    logits: Tensor, truth: Tensor, temperature: float = 1.0, bins: int = 15
) -> dict[str, Any]:
    probs = probabilities(logits, temperature)
    if bins < 1 or truth.shape != (len(logits),):
        raise ValueError("Invalid ECE bins or truth shape.")
    confidence, predicted = probs.max(1)
    correct = predicted.eq(truth).double()
    # Equal-width [left, right) bins; confidence=1 belongs to the final bin.
    indices = torch.clamp((confidence * bins).long(), max=bins - 1)
    details = []
    ece = 0.0
    for i in range(bins):
        mask = indices == i
        count = int(mask.sum())
        accuracy = float(correct[mask].mean()) if count else None
        mean = float(confidence[mask].mean()) if count else None
        if count:
            assert accuracy is not None and mean is not None
            ece += count / len(logits) * abs(accuracy - mean)
        details.append({"bin": i, "count": count, "accuracy": accuracy, "confidence": mean})
    return {
        "nll": float(F.cross_entropy(logits.double() / temperature, truth)),
        "ece": ece,
        "bins": details,
        "bin_convention": "[left,right), final bin includes 1",
    }


def fit_temperature(logits: Tensor, truth: Tensor) -> float:
    probabilities(logits)
    x, y = logits.detach().double().cpu(), truth.detach().long().cpu()
    log_t = torch.zeros((), dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_t], lr=0.25, max_iter=100, line_search_fn="strong_wolfe")

    def closure() -> Tensor:
        optimizer.zero_grad()
        loss = F.cross_entropy(x / log_t.clamp(-6.9, 6.9).exp(), y)
        loss.backward()  # type: ignore[no-untyped-call]
        return loss

    optimizer.step(closure)  # type: ignore[no-untyped-call]
    candidate = float(log_t.detach().clamp(-6.9, 6.9).exp())
    return min([1.0, candidate], key=lambda t: float(F.cross_entropy(x / t, y)))


def select_threshold(
    logits: Tensor, truth: Tensor, temperature: float, target_accuracy: float = 0.9
) -> dict[str, Any]:
    if not 0 <= target_accuracy <= 1:
        raise ValueError("Target accuracy must lie in [0,1].")
    confidence, predicted = probabilities(logits, temperature).max(1)
    if truth.shape != confidence.shape:
        raise ValueError("Truth shape mismatch.")
    correct = predicted.eq(truth)
    curve: list[dict[str, Any]] = [
        {
            "threshold": math.nextafter(1.0, 2.0),
            "coverage": 0.0,
            "accuracy": None,
            "accepted": 0,
        }
    ]
    for cutoff in sorted(set(confidence.tolist()), reverse=True):
        accepted = confidence >= cutoff
        curve.append(
            {
                "threshold": cutoff,
                "coverage": float(accepted.double().mean()),
                "accuracy": float(correct[accepted].double().mean()),
                "accepted": int(accepted.sum()),
            }
        )
    feasible = [
        r for r in curve if r["accuracy"] is not None and r["accuracy"] >= target_accuracy
    ]
    chosen = max(feasible, key=lambda r: r["coverage"]) if feasible else curve[0]
    return {
        **chosen,
        "target_accuracy": target_accuracy,
        "target_met": bool(feasible),
        "acceptance": "confidence >= threshold; uncertain otherwise",
        "accuracy_vs_coverage": curve,
        "interpretation": "optimistic: same VAL for selection, calibration and threshold",
        "guarantee_on_new_images": False,
    }


def paired_bootstrap(
    truth: list[int],
    reference: list[int],
    candidate: list[int],
    sources: list[str],
    *,
    classes: int = 38,
    resamples: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    from plantdisease.training.metrics import metrics

    if len({len(truth), len(reference), len(candidate), len(sources)}) != 1 or not truth:
        raise ValueError("Paired bootstrap needs aligned nonempty objects and sources.")
    if resamples < 1:
        raise ValueError("Positive resamples required.")
    clusters = {s: [i for i, v in enumerate(sources) if v == s] for s in sorted(set(sources))}
    keys = sorted(clusters)
    rng = np.random.default_rng(seed)

    def difference(indices: list[int]) -> dict[str, float]:
        y = [truth[i] for i in indices]
        a = metrics(y, [reference[i] for i in indices], classes)
        b = metrics(y, [candidate[i] for i in indices], classes)
        return {k: b[k] - a[k] for k in ["accuracy", "macro_f1_all_classes"]}

    point = difference(list(range(len(truth))))
    draws = [
        difference(
            [i for k in rng.integers(len(keys), size=len(keys)) for i in clusters[keys[k]]]
        )
        for _ in range(resamples)
    ]
    return {
        "direction": "candidate minus reference",
        "unit": "paired source_image",
        "sources": len(keys),
        "objects": len(truth),
        "resamples": resamples,
        "confidence": 0.95,
        "difference": point,
        "intervals": {
            k: np.quantile([d[k] for d in draws], [0.025, 0.975]).tolist() for k in point
        },
    }
