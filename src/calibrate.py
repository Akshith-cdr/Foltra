"""Fit temperature scaling and the 'uncertain' threshold on PlantDoc validation crops.

python -m src.calibrate
"""

import argparse
import math

import torch
from torch.nn import functional as F

from src.utils import load_config, save_json


def probabilities(logits, temperature=1.0):
    return (logits.double() / temperature).softmax(1)


def expected_calibration_error(probs, truth, bins=15):
    confidence, predicted = probs.max(1)
    correct = predicted.eq(truth).double()
    index = torch.clamp((confidence * bins).long(), max=bins - 1)
    ece = 0.0
    for b in range(bins):
        mask = index == b
        if mask.any():
            ece += mask.double().mean().item() * abs(correct[mask].mean().item() - confidence[mask].mean().item())
    return ece


def fit_temperature(logits, truth):
    """Minimise validation NLL over log T; keep T = 1 if that is better."""
    x, y = logits.detach().double().cpu(), truth.long().cpu()
    log_t = torch.zeros((), dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_t], lr=0.25, max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy(x / log_t.clamp(-6.9, 6.9).exp(), y)
        loss.backward()
        return loss

    optimizer.step(closure)
    candidate = float(log_t.detach().clamp(-6.9, 6.9).exp())
    return min([1.0, candidate], key=lambda t: float(F.cross_entropy(x / t, y)))


def select_threshold(logits, truth, temperature, target_accuracy=0.9):
    """Lowest confidence cutoff that still keeps accepted accuracy >= target (max coverage)."""
    confidence, predicted = probabilities(logits, temperature).max(1)
    correct = predicted.eq(truth)
    best = {"threshold": math.nextafter(1.0, 2.0), "coverage": 0.0, "accuracy": None}
    for cutoff in sorted(set(confidence.tolist()), reverse=True):
        accepted = confidence >= cutoff
        accuracy = float(correct[accepted].double().mean())
        coverage = float(accepted.double().mean())
        if accuracy >= target_accuracy and coverage > best["coverage"]:
            best = {"threshold": cutoff, "coverage": coverage, "accuracy": accuracy}
    return best


def main():
    from src.datasets import CropDataset
    from src.evaluate import predict
    from src.model import load_model
    from src.transforms import eval_transform
    from src.utils import get_device

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--checkpoint", default="models/best.pt")
    parser.add_argument("--output", default="models/calibration.json")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = get_device()
    model = load_model(cfg["model"], args.checkpoint, device)
    dataset = CropDataset(cfg["data"]["crops"], "val", eval_transform(cfg["augment"]["size"]))
    dataset.rows = [r for r in dataset.rows if r["origin"] == "pd_train"]
    logits = predict(model, dataset, device, cfg["evaluate"]["batch_size"])
    truth = torch.tensor([int(r["target_index"]) for r in dataset.rows])

    temperature = fit_temperature(logits, truth)
    threshold = select_threshold(logits, truth, temperature, cfg["evaluate"]["calibration_target_accuracy"])
    result = {
        "temperature": temperature,
        "threshold": threshold["threshold"],
        "coverage_at_threshold": threshold["coverage"],
        "accuracy_at_threshold": threshold["accuracy"],
        "ece_before": expected_calibration_error(probabilities(logits), truth),
        "ece_after": expected_calibration_error(probabilities(logits, temperature), truth),
        "fitted_on": f"PlantDoc validation, {len(truth)} crops",
    }
    save_json(args.output, result)
    print(result)


if __name__ == "__main__":
    main()
