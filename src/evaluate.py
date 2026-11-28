"""Evaluate a checkpoint on the validation or test crops.

python -m src.evaluate --split val
python -m src.evaluate --split test
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.calibrate import expected_calibration_error, probabilities
from src.datasets import CropDataset
from src.model import load_model
from src.transforms import eval_transform
from src.utils import get_device, load_classes, load_config, save_json


def metrics(truth, predicted, num_classes=38, min_support=10, eligible=None):
    confusion = np.zeros((num_classes, num_classes), np.int64)
    np.add.at(confusion, (truth, predicted), 1)
    support, predicted_count = confusion.sum(1), confusion.sum(0)
    correct = confusion.diagonal()
    denom = support + predicted_count
    f1 = np.divide(2 * correct, denom, out=np.zeros(num_classes), where=denom > 0)
    if eligible is None:
        eligible = np.flatnonzero(support >= min_support).tolist()
    return {
        "accuracy": float(correct.sum() / support.sum()),
        "macro_f1_all_classes": float(f1.mean()),
        "macro_f1_supported": float(f1[eligible].mean()) if eligible else None,
        "min_support": min_support,
        "supported_classes": eligible,
        "per_class_f1": f1.tolist(),
        "support": support.tolist(),
        "confusion": confusion.tolist(),
    }


def bootstrap(truth, predicted, sources, num_classes=38, min_support=10, resamples=1000, seed=42):
    """95% intervals from resampling whole source images, since crops of one photo are correlated."""
    point = metrics(truth, predicted, num_classes, min_support)
    clusters = defaultdict(list)
    for i, source in enumerate(sources):
        clusters[source].append(i)
    keys = sorted(clusters)
    rng = np.random.default_rng(seed)
    values = defaultdict(list)
    for _ in range(resamples):
        indices = [i for k in rng.integers(len(keys), size=len(keys)) for i in clusters[keys[k]]]
        result = metrics([truth[i] for i in indices], [predicted[i] for i in indices],
                         num_classes, min_support, point["supported_classes"])
        for name in ["accuracy", "macro_f1_all_classes", "macro_f1_supported"]:
            if result[name] is not None:
                values[name].append(result[name])
    return {name: np.quantile(v, [0.025, 0.975]).tolist() for name, v in values.items()}


@torch.no_grad()
def predict(model, dataset, device, batch_size=32, amp=False):
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    outputs = []
    for batch in loader:
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
            outputs.append(model(batch["image"].to(device)).float().cpu())
    return torch.cat(outputs)


def domain_report(logits, rows, origin, num_classes, min_support, temperature=1.0, resamples=0):
    keep = [i for i, r in enumerate(rows) if r["origin"] == origin]
    if not keep:
        raise ValueError(f"no {origin} crops in this split")
    probs = probabilities(logits[keep], temperature)
    truth = [int(rows[i]["target_index"]) for i in keep]
    predicted = probs.argmax(1).tolist()
    report = metrics(truth, predicted, num_classes, min_support)
    report["crops"] = len(keep)
    report["source_images"] = len({rows[i]["source_id"] for i in keep})
    report["ece"] = expected_calibration_error(probs, torch.tensor(truth))
    if resamples:
        sources = [rows[i]["source_id"] for i in keep]
        report["ci95"] = bootstrap(truth, predicted, sources, num_classes, min_support, resamples)
    return report


def save_report(output, name, report, classes):
    output.mkdir(parents=True, exist_ok=True)
    summary = {k: v for k, v in report.items() if k not in {"per_class_f1", "support", "confusion"}}
    save_json(output / f"{name}_metrics.json", summary)
    with open(output / f"{name}_per_class.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["class", "support", "f1"])
        for cls, support, f1 in zip(classes, report["support"], report["per_class_f1"]):
            writer.writerow([cls, support, round(f1, 4) if support else "N/A"])
    with open(output / f"{name}_confusion.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["true\\predicted", *classes])
        for cls, counts in zip(classes, report["confusion"]):
            writer.writerow([cls, *counts])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--split", choices=["val", "test"], required=True)
    parser.add_argument("--checkpoint", default="models/best.pt")
    parser.add_argument("--calibration", default="models/calibration.json")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    classes = load_classes(cfg["data"]["label_map"])
    device = get_device()
    temperature = 1.0
    if Path(args.calibration).is_file():
        temperature = json.loads(Path(args.calibration).read_text())["temperature"]

    model = load_model(cfg["model"], args.checkpoint, device)
    dataset = CropDataset(cfg["data"]["crops"], args.split, eval_transform(cfg["augment"]["size"]))
    logits = predict(model, dataset, device, cfg["evaluate"]["batch_size"])

    output = Path(args.output or f"results/{args.split}")
    resamples = cfg["evaluate"]["bootstrap_resamples"]
    domains = {"val": [("pd_train", "plantdoc_val", 10), ("pv", "plantvillage_val", 10)],
               "test": [("pd_test", "plantdoc_test", 1)]}[args.split]
    for origin, name, min_support in domains:
        report = domain_report(logits, dataset.rows, origin, len(classes), min_support, temperature, resamples)
        save_report(output, name, report, classes)
        supported = report["macro_f1_supported"]
        print(f"{name}: accuracy {report['accuracy']:.4f}, "
              f"macro-F1 (38 classes) {report['macro_f1_all_classes']:.4f}, "
              f"macro-F1 (classes with >= {min_support} crops) "
              f"{'n/a' if supported is None else f'{supported:.4f}'}")

    probs = probabilities(logits, temperature)
    with open(output / "predictions.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["object_id", "source_id", "origin", "target", "predicted", "confidence"])
        for row, p in zip(dataset.rows, probs):
            writer.writerow([row["object_id"], row["source_id"], row["origin"], row["target_index"],
                             int(p.argmax()), round(float(p.max()), 6)])


if __name__ == "__main__":
    main()
