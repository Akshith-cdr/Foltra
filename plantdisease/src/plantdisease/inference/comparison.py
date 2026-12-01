"""Compare saved development predictions, without loading a model or any image."""

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from plantdisease.data.cache import identity
from plantdisease.errors import DataError
from plantdisease.reporting import write_csv
from plantdisease.training.metrics import metrics

METRICS = ("macro_f1_all_classes", "macro_f1_support_ge_minimum", "accuracy")


def saved_predictions(run: Path, precision: str) -> tuple[dict[str, Any], list[dict[str, str]]]:
    context = json.loads((run / "data_config.json").read_text())
    name = "calibration/val_logits.csv" if precision == "fp32" else "best_val_predictions.csv"
    with (run / name).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if any(r["role"] != "val" or r["origin"] not in {"pd_train", "pv"} for r in rows):
        raise DataError("Comparison accepts saved development VAL predictions only.")
    selected = [r for r in rows if r["origin"] == "pd_train"]
    if not selected or len({r["object_id"] for r in selected}) != len(selected):
        raise DataError("Comparison needs distinct PlantDoc VAL objects.")
    allowed = set(context["val_object_ids"])
    if any(r["object_id"] not in allowed for r in selected):
        raise DataError("Predictions disagree with the run's frozen VAL cohort.")
    if precision == "selection":
        selected = [
            {**r, "target": r["target_index"], "predicted": r["prediction"]} for r in selected
        ]
    return context, selected


def compare_runs(
    reference: Path,
    candidate: Path,
    *,
    precision: str = "selection",
    resamples: int = 2000,
    seed: int = 42,
    minimum_support: int = 10,
) -> list[dict[str, Any]]:
    if precision not in {"selection", "fp32"} or resamples < 1 or minimum_support < 1:
        raise DataError("Invalid precision, bootstrap count or minimum support.")
    ca, a = saved_predictions(reference, precision)
    cb, b = saved_predictions(candidate, precision)
    recorded_precision = []
    for run in [reference, candidate]:
        summary = run / "summary.json"
        recorded_precision.append(
            json.loads(summary.read_text()).get("precision") if summary.exists() else None
        )
    if (
        precision == "selection"
        and all(recorded_precision)
        and recorded_precision[0] != recorded_precision[1]
    ):
        raise DataError("Selection precisions differ; use matching FP32 outputs instead.")
    if any(ca[k] != cb[k] for k in ["frozen_release_sha256", "label_map"]):
        raise DataError("Runs must share frozen release and label-map identity.")
    if len(ca["label_map"]["shared_classes"]) != 38:
        raise DataError("Comparison requires the fixed 38-class label map.")
    aa, bb = ({r["object_id"]: r for r in rows} for rows in [a, b])
    common = sorted(aa.keys() & bb.keys())
    if not common:
        raise DataError("Runs have no common PlantDoc VAL objects.")
    if any(aa[k][f] != bb[k][f] for k in common for f in ["target", "source_id"]):
        raise DataError("Common objects have different ground truth or source IDs.")
    truth = [int(aa[k]["target"]) for k in common]
    ap, bp = ([int(data[k]["predicted"]) for k in common] for data in [aa, bb])
    eligible = metrics(truth, ap, minimum=minimum_support)["eligible_class_ids"]
    clusters: dict[str, list[int]] = {}
    for i, k in enumerate(common):
        clusters.setdefault(aa[k]["source_id"], []).append(i)
    keys = sorted(clusters)

    def score(indices: list[int], predictions: list[int]) -> dict[str, Any]:
        return metrics(
            [truth[i] for i in indices],
            [predictions[i] for i in indices],
            minimum=minimum_support,
            eligible=eligible,
        )

    full = list(range(len(common)))
    left, right = score(full, ap), score(full, bp)
    values: dict[str, list[float]] = {m: [] for m in METRICS}
    rng = np.random.default_rng(seed)
    for _ in range(resamples):
        indices = [
            i for k in rng.integers(len(keys), size=len(keys)) for i in clusters[keys[k]]
        ]
        x, y = score(indices, ap), score(indices, bp)
        for m in METRICS:
            if x[m] is not None:
                values[m].append(y[m] - x[m])
    return [
        {
            "reference": str(reference.resolve()),
            "candidate": str(candidate.resolve()),
            "prediction_view": precision,
            "recorded_selection_precisions": json.dumps(recorded_precision),
            "metric": m,
            "reference_value": left[m],
            "candidate_value": right[m],
            "difference": right[m] - left[m] if left[m] is not None else None,
            "ci_low": float(np.quantile(values[m], 0.025)) if values[m] else None,
            "ci_high": float(np.quantile(values[m], 0.975)) if values[m] else None,
            "direction": "candidate minus reference",
            "unit": "paired source_image",
            "objects": len(common),
            "sources": len(keys),
            "reference_excluded": len(a) - len(common),
            "candidate_excluded": len(b) - len(common),
            "cohort_sha256": identity(common),
            "eligible_class_ids_fixed": json.dumps(eligible),
            "minimum_support": minimum_support,
            "fixed_classes": 38,
            "resamples": resamples,
            "seed": seed,
            "confidence": 0.95,
            "interpretation": "VAL-only; selection optimism and seed variability excluded",
        }
        for m in METRICS
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--precision", choices=["selection", "fp32"], default="selection")
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--minimum-support", type=int, default=10)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output and (
        args.output.exists()
        or any(
            args.output.resolve().is_relative_to(r.resolve())
            for r in [args.reference, args.candidate]
        )
    ):
        parser.error("Output must be new and outside both completed run folders.")
    try:
        result = compare_runs(
            args.reference,
            args.candidate,
            precision=args.precision,
            resamples=args.resamples,
            seed=args.seed,
            minimum_support=args.minimum_support,
        )
    except (DataError, ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_csv(args.output, result)
    print(json.dumps(result, indent=2))
    return 0
