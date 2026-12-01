"""Explicit one-shot official-test consumer. Never invoked by training or calibration."""

import argparse
import fcntl
import json
import os
import re
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from plantdisease.data.cache import identity, safe_path
from plantdisease.data.images import read_rgb
from plantdisease.data.labels import load_labels
from plantdisease.data.records import Asset, read_annotations, sha256_file
from plantdisease.errors import DataError
from plantdisease.inference.bundle import RunBundle
from plantdisease.inference.calibration import calibration_metrics, probabilities
from plantdisease.inference.predict import prepare_image
from plantdisease.reporting import write_csv, write_json
from plantdisease.training.metrics import bootstrap, metrics

TestFactory = Callable[[], tuple[Tensor, Tensor, list[dict[str, Any]]]]


def one_shot(
    root: Path,
    run_id: str,
    checkpoint: Path,
    factory: TestFactory,
    calibration: dict[str, Any],
    classes: list[str],
    *,
    force: bool = False,
    resamples: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,100}", run_id):
        raise DataError("Run ID must be a simple name.")
    if len(classes) != 38:
        raise DataError("Official evaluation requires the fixed 38-class label map.")
    digest = sha256_file(checkpoint)
    if calibration["checkpoint_sha256"] != digest:
        raise DataError("Calibration checkpoint identity mismatch.")
    root.mkdir(parents=True, exist_ok=True)
    log = root / f"{run_id}.jsonl"
    # Serializes attempts, including --force, and protects the refusal check from races.
    with (root / f"{run_id}.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        previous = (
            [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
        )
        attempts = [r for r in previous if r["event"] == "started"]
        if attempts and not force:
            raise DataError(f"Official test already requested for {run_id}; --force required.")
        attempt = len(attempts) + 1

        def record(event: str, **details: Any) -> None:
            with log.open("a") as stream:
                stream.write(
                    json.dumps(
                        {
                            "event": event,
                            "run_id": run_id,
                            "attempt": attempt,
                            "force": force,
                            "checkpoint_sha256": digest,
                            "calibration_sha256": identity(calibration),
                            "utc": datetime.now(UTC).isoformat(),
                            **details,
                        },
                        allow_nan=False,
                    )
                    + "\n"
                )
                stream.flush()
                os.fsync(stream.fileno())

        # Claim before the factory opens any test image/annotation. Failed uses also count.
        record("started")
        output = root / f"{run_id}_attempt_{attempt:03d}"
        try:
            logits, truth, rows = factory()
            if (
                len(rows) != len(truth)
                or logits.shape != (len(rows), 38)
                or any(r["role"] != "test_locked" or r["origin"] != "pd_test" for r in rows)
                or len({r["object_id"] for r in rows}) != len(rows)
            ):
                raise DataError(
                    "Final evaluator requires distinct locked official-test objects."
                )
            temperature = calibration["temperature"]
            probs = probabilities(logits, temperature)
            predicted = probs.argmax(1).tolist()
            y = truth.tolist()
            result = metrics(y, predicted, 38, minimum=1)
            supported = [r["class_id"] for r in result["per_class"] if r["support"]]
            result.update(
                {
                    "macro_f1_test_supported_classes": result["macro_f1_support_ge_minimum"],
                    "test_supported_class_ids": supported,
                    "unsupported_classes": [
                        classes[i] for i in range(38) if i not in supported
                    ],
                    "unsupported_display": "N/A",
                    "calibrated": calibration_metrics(
                        logits, truth, temperature, calibration.get("ece_bins", 15)
                    ),
                    "bootstrap": bootstrap(
                        y,
                        predicted,
                        [r["source_id"] for r in rows],
                        classes=38,
                        minimum=1,
                        resamples=resamples,
                        seed=seed,
                    ),
                    "checkpoint_sha256": digest,
                    "calibration_sha256": identity(calibration),
                    "run_id": run_id,
                    "attempt": attempt,
                    "temperature_source": "PlantDoc VAL; optimistic selection/calibration",
                    "test_used_for_fitting_or_selection": False,
                }
            )
            result["bootstrap"]["supported_class_macro_f1_interval"] = result["bootstrap"][
                "intervals"
            ]["macro_f1_support_ge_minimum"]
            for r in result["per_class"]:
                r["class_name"] = classes[r["class_id"]]
                if not r["support"]:
                    r["f1"] = None
                r["display_accuracy"] = r["accuracy"] if r["support"] else "N/A"
            output.mkdir()
            write_csv(
                output / "predictions.csv",
                [
                    {
                        **row,
                        "target": y[i],
                        "predicted": predicted[i],
                        "confidence": float(probs[i].max()),
                        "logits": json.dumps(logits[i].tolist()),
                        "probabilities": json.dumps(probs[i].tolist()),
                    }
                    for i, row in enumerate(rows)
                ],
            )
            write_csv(output / "per_class.csv", result["per_class"])
            write_csv(
                output / "confusion.csv",
                [
                    {"class_name": classes[i], **dict(zip(classes, values, strict=True))}
                    for i, values in enumerate(result["confusion_matrix"])
                ],
            )
            write_json(output / "metrics.json", result)
            record("completed", output=output.name, objects=len(rows))
            return result
        except Exception as exc:
            record("failed", error=f"{type(exc).__name__}: {exc}")
            raise


def official_factory(bundle: RunBundle) -> TestFactory:
    # Prerequisites only: do not open test images/annotations before the guard.
    # Constructing the factory must fail BEFORE one_shot records a started use.
    for path, exists, description in [
        (
            bundle.cfg.dataset / "plantdoc/test/img",
            (bundle.cfg.dataset / "plantdoc/test/img").is_dir(),
            "official test image folder",
        ),
        (
            bundle.cfg.dataset / "plantdoc/test/ann",
            (bundle.cfg.dataset / "plantdoc/test/ann").is_dir(),
            "official test annotation folder",
        ),
        (bundle.cfg.label_map, bundle.cfg.label_map.is_file(), "label map"),
        (bundle.checkpoint, bundle.checkpoint.is_file(), "checkpoint"),
    ]:
        if not exists:
            raise DataError(f"Missing {description}: {path}; final-test guard not consumed.")

    def read_and_predict() -> tuple[Tensor, Tensor, list[dict[str, Any]]]:
        # Use frozen source metadata; do not collect or hash other datasets again.
        sources = [
            r
            for r in bundle.protected_sources()
            if r["origin"] == "pd_test" and r["role"] == "test_locked"
        ]
        if not sources:
            raise DataError("No frozen official test metadata.")
        assets = [Asset(r["source_id"], r["path"], "pd_test") for r in sources]
        _, mappings = load_labels(bundle.cfg.label_map)
        rows, _ = read_annotations(bundle.cfg.dataset, assets, mappings, split="test")
        by_source = {r["source_id"]: r for r in sources}
        outputs = []
        for row in rows:
            source = by_source[row["source_id"]]
            path = safe_path(bundle.cfg.dataset, row["image_path"])
            if sha256_file(path) != source["sha256"]:
                raise DataError("Official test image differs from frozen Stage A hash.")
            image = read_rgb(path)[0]
            if image.size != (row["width"], row["height"]):
                raise DataError("Official test annotation/EXIF dimensions disagree.")
            box = [row[k] for k in ["left", "top", "right", "bottom"]]
            x = prepare_image(
                image, bundle.cfg.section("cache"), bundle.cfg.section("transforms"), box
            )
            with torch.inference_mode():
                outputs.append(bundle.model(x.unsqueeze(0)).cpu())
            row["role"] = "test_locked"
        return torch.cat(outputs), torch.tensor([r["target_index"] for r in rows]), rows

    return read_and_predict


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--resamples", type=int, default=500)
    args = parser.parse_args()
    torch.set_num_threads(2)
    bundle = RunBundle(args.project, args.checkpoint)
    bundle.predictor(args.calibration)  # Full identity validation, no fitting.
    result = one_shot(
        bundle.project / bundle.raw["paths"]["output_root"] / "official_test_uses",
        args.run_id,
        args.checkpoint,
        official_factory(bundle),
        json.loads(args.calibration.read_text()),
        bundle.release.classes,
        force=args.force,
        resamples=args.resamples,
    )
    print(
        json.dumps(
            {
                k: result[k]
                for k in ["accuracy", "macro_f1_all_classes", "macro_f1_test_supported_classes"]
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
