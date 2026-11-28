"""Sequential resumable multi-seed VAL-only ablations with paired source CIs."""

import argparse
import copy
import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml

from plantdisease.data.cache import identity
from plantdisease.errors import DataError
from plantdisease.inference.bundle import RunBundle
from plantdisease.inference.calibration import paired_bootstrap
from plantdisease.reporting import write_csv, write_json
from plantdisease.training.config import load_config
from plantdisease.training.metrics import metrics

Train = Callable[[Path, Path, str, Path, bool], None]


def launch(
    project: Path, config: Path, run_id: str, run: Path, resume: bool, *, smoke: bool = False
) -> None:
    command = [
        sys.executable,
        "-m",
        "plantdisease.training.runner",
        "smoke" if smoke else "train",
        "--config",
        str(config),
        "--project-root",
        str(project),
        "--run-id",
        run_id,
    ]
    if smoke:
        command += [
            "--smoke-report",
            str(config.parent.parent / "smoke_reports" / f"{run_id}.json"),
        ]
    if resume and (run / "last.pt").exists():
        command += ["--resume", str(run / "last.pt")]
    subprocess.run(command, cwd=project, check=True)


def compare_predictions(
    predictions: dict[str, list[dict[str, str]]],
    reference: str,
    *,
    resamples: int = 500,
    seed: int = 42,
) -> list[dict[str, Any]]:
    if reference not in predictions:
        raise DataError("Missing reference preset.")
    indexed = {}
    for name, rows in predictions.items():
        if (
            not rows
            or any(r["role"] != "val" or r["origin"] != "pd_train" for r in rows)
            or len({r["object_id"] for r in rows}) != len(rows)
        ):
            raise DataError("Ablation comparison accepts distinct PlantDoc VAL objects only.")
        indexed[name] = {r["object_id"]: r for r in rows}
    common = sorted(set.intersection(*(set(v) for v in indexed.values())))
    if not common:
        raise DataError("Presets have no common PlantDoc VAL cohort.")
    ref = indexed[reference]
    for objects in indexed.values():
        for oid in common:
            if any(objects[oid][k] != ref[oid][k] for k in ["target", "source_id"]):
                raise DataError("Paired VAL truth/source mismatch.")
    truth = [int(ref[oid]["target"]) for oid in common]
    source = [ref[oid]["source_id"] for oid in common]
    ref_pred = [int(ref[oid]["predicted"]) for oid in common]
    report = []
    for name, objects in indexed.items():
        full = metrics(
            [int(r["target"]) for r in objects.values()],
            [int(r["predicted"]) for r in objects.values()],
        )
        paired = paired_bootstrap(
            truth,
            ref_pred,
            [int(objects[o]["predicted"]) for o in common],
            source,
            resamples=resamples,
            seed=seed,
        )
        report.append(
            {
                "preset": name,
                "reference": reference,
                "seed": seed,
                "plantdoc_val_macro_f1": full["macro_f1_all_classes"],
                "plantdoc_val_accuracy": full["accuracy"],
                "full_val_objects": len(objects),
                "paired_common_objects": len(common),
                "excluded_from_paired": len(objects) - len(common),
                "paired_cohort_sha256": identity(common),
                "delta_macro_f1": paired["difference"]["macro_f1_all_classes"],
                "delta_macro_f1_ci_low": paired["intervals"]["macro_f1_all_classes"][0],
                "delta_macro_f1_ci_high": paired["intervals"]["macro_f1_all_classes"][1],
                "delta_accuracy": paired["difference"]["accuracy"],
                "delta_accuracy_ci_low": paired["intervals"]["accuracy"][0],
                "delta_accuracy_ci_high": paired["intervals"]["accuracy"][1],
                "ci_unit": "paired source_image; common cohort across all presets",
            }
        )
    return report


def run_suite(
    project: Path,
    matrix: dict[str, Any],
    *,
    resume: bool = False,
    train: Train | None = None,
    smoke: bool = False,
    collect: Callable[[Path, Path], list[dict[str, str]]] | None = None,
) -> list[dict[str, Any]]:
    if (
        matrix.get("schema_version", 1) != 1
        or type(matrix["bootstrap_resamples"]) is not int
        or matrix["bootstrap_resamples"] < 1
    ):
        raise DataError("Invalid ablation schema or bootstrap resamples.")
    _, base = load_config(project / matrix["training_config"])
    root = (project / base["paths"]["output_root"]).resolve()
    suite_id = matrix["suite_id"]
    import re

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,60}", suite_id):
        raise DataError("Suite ID must be a simple name.")
    if (
        not matrix["seeds"]
        or len(set(matrix["seeds"])) != len(matrix["seeds"])
        or any(type(s) is not int or not 0 <= s < 2**31 for s in matrix["seeds"])
        or matrix["reference"] not in matrix["presets"]
    ):
        raise DataError("Invalid suite seeds/reference.")
    directory = root / suite_id
    receipt = directory / "suite.json"
    suite_identity = {"matrix": matrix, "smoke": smoke}
    if receipt.exists() and (not resume or json.loads(receipt.read_text()) != suite_identity):
        raise DataError("Existing suite requires --resume and the identical matrix.")
    directory.mkdir(parents=True, exist_ok=True)
    write_json(receipt, suite_identity)
    configs = directory / "configs"
    configs.mkdir(exist_ok=True)
    comparison = []
    for seed in matrix["seeds"]:
        predictions = {}
        for name, options in matrix["presets"].items():
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,30}", name):
                raise DataError("Invalid preset name.")
            raw = copy.deepcopy(base)
            raw["run"].update(seed=seed, preset=options["preset"])
            if "epochs" in options:
                epochs = options["epochs"]
                if (
                    set(epochs) != {"lp", "ft"}
                    or any(type(v) is not int or v < 0 for v in epochs.values())
                    or sum(epochs.values()) < 1
                ):
                    raise DataError("Preset epochs need nonnegative lp/ft and positive total.")
                raw["training"].update(lp_epochs=epochs["lp"], ft_epochs=epochs["ft"])
            for key, value in options.get("overrides", {}).items():
                if key not in {
                    "labels.exclude_hypothesis_healthy",
                    "labels.exclude_hypothesis_specificity",
                    "sampling.class_balance_power",
                    "augmentation.crop_scale",
                }:
                    raise DataError(f"Unsupported ablation override: {key}")
                section, field = key.split(".")
                raw[section][field] = value
            run_id = f"{suite_id}_{name}_s{seed}"
            path = configs / f"{run_id}.yaml"
            content = yaml.safe_dump(raw, sort_keys=False)
            if path.exists() and path.read_text() != content:
                raise DataError("Ablation base configuration changed; use a new suite ID.")
            path.write_text(content)
            load_config(path)  # Validate every override before a training subprocess.
            run = root / run_id
            if train is None:
                launch(project, path, run_id, run, resume, smoke=smoke)
            else:
                train(project, path, run_id, run, resume)
            if collect is None:
                bundle = RunBundle(project, run / "best.pt")
                logits, truth, rows = bundle.validation_logits()
                predictions[name] = [
                    {
                        **r,
                        "target": str(int(truth[i])),
                        "predicted": str(int(logits[i].argmax())),
                    }
                    for i, r in enumerate(rows)
                ]
            else:
                predictions[name] = collect(project, run)
            write_csv(directory / f"{name}_s{seed}_val.csv", predictions[name])
        comparison += compare_predictions(
            predictions, matrix["reference"], resamples=matrix["bootstrap_resamples"], seed=seed
        )
        write_csv(directory / "comparison.csv", comparison)
    write_json(
        directory / "comparison_notes.json",
        {
            "official_test_used": False,
            "tiny_model_real_subset_smoke": smoke,
            "selection_and_comparison_set": "PlantDoc VAL (optimistic)",
            "pairing": "same seed and source draws; common objects across all presets",
            "full_scores": "each run's configured VAL view; H?/S? views can differ",
            "differences": "common cohort only, denominator fixed at 38",
            "seeds": matrix["seeds"],
            "intervals": "per seed; no across-seed generalization claim",
        },
    )
    return comparison


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/stage_d_ablations.yaml"))
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    import torch

    torch.set_num_threads(2)
    result = run_suite(
        args.project,
        yaml.safe_load(args.config.read_text()),
        resume=args.resume,
        smoke=args.smoke,
    )
    print(f"Completed {len(result)} preset/seed comparisons.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
