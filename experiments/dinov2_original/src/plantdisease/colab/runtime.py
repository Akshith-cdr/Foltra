"""Cache-only Colab workflow; CPU notebook validation is an explicit, labelled stub."""

import copy
import json
import os
import time
from pathlib import Path
from typing import Any

import torch
import yaml

from plantdisease.colab.bundle import extract_archive, verify_sums
from plantdisease.colab.telemetry import timed_cell  # noqa: F401 - notebook API
from plantdisease.data.cache import FrozenRelease, csv_rows, identity, validate_cache
from plantdisease.data.compositing import validate_composites
from plantdisease.data.datasets import CachedDataset
from plantdisease.data.images import read_rgb
from plantdisease.data.loaders import find_composite_cache
from plantdisease.data.records import sha256_file
from plantdisease.errors import DataError
from plantdisease.inference.ablations import run_suite
from plantdisease.inference.bundle import RunBundle
from plantdisease.inference.pseudo import pseudo_labels
from plantdisease.inference.runner import development_export
from plantdisease.reporting import write_json
from plantdisease.stage_b import find_crop_cache
from plantdisease.stage_b_config import load_settings
from plantdisease.training.config import data_settings, load_config
from plantdisease.training.engine import fit, seed_all
from plantdisease.training.model import build_model
from plantdisease.training.runner import IndexedView, subset_indices

FINAL_CONFIRMATION = "I CONFIRM ONE OFFICIAL PLANTDOC TEST RUN"


def unpack_bundles(source: Path, project: Path) -> dict[str, str]:
    sums = verify_sums(source)
    local = project.parent / "bundle_zips"
    local.mkdir(parents=True, exist_ok=True)
    result = {}
    import shutil

    for name, digest in sums.items():
        if not name.endswith(".zip"):
            continue
        path = local / name
        if not path.exists() or sha256_file(path) != digest:
            temporary = path.with_suffix(".copying")
            shutil.copyfile(source / name, temporary)
            if sha256_file(temporary) != digest:
                raise DataError(f"Copied zip checksum mismatch: {name}")
            os.replace(temporary, path)
        result[name] = extract_archive(path, project, digest)
        print(name, result[name], flush=True)
    return result


def configure(
    project: Path,
    drive: Path,
    *,
    cpu_test: bool = False,
    grad_scaler_init_scale: float | None = None,
) -> Path:
    """Only runtime YAML is changed; release/cache bytes and prepared labels stay frozen."""
    project, drive = project.resolve(), drive.resolve()
    raw_b = yaml.safe_load((project / "configs/stage_b.yaml").read_text())
    raw_b["paths"].update(
        dataset_root=os.environ.get(
            "PLANTDISEASE_DATASET_ROOT", str(drive / "optional_data/official_test")
        ),
        frozen_release="artifacts/stage_a_v1",
        release_reference="manifests/stage_a_v1/release_reference.json",
        output_root=os.environ.get("PLANTDISEASE_CACHE_ROOT", "artifacts/stage_b_v1"),
    )
    path_b = project / "configs/colab_data_runtime.yaml"
    path_b.write_text(yaml.safe_dump(raw_b, sort_keys=False))
    _, raw = load_config(project / "configs/stage_c.yaml")
    raw["paths"].update(
        data_config="configs/colab_data_runtime.yaml",
        output_root=str(drive / "runs"),
        model_cache="artifacts/model_cache",
    )
    raw["run"].update(device="cpu" if cpu_test else "cuda", workers=0 if cpu_test else 2)
    if grad_scaler_init_scale is not None:
        raw["training"]["grad_scaler_init_scale"] = grad_scaler_init_scale
    if cpu_test:
        raw["model"]["pretrained"] = False
        raw["evaluation"]["bootstrap_resamples"] = 10
    path = project / "configs/colab_training_runtime.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    load_config(path)
    (drive / "runs").mkdir(parents=True, exist_ok=True)
    return path


def verify_data(project: Path, *, composites: bool = False) -> dict[str, Any]:
    cfg = load_settings(project / "configs/colab_data_runtime.yaml")
    release = FrozenRelease(cfg)
    anchor = json.loads(cfg.reference.read_text()) if cfg.reference else {}
    if (
        sha256_file(project / "manifests/stage_a_v1/split_manifest.json")
        != anchor["membership_sha256"]
    ):
        raise DataError("Membership hash mismatch after extraction.")
    cache = find_crop_cache(cfg, release)
    crops = validate_cache(cache, release, deep=True)
    comp = None
    if composites:
        comp_root = find_composite_cache(cfg, release, cache)
        comp = len(validate_composites(comp_root, release, deep=True))
    report = {
        "status": "PASS",
        "frozen_release_sha256": release.digest,
        "crop_images_hashed": len(crops),
        "composites_hashed": comp,
        "prepare_invoked": False,
        "raw_dataset_required": False,
    }
    print(json.dumps(report, indent=2), flush=True)
    return report


def smoke(project: Path, config: Path, *, cpu_test: bool = False) -> dict[str, Any]:
    if not cpu_test and not torch.cuda.is_available():
        raise DataError("FAIL: GPU required for the real DINOv2 fp16 smoke.")
    torch.set_num_threads(2)
    _, raw = load_config(config)
    plan = yaml.safe_load((project / "configs/colab_plan.yaml").read_text())
    raw = copy.deepcopy(raw)
    raw["run"].update(preset="field_mix", seed=plan["smoke"]["seed"], workers=0)
    raw["training"].update(
        lp_epochs=0, ft_epochs=1, physical_batch=plan["smoke"]["physical_batch"]
    )
    raw["sampling"]["batches_per_epoch"] = 2 if cpu_test else plan["smoke"]["batches"]
    raw["evaluation"]["bootstrap_resamples"] = 10
    if cpu_test:
        raw["model"].update(name="tiny_vit_smoke", pretrained=False)
    gpu = "CPU VALIDATION STUB" if cpu_test else torch.cuda.get_device_name(0)
    smoke_identity = identity(
        {
            "config": raw,
            "runtime_data_yaml_sha256": sha256_file(
                project / "configs/colab_data_runtime.yaml"
            ),
            "anchor_sha256": sha256_file(
                project / "manifests/stage_a_v1/release_reference.json"
            ),
        }
    )
    # Preserve legacy paths and artifacts; explicit new settings get a fresh namespace.
    smoke_name = (
        f"_hardware_smoke_{smoke_identity[:12]}"
        if "grad_scaler_init_scale" in raw["training"]
        else "_hardware_smoke"
    )
    directory = project / raw["paths"]["output_root"] / smoke_name
    report_path = directory / "smoke.json"
    if report_path.exists():
        report: dict[str, Any] = json.loads(report_path.read_text())
        if report["gpu_name"] != gpu or report.get("config_sha256") != smoke_identity:
            raise DataError("GPU changed; choose a fresh smoke output directory.")
        print(json.dumps(report, indent=2), "\nPASS", flush=True)
        return report
    seed_all(raw["run"]["seed"])
    cfg = data_settings(project, raw)
    release = FrozenRelease(cfg)
    cache = find_crop_cache(cfg, release)
    train_base = CachedDataset(cfg, release, cache, "train")
    val_base = CachedDataset(cfg, release, cache, "val")
    train = IndexedView(train_base, subset_indices(train_base, training=True))
    val = IndexedView(val_base, subset_indices(val_base, training=False))
    context = {
        "transforms": cfg.section("transforms"),
        "settings": cfg.raw,
        "frozen_release_sha256": release.digest,
        "crop_receipt_sha256": sha256_file(cache / "receipt.json"),
        "composite_receipt_sha256": None,
        "label_map": json.loads(cfg.label_map.read_text()),
        "train_object_ids": [r["object_id"] for r in train.rows],
        "val_object_ids": [r["object_id"] for r in val.rows],
        "official_test_used": False,
        "tiny_model_real_subset": cpu_test,
    }
    resume = directory / "last.pt" if (directory / "last.pt").exists() else None
    model = build_model(
        raw["model"],
        project / raw["paths"]["model_cache"],
        tiny=cpu_test,
        resume=resume is not None,
    )
    if not cpu_test:
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    try:
        summary = fit(
            model, train, val, release.classes, raw, directory, context, resume=resume
        )
    except Exception:
        print("FAIL: hardware smoke; resolve the error before RUN_PLAN.", flush=True)
        raise
    events = [json.loads(s) for s in (directory / "events.jsonl").read_text().splitlines()]
    steps = [e for e in events if e.get("status") == "updated"]
    if (
        len(steps) != raw["sampling"]["batches_per_epoch"]
        or summary["history"][0]["skipped_steps"]
    ):
        raise DataError("FAIL: smoke has skipped/nonfinite or missing training updates.")
    timed = steps[1:]  # Exclude first optimizer allocation/warmup and worker startup.
    elapsed = sum(e["batch_seconds"] for e in timed)
    throughput = 32 * len(timed) / elapsed
    report = {
        "mode": "CPU_STUB_NO_GPU_FP16_TEST" if cpu_test else "REAL_DINOV2_FP16_GPU",
        "gpu_name": gpu,
        "config_sha256": smoke_identity,
        "architecture": raw["model"]["name"],
        "precision": summary["precision"],
        "logical_batch": 32,
        "physical_batch": steps[-1]["physical_batch"],
        "samples_per_second": throughput,
        "peak_allocated_bytes": None if cpu_test else torch.cuda.max_memory_allocated(),
        "oom_fallback_triggered": any(e.get("oom_retries", 0) for e in events)
        or any(e.get("event") == "optimizer_oom_epoch_rollback" for e in events),
        "estimated_training_minutes_per_epoch": 273 * 32 / throughput / 60,
        "wall_seconds_including_validation_checkpoint_io": time.perf_counter() - started,
        "estimate_excludes": "full VAL, export and Drive checkpoint writes; allow overhead",
        "timed_batches": len(timed),
        "status": "PASS",
        "gpu_fp16_tested": not cpu_test,
        "official_test_used": False,
    }
    write_json(report_path, report)
    print(json.dumps(report, indent=2), "\nPASS", flush=True)
    return report


def make_run_plan(
    project: Path,
    config: Path,
    toggles: dict[str, bool],
    smoke_report: dict[str, Any],
    *,
    cpu_test: bool = False,
    reference: str | None = None,
) -> dict[str, Any]:
    plan = yaml.safe_load((project / "configs/colab_plan.yaml").read_text())
    chosen = {k: v for k, v in plan["presets"].items() if toggles.get(k, False)}
    if not chosen:
        raise DataError("Enable at least one RUN_PLAN preset.")
    reference = reference or (
        plan["reference"] if plan["reference"] in chosen else next(iter(chosen))
    )
    if reference not in chosen:
        raise DataError("RUN_PLAN must include its configured reference preset.")
    if any(v["preset"] == "field_mix_compositing" for v in chosen.values()):
        cfg = load_settings(project / "configs/colab_data_runtime.yaml")
        release = FrozenRelease(cfg)
        find_composite_cache(cfg, release, find_crop_cache(cfg, release))
    matrix: dict[str, Any] = {
        "schema_version": 1,
        "training_config": str(config.relative_to(project)),
        "suite_id": "notebook_cpu" if cpu_test else plan["suite_id"],
        "seeds": [42] if cpu_test else plan["seeds"],
        "reference": reference,
        "bootstrap_resamples": 10 if cpu_test else plan["bootstrap_resamples"],
        "presets": chosen,
    }
    epochs = sum(v["epochs"]["lp"] + v["epochs"]["ft"] for v in chosen.values())
    estimate = (
        epochs * len(matrix["seeds"]) * smoke_report["estimated_training_minutes_per_epoch"]
    )
    print("LP/FT epochs per preset:", {k: v["epochs"] for k, v in chosen.items()})
    print(f"Estimated training total: {estimate:.1f} minutes + VAL/Drive/export overhead.")
    if cpu_test:
        print("CPU STUB: this estimate is not a T4 estimate; each run uses one tiny epoch.")
    return matrix


def run_plan(
    project: Path, matrix: dict[str, Any], *, cpu_test: bool = False
) -> list[dict[str, Any]]:
    torch.set_num_threads(2)
    return run_suite(project, matrix, resume=True, smoke=cpu_test)


def show_results(project: Path, matrix: dict[str, Any]) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _, raw = load_config(project / matrix["training_config"])
    output = project / raw["paths"]["output_root"]
    suite = output / matrix["suite_id"]
    rows = csv_rows(suite / "comparison.csv")
    for row in rows:
        print(
            {
                key: row[key]
                for key in [
                    "preset",
                    "seed",
                    "plantdoc_val_macro_f1",
                    "plantdoc_val_accuracy",
                    "delta_macro_f1_ci_low",
                    "delta_macro_f1_ci_high",
                ]
            }
        )
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for seed in matrix["seeds"]:
        for preset in matrix["presets"]:
            run_id = f"{matrix['suite_id']}_{preset}_s{seed}"
            history = json.loads((output / run_id / "history.json").read_text())
            per_run, run_axes = plt.subplots(1, 2, figsize=(8, 3))
            run_axes[0].plot(
                [v["epoch"] + 1 for v in history], [v["mean_loss"] for v in history], marker="o"
            )
            run_axes[1].plot(
                [v["epoch"] + 1 for v in history],
                [v["plantdoc_val_macro_f1"] for v in history],
                marker="o",
            )
            run_axes[0].set(title="Training loss", xlabel="Epoch")
            run_axes[1].set(title="PlantDoc VAL macro-F1", xlabel="Epoch")
            per_run.suptitle(run_id)
            per_run.tight_layout()
            per_run.savefig(output / run_id / "curves.png", dpi=140)
            plt.close(per_run)
            axes[0].plot(
                [v["epoch"] + 1 for v in history],
                [v["mean_loss"] for v in history],
                marker="o",
                label=run_id,
            )
            axes[1].plot(
                [v["epoch"] + 1 for v in history],
                [v["plantdoc_val_macro_f1"] for v in history],
                marker="o",
                label=run_id,
            )
    axes[0].set(title="Training loss", xlabel="Epoch")
    axes[1].set(title="PlantDoc VAL fixed-38 macro-F1", xlabel="Epoch")
    axes[1].legend(fontsize=6)
    figure.tight_layout()
    figure.savefig(suite / "curves.png", dpi=140)
    plt.close(figure)
    return Path(suite)


def selected_bundle(project: Path, matrix: dict[str, Any]) -> RunBundle:
    # Explicit reference preset and first configured seed; no best-seed cherry-picking.
    _, raw = load_config(project / matrix["training_config"])
    name = f"{matrix['suite_id']}_{matrix['reference']}_s{matrix['seeds'][0]}"
    return RunBundle(project, project / raw["paths"]["output_root"] / name / "best.pt")


def calibrate_demo(bundle: RunBundle) -> Path:
    output = bundle.directory / "calibration"
    report = bundle.calibrate(output)
    print(
        "OPTIMISTIC same-VAL calibration:",
        {
            "nll_before": report["before"]["nll"],
            "nll_after": report["after"]["nll"],
            "ece_before": report["before"]["ece"],
            "ece_after": report["after"]["ece"],
            "coverage": report["selection"]["coverage"],
            "target_met": report["selection"]["target_met"],
        },
    )
    # Use an already encoded validation crop directly, without a second JPEG round trip.
    logits, _, rows = bundle.validation_logits()
    from plantdisease.inference.calibration import probabilities

    probs = probabilities(logits[:1], report["temperature"])[0]
    values, ids = probs.topk(3)
    print(
        "VAL API-equivalent cache result:",
        rows[0]["object_id"],
        [(bundle.release.classes[int(i)], float(v)) for v, i in zip(values, ids, strict=True)],
    )
    index = {r["object_id"]: r for r in csv_rows(bundle.cache / "index.csv")}
    image = read_rgb(bundle.cache / index[rows[0]["object_id"]]["cache_path"])[0]
    print(
        "Public image API demo (re-encoded input crop):",
        bundle.predictor(output / "calibration.json").predict(image)[0],
    )
    return output / "calibration.json"


def export_selected(bundle: RunBundle, *, cpu_test: bool = False) -> dict[str, Any]:
    existing = bundle.directory / "export/export.json"
    if existing.is_file():
        saved: dict[str, Any] = json.loads(existing.read_text())
        if saved["source_run_checkpoint_sha256"] == bundle.digest:
            print("Reusing completed export for the same best checkpoint.")
            return saved
    report = development_export(
        bundle,
        bundle.directory / "export",
        {
            "opset": 17,
            "atol": 1e-4,
            "rtol": 1e-4,
            "warmup": 1 if cpu_test else 3,
            "repeats": 2 if cpu_test else 10,
        },
    )
    print("ONNX:", report["onnx"]["status"], "TorchScript:", report["torchscript"]["status"])
    return report


def optional_pseudo(
    bundle: RunBundle, calibration: Path, drive: Path, *, enabled: bool = False
) -> dict[str, Any]:
    result = pseudo_labels(
        bundle.predictor(calibration),
        drive / "optional_data/unlabeled",
        bundle.directory / "pseudo/proposals.csv",
        bundle.protected_sources(),
        enabled=enabled,
        checkpoint_sha256=bundle.digest,
        calibration_sha256=sha256_file(calibration),
    )
    print(result)
    return result


def final_test(bundle: RunBundle, calibration: Path, confirmation: str) -> str:
    print("FINAL TEST can only run once per run-id; existing one-shot guard remains active.")
    if confirmation != FINAL_CONFIRMATION:
        print("SKIPPED: exact FINAL_TEST_CONFIRMATION string not set; no test data accessed.")
        return "SKIPPED"
    from plantdisease.inference.final_test import official_factory, one_shot

    bundle.predictor(calibration)
    root = bundle.project / bundle.raw["paths"]["output_root"] / "official_test_uses"
    one_shot(
        root,
        bundle.directory.name,
        bundle.checkpoint,
        official_factory(bundle),
        json.loads(calibration.read_text()),
        bundle.release.classes,
    )
    return "COMPLETED"
