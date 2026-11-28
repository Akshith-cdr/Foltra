"""Transactional logical batches, epoch checkpoints, LP-FT and development metrics."""

import gc
import json
import math
import os
import platform
import random
import shutil
import time
from importlib.metadata import distributions
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.amp.grad_scaler import GradScaler
from torch.utils.data import DataLoader

from plantdisease.data.augment import cutmix
from plantdisease.data.datasets import seed_worker
from plantdisease.data.sampling import DomainBatchSampler
from plantdisease.environment import active_versions
from plantdisease.errors import DataError
from plantdisease.reporting import write_csv, write_json
from plantdisease.training.checkpoint import (
    atomic_save,
    read_checkpoint,
    restore_rng,
    rng_state,
)
from plantdisease.training.config import config_hash
from plantdisease.training.metrics import bootstrap, metrics
from plantdisease.training.model import WarmupCosine, parameter_groups, set_phase


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


def scaler_for(device: torch.device, init_scale: float = 65536.0) -> GradScaler:
    return GradScaler("cuda", init_scale=init_scale, enabled=device.type == "cuda")


def event(path: Path, value: dict[str, Any]) -> None:
    with path.open("a") as stream:
        stream.write(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")


def logical_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    images: torch.Tensor,
    targets: torch.Tensor,
    device: torch.device,
    physical: int,
    settings: dict[str, Any],
) -> dict[str, Any]:
    """Activation OOM retries discard partial gradients and replay the logical batch.

    An optimizer-update OOM propagates to fit(), which restores the last atomic
    epoch checkpoint before retrying the epoch at a smaller physical batch.
    """
    original_rng = rng_state()
    oom_retries = 0
    while True:
        optimizer.zero_grad(set_to_none=True)
        loss_total = 0.0
        unscaled = False
        try:
            for start in range(0, len(images), physical):
                end = min(start + physical, len(images))
                x, y = images[start:end].to(device), targets[start:end].to(device)
                with torch.autocast(
                    device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"
                ):
                    logits = model(x)
                    smooth = (
                        y * (1 - settings["label_smoothing"])
                        + settings["label_smoothing"] / y.shape[1]
                    )
                    loss = -(smooth * torch.log_softmax(logits.float(), dim=1)).sum(1).mean()
                if not bool(torch.isfinite(loss)):
                    optimizer.zero_grad(set_to_none=True)
                    if scaler.is_enabled():
                        scaler.scale(loss)  # Initialize scale before an explicit backoff.
                        scaler.update(new_scale=max(1.0, scaler.get_scale() / 2))
                    return {
                        "status": "skipped_nonfinite_loss",
                        "loss": None,
                        "physical_batch": physical,
                        "oom_retries": oom_retries,
                    }
                fraction = (end - start) / len(images)
                scaler.scale(loss * fraction).backward()
                loss_total += float(loss.detach()) * fraction
            scaler.unscale_(optimizer)
            unscaled = True
            norm = torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], settings["gradient_clip"]
            )
            finite = bool(torch.isfinite(norm))
        except torch.cuda.OutOfMemoryError:
            optimizer.zero_grad(set_to_none=True)
            if unscaled and scaler.is_enabled():
                state = scaler.state_dict()
                scaler.update(new_scale=scaler.get_scale())
                scaler.load_state_dict(state)
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if physical == 1:
                raise DataError(
                    "CUDA OOM at physical batch 1. No update saved; resume the last checkpoint."
                ) from None
            physical = max(1, physical // 2)
            oom_retries += 1
            restore_rng(original_rng)
            continue
        if not finite:
            optimizer.zero_grad(set_to_none=True)
            scaler.update()
            return {
                "status": "skipped_nonfinite_gradient",
                "loss": None,
                "physical_batch": physical,
                "oom_retries": oom_retries,
            }
        # Outside the local retry handler: this may have partially mutated optimizer
        # state if it OOMs. fit restores the complete last checkpoint, never reuses it.
        scaler.step(optimizer)
        scaler.update()
        return {
            "status": "updated",
            "loss": loss_total,
            "gradient_norm": float(norm),
            "physical_batch": physical,
            "oom_retries": oom_retries,
        }


def evaluate(
    model: nn.Module,
    dataset: Any,
    classes: list[str],
    device: torch.device,
    physical: int,
    options: dict[str, Any],
    seed: int,
    directory: Path,
) -> dict[str, Any]:
    if any(r["role"] != "val" or r["origin"] not in {"pd_train", "pv"} for r in dataset.rows):
        raise DataError(
            "Evaluation accepts VAL metadata only; locked rows rejected before inference."
        )
    model.eval()
    rows: list[dict[str, Any]] = []
    loader = DataLoader(
        dataset,
        batch_size=physical,
        shuffle=False,
        num_workers=0,
        generator=torch.Generator().manual_seed(seed),
    )
    with torch.inference_mode():
        for batch in loader:
            start = 0
            while start < len(batch["target"]):
                end = min(start + physical, len(batch["target"]))
                try:
                    with torch.autocast(
                        device_type=device.type,
                        dtype=torch.float16,
                        enabled=device.type == "cuda",
                    ):
                        logits = model(batch["image"][start:end].to(device)).float().cpu()
                except torch.cuda.OutOfMemoryError:
                    if physical == 1:
                        raise DataError(
                            "Evaluation OOM at physical batch 1; no test data was used."
                        ) from None
                    physical = max(1, physical // 2)
                    torch.cuda.empty_cache()
                    continue
                if not bool(torch.isfinite(logits).all()):
                    raise DataError(
                        "Nonfinite validation logits; no valid selection metric released."
                    )
                probabilities = logits.softmax(1)
                for j, i in enumerate(range(start, end)):
                    row = dataset.rows[int(batch["row_index"][i])]
                    if row["role"] != "val" or row["origin"] not in {"pd_train", "pv"}:
                        raise DataError(
                            "Evaluation is restricted to frozen development VAL rows."
                        )
                    rows.append(
                        {
                            "object_id": row["object_id"],
                            "source_id": row["source_id"],
                            "origin": row["origin"],
                            "role": "val",
                            "original_label": row["original_label"],
                            "mapped_label": row["mapped_label"],
                            "status": row["status"],
                            "target_index": int(batch["target"][i]),
                            "prediction": int(probabilities[j].argmax()),
                            "confidence": float(probabilities[j].max()),
                            "logits": json.dumps(logits[j].tolist()),
                            "probabilities": json.dumps(probabilities[j].tolist()),
                        }
                    )
                start = end
    write_csv(directory / "predictions.csv", rows)
    result: dict[str, Any] = {
        "selection": "plantdoc_val.macro_f1_all_classes",
        "physical_batch": physical,
    }
    for origin, name in [("pd_train", "plantdoc_val"), ("pv", "plantvillage_val")]:
        selected = [r for r in rows if r["origin"] == origin]
        if not selected:
            if origin == "pd_train":
                raise DataError(
                    "PlantDoc VAL is required for checkpoint selection, including baseline."
                )
            result[name] = {"status": "ABSENT"}
            continue
        truth = [r["target_index"] for r in selected]
        predicted = [r["prediction"] for r in selected]
        report = metrics(truth, predicted, len(classes), options["minimum_support"])
        report["bootstrap"] = bootstrap(
            truth,
            predicted,
            [r["source_id"] for r in selected],
            classes=len(classes),
            minimum=options["minimum_support"],
            resamples=options["bootstrap_resamples"],
            seed=seed,
        )
        for cls in report["per_class"]:
            cls["class_name"] = classes[cls["class_id"]]
        write_csv(directory / f"{name}_per_class.csv", report["per_class"])
        matrix = [
            {"true_class": cls, **dict(zip(classes, values, strict=True))}
            for cls, values in zip(classes, report["confusion_matrix"], strict=True)
        ]
        write_csv(directory / f"{name}_confusion.csv", matrix)
        result[name] = report
    write_json(directory / "metrics.json", result)
    return result


def environment_info(device: torch.device, raw: dict[str, Any]) -> dict[str, Any]:
    """Record active imports separately from potentially duplicated distribution metadata."""
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "active_versions": active_versions(),
        "grad_scaler_init_scale": raw["training"].get("grad_scaler_init_scale", 65536.0),
        "cuda_build": torch.version.cuda,
        "device": str(device),
        "precision": "fp16" if device.type == "cuda" else "fp32",
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "packages": {
            d.metadata["Name"]: d.version for d in distributions() if d.metadata["Name"]
        },
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "crop_scale": raw["augmentation"]["crop_scale"],
    }


def fit(
    model: nn.Module,
    train_data: Any,
    val_data: Any,
    classes: list[str],
    raw: dict[str, Any],
    directory: Path,
    data_context: dict[str, Any],
    *,
    resume: Path | None = None,
    stop_after: int | None = None,
    compact_outputs: bool = False,
) -> dict[str, Any]:
    """Resume from the last complete epoch, including across the LP -> FT boundary."""
    device_name = raw["run"]["device"]
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise DataError("CUDA requested but unavailable; select cpu for smoke or use Colab T4.")
    model.to(device)
    settings = raw["training"]
    total_epochs = settings["lp_epochs"] + settings["ft_epochs"]
    digest = config_hash(raw, data_context)
    phase = "lp" if settings["lp_epochs"] else "ft"
    physical = settings["physical_batch"]
    initial_scale = settings.get("grad_scaler_init_scale", 65536.0)
    scaler = scaler_for(device, initial_scale)
    optimizer: torch.optim.Optimizer
    scheduler: WarmupCosine

    def make_optimizer(chosen: str) -> tuple[torch.optim.Optimizer, WarmupCosine]:
        set_phase(model, chosen)
        opt = torch.optim.AdamW(parameter_groups(model, chosen, settings), foreach=False)
        steps = settings[f"{chosen}_epochs"] * raw["sampling"]["batches_per_epoch"]
        return opt, WarmupCosine(opt, steps, math.floor(steps * settings["warmup_fraction"]))

    optimizer, scheduler = make_optimizer(phase)
    epoch, best = 0, None
    history: list[dict[str, Any]] = []

    def state(completed_epoch: int) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "config_hash": digest,
            "epoch": completed_epoch,
            "phase": phase,
            "best_metric": best,
            "history": history,
            "physical_batch": physical,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "rng": rng_state(),
            "precision": "fp16" if device.type == "cuda" else "fp32",
            "sampler_next_epoch": completed_epoch + 1,
        }

    def restore(path: Path) -> None:
        nonlocal optimizer, scheduler, epoch, phase, physical, best, history
        saved = read_checkpoint(path)
        if saved["config_hash"] != digest:
            raise DataError(
                "Resume config/data identity hash mismatch; use the original run settings."
            )
        phase = saved["phase"]
        optimizer, scheduler = make_optimizer(phase)
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
        epoch, physical = saved["epoch"] + 1, saved["physical_batch"]
        best, history = saved["best_metric"], saved["history"]
        restore_rng(saved["rng"])

    if resume is not None:
        if directory.resolve() != resume.resolve().parent:
            raise DataError("Resume must continue in the checkpoint's original run directory.")
        restore(resume)
        event(
            directory / "events.jsonl",
            {"event": "resumed", "next_epoch": epoch, "config_hash": digest},
        )
    else:
        if directory.exists():
            raise DataError(
                "Run directory already exists. Choose a new run ID or explicitly --resume."
            )
        directory.mkdir(parents=True)
        write_json(directory / "config.json", raw)
        write_json(directory / "data_config.json", data_context)
        write_json(
            directory / "label_map.json",
            data_context.get("label_map", {"version": 1, "shared_classes": classes}),
        )
        write_json(directory / "environment.json", environment_info(device, raw))
        atomic_save(directory / "last.pt", state(-1))
    preset = raw["presets"][raw["run"]["preset"]]
    while epoch < total_epochs and (stop_after is None or epoch < stop_after):
        desired = "lp" if epoch < settings["lp_epochs"] else "ft"
        if desired != phase:
            phase = desired
            optimizer, scheduler = make_optimizer(phase)
            atomic_save(directory / "last.pt", state(epoch - 1))
        set_phase(model, phase)
        groups = [{k: v for k, v in g.items() if k != "params"} for g in optimizer.param_groups]
        write_json(directory / f"optimizer_groups_{phase}.json", groups)
        sampler = DomainBatchSampler(
            train_data.rows,
            plantdoc=preset["plantdoc"],
            plantvillage=preset["plantvillage"],
            batches=raw["sampling"]["batches_per_epoch"],
            seed=raw["run"]["seed"],
            class_balance_power=raw["sampling"]["class_balance_power"],
        )
        sampler.set_epoch(epoch)
        workers = raw["run"]["workers"]
        # Epoch-specific generator + nonpersistent workers means restart has the same
        # worker augmentation streams. No hidden persistent-worker RNG is discarded.
        loader = DataLoader(
            train_data,
            batch_sampler=sampler,
            num_workers=workers,
            worker_init_fn=seed_worker,
            persistent_workers=False,
            multiprocessing_context="spawn" if workers else None,
            generator=torch.Generator().manual_seed(raw["run"]["seed"] + epoch),
        )
        losses, skipped, updates = [], 0, 0
        previous_batch_end = time.perf_counter()
        try:
            for number, batch in enumerate(loader):
                observed = {
                    origin: batch["origin"].count(origin) for origin in ["pd_train", "pv"]
                }
                if observed != {"pd_train": preset["plantdoc"], "pv": preset["plantvillage"]}:
                    raise DataError("Logical source-domain batch ratio changed.")
                mix = data_context["transforms"]
                mixed = cutmix(
                    batch["image"],
                    batch["target"],
                    len(classes),
                    probability=mix["cutmix_probability"],
                    alpha=mix["cutmix_alpha"],
                    seed=raw["run"]["seed"] + epoch * len(sampler) + number,
                )
                result = logical_step(
                    model,
                    optimizer,
                    scaler,
                    mixed["images"],
                    mixed["targets"],
                    device,
                    physical,
                    settings,
                )
                if device.type == "cuda":
                    torch.cuda.synchronize()
                result["batch_seconds"] = time.perf_counter() - previous_batch_end
                previous_batch_end = time.perf_counter()
                physical = result["physical_batch"]
                if result["status"] == "updated":
                    scheduler.step()
                    losses.append(result["loss"])
                    updates += 1
                else:
                    skipped += 1
                event(
                    directory / "events.jsonl",
                    {
                        "epoch": epoch,
                        "batch": number,
                        "phase": phase,
                        **result,
                        "source_ids": batch["source_id"],
                        "object_ids": batch["object_id"],
                        "logical_batch_size": len(batch["target"]),
                        "domain_counts": observed,
                        "composited_images": int(batch["composited"].sum())
                        if "composited" in batch
                        else 0,
                        "class_balance_power": raw["sampling"]["class_balance_power"],
                    },
                )
        except torch.cuda.OutOfMemoryError:
            # Optimizer OOM can partially mutate parameters/state. Reload the last
            # complete epoch (or phase boundary), never retry a partially applied update.
            reduced = max(1, physical // 2)
            if physical == 1:
                raise DataError(
                    "Optimizer CUDA OOM at batch 1; last.pt remains the safe recovery point."
                ) from None
            optimizer.zero_grad(set_to_none=True)
            del loader
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            restore(directory / "last.pt")
            physical = reduced
            event(
                directory / "events.jsonl",
                {
                    "event": "optimizer_oom_epoch_rollback",
                    "epoch": epoch,
                    "physical_batch": physical,
                },
            )
            continue
        evaluation_dir = directory / f"epoch_{epoch:03d}"
        evaluation_dir.mkdir(exist_ok=True)
        report = evaluate(
            model,
            val_data,
            classes,
            device,
            physical,
            raw["evaluation"],
            raw["run"]["seed"],
            evaluation_dir,
        )
        if compact_outputs:
            # Output policy only: preserve all calculations and checkpoint identity.
            import csv

            predictions_path = evaluation_dir / "predictions.csv"
            with predictions_path.open(newline="") as stream:
                compact_rows = [
                    {k: v for k, v in row.items() if k not in {"logits", "probabilities"}}
                    for row in csv.DictReader(stream)
                ]
            write_csv(predictions_path, compact_rows)
        selection = report["plantdoc_val"]["macro_f1_all_classes"]
        improved = best is None or selection > best
        if improved:
            best = selection
        history.append(
            {
                "epoch": epoch,
                "phase": phase,
                "mean_loss": float(np.mean(losses)) if losses else None,
                "updated_steps": updates,
                "skipped_steps": skipped,
                "physical_batch": physical,
                "plantdoc_val_macro_f1": selection,
                "pv_val_macro_f1": report["plantvillage_val"].get("macro_f1_all_classes"),
                "lr_next": [float(g["lr"]) for g in optimizer.param_groups],
            }
        )
        write_json(evaluation_dir / "sampling.json", sampler.repetition_report())
        write_json(directory / "history.json", history)
        atomic_save(directory / "last.pt", state(epoch))
        if improved:
            atomic_save(directory / "best.pt", state(epoch))
        # Only two rolling prediction tables; each epoch retains small metric files.
        os.replace(evaluation_dir / "predictions.csv", directory / "last_val_predictions.csv")
        if improved:
            temporary = directory / "best_val_predictions.tmp"
            shutil.copyfile(directory / "last_val_predictions.csv", temporary)
            os.replace(temporary, directory / "best_val_predictions.csv")
        epoch += 1
    summary = {
        "status": "COMPLETE" if epoch == total_epochs else "INTERRUPTED_AT_EPOCH_BOUNDARY",
        "completed_epochs": epoch,
        "best_plantdoc_val_macro_f1": best,
        "selection_metric": "plantdoc_val.macro_f1_all_classes",
        "config_hash": digest,
        "precision": "fp16" if device.type == "cuda" else "fp32",
        "history": history,
    }
    write_json(directory / "summary.json", summary)
    (directory / "FAILED.json").unlink(missing_ok=True)
    return summary
