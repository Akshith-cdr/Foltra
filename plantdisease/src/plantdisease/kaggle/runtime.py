"""One-preset Kaggle execution; data/weights live in scratch, runs are saved."""

import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
import yaml
from torch.utils.data import DataLoader

from plantdisease.colab import runtime as colab
from plantdisease.data.cache import FrozenRelease, csv_rows
from plantdisease.data.compositing import validate_composites
from plantdisease.data.datasets import CachedDataset
from plantdisease.data.loaders import find_composite_cache
from plantdisease.data.sampling import DomainBatchSampler
from plantdisease.errors import DataError
from plantdisease.inference.ablations import run_suite
from plantdisease.reporting import write_json
from plantdisease.stage_b import find_crop_cache
from plantdisease.training.config import data_settings, load_config
from plantdisease.training.engine import seed_all
from plantdisease.training.model import build_model

PRESETS = ("field_mix_compositing", "baseline", "field_mix")
# Kaggle documents 20 GB; use decimal bytes conservatively.
OUTPUT_LIMIT = 20_000_000_000


def configure(project: Path, working: Path, preset: str, *, cpu_test: bool = False) -> Path:
    if preset not in PRESETS:
        raise DataError(f"RUN_PRESET must be one of {PRESETS}.")
    path = colab.configure(project, working, grad_scaler_init_scale=1.0, cpu_test=cpu_test)
    raw = yaml.safe_load(path.read_text())
    plan = yaml.safe_load((project / "configs/colab_plan.yaml").read_text())
    raw["run"]["preset"] = preset
    raw["training"].update(
        lp_epochs=plan["presets"][preset]["epochs"]["lp"],
        ft_epochs=plan["presets"][preset]["epochs"]["ft"],
    )
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    load_config(path)
    return path


def ensure_weights(project: Path, config: Path) -> str:
    """Use the exact timm HF cache, checking offline first; never substitute weights."""
    import timm
    from huggingface_hub import constants, hf_hub_download

    _, raw = load_config(config)
    cache = project / raw["paths"]["model_cache"]
    pretrained = timm.get_pretrained_cfg(raw["model"]["name"])
    if pretrained is None or not pretrained.hf_hub_id:
        raise DataError("STOP: expected bundle v2 DINOv2 Hugging Face weight recipe.")
    repo = pretrained.hf_hub_id
    # timm 1.0.22 prefers model.safetensors over pytorch_model.bin.
    filename = "model.safetensors"
    try:
        saved = hf_hub_download(repo, filename, cache_dir=cache, local_files_only=True)
        os.environ["HF_HUB_OFFLINE"] = "1"
        constants.HF_HUB_OFFLINE = True
        print("DINOv2 weights: verified cache lookup; internet not required.", saved)
        return str(saved)
    except OSError:
        pass
    # A previous successful cell may have enabled offline mode in this kernel.
    os.environ["HF_HUB_OFFLINE"] = "0"
    constants.HF_HUB_OFFLINE = False
    try:
        saved = hf_hub_download(repo, filename, cache_dir=cache, etag_timeout=10)
    except Exception as exc:
        raise DataError(
            "STOP: DINOv2 weights are not cached and download failed. Enable Internet "
            "in Kaggle Settings, check huggingface.co access, then rerun. "
            f"Original error: {type(exc).__name__}: {exc}"
        ) from exc
    os.environ["HF_HUB_OFFLINE"] = "1"
    constants.HF_HUB_OFFLINE = True
    print("DINOv2 weights downloaded to scratch:", saved)
    return str(saved)


def output_budget(working: Path, *, parameter_count: int = 85_754_150) -> dict[str, Any]:
    # Each full FT checkpoint: FP32 model + two FP32 AdamW moments (~12 bytes/param).
    # Two retained checkpoints, plus one atomic-save temporary at peak.
    checkpoint = parameter_count * 12 + 16 * 1024**2
    metrics_allowance = 256 * 1024**2
    existing = sum(p.stat().st_size for p in working.rglob("*") if p.is_file())
    report: dict[str, Any] = {
        "expected_new_preset_retained_bytes": 2 * checkpoint + metrics_allowance,
        "expected_new_preset_peak_bytes": 3 * checkpoint + metrics_allowance,
        "existing_working_bytes": existing,
        "conservative_peak_with_existing_bytes": existing + 3 * checkpoint + metrics_allowance,
        "kaggle_output_limit_bytes": OUTPUT_LIMIT,
        "limit_source": "https://www.kaggle.com/docs/notebooks#technical-specifications",
        "note": "Upper estimate includes existing runs and atomic-save temporary; no exports.",
    }
    print(json.dumps(report, indent=2))
    if report["conservative_peak_with_existing_bytes"] >= OUTPUT_LIMIT:
        raise DataError(
            "STOP: expected outputs exceed Kaggle's 20 GB budget. Archive old runs."
        )
    return report


def smoke(project: Path, config: Path, *, cpu_test: bool = False) -> dict[str, Any]:
    """Three real training batches, forward only; no optimizer/checkpoint artifacts."""
    if not cpu_test and not torch.cuda.is_available():
        raise DataError("FAIL: GPU required for DINOv2 fp16 smoke.")
    torch.set_num_threads(2)
    _, raw = load_config(config)
    plan = yaml.safe_load((project / "configs/colab_plan.yaml").read_text())["smoke"]
    seed_all(plan["seed"])
    cfg = data_settings(project, raw)
    release = FrozenRelease(cfg)
    cache = find_crop_cache(cfg, release)
    comp_root = None
    composites = None
    if cfg.section("compositing")["enabled"]:
        comp_root = find_composite_cache(cfg, release, cache)
        composites = validate_composites(comp_root, release)
    data = CachedDataset(
        cfg, release, cache, "train", composites=composites, composite_root=comp_root
    )
    preset = raw["presets"][raw["run"]["preset"]]
    sampler = DomainBatchSampler(
        data.rows,
        plantdoc=preset["plantdoc"],
        plantvillage=preset["plantvillage"],
        batches=plan["batches"],
        seed=plan["seed"],
        class_balance_power=raw["sampling"]["class_balance_power"],
    )
    device = torch.device("cpu" if cpu_test else "cuda")
    model = build_model(raw["model"], project / raw["paths"]["model_cache"], tiny=cpu_test)
    model.to(device).eval()
    before = [p._version for p in model.parameters()]
    if not cpu_test:
        torch.cuda.reset_peak_memory_stats()
    elapsed = []
    try:
        with torch.inference_mode():
            for batch in DataLoader(data, batch_sampler=sampler, num_workers=0):
                tick = time.perf_counter()
                for x in batch["image"].split(plan["physical_batch"]):
                    with torch.autocast(device.type, dtype=torch.float16, enabled=not cpu_test):
                        logits = model(x.to(device))
                    if not cpu_test and logits.dtype != torch.float16:
                        raise DataError("FAIL: expected fp16 smoke logits on GPU.")
                    if logits.shape != (len(x), 38) or not bool(torch.isfinite(logits).all()):
                        raise DataError("FAIL: nonfinite or incorrectly shaped smoke logits.")
                if not cpu_test:
                    torch.cuda.synchronize()
                elapsed.append(time.perf_counter() - tick)
        if before != [p._version for p in model.parameters()]:
            raise DataError("FAIL: forward smoke changed model parameters.")
        report = {
            "status": "PASS",
            "mode": "CPU_STUB_FP32" if cpu_test else "REAL_DINOV2_FP16",
            "precision": "fp32" if cpu_test else "fp16",
            "gpu_name": "CPU STUB" if cpu_test else torch.cuda.get_device_name(0),
            "samples_per_second": 32 * (len(elapsed) - 1) / sum(elapsed[1:]),
            "peak_allocated_bytes": None if cpu_test else torch.cuda.max_memory_allocated(),
            "batches": len(elapsed),
            "warmup_batches_excluded": 1,
            "logical_batch": 32,
            "physical_batch": plan["physical_batch"],
            "seed": plan["seed"],
            "parameters": sum(p.numel() for p in model.parameters()),
            "optimizer_steps": 0,
            "gpu_fp16_tested": not cpu_test,
        }
        print(json.dumps(report, indent=2), "\nPASS")
        return report
    except Exception:
        print("FAIL: smoke did not complete; fix the error before training.")
        raise
    finally:
        del model
        gc.collect()
        if not cpu_test:
            torch.cuda.empty_cache()


def make_plan(project: Path, config: Path, preset: str) -> dict[str, Any]:
    if preset not in PRESETS:
        raise DataError("Invalid RUN_PRESET.")
    plan = yaml.safe_load((project / "configs/colab_plan.yaml").read_text())
    return {
        "schema_version": 1,
        "training_config": str(config.relative_to(project)),
        "suite_id": f"kaggle_v2_{preset}",
        "seeds": [42],
        "reference": preset,
        "bootstrap_resamples": plan["bootstrap_resamples"],
        "presets": {preset: plan["presets"][preset]},
    }


def run_plan(project: Path, matrix: dict[str, Any]) -> list[dict[str, Any]]:
    def train(project: Path, config: Path, run_id: str, run: Path, resume: bool) -> None:
        command = [
            sys.executable,
            "-m",
            "plantdisease.training.runner",
            "train",
            "--config",
            str(config),
            "--project-root",
            str(project),
            "--run-id",
            run_id,
            "--compact-outputs",
        ]
        if resume and (run / "last.pt").is_file():
            command += ["--resume", str(run / "last.pt")]
            print("Resuming:", run / "last.pt", flush=True)
        subprocess.run(command, cwd=project, check=True)

    def collect(project: Path, run: Path) -> list[dict[str, str]]:
        return [
            {**r, "target": r["target_index"], "predicted": r["prediction"]}
            for r in csv_rows(run / "best_val_predictions.csv")
            if r["origin"] == "pd_train"
        ]

    return run_suite(project, matrix, resume=True, train=train, collect=collect)


def validation_outputs(project: Path, matrix: dict[str, Any]) -> Path:
    suite = colab.show_results(project, matrix)
    _, raw = load_config(project / matrix["training_config"])
    root = project / raw["paths"]["output_root"]
    preset = matrix["reference"]
    run = root / f"{matrix['suite_id']}_{preset}_s42"
    history = json.loads((run / "history.json").read_text())
    # Strict '>' selection in fit: earliest epoch wins ties.
    best = max(history, key=lambda row: row["plantdoc_val_macro_f1"])
    path = run / f"epoch_{best['epoch']:03d}/metrics.json"
    report = json.loads(path.read_text())
    write_json(run / "best_validation_metrics.json", report)
    print("Best-checkpoint validation metrics:", path)
    print(json.dumps({k: report[k] for k in ["plantdoc_val", "plantvillage_val"]}, indent=2))
    print("Same VAL used for checkpoint selection; optimistic. Official test unused.")
    return suite
