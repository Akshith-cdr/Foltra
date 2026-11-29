"""Validated Stage C settings and effective data views; no preparation calls."""

import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import yaml

from plantdisease.errors import DataError
from plantdisease.stage_b_config import Settings, load_settings

FIELDS = {
    "paths": {"data_config", "output_root", "model_cache"},
    "run": {"preset", "seed", "device", "workers"},
    "model": {"name", "input_size", "classes", "pretrained", "drop_path"},
    "training": {
        "lp_epochs",
        "ft_epochs",
        "physical_batch",
        "backbone_lr",
        "head_lr",
        "layer_decay",
        "weight_decay",
        "warmup_fraction",
        "label_smoothing",
        "gradient_clip",
    },
    "sampling": {"class_balance_power", "batches_per_epoch"},
    "augmentation": {"crop_scale"},
    "labels": {"exclude_hypothesis_healthy", "exclude_hypothesis_specificity"},
    "evaluation": {"bootstrap_resamples", "minimum_support"},
    "presets": {"baseline", "field_mix", "field_mix_compositing"},
}


def load_config(path: Path, preset: str | None = None) -> tuple[Path, dict[str, Any]]:
    path = path.resolve()
    try:
        raw = yaml.safe_load(path.read_text())
    except (OSError, yaml.YAMLError) as exc:
        raise DataError(f"Cannot read Stage C configuration: {exc}") from exc
    if not isinstance(raw, dict) or set(raw) != {"schema_version", *FIELDS}:
        raise DataError("Stage C sections are missing or unknown.")
    if raw["schema_version"] != 1:
        raise DataError("Stage C requires schema_version 1.")
    for section, fields in FIELDS.items():
        allowed = fields | ({"grad_scaler_init_scale"} if section == "training" else set())
        if not isinstance(raw[section], dict) or not fields <= set(raw[section]) <= allowed:
            raise DataError(f"Stage C {section} must contain {sorted(fields)}.")
    # Do not insert the legacy default: old checkpoint config identities must stay exact.
    initial_scale = raw["training"].get("grad_scaler_init_scale", 65536.0)
    if (
        type(initial_scale) not in (int, float)
        or not math.isfinite(initial_scale)
        or initial_scale <= 0
    ):
        raise DataError("training.grad_scaler_init_scale must be finite and positive.")
    if preset is not None:
        raw["run"]["preset"] = preset
    if raw["run"]["preset"] not in raw["presets"]:
        raise DataError("Choose baseline, field_mix or field_mix_compositing.")
    if raw["run"]["device"] not in {"auto", "cpu", "cuda"}:
        raise DataError("Device must be auto, cpu or cuda.")
    bounds = {
        "run.seed": (0, 2**31 - 1),
        "run.workers": (0, 2),
        "model.drop_path": (0, 0.9),
        "training.lp_epochs": (0, 10000),
        "training.ft_epochs": (0, 10000),
        "training.physical_batch": (1, 32),
        "training.backbone_lr": (1e-9, 1),
        "training.head_lr": (1e-9, 1),
        "training.layer_decay": (0.01, 1),
        "training.weight_decay": (0, 1),
        "training.warmup_fraction": (0, 0.9),
        "training.label_smoothing": (0, 0.99),
        "training.gradient_clip": (0.01, 1000),
        "sampling.class_balance_power": (0, 1),
        "sampling.batches_per_epoch": (1, 100000),
        "evaluation.bootstrap_resamples": (1, 100000),
        "evaluation.minimum_support": (1, 10000),
    }
    integer_fields = {
        "run.seed",
        "run.workers",
        "training.lp_epochs",
        "training.ft_epochs",
        "training.physical_batch",
        "sampling.batches_per_epoch",
        "evaluation.bootstrap_resamples",
        "evaluation.minimum_support",
    }
    for name, (lo, hi) in bounds.items():
        section, field = name.split(".")
        value = raw[section][field]
        if type(value) not in (int, float) or not lo <= value <= hi:
            raise DataError(f"{name} must be finite and in [{lo}, {hi}].")
        if name in integer_fields and type(value) is not int:
            raise DataError(f"{name} must be an integer.")
    if raw["training"]["lp_epochs"] + raw["training"]["ft_epochs"] < 1:
        raise DataError("At least one LP or FT epoch is required.")
    if (
        raw["model"]["input_size"] != 224
        or raw["model"]["classes"] != 38
        or raw["model"]["name"] != "vit_base_patch14_dinov2.lvd142m"
    ):
        raise DataError(
            "Production Stage C requires the named DINOv2 model, explicit 224 and 38 classes."
        )
    for value in [raw["model"]["pretrained"], *raw["labels"].values()]:
        if type(value) is not bool:
            raise DataError("Pretrained and label switches must be booleans.")
    scale = raw["augmentation"]["crop_scale"]
    if (
        not isinstance(scale, list)
        or len(scale) != 2
        or any(type(v) not in (int, float) for v in scale)
        or not 0 < scale[0] <= scale[1] <= 1
    ):
        raise DataError("augmentation.crop_scale must be an ordered pair in (0, 1].")
    for values in raw["presets"].values():
        if (
            not isinstance(values, dict)
            or set(values) != {"plantdoc", "plantvillage", "compositing"}
            or any(
                type(values[k]) is not int or values[k] < 0
                for k in ["plantdoc", "plantvillage"]
            )
            or values["plantdoc"] + values["plantvillage"] != 32
            or type(values["compositing"]) is not bool
        ):
            raise DataError(
                "Each preset needs integer PD/PV counts summing to 32 and a compositing bool."
            )
    project = path.parent.parent if path.parent.name == "configs" else path.parent
    for value in raw["paths"].values():
        if not isinstance(value, str) or not value:
            raise DataError("Stage C paths must be nonempty strings.")
    return project, raw


def data_settings(project: Path, raw: dict[str, Any]) -> Settings:
    cfg = load_settings(project / raw["paths"]["data_config"])
    cfg.raw.update(labels=copy.deepcopy(raw["labels"]))
    cfg.raw["transforms"]["crop_scale"] = raw["augmentation"]["crop_scale"].copy()
    cfg.raw["transforms"]["size"] = 224
    cfg.raw["compositing"]["enabled"] = raw["presets"][raw["run"]["preset"]]["compositing"]
    return cfg


def config_hash(raw: dict[str, Any], data: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps({"training": raw, "data": data}, sort_keys=True).encode()
    ).hexdigest()
