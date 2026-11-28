"""Independent Stage B settings; Stage A snapshots and membership stay immutable."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from plantdisease.errors import DataError


@dataclass(frozen=True)
class Settings:
    project: Path
    dataset: Path
    release: Path
    reference: Path | None
    label_map: Path
    output: Path
    raw: dict[str, Any]

    def section(self, name: str) -> dict[str, Any]:
        return dict(self.raw[name])

    @property
    def seed(self) -> int:
        return int(self.raw["seed"])


def load_settings(path: Path) -> Settings:
    path = path.resolve()
    try:
        raw = yaml.safe_load(path.read_text())
    except (OSError, yaml.YAMLError) as exc:
        raise DataError(f"Cannot load Stage B YAML: {exc}") from exc
    fields = {
        "labels": {"exclude_hypothesis_healthy", "exclude_hypothesis_specificity"},
        "paths": {
            "dataset_root",
            "frozen_release",
            "release_reference",
            "label_map",
            "output_root",
        },
        "cache": {"margin", "short_side", "jpeg_quality", "minimum_crop_size"},
        "sampler": {"plantdoc_per_batch", "plantvillage_per_batch", "batches_per_epoch"},
        "transforms": {
            "size",
            "policy",
            "crop_scale",
            "color_jitter",
            "blur_probability",
            "jpeg_probability",
            "jpeg_quality",
            "cutmix_probability",
            "cutmix_alpha",
        },
        "compositing": {
            "enabled",
            "probability",
            "minimum_background_side",
            "foreground_scale",
            "mask_threshold",
            "minimum_mask_fraction",
            "maximum_mask_fraction",
            "grabcut_iterations",
        },
    }
    if not isinstance(raw, dict) or set(raw) != {"schema_version", "seed", *fields}:
        raise DataError("Stage B configuration has missing or unknown sections.")
    if raw["schema_version"] != 1 or type(raw["seed"]) is not int:
        raise DataError("Stage B requires schema_version 1 and integer seed.")
    for section, keys in fields.items():
        if not isinstance(raw[section], dict) or set(raw[section]) != keys:
            raise DataError(f"Stage B {section} requires exactly {sorted(keys)}.")
    if any(type(v) is not bool for v in raw["labels"].values()):
        raise DataError("Stage B label-policy switches must be boolean.")
    bounds = {
        "cache.margin": (0, 0.5),
        "cache.short_side": (32, 2048),
        "cache.jpeg_quality": (1, 100),
        "cache.minimum_crop_size": (1, 1024),
        "sampler.plantdoc_per_batch": (0, 1024),
        "sampler.plantvillage_per_batch": (0, 1024),
        "sampler.batches_per_epoch": (1, 100000),
        "transforms.size": (16, 1024),
        "transforms.color_jitter": (0, 0.5),
        "transforms.blur_probability": (0, 1),
        "transforms.jpeg_probability": (0, 1),
        "transforms.cutmix_probability": (0, 1),
        "transforms.cutmix_alpha": (0.01, 100),
        "compositing.probability": (0, 1),
        "compositing.minimum_background_side": (1, 1024),
        "compositing.mask_threshold": (0, 254),
        "compositing.minimum_mask_fraction": (0.001, 0.49),
        "compositing.maximum_mask_fraction": (0.5, 0.999),
        "compositing.grabcut_iterations": (1, 20),
    }
    integers = {
        "cache.short_side",
        "cache.jpeg_quality",
        "cache.minimum_crop_size",
        "sampler.plantdoc_per_batch",
        "sampler.plantvillage_per_batch",
        "sampler.batches_per_epoch",
        "transforms.size",
        "compositing.minimum_background_side",
        "compositing.mask_threshold",
        "compositing.grabcut_iterations",
    }
    for name, (low, high) in bounds.items():
        section, key = name.split(".")
        value = raw[section][key]
        if type(value) not in (int, float) or not low <= value <= high:
            raise DataError(f"{name} must be finite and in [{low}, {high}].")
        if name in integers and type(value) is not int:
            raise DataError(f"{name} must be an integer.")
    if sum(raw["sampler"][k] for k in ["plantdoc_per_batch", "plantvillage_per_batch"]) < 1:
        raise DataError("The sampler needs a positive total batch size.")
    for section, key, low, high in [
        ("transforms", "crop_scale", 0.01, 1),
        ("transforms", "jpeg_quality", 1, 100),
        ("compositing", "foreground_scale", 0.1, 1),
    ]:
        values = raw[section][key]
        if (
            not isinstance(values, list)
            or len(values) != 2
            or any(type(v) not in (int, float) for v in values)
            or not low <= values[0] <= values[1] <= high
        ):
            raise DataError(f"{section}.{key} must be an ordered pair in [{low}, {high}].")
    if any(type(v) is not int for v in raw["transforms"]["jpeg_quality"]):
        raise DataError("JPEG quality bounds must be integers.")
    if raw["transforms"]["policy"] not in {"trivial", "rand"}:
        raise DataError("transforms.policy must be trivial or rand.")
    if type(raw["compositing"]["enabled"]) is not bool:
        raise DataError("compositing.enabled must be boolean.")
    project = path.parent.parent if path.parent.name == "configs" else path.parent

    def resolve(key: str) -> Path:
        value = raw["paths"][key]
        if not isinstance(value, str) or not value:
            raise DataError(f"paths.{key} must be a nonempty string.")
        return (project / value).resolve()

    reference = raw["paths"]["release_reference"]
    cfg = Settings(
        project,
        resolve("dataset_root"),
        resolve("frozen_release"),
        None if reference is None else resolve("release_reference"),
        resolve("label_map"),
        resolve("output_root"),
        raw,
    )
    if cfg.output == project or not cfg.output.is_relative_to(project):
        raise DataError("Stage B output_root must be a directory inside this project.")
    for protected in (cfg.dataset, cfg.release, cfg.label_map):
        if cfg.output.is_relative_to(protected) or protected.is_relative_to(cfg.output):
            raise DataError("Stage B output must not overlap raw data or the frozen release.")
    return cfg
