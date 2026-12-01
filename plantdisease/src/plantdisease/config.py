"""Load one portable YAML configuration and validate all consequential settings."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from plantdisease.errors import DataError


@dataclass(frozen=True)
class Config:
    """Validated configuration; paths resolve relative to the project root."""

    project: Path
    raw: dict[str, Any]
    dataset: Path
    output: Path
    label_map: Path
    private_test: Path
    backgrounds: Path

    def section(self, name: str) -> dict[str, Any]:
        """Return a checked configuration section."""
        value = self.raw[name]
        assert isinstance(value, dict)
        return value


def load_config(path: Path) -> Config:
    """Load YAML without changing inputs; reject typos, bad types and unsafe outputs."""
    path = path.resolve()
    if not path.is_file():
        raise DataError(
            f"Configuration not found: {path}. Supply --config with an existing YAML."
        )
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise DataError(
            f"Invalid YAML in {path}: {exc}. Fix the configuration syntax."
        ) from exc
    if not isinstance(raw, dict):
        raise DataError("Configuration must be a YAML mapping.")
    expected = {
        "schema_version",
        "paths",
        "seed",
        "labels",
        "split",
        "crop",
        "duplicates",
        "review",
    }
    if set(raw) != expected or raw["schema_version"] != 1:
        raise DataError(f"Use schema_version: 1 and exactly these sections: {sorted(expected)}")
    keys = {
        "paths": {
            "dataset_root",
            "output_root",
            "label_map",
            "my_field_test",
            "backgrounds",
            "drive_root",
            "local_root",
        },
        "labels": {"exclude_hypothesis_healthy", "exclude_hypothesis_specificity"},
        "split": {"validation_fraction", "minimum_sources_for_coverage", "search_trials"},
        "crop": {"margin", "comparison_margin"},
        "duplicates": {
            "verification_blur_sigma",
            "orb_max_features",
            "orb_ratio_test",
            "ransac_reprojection_threshold",
            "phash_radius",
            "max_candidates_per_image",
            "correlation_min",
            "color_mae_max",
            "orb_min_inliers",
            "orb_inlier_ratio_min",
            "orb_coverage_min",
            "aligned_correlation_min",
            "aligned_color_mae_max",
        },
        "review": {
            "tiny_side_pixels",
            "fruit_color_fraction",
            "green_fruit_circularity",
            "text_component_min",
        },
    }
    for section, fields in keys.items():
        if not isinstance(raw[section], dict) or set(raw[section]) != fields:
            raise DataError(f"{section} must contain exactly: {sorted(fields)}")
    if type(raw["seed"]) is not int:
        raise DataError("seed must be an integer.")
    for key, value in raw["labels"].items():
        if type(value) is not bool:
            raise DataError(f"labels.{key} must be true or false, not a string.")
    ranges = {
        "split.validation_fraction": (0.01, 0.49),
        "duplicates.verification_blur_sigma": (0.01, 4.0),
        "duplicates.orb_ratio_test": (0.1, 0.95),
        "duplicates.ransac_reprojection_threshold": (0.1, 10.0),
        "crop.margin": (0.0, 0.5),
        "crop.comparison_margin": (0.0, 0.5),
        "duplicates.correlation_min": (0.0, 1.0),
        "duplicates.color_mae_max": (0.0, 1.0),
        "duplicates.orb_inlier_ratio_min": (0.0, 1.0),
        "duplicates.orb_coverage_min": (0.0, 1.0),
        "duplicates.aligned_correlation_min": (0.0, 1.0),
        "duplicates.aligned_color_mae_max": (0.0, 1.0),
        "review.fruit_color_fraction": (0.0, 1.0),
        "review.green_fruit_circularity": (0.0, 1.0),
    }
    for name, (low, high) in ranges.items():
        section, field = name.split(".")
        v = raw[section][field]
        if type(v) not in (int, float) or not low <= v <= high:
            raise DataError(f"{name} must be a finite number in [{low}, {high}].")
    integer_ranges = {
        "split.minimum_sources_for_coverage": (2, 1000),
        "split.search_trials": (1, 10000),
        "duplicates.phash_radius": (0, 12),
        "duplicates.orb_max_features": (100, 10000),
        "duplicates.max_candidates_per_image": (1, 100000),
        "duplicates.orb_min_inliers": (4, 1000),
        "review.tiny_side_pixels": (1, 10000),
        "review.text_component_min": (1, 10000),
    }
    for name, (low, high) in integer_ranges.items():
        section, field = name.split(".")
        v = raw[section][field]
        if type(v) is not int or not low <= v <= high:
            raise DataError(f"{name} must be an integer in [{low}, {high}].")
    project = path.parent.parent if path.parent.name == "configs" else path.parent

    def resolve(field: str) -> Path:
        value = raw["paths"][field]
        if not isinstance(value, str) or not value:
            raise DataError(f"paths.{field} must be a nonempty path string.")
        return (project / value).resolve()

    cfg = Config(
        project,
        raw,
        resolve("dataset_root"),
        resolve("output_root"),
        resolve("label_map"),
        resolve("my_field_test"),
        resolve("backgrounds"),
    )
    if not cfg.output.is_relative_to(project) or cfg.output == project:
        raise DataError("output_root must be a new directory inside this project.")
    for protected in (cfg.dataset, cfg.private_test, cfg.backgrounds):
        if cfg.output.is_relative_to(protected) or protected.is_relative_to(cfg.output):
            raise DataError(
                "output_root must not overlap datasets, private test, or backgrounds."
            )
    if not cfg.dataset.is_dir():
        raise DataError(f"Dataset root missing: {cfg.dataset}. Fix paths.dataset_root.")
    return cfg
