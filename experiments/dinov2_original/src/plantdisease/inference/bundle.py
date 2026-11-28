"""Reload trusted best checkpoints and the exact frozen development cohort."""

import json
from pathlib import Path
from typing import Any

import torch

from plantdisease.data.cache import FrozenRelease, csv_rows
from plantdisease.data.datasets import CachedDataset
from plantdisease.data.records import sha256_file
from plantdisease.errors import DataError
from plantdisease.inference.calibration import (
    calibration_metrics,
    fit_temperature,
    select_threshold,
)
from plantdisease.inference.predict import Predictor
from plantdisease.reporting import write_csv, write_json
from plantdisease.stage_b import find_crop_cache
from plantdisease.training.checkpoint import read_checkpoint
from plantdisease.training.config import config_hash, data_settings
from plantdisease.training.model import build_model


class RunBundle:
    def __init__(self, project: Path, checkpoint: Path):
        self.project, self.checkpoint = project.resolve(), checkpoint.resolve()
        self.directory = self.checkpoint.parent
        self.raw = json.loads((self.directory / "config.json").read_text())
        self.context = json.loads((self.directory / "data_config.json").read_text())
        self.state = read_checkpoint(self.checkpoint)
        self.digest = sha256_file(self.checkpoint)
        if self.state["config_hash"] != config_hash(self.raw, self.context):
            raise DataError("Checkpoint config/data identity mismatch.")
        self.cfg = data_settings(self.project, self.raw)
        for key, value in self.context["settings"].items():
            if key != "paths" and self.cfg.raw[key] != value:
                raise DataError(f"Development preprocessing changed since training: {key}")
        self.release = FrozenRelease(self.cfg)
        self.cache = find_crop_cache(self.cfg, self.release)
        if (
            self.release.digest != self.context["frozen_release_sha256"]
            or sha256_file(self.cache / "receipt.json") != self.context["crop_receipt_sha256"]
            or json.loads(self.cfg.label_map.read_text()) != self.context["label_map"]
        ):
            raise DataError("Run's release/cache/label-map identity differs.")
        self.model = (
            build_model(
                self.raw["model"],
                self.project / self.raw["paths"]["model_cache"],
                tiny=self.context["tiny_model_real_subset"],
                resume=True,
            )
            .cpu()
            .float()
            .eval()
        )
        self.model.load_state_dict(self.state["model"])

    def validation_logits(self) -> tuple[torch.Tensor, torch.Tensor, list[dict[str, Any]]]:
        if self.checkpoint.name != "best.pt":
            raise DataError("Calibration and ablation selection require best.pt.")
        dataset = CachedDataset(self.cfg, self.release, self.cache, "val")
        by_id = {row["object_id"]: i for i, row in enumerate(dataset.rows)}
        ids = self.context["val_object_ids"]
        if len(set(ids)) != len(ids) or any(oid not in by_id for oid in ids):
            raise DataError("Saved validation cohort disagrees with frozen manifests.")
        rows = [
            dataset.rows[by_id[oid]]
            for oid in ids
            if dataset.rows[by_id[oid]]["origin"] == "pd_train"
        ]
        if not rows or any(r["role"] != "val" for r in rows):
            raise DataError("PlantDoc VAL only is required.")
        outputs = []
        with torch.inference_mode():
            for offset in range(0, len(rows), 8):
                x = torch.stack(
                    [dataset[by_id[r["object_id"]]]["image"] for r in rows[offset : offset + 8]]
                )
                outputs.append(self.model(x).cpu())
        logits = torch.cat(outputs)
        truth = torch.tensor([int(r["target_index"]) for r in rows])
        return logits, truth, rows

    def calibrate(self, output: Path, target: float = 0.9, bins: int = 15) -> dict[str, Any]:
        logits, truth, rows = self.validation_logits()
        temperature = fit_temperature(logits, truth)
        threshold = select_threshold(logits, truth, temperature, target)
        artifact = {
            "schema_version": 1,
            "checkpoint_sha256": self.digest,
            "config_hash": self.state["config_hash"],
            "frozen_release_sha256": self.release.digest,
            "cache": self.cfg.section("cache"),
            "transforms": self.cfg.section("transforms"),
            "label_map": self.context["label_map"],
            "classes": self.release.classes,
            "temperature": temperature,
            "ece_bins": bins,
            "temperature_search_bounds": [0.0010077854290485105, 992.2747156050262],
            "threshold": threshold["threshold"],
            "before": calibration_metrics(logits, truth, bins=bins),
            "after": calibration_metrics(logits, truth, temperature, bins),
            "selection": threshold,
            "val_objects": len(rows),
            "val_sources": len({r["source_id"] for r in rows}),
            "checkpoint_epoch": self.state["epoch"],
            "official_test_used": False,
            "interpretation": "optimistic: same PlantDoc VAL for selection and calibration",
        }
        output.mkdir(parents=True, exist_ok=True)
        write_csv(
            output / "val_logits.csv",
            [
                {
                    **{
                        k: r[k]
                        for k in [
                            "object_id",
                            "source_id",
                            "origin",
                            "role",
                            "original_label",
                            "mapped_label",
                            "status",
                        ]
                    },
                    "target": int(truth[i]),
                    "predicted": int(logits[i].argmax()),
                    "logits": json.dumps(logits[i].tolist()),
                }
                for i, r in enumerate(rows)
            ],
        )
        write_json(output / "calibration.json", artifact)
        return artifact

    def predictor(self, calibration: Path) -> Predictor:
        artifact = json.loads(calibration.read_text())
        if (
            artifact["checkpoint_sha256"] != self.digest
            or artifact["config_hash"] != self.state["config_hash"]
            or artifact["frozen_release_sha256"] != self.release.digest
            or artifact["cache"] != self.cfg.section("cache")
            or artifact["transforms"] != self.cfg.section("transforms")
            or artifact["label_map"] != self.context["label_map"]
            or artifact["classes"] != self.release.classes
        ):
            raise DataError("Calibration does not belong to this checkpoint/data recipe.")
        return Predictor(
            self.model,
            self.release.classes,
            artifact["cache"],
            artifact["transforms"],
            artifact["temperature"],
            artifact["threshold"],
        )

    def protected_sources(self) -> list[dict[str, str]]:
        # Frozen metadata only, including the already authorized Stage A test hashes.
        return csv_rows(self.cfg.release / "sources.csv")
