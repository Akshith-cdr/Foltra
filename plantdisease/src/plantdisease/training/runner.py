"""Stage C CLI: explicit production training or a tiny real-development CPU smoke."""

import argparse
import json
import os
import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from plantdisease.data.cache import FrozenRelease
from plantdisease.data.compositing import validate_composites
from plantdisease.data.datasets import CachedDataset
from plantdisease.data.loaders import find_composite_cache
from plantdisease.data.records import sha256_file
from plantdisease.errors import DataError
from plantdisease.reporting import write_json
from plantdisease.stage_b import find_crop_cache
from plantdisease.training.config import data_settings, load_config
from plantdisease.training.engine import fit, seed_all
from plantdisease.training.model import build_model


class IndexedView(Dataset[dict[str, Any]]):
    def __init__(self, dataset: Any, indices: list[int] | None = None):
        self.dataset = dataset
        self.indices = list(range(len(dataset))) if indices is None else indices
        self.rows = [dataset.rows[i] for i in self.indices]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return {**self.dataset[self.indices[index]], "row_index": index}


def subset_indices(dataset: CachedDataset, *, training: bool) -> list[int]:
    selected = []
    for domain in ["pd_train", "pv"]:
        classes = sorted(
            {int(r["target_index"]) for r in dataset.rows if r["origin"] == domain}
        )[:3]
        for cls in classes:
            candidates = [
                (i, r)
                for i, r in enumerate(dataset.rows)
                if r["origin"] == domain and int(r["target_index"]) == cls
            ]
            if training:
                sources = sorted({r["source_id"] for _, r in candidates})[:2]
                for source in sources:
                    selected += [i for i, r in candidates if r["source_id"] == source][:2]
            else:
                selected += [i for i, _ in candidates][:12]
    return sorted(selected)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["train", "smoke"])
    parser.add_argument("--config", type=Path, default=Path("configs/stage_c.yaml"))
    parser.add_argument("--preset", choices=["baseline", "field_mix", "field_mix_compositing"])
    parser.add_argument("--run-id")
    parser.add_argument("--project-root", type=Path, help="Root for generated ablation configs")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--smoke-report", type=Path)
    parser.add_argument("--compact-outputs", action="store_true")
    args = parser.parse_args()
    directory = None
    fresh_run = False
    try:
        project, raw = load_config(args.config, args.preset)
        if args.project_root is not None:
            project = args.project_root.resolve()
        if args.command == "smoke":
            raw["run"].update(device="cpu", workers=0)
            raw["model"].update(name="tiny_vit_smoke", pretrained=False)
            raw["training"].update(lp_epochs=0, ft_epochs=1, physical_batch=8)
            raw["sampling"]["batches_per_epoch"] = 2
            raw["evaluation"]["bootstrap_resamples"] = 100
        torch.set_num_threads(2)
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        seed_all(raw["run"]["seed"])
        data_cfg = data_settings(project, raw)
        release = FrozenRelease(data_cfg)
        cache = find_crop_cache(data_cfg, release)
        composite_root = None
        composites = None
        if data_cfg.section("compositing")["enabled"]:
            composite_root = find_composite_cache(data_cfg, release, cache)
            composites = validate_composites(composite_root, release)
        train_base = CachedDataset(
            data_cfg,
            release,
            cache,
            "train",
            composites=composites,
            composite_root=composite_root,
        )
        val_base = CachedDataset(data_cfg, release, cache, "val")
        train = IndexedView(
            train_base,
            subset_indices(train_base, training=True) if args.command == "smoke" else None,
        )
        preset = raw["presets"][raw["run"]["preset"]]
        active = {
            d
            for d, count in [("pd_train", preset["plantdoc"]), ("pv", preset["plantvillage"])]
            if count
        }
        train = IndexedView(
            train_base, [i for i in train.indices if train_base.rows[i]["origin"] in active]
        )
        val = IndexedView(
            val_base,
            subset_indices(val_base, training=False) if args.command == "smoke" else None,
        )
        context = {
            "transforms": data_cfg.section("transforms"),
            "settings": data_cfg.raw,
            "frozen_release_sha256": release.digest,
            "crop_receipt_sha256": sha256_file(cache / "receipt.json"),
            "composite_receipt_sha256": sha256_file(composite_root / "receipt.json")
            if composite_root is not None
            else None,
            "label_map": json.loads(data_cfg.label_map.read_text()),
            "train_object_ids": [r["object_id"] for r in train.rows],
            "val_object_ids": [r["object_id"] for r in val.rows],
            "official_test_used": False,
            "tiny_model_real_subset": args.command == "smoke",
        }
        root = (project / raw["paths"]["output_root"]).resolve()
        for protected in [data_cfg.dataset, data_cfg.release, data_cfg.output]:
            if root.is_relative_to(protected) or protected.is_relative_to(root):
                raise DataError(
                    "Training output root must not overlap raw data, release or caches."
                )
        run_id = args.run_id or (
            args.resume.parent.name
            if args.resume
            else datetime.now(UTC).strftime("%Y%m%dT%H%M%S_%f") + "_" + raw["run"]["preset"]
        )
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,100}", run_id):
            raise DataError("Run ID must be a simple directory name.")
        directory = root / run_id
        if directory.exists() and args.resume is None:
            raise DataError("Run exists. Choose a new run ID or --resume its last.pt.")
        fresh_run = not directory.exists()
        model = build_model(
            raw["model"],
            project / raw["paths"]["model_cache"],
            tiny=args.command == "smoke",
            resume=args.resume is not None,
        )
        summary = fit(
            model,
            train,
            val,
            release.classes,
            raw,
            directory,
            context,
            resume=args.resume,
            compact_outputs=args.compact_outputs,
        )
        if args.command == "smoke":
            smoke_report = args.smoke_report or (
                project / "reports" / f"stage_c_smoke_{raw['run']['preset']}.json"
            )
            smoke_report.parent.mkdir(parents=True, exist_ok=True)
            write_json(
                smoke_report,
                {
                    **summary,
                    "run_directory": (
                        directory.relative_to(project).as_posix()
                        if directory.is_relative_to(project)
                        else str(directory)
                    ),
                    "train_crops": len(train),
                    "val_crops": len(val),
                    "tiny_model": True,
                    "pretrained": False,
                },
            )
        print(json.dumps(summary, indent=2))
    except (DataError, OSError, ValueError, RuntimeError) as exc:
        message = f"{type(exc).__name__}: {str(exc).splitlines()[0]}"
        if fresh_run and directory is not None and directory.exists():
            write_json(
                directory / "FAILED.json",
                {
                    "error": message,
                    "recovery": "Resume last.pt with the same config; no partial epoch saved.",
                },
            )
        print(f"ERROR: {message}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
