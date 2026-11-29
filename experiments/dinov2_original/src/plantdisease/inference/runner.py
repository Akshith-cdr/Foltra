"""Stage D development commands. Official test has its own explicit entry point."""

import argparse
import json
import os
from pathlib import Path
from typing import Any

import torch
import yaml

from plantdisease.data.datasets import CachedDataset
from plantdisease.data.records import sha256_file
from plantdisease.inference.bundle import RunBundle
from plantdisease.inference.export import export_model
from plantdisease.inference.pseudo import pseudo_labels
from plantdisease.reporting import write_json
from plantdisease.training.config import load_config
from plantdisease.training.engine import seed_all
from plantdisease.training.model import build_model


def development_export(
    bundle: RunBundle, output: Path, options: dict[str, Any], *, real_dinov2: bool = False
) -> dict[str, Any]:
    dataset = CachedDataset(bundle.cfg, bundle.release, bundle.cache, "val")
    selected = []
    permitted = set(bundle.context["val_object_ids"])
    for domain in ["pd_train", "pv"]:
        selected += [
            i
            for i, r in enumerate(dataset.rows)
            if r["origin"] == domain and r["object_id"] in permitted
        ][:1]
    batch = torch.stack([dataset[i]["image"] for i in selected])
    model = bundle.model
    architecture = bundle.raw["model"]["name"]
    weights = "selected trained checkpoint"
    if real_dinov2:
        _, raw = load_config(bundle.project / "configs/stage_c.yaml")
        seed_all(42)
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "10")
        os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "30")
        model = build_model(
            {**raw["model"], "pretrained": True}, bundle.project / raw["paths"]["model_cache"]
        ).eval()
        architecture = raw["model"]["name"]
        weights = "real pretrained DINOv2 backbone; newly initialized UNTRAINED 38-class head"
    report = export_model(model, batch, output, **options)
    write_json(
        output / "preprocessing.json",
        {
            "cache": bundle.cfg.section("cache"),
            "transforms": bundle.cfg.section("transforms"),
            "classes": bundle.release.classes,
            "label_map": bundle.context["label_map"],
            "output": "raw logits",
            "normalization": "ImageNet mean/std",
        },
    )
    report.update(
        {
            "architecture": architecture,
            "weights": weights,
            "source_run_checkpoint_sha256": bundle.digest if not real_dinov2 else None,
            "development_objects": [dataset.rows[i]["object_id"] for i in selected],
            "development_origins": [dataset.rows[i]["origin"] for i in selected],
            "official_test_used": False,
            "calibrated_probabilities_exported": False,
            "output": "raw logits; apply checkpoint-matched temperature and labels externally",
        }
    )
    write_json(output / "export.json", report)
    return report


def checkpoint_inventory(root: Path) -> list[dict[str, Any]]:
    result = []
    for name in [
        "stage_c_field_mix_final",
        "stage_c_baseline_final",
        "stage_c_compositing_logged",
    ]:
        folder = root / name
        paths = sorted(folder.glob("*.pt"))
        result.append(
            {
                "run_id": name,
                "policy_pass": {p.name for p in paths} == {"best.pt", "last.pt"},
                "checkpoints": {
                    p.name: {"bytes": p.stat().st_size, "sha256": sha256_file(p)} for p in paths
                },
                "per_epoch_checkpoint_files": len(list(folder.glob("epoch_*/*.pt"))),
            }
        )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["calibrate", "predict", "pseudo", "export"])
    parser.add_argument("--config", type=Path, default=Path("configs/stage_d.yaml"))
    parser.add_argument("--image", type=Path)
    parser.add_argument("--boxes", help="JSON XYXY box list in EXIF-oriented coordinates")
    parser.add_argument("--real-dinov2", action="store_true")
    args = parser.parse_args()
    path = args.config.resolve()
    project = path.parent.parent if path.parent.name == "configs" else path.parent
    raw = yaml.safe_load(path.read_text())
    if raw["schema_version"] != 1:
        raise ValueError("Stage D requires schema_version 1.")
    torch.set_num_threads(2)
    bundle = RunBundle(project, project / raw["checkpoint"])
    output = (project / raw["output"]).resolve()
    if output == project or project.is_relative_to(output):
        raise ValueError("Stage D output must not contain the project root.")
    for protected in [
        bundle.cfg.dataset,
        bundle.cfg.release,
        bundle.cfg.output,
        bundle.directory,
        project / "src",
        project / "configs",
        project / "manifests",
        project / ".git",
    ]:
        if output.is_relative_to(protected) or protected.is_relative_to(output):
            raise ValueError("Stage D output overlaps protected data/code/checkpoints.")
    output.mkdir(parents=True, exist_ok=True)
    calibration = output / "calibration" / "calibration.json"
    result: Any
    if args.command == "calibrate":
        result = bundle.calibrate(
            output / "calibration",
            raw["calibration"]["target_accuracy"],
            raw["calibration"]["ece_bins"],
        )
        write_json(
            output / "checkpoint_sizes.json", checkpoint_inventory(project / "experiments")
        )
    elif args.command == "predict":
        if args.image is None:
            raise ValueError("--image is required.")
        result = bundle.predictor(calibration).predict(
            args.image, json.loads(args.boxes) if args.boxes else None
        )
    elif args.command == "pseudo":
        options = raw["pseudo"]
        result = pseudo_labels(
            bundle.predictor(calibration),
            project / options["folder"],
            output / "pseudo" / "proposals.csv",
            bundle.protected_sources(),
            enabled=options["enabled"],
            confidence=options["confidence"],
            per_class_cap=options["per_class_cap"],
            checkpoint_sha256=bundle.digest,
            calibration_sha256=sha256_file(calibration),
        )
        write_json(output / "pseudo_status.json", result)
    else:
        result = development_export(
            bundle,
            output / ("export_real_dinov2" if args.real_dinov2 else "export_selected"),
            raw["export"],
            real_dinov2=args.real_dinov2,
        )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
