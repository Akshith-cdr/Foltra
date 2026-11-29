"""Train Week 7 from the completed Week 6 model using grouped PlantDoc train crops."""
import argparse
import hashlib
import inspect
import json
import math
import platform
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
import torchvision
from PIL import Image
from torch.utils.data import DataLoader, Sampler, Subset, WeightedRandomSampler

from src.datasets.plantdoc_adaptation import (
    PlantDocAdaptationDataset, exclude_test_matches, sha256_file, split_source_groups,
)
from src.datasets.plantvillage import create_dataset
from src.evaluation.evaluate import evaluate
from src.evaluation.evaluate_robust_augmentation import collect_outputs, metric_block
from src.models.resnet_baseline import build_model
from src.preprocessing.transforms import build_transforms
from src.training.train_baseline import seed_worker, select_device
from src.utils.config import dataset_path, ensure_output_path, load_config, manifest_path, project_path
from src.utils.progress import progress_batches


class PlantVillageEpochBatches(Sampler):
    """One shuffled pass, padding the last batch with the first few samples."""

    def __init__(self, dataset_size, batch_size, seed):
        if dataset_size < batch_size or batch_size < 1:
            raise ValueError("PlantVillage dataset must contain at least one complete batch")
        self.dataset_size = dataset_size
        self.batch_size = batch_size
        self.seed = seed

    def __len__(self):
        return math.ceil(self.dataset_size / self.batch_size)

    def __iter__(self):
        order = torch.randperm(self.dataset_size, generator=torch.Generator().manual_seed(self.seed)).tolist()
        order += order[:len(self) * self.batch_size - self.dataset_size]
        for offset in range(0, len(order), self.batch_size):
            yield order[offset:offset + self.batch_size]


def plantdoc_sampling_weights(records):
    """Weights come exclusively from the adaptation train records."""
    if not records:
        raise ValueError("PlantDoc adaptation train group is empty")
    counts = Counter(record["target_index"] for record in records)
    return torch.tensor([1.0 / counts[record["target_index"]] for record in records], dtype=torch.double)


def make_mixed_loaders(plantvillage, plantdoc, config, epoch):
    pv_count = int(config["plantvillage_per_batch"])
    pd_count = int(config["plantdoc_per_batch"])
    if pv_count < 1 or pd_count < 1 or pv_count + pd_count != int(config["batch_size"]):
        raise ValueError("PlantVillage and PlantDoc batch counts must sum to batch_size")
    steps = math.ceil(len(plantvillage) / pv_count)
    seed = int(config["seed"]) + epoch
    pv_batches = PlantVillageEpochBatches(len(plantvillage), pv_count, seed)
    weights = plantdoc_sampling_weights(plantdoc.records)
    pd_sampler = WeightedRandomSampler(weights, num_samples=steps * pd_count, replacement=True,
                                       generator=torch.Generator().manual_seed(seed + 100000))
    worker_count = int(config["num_workers"])
    common = {"num_workers": worker_count, "worker_init_fn": seed_worker}
    pv_loader = DataLoader(plantvillage, batch_sampler=pv_batches,
                           generator=torch.Generator().manual_seed(seed + 200000), **common)
    pd_loader = DataLoader(plantdoc, batch_size=pd_count, sampler=pd_sampler, drop_last=True,
                           generator=torch.Generator().manual_seed(seed + 300000), **common)
    if len(pv_loader) != len(pd_loader):
        raise RuntimeError("Mixed loader lengths differ")
    return pv_loader, pd_loader


class MixedBatchLoader:
    def __init__(self, pv_loader, pd_loader, pv_count, pd_count):
        self.pv_loader, self.pd_loader = pv_loader, pd_loader
        self.pv_count, self.pd_count = pv_count, pd_count

    def __len__(self):
        return len(self.pv_loader)

    def __iter__(self):
        for (pv_images, pv_labels), (pd_images, pd_labels) in zip(self.pv_loader, self.pd_loader):
            if len(pv_labels) != self.pv_count or len(pd_labels) != self.pd_count:
                raise RuntimeError("Mixed batch composition changed")
            yield torch.cat((pv_images, pd_images)), torch.cat((pv_labels, pd_labels))


def load_week6_checkpoint(path, expected_sha256, manifests):
    """Load a pinned, trusted local artifact across PyTorch 1.12 and newer releases."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Week 6 checkpoint missing: {path}")
    digest = sha256_file(path)
    if digest != expected_sha256:
        raise ValueError(f"Week 6 checkpoint SHA-256 mismatch: {digest}")
    supports_weights_only = "weights_only" in inspect.signature(torch.load).parameters
    kwargs = {"weights_only": True} if supports_weights_only else {}
    checkpoint = torch.load(path, map_location="cpu", **kwargs)
    if "model_state_dict" not in checkpoint:
        raise ValueError("Week 6 checkpoint has no model_state_dict")
    mapping = checkpoint.get("class_to_idx")
    if not isinstance(mapping, dict) or len(mapping) != 38 or sorted(mapping.values()) != list(range(38)):
        raise ValueError("Week 6 checkpoint must have a contiguous 38-class mapping")
    if checkpoint.get("preprocessing") != load_config("preprocessing")["images"]:
        raise ValueError("Week 6 preprocessing metadata differs from current preprocessing")
    if checkpoint.get("smoke"):
        raise ValueError("Cannot adapt from a smoke checkpoint")
    profile = checkpoint.get("training_augmentation", {}).get("profile")
    if profile != "field_style_v1" or checkpoint.get("config", {}).get("augmentation", {}).get("profile") != profile:
        raise ValueError("Week 6 checkpoint is not field_style_v1")
    status = checkpoint.get("status")
    epochs = checkpoint.get("config", {}).get("training", {}).get("epochs")
    if status not in (None, "completed") and not (status == "running" and checkpoint.get("epoch") == epochs):
        raise ValueError(f"Week 6 checkpoint does not indicate completed epochs: {status}")
    for split, manifest in manifests.items():
        if checkpoint.get("config", {}).get("manifests", {}).get(split) != manifest:
            raise ValueError(f"Week 6 manifest name changed: {split}")
        if sha256_file(manifest_path(manifest)) != checkpoint.get("manifest_sha256", {}).get(split):
            raise ValueError(f"Week 6 manifest hash changed: {manifest}")
    return checkpoint, digest, ("weights_only" if supports_weights_only else "trusted_pickle")


def validate_week6_augmentation(checkpoint, active_augmentation):
    """Reject any drift from the exact augmentation saved with the source model."""
    recorded = checkpoint.get("training_augmentation")
    if recorded != active_augmentation:
        raise ValueError("Active Week 7 augmentation differs from Week 6 checkpoint training_augmentation")
    return recorded


def save_checkpoint_atomic(checkpoint, path):
    """Preserve the previous best.pt if serialization is interrupted or fails."""
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        torch.save(checkpoint, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def build_adaptation_model(checkpoint):
    model = build_model(38, pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    if model.fc.out_features != 38:
        raise RuntimeError("Adaptation model output is not 38 classes")
    return model


def new_output(root, smoke):
    root = ensure_output_path(root).resolve()
    experiments = project_path("experiments").resolve()
    if experiments not in root.parents or "outputs" not in root.relative_to(experiments).parts:
        raise ValueError("output_root must be under experiments/<experiment>/outputs")
    mode = "smoke" if smoke else "train"
    output = root / f"{mode}_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{uuid4().hex[:8]}"
    output.mkdir(parents=True, exist_ok=False)
    return output


def _subset(dataset, limit, seed):
    if limit < 1:
        raise ValueError("Smoke sample limit must be positive")
    indices = random.Random(seed).sample(range(len(dataset)), min(limit, len(dataset)))
    if isinstance(dataset, PlantDocAdaptationDataset):
        return dataset.with_records([dataset.records[i] for i in indices], transform=dataset.transform)
    return Subset(dataset, indices)


def _json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run(config, smoke=False):
    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(int(config["cpu_threads"]))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.enabled = False
    training = dict(config["training"])
    if smoke:
        training["epochs"] = int(config["smoke"]["epochs"])
    if training["epochs"] < 1 or training["learning_rate"] <= 0 or training["weight_decay"] < 0:
        raise ValueError("Invalid adaptation training settings")
    if config["augmentation"]["profile"] != "field_style_v1":
        raise ValueError("Week 7 requires field_style_v1")
    week6_augmentation = load_config("robust_augmentation")["augmentation"]
    if week6_augmentation["profile"] != "field_style_v1":
        raise ValueError("Week 6 augmentation configuration changed")
    source_path = project_path(config["checkpoint"])
    checkpoint, source_sha256, load_method = load_week6_checkpoint(
        source_path, config["checkpoint_sha256"], config["manifests"]
    )
    week6_augmentation = validate_week6_augmentation(checkpoint, week6_augmentation)
    mapping = checkpoint["class_to_idx"]
    plantdoc_cfg = config["plantdoc"]
    if plantdoc_cfg["split"] != "train" or len(plantdoc_cfg["mappings"]) != 12:
        raise ValueError("Week 7 requires exactly 12 approved PlantDoc train classes")
    if set(plantdoc_cfg["mappings"].values()) - set(mapping):
        raise ValueError("PlantDoc mapping is absent from Week 6 class mapping")
    train_transform = build_transforms(True, week6_augmentation)
    val_transform = build_transforms(False)
    root = dataset_path(plantdoc_cfg["dataset"])
    full_pd = PlantDocAdaptationDataset(root, "train", plantdoc_cfg["mappings"], mapping)
    eligible, exclusion = exclude_test_matches(full_pd, plantdoc_cfg["expected"])
    pd_train_records, pd_val_records, assignment = split_source_groups(
        eligible, plantdoc_cfg["mappings"], int(plantdoc_cfg["split_seed"]),
        float(plantdoc_cfg["validation_fraction"])
    )
    assignment["excluded"] = [row["filename"] for row in exclusion["excluded"]]
    pd_train = full_pd.with_records(pd_train_records, train_transform)
    pd_val = full_pd.with_records(pd_val_records, val_transform)
    pv_train = create_dataset("train", train_transform, mapping)
    pv_val = create_dataset("val", val_transform, mapping)
    if smoke:
        pd_train = _subset(pd_train, config["smoke"]["plantdoc_train_samples"], seed)
        pd_val = _subset(pd_val, config["smoke"]["plantdoc_val_samples"], seed + 1)
        pv_train = _subset(pv_train, config["smoke"]["plantvillage_samples"], seed + 2)
        pv_val = _subset(pv_val, config["smoke"]["plantvillage_val_samples"], seed + 3)
    output = new_output(config["output_root"], smoke)
    run_path = output / "run.json"
    metadata = {"status": "running", "smoke": smoke, "config": config,
                "effective_training": training, "seed": seed}
    try:
        _json(run_path, metadata)
        _json(output / "plantdoc_assignments.json", assignment)
        assignment_sha256 = sha256_file(output / "plantdoc_assignments.json")
        device = select_device(config["device"])
        names = sorted(mapping, key=mapping.get)
        approved_names = list(plantdoc_cfg["mappings"].values())
        approved_indices = [mapping[name] for name in approved_names]
        metadata = {
            "status": "running", "smoke": smoke, "config": config, "effective_training": training,
            "seed": seed, "device": str(device), "torch_version": torch.__version__,
            "torchvision_version": torchvision.__version__, "python_version": platform.python_version(),
            "checkpoint_source": {
                "path": config["checkpoint"], "sha256": source_sha256,
                "epoch": checkpoint.get("epoch"), "validation_loss": checkpoint.get("validation_loss"),
                "status": checkpoint.get("status"), "load_method": load_method,
                "class_to_idx": mapping, "preprocessing": checkpoint["preprocessing"],
                "augmentation_profile": checkpoint["training_augmentation"]["profile"],
                "optimizer_state_resumed": False,
                "status_interpretation": "running at final configured epoch is a Week 6 best.pt save-time status",
            },
            "class_to_idx": mapping, "plantdoc_mapping": plantdoc_cfg["mappings"],
            "plantvillage_manifest_sha256": checkpoint["manifest_sha256"],
            "plantdoc_split_seed": assignment["seed"],
            "plantdoc_validation_fraction": assignment["validation_fraction"],
            "plantdoc_assignments_file": "plantdoc_assignments.json",
            "plantdoc_assignments_sha256": assignment_sha256,
            "plantdoc_class_objects": assignment["class_objects"],
            "plantdoc_exclusion": exclusion,
            "batch_composition": {
                "plantvillage": training["plantvillage_per_batch"],
                "plantdoc": training["plantdoc_per_batch"], "total": training["batch_size"],
            },
            "sampler": "PlantVillage seeded shuffle once per epoch with final-batch padding; PlantDoc weighted replacement by inverse adaptation-train class frequency",
            "optimizer": {"type": "AdamW", "learning_rate": training["learning_rate"],
                          "weight_decay": training["weight_decay"], "resumed": False},
            "augmentation": week6_augmentation,
            "cudnn_runtime": {"enabled": torch.backends.cudnn.enabled,
                              "reason": "K80/PyTorch 1.12.1+cu113 cuDNN convolution failure"},
            "transform_compatibility": {"antialias_keyword_supported": "antialias" in inspect.signature(torchvision.transforms.RandomResizedCrop).parameters, "pil_bilinear_antialias_implicit": True, "jitter_ranges_tuple_normalized": True},
            "selection": "highest PlantDoc validation macro F1; lowest loss; earliest epoch",
        }
        _json(run_path, metadata)
    except KeyboardInterrupt:
        metadata["status"] = "interrupted"
        _json(run_path, metadata)
        raise
    except Exception as exc:
        metadata.update(status="failed", error=str(exc))
        _json(run_path, metadata)
        raise
    try:
        model = build_adaptation_model(checkpoint).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=training["learning_rate"],
                                      weight_decay=training["weight_decay"])
        pv_val_loader = DataLoader(pv_val, batch_size=training["batch_size"], shuffle=False,
                                   num_workers=training["num_workers"])
        pd_val_loader = DataLoader(pd_val, batch_size=training["batch_size"], shuffle=False,
                                   num_workers=training["num_workers"])
        best_f1, best_loss, best_epoch = -1.0, float("inf"), None
        history = []
        for epoch in range(1, training["epochs"] + 1):
            pv_loader, pd_loader = make_mixed_loaders(pv_train, pd_train, {**training, "seed": seed}, epoch)
            model.train()
            total_loss, total_count = 0.0, 0
            batches = MixedBatchLoader(pv_loader, pd_loader, training["plantvillage_per_batch"],
                                       training["plantdoc_per_batch"])
            for images, labels in progress_batches(batches, f"Week 7 epoch {epoch} train",
                                                   training["log_every_batches"]):
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = torch.nn.functional.cross_entropy(model(images), labels)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(labels)
                total_count += len(labels)
            pv_metrics = evaluate(model, pv_val_loader, device, 38)
            targets, logits, _, pd_loss = collect_outputs(
                model, pd_val_loader, device, f"Week 7 epoch {epoch} PlantDoc val",
                training["log_every_batches"])
            predictions = logits.argmax(axis=1)
            pd_metrics = metric_block(targets, predictions, approved_indices, approved_names, names, loss=pd_loss)
            row = {"epoch": epoch, "train_loss": total_loss / total_count,
                   "plantdoc_validation": pd_metrics,
                   "plantvillage_validation": {"loss": pv_metrics["loss"],
                                               "accuracy": pv_metrics["accuracy"]}}
            history.append(row)
            _json(output / "history.json", history)
            f1 = pd_metrics["macro_f1"]
            if f1 > best_f1 or (f1 == best_f1 and pd_loss < best_loss):
                candidate_metadata = {**metadata, "best_epoch": epoch,
                                      "best_plantdoc_validation_macro_f1": f1,
                                      "best_plantdoc_validation_loss": pd_loss,
                                      "plantvillage_validation_at_best": row["plantvillage_validation"]}
                save_checkpoint_atomic({**candidate_metadata, "model_state_dict": model.state_dict(),
                                        "optimizer_state_dict": optimizer.state_dict()}, output / "best.pt")
                metadata.update(candidate_metadata)
                best_f1, best_loss, best_epoch = f1, pd_loss, epoch
            print(json.dumps({"epoch": epoch, "plantdoc_macro_f1": f1,
                              "plantdoc_loss": pd_loss,
                              "plantvillage_accuracy": pv_metrics["accuracy"]}), flush=True)
        best_checkpoint = torch.load(output / "best.pt", map_location="cpu")
        completed_metadata = {**metadata, "status": "completed", "best_epoch": best_epoch}
        best_checkpoint.update(completed_metadata)
        save_checkpoint_atomic(best_checkpoint, output / "best.pt")
        metadata.update(status="completed", best_epoch=best_epoch)
    except KeyboardInterrupt:
        metadata["status"] = "interrupted"
        raise
    except Exception as exc:
        metadata.update(status="failed", error=str(exc))
        raise
    finally:
        _json(run_path, metadata)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="supervised_adaptation")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(load_config(args.config), smoke=args.smoke)


if __name__ == "__main__":
    main()
