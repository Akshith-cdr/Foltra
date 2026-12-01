"""Stage B CPU commands; never prepare, train or read official test pixels."""

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps
from torch.utils.data import DataLoader

from plantdisease.data.augment import MEAN, STD, cutmix
from plantdisease.data.cache import (
    FrozenRelease,
    build_crop_cache,
    safe_path,
    validate_cache,
)
from plantdisease.data.compositing import build_composite_cache, validate_composites
from plantdisease.data.datasets import CachedDataset, seed_worker
from plantdisease.data.images import read_rgb
from plantdisease.data.labels import label_enabled
from plantdisease.data.loaders import find_composite_cache
from plantdisease.data.sampling import DomainBatchSampler
from plantdisease.errors import DataError
from plantdisease.reporting import write_json
from plantdisease.stage_b_config import Settings, load_settings


def find_crop_cache(cfg: Settings, release: FrozenRelease) -> Path:
    matches = []
    for root in sorted(cfg.output.glob("crops_*")):
        if not (root / "receipt.json").is_file() or (root / "BUILDING.json").exists():
            continue
        receipt = json.loads((root / "receipt.json").read_text())
        if (
            receipt["recipe"]["release_sha256"] == release.digest
            and receipt["recipe"]["cache"] == cfg.section("cache")
            and receipt["rows"] == len(release.rows)
        ):
            matches.append(root)
    if len(matches) != 1:
        raise DataError(
            "Need exactly one full cache for these settings. Run build-cache; "
            "keep subset experiments under another output_root."
        )
    return matches[0]


def image_from_tensor(tensor: torch.Tensor) -> Image.Image:
    rgb = tensor.detach().cpu() * torch.tensor(STD)[:, None, None]
    rgb = (rgb + torch.tensor(MEAN)[:, None, None]).clamp(0, 1)
    return Image.fromarray((rgb.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8))


def contact_sheet(images: list[tuple[Image.Image, str]], path: Path, columns: int = 8) -> None:
    if path.exists():
        raise DataError(
            f"Review sheet already exists: {path}. Preserve it or select another output."
        )
    width, photo, text_height = 224, 192, 64
    sheet = Image.new(
        "RGB",
        (columns * width, ((len(images) + columns - 1) // columns) * (photo + text_height)),
        "white",
    )
    draw = ImageDraw.Draw(sheet)
    for i, (image, label) in enumerate(images):
        x, y = (i % columns) * width, (i // columns) * (photo + text_height)
        sheet.paste(ImageOps.pad(image, (width, photo)), (x, y))
        # Preserve the full label in the accompanying JSON; wrap visible text.
        lines = [label[j : j + 34] for j in range(0, min(len(label), 136), 34)]
        draw.multiline_text((x + 3, y + photo + 2), "\n".join(lines), fill="black", spacing=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)
    write_json(path.with_suffix(".json"), [label for _, label in images])


def make_previews(cfg: Settings, release: FrozenRelease, cache: Path, composites: Path) -> None:
    rows = validate_cache(cache, release)
    pd = [r for r in rows if r["origin"] == "pd_train" and r["role"] == "train"]
    rng = np.random.default_rng(cfg.seed)
    # Seeded coverage first, then extra randomly chosen crops to reach 64.
    selected = []
    for cls in sorted({r["target_index"] for r in pd}, key=int):
        candidates = [r for r in pd if r["target_index"] == cls]
        selected.append(candidates[int(rng.integers(len(candidates)))])
    remaining = [r for r in pd if r not in selected]
    selected += [
        remaining[i] for i in rng.choice(len(remaining), 64 - len(selected), replace=False)
    ]
    directory = cfg.project / "reports"
    contact_sheet(
        [
            (
                read_rgb(safe_path(cache, r["cache_path"]))[0],
                r["mapped_label"] + " [" + r["status"] + "]\n" + r["object_id"],
            )
            for r in selected
        ],
        directory / "stage_b_plantdoc_64.jpg",
    )
    train = CachedDataset(cfg, release, cache, "train")
    pv_index = next(i for i, r in enumerate(train.rows) if r["origin"] == "pv")
    torch.manual_seed(cfg.seed)
    augmented = [
        (
            image_from_tensor(train[pv_index]["image"]),
            f"Augmentation {i + 1}\n{train.rows[pv_index]['mapped_label']}",
        )
        for i in range(12)
    ]
    original = read_rgb(safe_path(cache, train.rows[pv_index]["cache_path"]))[0]
    contact_sheet(
        [(original, "Original COLOR\n" + train.rows[pv_index]["mapped_label"]), *augmented],
        directory / "stage_b_plantvillage_augmentations.jpg",
        columns=4,
    )
    index = validate_composites(composites, release)
    if len(index) < 32:
        raise DataError("Need 32 successful composites for the requested review sheet.")
    chosen = sorted(index.values(), key=lambda r: r["object_id"])[:32]
    contact_sheet(
        [
            (
                read_rgb(safe_path(composites, r["cache_path"]))[0],
                r["mapped_label"]
                + "\n"
                + r["mask_method"]
                + "; BG "
                + r["background_source_id"],
            )
            for r in chosen
        ],
        directory / "stage_b_composites_32.jpg",
    )


def smoke(
    cfg: Settings, release: FrozenRelease, cache: Path, *, workers: int = 0, batches: int = 4
) -> dict[str, Any]:
    torch.set_num_threads(2)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    composite_root = None
    composites = None
    if cfg.section("compositing")["enabled"]:
        composite_root = find_composite_cache(cfg, release, cache)
        composites = validate_composites(composite_root, release)
    dataset = CachedDataset(
        cfg, release, cache, "train", composites=composites, composite_root=composite_root
    )
    sampler_settings = cfg.section("sampler")
    sampler = DomainBatchSampler(
        dataset.rows,
        plantdoc=sampler_settings["plantdoc_per_batch"],
        plantvillage=sampler_settings["plantvillage_per_batch"],
        batches=batches,
        seed=cfg.seed,
    )
    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=workers,
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(cfg.seed),
        multiprocessing_context="spawn" if workers else None,
    )
    started = time.monotonic()
    seen = []
    previous = time.monotonic()
    for number, batch in enumerate(loader):
        loaded = time.monotonic()
        data_seconds = loaded - previous
        counts = {domain: batch["origin"].count(domain) for domain in ["pd_train", "pv"]}
        if counts != {"pd_train": sampler.counts["pd_train"], "pv": sampler.counts["pv"]}:
            raise DataError("Logical batch ratio mismatch.")
        options = cfg.section("transforms")
        mixed = cutmix(
            batch["image"],
            batch["target"],
            len(release.classes),
            probability=options["cutmix_probability"],
            alpha=options["cutmix_alpha"],
            seed=cfg.seed + number,
        )
        assert torch.equal(mixed["labels_a"], batch["target"])
        assert torch.allclose(mixed["targets"].sum(dim=1), torch.ones(len(batch["target"])))
        seen.append(
            {
                "counts": counts,
                "shape": list(batch["image"].shape),
                "cutmix_lambda": mixed["lambda"],
                "data_seconds": round(data_seconds, 4),
                "composited_images": int(batch["composited"].sum().item()),
            }
        )
        previous = time.monotonic()
    evaluation = CachedDataset(cfg, release, cache, "val")
    assert torch.equal(evaluation[0]["image"], evaluation[0]["image"])
    return {
        "status": "PASS_CPU_CACHE_ONLY",
        "workers": workers,
        "batches": seen,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "sampler": sampler.repetition_report(),
        "deterministic_eval": True,
        "compositing_enabled": cfg.section("compositing")["enabled"],
        "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "training_or_model_execution": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage B cached data tools (CPU)")
    parser.add_argument(
        "command",
        choices=[
            "build-cache",
            "build-composites",
            "verify",
            "preview",
            "smoke",
            "sampling-report",
        ],
    )
    parser.add_argument("--config", type=Path, default=Path("configs/stage_b.yaml"))
    parser.add_argument("--workers", type=int, choices=[0, 1, 2], default=0)
    args = parser.parse_args()
    try:
        cfg = load_settings(args.config)
        torch.set_num_threads(2)
        release = FrozenRelease(cfg)
        cfg.output.mkdir(parents=True, exist_ok=True)
        if args.command == "build-cache":
            print(build_crop_cache(cfg, release))
            return 0
        cache = find_crop_cache(cfg, release)
        if args.command == "build-composites":
            print(build_composite_cache(cfg, release, cache))
        elif args.command == "verify":
            rows = validate_cache(cache, release, deep=True)
            print(
                json.dumps(
                    {
                        "status": "VERIFIED",
                        "cached_images": len(rows),
                        "frozen_release_sha256": release.digest,
                    },
                    indent=2,
                )
            )
        elif args.command == "preview":
            composite_roots = []
            for root in cfg.output.glob("composites_*"):
                if (root / "receipt.json").exists():
                    receipt = json.loads((root / "receipt.json").read_text())
                    from plantdisease.data.records import sha256_file

                    if receipt["recipe"]["crop_receipt_sha256"] == sha256_file(
                        cache / "receipt.json"
                    ):
                        composite_roots.append(root)
            if len(composite_roots) != 1:
                raise DataError("Run build-composites once for this cache before preview.")
            make_previews(cfg, release, cache, composite_roots[0])
            print("Saved all three requested contact sheets to reports/.")
        elif args.command == "smoke":
            result = smoke(cfg, release, cache, workers=args.workers)
            write_json(
                cfg.project / "reports" / f"stage_b_smoke_workers_{args.workers}.json", result
            )
            print(json.dumps(result, indent=2))
        else:
            rows = validate_cache(cache, release)
            settings = cfg.section("sampler")
            sampler = DomainBatchSampler(
                [
                    r
                    for r in rows
                    if r["role"] == "train"
                    and label_enabled(r["status"], cfg.section("labels"))
                ],
                plantdoc=settings["plantdoc_per_batch"],
                plantvillage=settings["plantvillage_per_batch"],
                batches=settings["batches_per_epoch"],
                seed=cfg.seed,
            )
            for _ in sampler:
                pass
            report = sampler.repetition_report()
            report["label_policy"] = cfg.section("labels")
            write_json(cfg.project / "reports" / "stage_b_sampling.json", report)
            print(json.dumps(report, indent=2))
    except (DataError, OSError, ValueError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
