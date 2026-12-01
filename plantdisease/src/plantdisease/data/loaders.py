"""Ready-to-use cache-only CPU loaders; CutMix is applied after each logical batch."""

import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from plantdisease.data.cache import FrozenRelease
from plantdisease.data.compositing import validate_composites
from plantdisease.data.datasets import CachedDataset, seed_worker
from plantdisease.data.records import sha256_file
from plantdisease.data.sampling import DomainBatchSampler
from plantdisease.errors import DataError
from plantdisease.stage_b_config import Settings


def find_composite_cache(cfg: Settings, release: FrozenRelease, cache: Path) -> Path:
    """Toggle/probability control usage, not the already generated composite pixels."""
    matches = []
    expected = {
        k: v
        for k, v in cfg.section("compositing").items()
        if k not in {"enabled", "probability", "minimum_background_side"}
    }
    for root in cfg.output.glob("composites_*"):
        if not (root / "receipt.json").exists() or (root / "BUILDING.json").exists():
            continue
        receipt = json.loads((root / "receipt.json").read_text())
        recipe = receipt["recipe"]
        actual = {
            k: v
            for k, v in recipe["options"].items()
            if k not in {"enabled", "probability", "minimum_background_side"}
        }
        if (
            recipe["crop_receipt_sha256"] == sha256_file(cache / "receipt.json")
            and recipe["seed"] == cfg.seed
            and actual == expected
            and recipe["options"]["minimum_background_side"]
            == cfg.section("compositing")["minimum_background_side"]
            and receipt["selected"]
            == sum(r["origin"] == "pv" and r["role"] == "train" for r in release.rows)
        ):
            matches.append(root)
    if len(matches) != 1:
        raise DataError(
            "Enabled compositing requires exactly one compatible FULL offline cache. "
            "Run Stage B build-composites first."
        )
    return matches[0]


def create_loaders(
    cfg: Settings,
    release: FrozenRelease,
    cache: Path,
    *,
    workers: int = 2,
    policy: dict[str, bool] | None = None,
    pin_memory: bool = False,
) -> tuple[DataLoader[Any], DataLoader[Any], DomainBatchSampler]:
    if workers not in {0, 1, 2}:
        raise DataError("Use 0, 1 or 2 workers for the two-core data path.")
    composite_root = None
    composites = None
    if cfg.section("compositing")["enabled"]:
        composite_root = find_composite_cache(cfg, release, cache)
        composites = validate_composites(composite_root, release)
    train = CachedDataset(
        cfg,
        release,
        cache,
        "train",
        policy=policy,
        composites=composites,
        composite_root=composite_root,
    )
    val = CachedDataset(cfg, release, cache, "val", policy=policy)
    settings = cfg.section("sampler")
    sampler = DomainBatchSampler(
        train.rows,
        plantdoc=settings["plantdoc_per_batch"],
        plantvillage=settings["plantvillage_per_batch"],
        batches=settings["batches_per_epoch"],
        seed=cfg.seed,
    )
    common: dict[str, Any] = {
        "num_workers": workers,
        "worker_init_fn": seed_worker,
        "pin_memory": pin_memory,
        "multiprocessing_context": "spawn" if workers else None,
        "persistent_workers": workers > 0,
    }
    training = DataLoader(
        train,
        batch_sampler=sampler,
        generator=torch.Generator().manual_seed(cfg.seed),
        **common,
    )
    evaluation = DataLoader(
        val,
        batch_size=sum(sampler.counts.values()),
        shuffle=False,
        generator=torch.Generator().manual_seed(cfg.seed + 1),
        **common,
    )
    return training, evaluation, sampler
