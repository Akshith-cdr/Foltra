"""Cache-only development datasets and deterministic CPU worker initialization."""

import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from plantdisease.data.augment import ImageTransform
from plantdisease.data.cache import FrozenRelease, safe_path, validate_cache
from plantdisease.data.compositing import validate_composites
from plantdisease.data.images import read_rgb
from plantdisease.data.labels import label_enabled
from plantdisease.data.records import sha256_file
from plantdisease.errors import DataError
from plantdisease.stage_b_config import Settings


class CachedDataset(Dataset[dict[str, Any]]):
    """Never opens full-size originals, masks, annotations or held-out images."""

    def __init__(
        self,
        cfg: Settings,
        release: FrozenRelease,
        cache: Path,
        role: str,
        *,
        policy: dict[str, bool] | None = None,
        composites: dict[str, dict[str, str]] | None = None,
        composite_root: Path | None = None,
    ):
        if role not in {"train", "val"}:
            raise DataError("CachedDataset role must be train or val.")
        policy = cfg.section("labels") if policy is None else policy
        rows = validate_cache(cache, release)
        self.rows = [
            r for r in rows if r["role"] == role and label_enabled(r["status"], policy)
        ]
        if not self.rows:
            raise DataError("No enabled rows in this cache/role.")
        self.cache, self.cfg, self.role = cache, cfg, role
        self.transform = ImageTransform(cfg.section("transforms"), training=role == "train")
        self.composites = composites or {}
        self.composite_root = composite_root
        if self.composites and role != "train":
            raise DataError("Compositing is forbidden for validation/test.")
        verified = {}
        if composite_root is not None and self.composites:
            verified = validate_composites(composite_root, release)
            import json

            receipt = json.loads((composite_root / "receipt.json").read_text())
            if receipt["recipe"]["crop_receipt_sha256"] != sha256_file(cache / "receipt.json"):
                raise DataError("Composite cache belongs to another crop cache.")
        for oid, composite in self.composites.items():
            original = release.by_object.get(oid, {})
            if (
                original.get("origin") != "pv"
                or original.get("role") != "train"
                or composite.get("role") != "train"
                or composite_root is None
                or verified.get(oid) != composite
            ):
                raise DataError("Composite must join a frozen PlantVillage color training row.")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        root, relative, digest = self.cache, row["cache_path"], row["cache_sha256"]
        composited = False
        options = self.cfg.section("compositing")
        if (
            self.role == "train"
            and options["enabled"]
            and row["object_id"] in self.composites
            and torch.rand(()).item() < options["probability"]
        ):
            composite = self.composites[row["object_id"]]
            assert self.composite_root is not None
            root, relative, digest = (
                self.composite_root,
                composite["cache_path"],
                composite["cache_sha256"],
            )
            composited = True
        path = safe_path(root, relative)
        # Reading ~30KB twice costs much less than decoding originals; also detects
        # accidental post-startup corruption. No per-sample raw source verification.
        if sha256_file(path) != digest:
            raise DataError(f"Cached pixels changed: {relative}. Rebuild the cache.")
        image, _ = read_rgb(path)
        return {
            "image": self.transform(image),
            "target": int(row["target_index"]),
            "object_id": row["object_id"],
            "source_id": row["source_id"],
            "origin": row["origin"],
            "original_label": row["original_label"],
            "mapped_label": row["mapped_label"],
            "status": row["status"],
            "composited": composited,
        }


def seed_worker(worker_id: int) -> None:
    """Pass to DataLoader with a seeded torch.Generator (supports CPU spawn workers)."""
    del worker_id
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)
