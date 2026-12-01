"""Offline color-leaf compositing using frozen PlantDoc training strips only."""

import json
import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

from plantdisease.data.cache import (
    FrozenRelease,
    csv_rows,
    identity,
    resize_short,
    safe_path,
    save_jpeg,
    validate_cache,
)
from plantdisease.data.images import read_rgb
from plantdisease.data.records import sha256_file
from plantdisease.errors import DataError
from plantdisease.reporting import write_csv, write_json
from plantdisease.stage_b_config import Settings


def require_background(row: dict[str, str], release: FrozenRelease) -> None:
    source = release.sources.get(row.get("source_id", ""), {})
    if (
        source.get("origin") != "pd_train"
        or source.get("role") != "train"
        or row.get("role") != "train"
        or row.get("image_path") != source.get("path")
    ):
        raise DataError("Background rejected: only frozen PlantDoc train strips are permitted.")
    if row not in release.regions:
        raise DataError("Background rejected: region is not frozen outside-box metadata.")


def mask_key(path: Path) -> str:
    """Match class plus full original stem, removing only the declared mask suffix."""
    stem = path.stem
    if stem.lower().endswith("_final_masked"):
        stem = stem[: -len("_final_masked")]
    # This class's color export removed UUIDs; require an exact, unique
    # remaining filename within the same class. Never fuzzy-match masks.
    if path.parent.name == "Corn_(maize)___Common_rust_":
        stem = re.sub(r"^[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}___", "", stem)
    return path.parent.name + "/" + stem.casefold()


def mask_inventory(
    cfg: Settings, release: FrozenRelease
) -> tuple[dict[str, Path], list[dict[str, str]]]:
    root = cfg.dataset / "plantvillage/segmented"
    grouped: dict[str, list[Path]] = defaultdict(list)
    for path in sorted(root.glob("*/*")):
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            grouped[mask_key(path)].append(path)
    color_counts = Counter(
        mask_key(Path(r["image_path"])) for r in release.rows if r["origin"] == "pv"
    )
    color_keys = set(color_counts)
    issues: list[dict[str, str]] = []
    matches = {}
    for key, paths in grouped.items():
        if key not in color_keys or len(paths) != 1 or color_counts[key] != 1:
            reason = (
                "no_color_filename_match"
                if key not in color_keys
                else "ambiguous_mask_filename"
            )
            issues.extend(
                {"path": p.relative_to(cfg.dataset).as_posix(), "reason": reason} for p in paths
            )
        else:
            matches[key] = paths[0]
    return matches, issues


def valid_mask(mask: np.ndarray[Any, Any], options: dict[str, Any]) -> bool:
    fraction = float(np.mean(mask > 0))
    return bool(
        options["minimum_mask_fraction"] <= fraction <= options["maximum_mask_fraction"]
    )


def leaf_mask(
    color: Image.Image,
    segmented: Path | None,
    options: dict[str, Any],
    *,
    original_size: tuple[int, int],
    seed: int,
) -> tuple[Image.Image | None, str, str]:
    """Segmented pixels are thresholded to Boolean only; never used as color pixels."""
    reason = "missing_filename_match"
    if segmented is not None:
        try:
            source, _ = read_rgb(segmented)
            if source.size != original_size:
                reason = "mask_dimension_mismatch"
            else:
                mask = np.asarray(source).max(axis=2) > options["mask_threshold"]
                if valid_mask(mask, options):
                    image = Image.fromarray(mask.astype(np.uint8) * 255)
                    return image.resize(color.size, Image.Resampling.NEAREST), "segmented", ""
                reason = "mask_foreground_fraction_invalid"
        except DataError:
            reason = "mask_decode_failure"
    # GrabCut sees cached COLOR pixels only. Fixed RNG/thread settings make this
    # reproducible within the recorded OpenCV build, independent of preceding masks.
    rgb = np.asarray(color.convert("RGB"))
    height, width = rgb.shape[:2]
    labels = np.zeros((height, width), dtype=np.uint8)
    margin = max(1, round(min(width, height) * 0.04))
    if width <= margin * 2 + 1 or height <= margin * 2 + 1:
        return None, "failed", reason + ";grabcut_too_small"
    try:
        cv2.setRNGSeed(seed % (2**31 - 1))
        cv2.grabCut(
            cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
            labels,
            (margin, margin, width - 2 * margin, height - 2 * margin),
            np.zeros((1, 65), np.float64),
            np.zeros((1, 65), np.float64),
            options["grabcut_iterations"],
            cv2.GC_INIT_WITH_RECT,
        )
        foreground = (labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD)
        if valid_mask(foreground, options):
            return Image.fromarray(foreground.astype(np.uint8) * 255), "grabcut", reason
    except cv2.error:
        reason += ";grabcut_error"
    return None, "failed", reason + ";grabcut_invalid"


def compose(
    color: Image.Image,
    mask: Image.Image,
    background: Image.Image,
    options: dict[str, Any],
    seed: int,
) -> Image.Image:
    rng = np.random.default_rng(seed)
    width, height = color.size
    canvas = ImageOps.fit(background.convert("RGB"), color.size, Image.Resampling.LANCZOS)
    box = mask.getbbox()
    if box is None:
        raise DataError("Empty foreground mask cannot be composited.")
    leaf, alpha = color.crop(box), mask.crop(box)
    fraction = rng.uniform(*options["foreground_scale"])
    scale = fraction * min(width / leaf.width, height / leaf.height)
    size = max(1, round(leaf.width * scale)), max(1, round(leaf.height * scale))
    leaf = leaf.resize(size, Image.Resampling.LANCZOS)
    alpha = alpha.resize(size, Image.Resampling.BILINEAR)
    x, y = int(rng.integers(width - size[0] + 1)), int(rng.integers(height - size[1] + 1))
    canvas.paste(leaf, (x, y), alpha)
    return canvas


def build_background_cache(cfg: Settings, release: FrozenRelease) -> Path:
    minimum = cfg.section("compositing")["minimum_background_side"]
    recipe = {
        "version": 1,
        "release_sha256": release.digest,
        "minimum": minimum,
        "short_side": cfg.section("cache")["short_side"],
        "jpeg_quality": cfg.section("cache")["jpeg_quality"],
    }
    root = cfg.output / ("backgrounds_" + identity(recipe)[:16])
    if root.exists():
        if (root / "BUILDING.json").exists() or not (root / "receipt.json").exists():
            raise DataError(
                "Incomplete background cache; remove its partial directory and rebuild."
            )
        receipt = json.loads((root / "receipt.json").read_text())
        if (
            receipt["recipe"] != recipe
            or sha256_file(root / "index.csv") != receipt["index_sha256"]
        ):
            raise DataError("Background cache integrity failure.")
        for row in csv_rows(root / "index.csv"):
            region = {k: row[k] for k in release.regions[0]}
            require_background(region, release)
            if sha256_file(safe_path(root, row["cache_path"])) != row["cache_sha256"]:
                raise DataError("Background cache pixels changed.")
        return root
    root.mkdir(parents=True)
    write_json(root / "BUILDING.json", recipe)
    usable: dict[str, list[dict[str, str]]] = defaultdict(list)
    skipped = []
    for row in release.regions:
        require_background(row, release)
        if (
            min(
                float(row["right"]) - float(row["left"]),
                float(row["bottom"]) - float(row["top"]),
            )
            < minimum
        ):
            skipped.append({**row, "reason": "strip_below_minimum_side"})
        else:
            usable[row["source_id"]].append(row)
    index = []
    for sid, regions in sorted(usable.items()):
        source = release.sources[sid]
        path = safe_path(cfg.dataset, source["path"])
        if sha256_file(path) != source["sha256"]:
            raise DataError(f"Background source changed: {source['path']}")
        image, _ = read_rgb(path)
        for row in regions:
            box = tuple(int(float(row[k])) for k in ("left", "top", "right", "bottom"))
            crop = resize_short(
                image.crop((box[0], box[1], box[2], box[3])), cfg.section("cache")["short_side"]
            )
            name = identity(row["region_id"])
            relative = f"images/{name[:2]}/{name}.jpg"
            digest = save_jpeg(crop, root / relative, cfg.section("cache")["jpeg_quality"])
            index.append(
                {
                    **row,
                    "cache_path": relative,
                    "cache_sha256": digest,
                    "source_sha256": source["sha256"],
                }
            )
    if not index:
        raise DataError("No usable frozen training background strips; compositing cannot run.")
    write_csv(root / "index.csv", index)
    write_csv(root / "skipped_regions.csv", skipped)
    write_json(
        root / "receipt.json",
        {
            "recipe": recipe,
            "regions": len(index),
            "skipped_regions": len(skipped),
            "index_sha256": sha256_file(root / "index.csv"),
        },
    )
    (root / "BUILDING.json").unlink()
    return root


def build_composite_cache(
    cfg: Settings, release: FrozenRelease, cache: Path, *, limit: int | None = None
) -> Path:
    """Offline only: one deterministic variant per selected PV train source.

    Failed masks are reported; those objects retain the original color cache.
    No segmentation/GrabCut/raw background I/O occurs in the training loader.
    """
    cv2.setNumThreads(1)
    rows = [
        r
        for r in validate_cache(cache, release)
        if r["role"] == "train" and r["origin"] == "pv"
    ]
    rows.sort(key=lambda r: identity([cfg.seed, r["object_id"]]))
    if limit is not None:
        rows = rows[:limit]
    background = build_background_cache(cfg, release)
    regions = csv_rows(background / "index.csv")
    matches, issues = mask_inventory(cfg, release)
    # Hash only masks matched to selected TRAIN color sources, never val/test mask pixels.
    mask_hashes = {
        r["object_id"]: sha256_file(matches[mask_key(Path(r["image_path"]))])
        for r in rows
        if mask_key(Path(r["image_path"])) in matches
    }
    recipe = {
        "version": 2,
        "crop_receipt_sha256": sha256_file(cache / "receipt.json"),
        "background_index_sha256": sha256_file(background / "index.csv"),
        "options": cfg.section("compositing"),
        "seed": cfg.seed,
        "opencv": cv2.__version__,
        "mask_hashes_sha256": identity(mask_hashes),
        "selected_objects_sha256": identity([r["object_id"] for r in rows]),
    }
    root = cfg.output / ("composites_" + identity(recipe)[:16])
    if root.exists():
        validate_composites(root, release, deep=True, expected_recipe=recipe)
        return root
    root.mkdir(parents=True)
    write_json(root / "BUILDING.json", recipe)
    write_csv(root / "mask_inventory_issues.csv", issues, ["path", "reason"])
    write_json(root / "mask_hashes.json", mask_hashes)
    write_json(
        root / "mask_inventory_summary.json",
        {
            "unique_matching_filenames": len(matches),
            "issues": len(issues),
            "selected_training_color_images": len(rows),
            "matched_training_masks": len(mask_hashes),
            "segmented_is_mask_source_only": True,
        },
    )

    @lru_cache(maxsize=64)
    def background_image(relative: str) -> Image.Image:
        return read_rgb(safe_path(background, relative))[0]

    index, failures = [], []
    for number, row in enumerate(rows, 1):
        seed = int(identity([cfg.seed, row["object_id"]])[:8], 16)
        region = regions[seed % len(regions)]
        color, _ = read_rgb(safe_path(cache, row["cache_path"]))
        key = mask_key(Path(row["image_path"]))
        mask_path = matches.get(key)
        mask, method, reason = leaf_mask(
            color,
            mask_path,
            cfg.section("compositing"),
            original_size=(int(row["width"]), int(row["height"])),
            seed=seed,
        )
        provenance = {
            "object_id": row["object_id"],
            "source_id": row["source_id"],
            "role": "train",
            "origin": "pv",
            "target_index": row["target_index"],
            "mapped_label": row["mapped_label"],
            "mask_method": method,
            "mask_note": reason,
            "mask_path": mask_path.relative_to(cfg.dataset).as_posix() if mask_path else "",
            "mask_sha256": mask_hashes.get(row["object_id"], ""),
            "background_source_id": region["source_id"],
            "background_region_id": region["region_id"],
            "background_sha256": region["source_sha256"],
        }
        if mask is None:
            failures.append({**provenance, "action": "KEEP_ORIGINAL_COLOR"})
        else:
            image = compose(
                color,
                mask,
                background_image(region["cache_path"]),
                cfg.section("compositing"),
                seed,
            )
            name = identity(row["object_id"])
            relative = f"images/{name[:2]}/{name}.jpg"
            digest = save_jpeg(image, root / relative, cfg.section("cache")["jpeg_quality"])
            index.append({**provenance, "cache_path": relative, "cache_sha256": digest})
        if number % 2000 == 0 or number == len(rows):
            print(
                f"Composites: {number}/{len(rows)}, {len(index)} cached, "
                f"{len(failures)} failed masks",
                flush=True,
            )
    fields = (
        list(index[0])
        if index
        else ["object_id", "role", "origin", "cache_path", "cache_sha256"]
    )
    write_csv(root / "index.csv", index, fields)
    write_csv(root / "mask_failures.csv", failures)
    write_json(
        root / "receipt.json",
        {
            "recipe": recipe,
            "selected": len(rows),
            "composites": len(index),
            "failed_masks_keep_color": len(failures),
            "mask_methods": dict(Counter(r["mask_method"] for r in index)),
            "index_sha256": sha256_file(root / "index.csv"),
            "support_hashes": {
                name: sha256_file(root / name)
                for name in [
                    "mask_failures.csv",
                    "mask_inventory_issues.csv",
                    "mask_hashes.json",
                    "mask_inventory_summary.json",
                ]
            },
        },
    )
    (root / "BUILDING.json").unlink()
    return root


def validate_composites(
    root: Path,
    release: FrozenRelease,
    *,
    deep: bool = False,
    expected_recipe: dict[str, Any] | None = None,
) -> dict[str, dict[str, str]]:
    if (root / "BUILDING.json").exists() or not (root / "receipt.json").exists():
        raise DataError("Incomplete composite cache; rebuild it.")
    receipt = json.loads((root / "receipt.json").read_text())
    if expected_recipe is not None and receipt["recipe"] != expected_recipe:
        raise DataError("Composite recipe mismatch.")
    if sha256_file(root / "index.csv") != receipt["index_sha256"]:
        raise DataError("Composite index integrity failure.")
    for name, digest in receipt["support_hashes"].items():
        if sha256_file(safe_path(root, name)) != digest:
            raise DataError("Composite support report integrity failure.")
    result = {}
    region_lookup = {r["region_id"]: r for r in release.regions}
    for row in csv_rows(root / "index.csv"):
        original = release.by_object.get(row["object_id"], {})
        background = release.sources.get(row["background_source_id"], {})
        region = region_lookup.get(row["background_region_id"])
        if (
            original.get("origin") != "pv"
            or original.get("role") != "train"
            or row["role"] != "train"
            or row["origin"] != "pv"
            or original.get("source_id") != row["source_id"]
            or original.get("target_index") != row["target_index"]
            or original.get("mapped_label") != row["mapped_label"]
            or background.get("role") != "train"
            or background.get("origin") != "pd_train"
            or region is None
            or region["source_id"] != row["background_source_id"]
            or background.get("sha256") != row["background_sha256"]
        ):
            raise DataError(
                "Composite provenance rejected: training color + training PD strip required."
            )
        path = safe_path(root, row["cache_path"])
        if not path.is_file() or (deep and sha256_file(path) != row["cache_sha256"]):
            raise DataError("Composite pixels missing or changed.")
        result[row["object_id"]] = row
    if len(result) != receipt["composites"]:
        raise DataError("Composite index count mismatch.")
    return result
