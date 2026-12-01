"""Portable frozen-manifest crops. No test pixels, duplicate scan or preparation calls."""

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image, features
from PIL import __version__ as pillow_version

from plantdisease.data.images import crop_box, read_rgb
from plantdisease.data.labels import load_labels
from plantdisease.data.records import sha256_file
from plantdisease.errors import DataError
from plantdisease.reporting import write_csv, write_json
from plantdisease.stage_b_config import Settings

BUILDER_VERSION = 1


def csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def identity(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def safe_path(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(root.resolve()):
        raise DataError(f"Non-relative or escaping asset path: {relative}")
    return path


class FrozenRelease:
    """Verify frozen metadata once; keep only active development rows in consumers."""

    def __init__(self, cfg: Settings):
        self.cfg = cfg
        hashes_path = cfg.release / "release_hashes.json"
        if not hashes_path.is_file() or (cfg.release / "FAILED.json").exists():
            raise DataError("Restore the frozen Stage A release; do not rerun prepare.")
        self.digest = sha256_file(hashes_path)
        if cfg.reference is not None:
            reference = json.loads(cfg.reference.read_text())
            if reference["release_hashes_sha256"] != self.digest:
                raise DataError("Frozen release hash differs from the versioned reference.")
        hashes = json.loads(hashes_path.read_text())
        if not isinstance(hashes, dict):
            raise DataError("Malformed frozen release hashes.")
        for name, digest in hashes.items():
            if Path(name).name != name or sha256_file(cfg.release / name) != digest:
                raise DataError(f"Frozen manifest integrity failure: {name}")
        if json.loads(cfg.label_map.read_text()) != json.loads(
            (cfg.release / "label_map.json").read_text()
        ):
            raise DataError("Configured label map differs from frozen label_map v1.")
        self.classes, mappings = load_labels(cfg.label_map)
        self.sources = {
            r["source_id"]: r
            for r in csv_rows(cfg.release / "sources.csv")
            if r["role"] in {"train", "val"} and r["origin"] in {"pd_train", "pv"}
        }
        self.rows = []
        for row in csv_rows(cfg.release / "objects_all.csv"):
            if row["role"] not in {"train", "val"}:
                continue
            source = self.sources.get(row["source_id"])
            if (
                source is None
                or source["role"] != row["role"]
                or source["origin"] != row["origin"]
                or source["path"] != row["image_path"]
                or source["sha256"] != row["image_sha256"]
                or row["label_map_version"] != "1"
            ):
                raise DataError("Invalid development row/source relationship.")
            target = int(row["target_index"])
            if (
                target < 0
                or target >= len(self.classes)
                or self.classes[target] != row["mapped_label"]
            ):
                raise DataError("Frozen class index/name mismatch.")
            if row["origin"] == "pd_train":
                mapping = mappings[row["original_label"]]
                if (mapping.mapped_label, mapping.status) != (
                    row["mapped_label"],
                    row["status"],
                ):
                    raise DataError("Frozen row violates the label map.")
            elif (
                not row["image_path"].startswith("plantvillage/color/") or row["status"] != "PV"
            ):
                raise DataError("Only PlantVillage color may supply training pixels.")
            self.rows.append(row)
        self.by_object = {r["object_id"]: r for r in self.rows}
        if len(self.by_object) != len(self.rows):
            raise DataError("Repeated frozen object IDs.")
        self.regions = csv_rows(cfg.release / "background_regions.csv")
        for region in self.regions:
            source = self.sources.get(region["source_id"], {})
            if (
                source.get("origin") != "pd_train"
                or source.get("role") != "train"
                or region["role"] != "train"
                or source.get("path") != region["image_path"]
            ):
                raise DataError(
                    "Background rejected: only frozen PlantDoc train sources qualify."
                )


def effective_box(
    row: dict[str, Any], margin: float, minimum: int
) -> tuple[int, int, int, int]:
    """Expand context around a tiny crop; keep every annotation and original label."""
    x1, y1, x2, y2 = crop_box(row, margin)
    width, height = int(row["width"]), int(row["height"])
    result = []
    for lo, hi, limit in [(x1, x2, width), (y1, y2, height)]:
        size = min(limit, max(hi - lo, minimum))
        start = max(0, min(limit - size, math.floor((lo + hi - size) / 2)))
        result.extend([start, start + size])
    return result[0], result[2], result[1], result[3]


def resize_short(image: Image.Image, size: int) -> Image.Image:
    scale = size / min(image.size)
    return image.resize(
        (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
        Image.Resampling.LANCZOS,
    )


def save_jpeg(image: Image.Image, path: Path, quality: int) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(
        path, quality=quality, subsampling=0, optimize=False, progressive=False, exif=b""
    )
    return sha256_file(path)


def crop_recipe(
    cfg: Settings, release: FrozenRelease, rows: list[dict[str, str]]
) -> dict[str, Any]:
    return {
        "builder_version": BUILDER_VERSION,
        "release_sha256": release.digest,
        "cache": cfg.section("cache"),
        "object_ids_sha256": identity(sorted(r["object_id"] for r in rows)),
        "pillow": pillow_version,
        "jpeg_codec": features.version_codec("jpg"),
    }


def build_crop_cache(
    cfg: Settings, release: FrozenRelease, rows: list[dict[str, str]] | None = None
) -> Path:
    """Decode each source once; cache all approved rows, independent of label policy."""
    selected = release.rows if rows is None else rows
    if not selected:
        raise DataError("No development rows selected for cache.")
    for row in selected:
        if release.by_object.get(row["object_id"]) != row:
            raise DataError("Cache input must exactly match a frozen development row.")
    recipe = crop_recipe(cfg, release, selected)
    root = cfg.output / ("crops_" + identity(recipe)[:16])
    if root.exists():
        validate_cache(root, release, recipe=recipe)
        print(f"Verified reusable crop cache: {root.name}", flush=True)
        return root
    root.mkdir(parents=True)
    write_json(root / "BUILDING.json", recipe)
    settings = cfg.section("cache")
    by_source: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in selected:
        by_source[row["source_id"]].append(row)
    index, affected = [], []
    for number, (_sid, objects) in enumerate(sorted(by_source.items()), 1):
        first = objects[0]
        path = safe_path(cfg.dataset, first["image_path"])
        if sha256_file(path) != first["image_sha256"]:
            raise DataError(f"Source changed since Stage A: {first['image_path']}. Restore it.")
        image, _ = read_rgb(path)
        if image.size != (int(first["width"]), int(first["height"])):
            raise DataError(f"Source dimensions changed: {first['image_path']}")
        for row in sorted(objects, key=lambda r: r["object_id"]):
            if row["origin"] == "pd_train":
                box = effective_box(row, settings["margin"], settings["minimum_crop_size"])
                usual = crop_box(row, settings["margin"])
                tiny = (
                    min(
                        float(row["right"]) - float(row["left"]),
                        float(row["bottom"]) - float(row["top"]),
                    )
                    < settings["minimum_crop_size"]
                )
                expanded = box != usual
            else:
                box, tiny, expanded = (0, 0, image.width, image.height), False, False
            crop = resize_short(image.crop(box), settings["short_side"])
            name = identity(row["object_id"])
            relative = f"images/{name[:2]}/{name}.jpg"
            digest = save_jpeg(crop, root / relative, settings["jpeg_quality"])
            indexed = {
                **row,
                "cache_path": relative,
                "cache_sha256": digest,
                "cache_width": crop.width,
                "cache_height": crop.height,
                "crop_x1": box[0],
                "crop_y1": box[1],
                "crop_x2": box[2],
                "crop_y2": box[3],
                "tiny_original": tiny,
                "minimum_expanded": expanded,
            }
            index.append(indexed)
            if tiny or expanded:
                affected.append(indexed)
        if number % 2000 == 0 or number == len(by_source):
            print(
                f"Crop cache: {number}/{len(by_source)} sources, {len(index)} images",
                flush=True,
            )
    index.sort(key=lambda r: str(r["object_id"]))
    write_csv(root / "index.csv", index)
    write_csv(root / "minimum_crop_report.csv", affected, list(index[0]))
    summary = {
        "recipe": recipe,
        "rows": len(index),
        "source_images": len(by_source),
        "counts": dict(Counter(f"{r['origin']}:{r['role']}" for r in index)),
        "tiny_original_boxes": sum(bool(r["tiny_original"]) for r in index),
        "expanded_boxes": sum(bool(r["minimum_expanded"]) for r in index),
        "dropped_boxes": 0,
        "jpeg_bytes": sum((root / str(r["cache_path"])).stat().st_size for r in index),
        "index_sha256": sha256_file(root / "index.csv"),
        "minimum_crop_report_sha256": sha256_file(root / "minimum_crop_report.csv"),
    }
    write_json(root / "receipt.json", summary)
    (root / "BUILDING.json").unlink()
    return root


def validate_cache(
    root: Path,
    release: FrozenRelease,
    *,
    deep: bool = False,
    recipe: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    """Verify index/labels at startup; deep=True also hashes every cached image."""
    if (root / "BUILDING.json").exists() or not (root / "receipt.json").is_file():
        raise DataError("Incomplete crop cache. Remove its partial directory and rebuild.")
    receipt = json.loads((root / "receipt.json").read_text())
    if receipt["recipe"]["release_sha256"] != release.digest:
        raise DataError("Cache belongs to another frozen release.")
    if recipe is not None and receipt["recipe"] != recipe:
        raise DataError("Cache recipe mismatch.")
    if sha256_file(root / "index.csv") != receipt["index_sha256"]:
        raise DataError("Cache index hash mismatch.")
    if sha256_file(root / "minimum_crop_report.csv") != receipt["minimum_crop_report_sha256"]:
        raise DataError("Minimum crop report hash mismatch.")
    rows = csv_rows(root / "index.csv")
    if len(rows) != receipt["rows"] or len({r["object_id"] for r in rows}) != len(rows):
        raise DataError("Cache row count or identity mismatch.")
    for row in rows:
        frozen = release.by_object.get(row["object_id"])
        if frozen is None or any(row[k] != v for k, v in frozen.items()):
            raise DataError("Cache altered a frozen label, role or source field.")
        path = safe_path(root, row["cache_path"])
        if not path.is_file() or (deep and sha256_file(path) != row["cache_sha256"]):
            raise DataError(f"Missing or corrupt cache image: {row['cache_path']}")
    return rows
