"""Crop every annotated leaf once and save it as a small JPEG.

python -m src.prepare_data --split train
python -m src.prepare_data --split val
python -m src.prepare_data --split test
"""

import argparse
import csv
import json
import math
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image, ImageOps

from src.utils import load_config, load_label_mapping


def read_image(path):
    with Image.open(path) as image:
        image.load()
        return ImageOps.exif_transpose(image).convert("RGB")


def leaf_box(row, width, height, margin, min_size):
    left, top, right, bottom = (float(row[k]) for k in ("left", "top", "right", "bottom"))
    dx, dy = (right - left) * margin, (bottom - top) * margin
    x1, y1 = max(0, math.floor(left - dx)), max(0, math.floor(top - dy))
    x2, y2 = min(width, math.ceil(right + dx)), min(height, math.ceil(bottom + dy))
    box = []
    for lo, hi, limit in [(x1, x2, width), (y1, y2, height)]:
        size = min(limit, max(hi - lo, min_size))
        start = max(0, min(limit - size, math.floor((lo + hi - size) / 2)))
        box.extend([start, start + size])
    return box[0], box[2], box[1], box[3]


def resize_short(image, size):
    scale = size / min(image.size)
    new_size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    return image.resize(new_size, Image.Resampling.LANCZOS)


def crop_name(object_id):
    return object_id.replace(":", "_") + ".jpg"


def crop_source(job):
    image_path, rows, out_dir, settings = job
    image = read_image(image_path)
    for row in rows:
        target = out_dir / crop_name(row["object_id"])
        if target.exists():
            continue
        if row["origin"] == "pv":
            box = (0, 0, image.width, image.height)
        else:
            box = leaf_box(row, image.width, image.height, settings["margin"], settings["min_size"])
        crop = resize_short(image.crop(box), settings["short_side"])
        crop.save(target, quality=settings["jpeg_quality"], subsampling=0,
                  optimize=False, progressive=False, exif=b"")


def test_rows(dataset_root, splits_dir, label_map):
    mapping = load_label_mapping(label_map)
    rows = []
    with open(splits_dir / "test_images.csv", newline="") as f:
        images = list(csv.DictReader(f))
    for image in images:
        name = Path(image["image_path"]).name
        with open(dataset_root / "plantdoc/test/ann" / f"{name}.json") as f:
            annotation = json.load(f)
        for index, obj in enumerate(annotation["objects"]):
            (left, top), (right, bottom) = obj["points"]["exterior"]
            mapped, status, target = mapping[obj["classTitle"]]
            rows.append({
                "object_id": f"{image['source_id']}:{index}",
                "source_id": image["source_id"],
                "origin": "pd_test",
                "image_path": image["image_path"],
                "left": left, "top": top, "right": right, "bottom": bottom,
                "original_label": obj["classTitle"],
                "mapped_label": mapped,
                "status": status,
                "target_index": target,
            })
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--split", choices=["train", "val", "test"], required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    cfg = load_config(args.config)
    dataset_root = Path(cfg["data"]["dataset_root"])
    splits_dir = Path(cfg["data"]["splits"])
    out_dir = Path(cfg["data"]["crops"]) / args.split
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.split == "test":
        rows = test_rows(dataset_root, splits_dir, cfg["data"]["label_map"])
    else:
        with open(splits_dir / f"{args.split}.csv", newline="") as f:
            rows = list(csv.DictReader(f))

    by_image = defaultdict(list)
    for row in rows:
        by_image[row["image_path"]].append(row)
    jobs = [(dataset_root / path, items, out_dir, cfg["crops"]) for path, items in sorted(by_image.items())]

    with ProcessPoolExecutor(args.workers) as pool:
        for done, _ in enumerate(pool.map(crop_source, jobs, chunksize=64), 1):
            if done % 5000 == 0 or done == len(jobs):
                print(f"{args.split}: {done}/{len(jobs)} images")

    with open(Path(cfg["data"]["crops"]) / f"{args.split}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]) + ["crop_path"])
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "crop_path": f"{args.split}/{crop_name(row['object_id'])}"})
    print(f"Saved {len(rows)} crops to {out_dir}")


if __name__ == "__main__":
    main()
