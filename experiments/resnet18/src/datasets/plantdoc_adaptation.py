"""Approved PlantDoc train crops and source-image-level adaptation split."""
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageOps
from torch.utils.data import Dataset


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class PlantDocAdaptationDataset(Dataset):
    """Only the PlantDoc train split; `records` may select a source-group subset."""

    def __init__(self, root, split, label_mapping, class_to_idx, transform=None, records=None):
        if split != "train":
            raise ValueError("PlantDoc adaptation accepts only the train split")
        self.root = Path(root)
        self.split = split
        self.label_mapping = dict(label_mapping)
        self.class_to_idx = dict(class_to_idx)
        self.transform = transform
        if not self.label_mapping or len(set(self.label_mapping.values())) != len(self.label_mapping):
            raise ValueError("PlantDoc mapping must be nonempty and one-to-one")
        missing = set(self.label_mapping.values()) - set(self.class_to_idx)
        if missing:
            raise ValueError(f"Mapped classes absent from checkpoint: {sorted(missing)}")
        supplied = records is not None
        candidates = list(records) if supplied else self._read_records()
        self.records = [self._validate_record(record, verify_annotation=supplied) for record in candidates]

    def _validate_record(self, record, verify_annotation=False):
        """Keep supplied subsets inside the configured train tree and mapping."""
        train_dir = (self.root / "train").resolve()
        image_dir = (train_dir / "img").resolve()
        annotation_dir = (train_dir / "ann").resolve()
        try:
            image_dir.relative_to(train_dir)
            annotation_dir.relative_to(train_dir)
            image_path = Path(record["image_path"]).resolve(strict=True)
            annotation_path = Path(record["annotation_path"]).resolve(strict=True)
            image_relative = image_path.relative_to(image_dir)
            annotation_relative = annotation_path.relative_to(annotation_dir)
            plantdoc_class = record["plantdoc_class"]
            target_class = self.label_mapping[plantdoc_class]
            target_index = self.class_to_idx[target_class]
        except (KeyError, OSError, ValueError, TypeError) as exc:
            raise ValueError("PlantDoc adaptation record must reference an approved train image and annotation") from exc
        if (not image_path.is_file() or not annotation_path.is_file()
                or annotation_relative != Path(str(image_relative) + ".json")
                or record.get("target_class") != target_class
                or record.get("target_index") != target_index):
            raise ValueError("PlantDoc adaptation record has inconsistent train paths or target label")
        if verify_annotation:
            with annotation_path.open(encoding="utf-8") as handle:
                annotation = json.load(handle)
            objects = annotation.get("objects")
            index = record.get("object_index")
            if (not isinstance(objects, list) or not isinstance(index, int)
                    or isinstance(index, bool) or not 0 <= index < len(objects)):
                raise ValueError("PlantDoc adaptation record has an invalid annotation object index")
            obj = objects[index]
            exterior = obj.get("points", {}).get("exterior", [])
            expected_size = (annotation.get("size", {}).get("width"),
                             annotation.get("size", {}).get("height"))
            expected_bbox = tuple(value for point in exterior for value in point)
            if (obj.get("classTitle") != plantdoc_class or obj.get("geometryType") != "rectangle"
                    or tuple(record.get("bbox", ())) != expected_bbox
                    or tuple(record.get("annotated_size", ())) != expected_size):
                raise ValueError("PlantDoc adaptation record disagrees with its train annotation")
        return {**record, "image_path": image_path, "annotation_path": annotation_path}

    def _read_records(self):
        annotation_dir = self.root / "train" / "ann"
        image_dir = self.root / "train" / "img"
        if not annotation_dir.is_dir() or not image_dir.is_dir():
            raise FileNotFoundError("Expected PlantDoc train/img and train/ann directories")
        records = []
        for annotation_path in sorted(annotation_dir.glob("*.json"), key=lambda p: p.name):
            with annotation_path.open(encoding="utf-8") as handle:
                annotation = json.load(handle)
            objects = annotation.get("objects")
            if not isinstance(objects, list):
                raise ValueError(f"Missing objects list: {annotation_path}")
            image_path = image_dir / annotation_path.name[:-5]
            for object_index, obj in enumerate(objects):
                plantdoc_class = obj.get("classTitle")
                if plantdoc_class not in self.label_mapping:
                    continue
                if obj.get("geometryType") != "rectangle":
                    raise ValueError(f"Approved object is not a rectangle: {annotation_path} object {object_index}")
                exterior = obj.get("points", {}).get("exterior", [])
                if len(exterior) != 2 or any(len(point) != 2 for point in exterior):
                    raise ValueError(f"Invalid rectangle: {annotation_path} object {object_index}")
                left, top = exterior[0]
                right, bottom = exterior[1]
                width = annotation.get("size", {}).get("width")
                height = annotation.get("size", {}).get("height")
                values = (left, top, right, bottom, width, height)
                if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values):
                    raise ValueError(f"Non-numeric rectangle or image size: {annotation_path} object {object_index}")
                if not (0 <= left < right <= width and 0 <= top < bottom <= height):
                    raise ValueError(f"Out-of-bounds rectangle: {annotation_path} object {object_index}")
                if not image_path.is_file():
                    raise FileNotFoundError(f"Missing image for {annotation_path}: {image_path}")
                target_class = self.label_mapping[plantdoc_class]
                records.append({
                    "image_path": image_path, "annotation_path": annotation_path,
                    "object_index": object_index, "plantdoc_class": plantdoc_class,
                    "target_class": target_class, "target_index": self.class_to_idx[target_class],
                    "bbox": (left, top, right, bottom), "annotated_size": (width, height),
                })
        return records

    @property
    def source_images(self):
        return {record["image_path"] for record in self.records}

    def with_records(self, records, transform=None):
        return type(self)(self.root, "train", self.label_mapping, self.class_to_idx,
                          transform=transform, records=records)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        with Image.open(record["image_path"]) as source:
            source = ImageOps.exif_transpose(source)
            if source.size != record["annotated_size"]:
                raise ValueError(f"Annotation/image size mismatch for {record['image_path']}: "
                                 f"{record['annotated_size']} != {source.size}")
            crop = source.crop(record["bbox"]).convert("RGB")
        if self.transform is not None:
            crop = self.transform(crop)
        return crop, record["target_index"]


def exclude_test_matches(dataset, expected):
    """Read test filenames and image bytes only to build a leakage denylist."""
    test_dir = dataset.root / "test" / "img"
    if not test_dir.is_dir():
        raise FileNotFoundError(f"PlantDoc test image directory missing: {test_dir}")
    test_files = sorted((p for p in test_dir.iterdir() if p.is_file()), key=lambda p: p.name)
    if not test_files:
        raise ValueError("PlantDoc test image denylist is empty")
    test_names = {p.name for p in test_files}
    test_hashes = {sha256_file(p) for p in test_files}
    sources = sorted(dataset.source_images, key=lambda p: p.name)
    excluded = []
    accepted = set()
    for source in sources:
        digest = sha256_file(source)
        reasons = []
        if source.name in test_names:
            reasons.append("filename")
        if digest in test_hashes:
            reasons.append("sha256")
        if reasons:
            excluded.append({"filename": source.name, "sha256": digest, "reasons": reasons})
        else:
            accepted.add(source)
    filtered = [record for record in dataset.records if record["image_path"] in accepted]
    observed = {
        "approved_objects_before_exclusion": len(dataset),
        "approved_objects_after_exclusion": len(filtered),
        "source_images_after_exclusion": len(accepted),
        "approved_classes": len({r["plantdoc_class"] for r in filtered}),
    }
    wanted = {key: int(expected[key]) for key in observed}
    if observed != wanted:
        raise ValueError(f"PlantDoc adaptation pool mismatch: expected {wanted}, observed {observed}")
    details = {
        "counts": observed,
        "excluded_source_images": len(excluded),
        "excluded_approved_objects": len(dataset) - len(filtered),
        "excluded": excluded,
        "test_image_count": len(test_files),
        "test_image_sha256_count": len(test_hashes),
        "policy": "exclude PlantDoc train source if filename or SHA-256 matches any test image",
    }
    return filtered, details


def split_source_groups(records, classes, seed, validation_fraction):
    """Deterministically choose disjoint source groups with every class in both."""
    if not 0 < validation_fraction < 1:
        raise ValueError("PlantDoc validation_fraction must be between zero and one")
    by_source = defaultdict(list)
    for record in records:
        by_source[record["image_path"].name].append(record)
    sources = sorted(by_source)
    val_size = round(len(sources) * validation_fraction)
    if not 0 < val_size < len(sources):
        raise ValueError("PlantDoc split leaves an empty train or validation group")
    required = set(classes)
    if not required:
        raise ValueError("No approved PlantDoc classes")
    if any(sum(name in {r["plantdoc_class"] for r in group} for group in by_source.values()) < 2
           for name in required):
        raise ValueError("Cannot put every approved PlantDoc class in both source groups")
    rng = random.Random(seed)
    for _ in range(1000):
        order = sources[:]
        rng.shuffle(order)
        val_sources = set(order[:val_size])
        train_sources = set(order[val_size:])
        train_classes = {r["plantdoc_class"] for source in train_sources for r in by_source[source]}
        val_classes = {r["plantdoc_class"] for source in val_sources for r in by_source[source]}
        if required <= train_classes and required <= val_classes:
            break
    else:
        raise ValueError("Cannot form a source-group split containing all approved classes")
    train_records = [r for r in records if r["image_path"].name in train_sources]
    val_records = [r for r in records if r["image_path"].name in val_sources]
    if train_sources & val_sources or len(train_records) + len(val_records) != len(records):
        raise RuntimeError("Invalid PlantDoc source assignment")
    assignment = {
        "seed": int(seed), "validation_fraction": float(validation_fraction),
        "adaptation_train": sorted(train_sources), "adaptation_val": sorted(val_sources),
        "source_image_counts": {"adaptation_train": len(train_sources),
                                "adaptation_val": len(val_sources)},
        "object_counts": {"adaptation_train": len(train_records),
                          "adaptation_val": len(val_records)},
        "class_objects": {
            "adaptation_train": dict(sorted(Counter(r["plantdoc_class"] for r in train_records).items())),
            "adaptation_val": dict(sorted(Counter(r["plantdoc_class"] for r in val_records).items())),
        },
    }
    return train_records, val_records, assignment
