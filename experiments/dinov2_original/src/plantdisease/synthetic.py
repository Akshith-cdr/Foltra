"""Generate three synthetic photo identities plus duplicate/corrupt derivatives."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image, ImageDraw

from plantdisease.errors import DataError


def make_synthetic(project: Path, template: Path, *, corrupt: bool = False) -> Path:
    """Build isolated four-class fixtures, refusing an existing destination.

    There are two PD development photographs and one locked photograph, each
    with four labeled boxes. Copies are derivatives, not additional identities.
    PV images are distinct procedural images. The optional corrupt file also has
    an annotation, so image decoding (not a missing join) must reject it.
    """
    if project.exists():
        raise DataError(f"Synthetic destination already exists: {project}")
    try:
        config = yaml.safe_load(template.read_text())
    except yaml.YAMLError as exc:
        raise DataError(f"Invalid synthetic template YAML: {exc}") from exc
    if (
        not isinstance(config, dict)
        or not isinstance(config.get("paths"), dict)
        or not isinstance(config["paths"].get("dataset_root"), str)
    ):
        raise DataError("Synthetic template needs paths.dataset_root.")
    base = template.resolve().parent
    if base.name == "configs":
        base = base.parent
    protected = (base / config["paths"]["dataset_root"]).resolve()
    destination = project.resolve()
    if destination.is_relative_to(protected) or protected.is_relative_to(destination):
        raise DataError(
            "Synthetic destination must not overlap raw data. Use artifacts/ or a temp folder."
        )
    project.mkdir(parents=True)
    data = project / "data"
    classes = [f"Crop{i}___Disease{i}" for i in range(4)]
    for split in ("train", "test"):
        for child in ("img", "ann"):
            (data / "plantdoc" / split / child).mkdir(parents=True)
    config["paths"].update(
        dataset_root="data",
        output_root="artifacts/release",
        label_map="configs/label_map_v1.json",
    )
    config["split"]["search_trials"] = 32
    (project / "configs").mkdir()
    config_path = project / "configs/pipeline.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    labels = {
        "version": 1,
        "shared_classes": classes,
        "plantdoc_mappings": [
            {
                "original_label": f"label{i}",
                "mapped_label": cls,
                "status": ["D", "H?", "S?", "D"][i],
            }
            for i, cls in enumerate(classes)
        ],
    }
    (project / "configs/label_map_v1.json").write_text(json.dumps(labels, indent=2))
    boxes = [(8, 8, 60, 60), (68, 8, 120, 60), (8, 68, 60, 120), (68, 68, 120, 120)]

    def photo(seed: int) -> Image.Image:
        rng = np.random.default_rng(seed)
        pixels = rng.integers(20, 230, (128, 128, 3), dtype=np.uint8)
        image = Image.fromarray(pixels)
        draw = ImageDraw.Draw(image)
        for _ in range(24):
            x, y = map(int, rng.integers(0, 110, 2))
            draw.ellipse((x, y, x + 18, y + 12), fill=tuple(map(int, rng.integers(0, 256, 3))))
        return image

    def annotation(split: str, name: str, width: int = 128, height: int = 128) -> None:
        entries: list[dict[str, Any]] = [
            {
                "classTitle": f"label{i}",
                "geometryType": "rectangle",
                "points": {"exterior": [[x1, y1], [x2, y2]], "interior": []},
            }
            for i, (x1, y1, x2, y2) in enumerate(boxes)
        ]
        target = data / "plantdoc" / split / "ann" / (name + ".json")
        target.write_text(
            json.dumps({"size": {"width": width, "height": height}, "objects": entries})
        )

    for split, name, seed in [
        ("train", "source0.png", 100),
        ("train", "source1.png", 200),
        ("test", "locked.png", 300),
    ]:
        photo(seed).save(data / "plantdoc" / split / "img" / name)
        annotation(split, name)
    # A byte-identical development derivative must share a role with source0.
    original = data / "plantdoc/train/img/source0.png"
    (original.parent / "duplicate.png").write_bytes(original.read_bytes())
    annotation("train", "duplicate.png")
    # A test copy placed in official train must be excluded without reading test labels.
    locked = data / "plantdoc/test/img/locked.png"
    (original.parent / "test_copy.png").write_bytes(locked.read_bytes())
    annotation("train", "test_copy.png")
    for i, cls in enumerate(classes):
        folder = data / "plantvillage/color" / cls
        folder.mkdir(parents=True)
        photo(1000 + i).save(folder / "leaf.png")
    if corrupt:
        (original.parent / "corrupt.jpg").write_bytes(b"deliberately invalid image bytes")
        annotation("train", "corrupt.jpg")
    return config_path
