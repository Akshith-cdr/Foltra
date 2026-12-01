"""Image/box inference using the exact cached-val pixel preparation."""

import io
import math
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageOps
from torch import Tensor, nn

from plantdisease.data.augment import ImageTransform
from plantdisease.data.cache import effective_box, resize_short
from plantdisease.data.images import read_rgb
from plantdisease.errors import DataError
from plantdisease.inference.calibration import probabilities


def prepare_image(
    image: Image.Image,
    cache: dict[str, Any],
    transforms: dict[str, Any],
    box: list[float] | None = None,
) -> Tensor:
    image = ImageOps.exif_transpose(image).convert("RGB")
    if box is not None:
        if (
            len(box) != 4
            or any(not math.isfinite(v) for v in box)
            or not 0 <= box[0] < box[2] <= image.width
            or not 0 <= box[1] < box[3] <= image.height
        ):
            raise DataError("Box must be finite XYXY inside the EXIF-oriented image.")
        row = dict(zip(["left", "top", "right", "bottom"], box, strict=True))
        row.update(width=image.width, height=image.height)
        rectangle = effective_box(row, cache["margin"], cache["minimum_crop_size"])
        image = image.crop(rectangle)
    image = resize_short(image, cache["short_side"])
    # Reproduce Stage B's JPEG95 4:4:4 round trip before deterministic val transforms.
    stream = io.BytesIO()
    image.save(
        stream, format="JPEG", quality=cache["jpeg_quality"], subsampling=0, optimize=False
    )
    stream.seek(0)
    with Image.open(stream) as decoded:
        return ImageTransform(transforms, training=False)(decoded.convert("RGB"))


class Predictor:
    def __init__(
        self,
        model: nn.Module,
        classes: list[str],
        cache: dict[str, Any],
        transforms: dict[str, Any],
        temperature: float,
        threshold: float,
    ):
        if not 0 <= threshold <= math.nextafter(1.0, 2.0):
            raise ValueError("Threshold outside [0, nextafter(1)].")
        probabilities(torch.zeros(1, len(classes)), temperature)
        self.model = model.cpu().float().eval()
        self.classes = classes
        self.cache, self.transforms = cache, transforms
        self.temperature, self.threshold = temperature, threshold

    def predict(
        self, image: Image.Image | Path, boxes: list[list[float]] | None = None,
        *, crop: str | None = None,
    ) -> list[dict[str, Any]]:
        eligible_ids = None
        if crop is not None:
            crop_name = crop.strip().casefold()
            matching_ids = [
                i for i, label in enumerate(self.classes)
                if label.partition("___")[0].casefold() == crop_name
            ]
            if not matching_ids:
                raise ValueError(f"Unknown crop {crop!r} in the classifier classes.")
            eligible_ids = torch.tensor(matching_ids, dtype=torch.long)

        rgb = read_rgb(image)[0] if isinstance(image, Path) else image
        tensors = (
            [prepare_image(rgb, self.cache, self.transforms, b) for b in boxes]
            if boxes is not None
            else [prepare_image(rgb, self.cache, self.transforms)]
        )
        if not tensors:
            return []
        # Bound memory for arbitrary box lists.
        with torch.inference_mode():
            logits = torch.cat([self.model(x.unsqueeze(0)) for x in tensors])
            probs = probabilities(logits, self.temperature)
        result = []
        for i, row in enumerate(probs):
            # Select from the full softmax so the frozen cutoff sees the original scores.
            candidates = row if eligible_ids is None else row[eligible_ids]
            scores, ids = candidates.topk(min(3, len(candidates)))
            if eligible_ids is not None:
                ids = eligible_ids[ids]
            result.append(
                {
                    "box": boxes[i] if boxes is not None else None,
                    "top3": [
                        {
                            "label": self.classes[int(k)],
                            "class_id": int(k),
                            "probability": float(p),
                        }
                        for p, k in zip(scores, ids, strict=True)
                    ],
                    "uncertain": float(scores[0]) < self.threshold,
                    "temperature": self.temperature,
                }
            )
        return result
