"""CPU image transforms and CutMix with explicit, auditable target semantics."""

import io
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torchvision import transforms as T

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class JPEGCompression:
    def __init__(self, probability: float, quality: list[int]):
        self.probability = probability
        self.quality = quality

    def __call__(self, image: Image.Image) -> Image.Image:
        if torch.rand(()).item() >= self.probability:
            return image
        quality = int(torch.randint(self.quality[0], self.quality[1] + 1, ()).item())
        stream = io.BytesIO()
        image.save(stream, format="JPEG", quality=quality)
        stream.seek(0)
        with Image.open(stream) as encoded:
            return encoded.convert("RGB").copy()


class ImageTransform:
    """Eval: aspect-preserving resize plus center crop; train uses only cached RGB."""

    def __init__(self, settings: dict[str, Any], *, training: bool):
        size = settings["size"]
        operations: list[Any] = [RGB()]
        if training:
            policy = (
                T.TrivialAugmentWide() if settings["policy"] == "trivial" else T.RandAugment()
            )
            operations += [
                T.RandomResizedCrop(size, scale=tuple(settings["crop_scale"]), antialias=True),
                T.RandomHorizontalFlip(),
                policy,
                T.ColorJitter(
                    brightness=settings["color_jitter"],
                    contrast=settings["color_jitter"],
                    saturation=settings["color_jitter"],
                    hue=0.03,
                ),
                T.RandomApply(
                    [T.GaussianBlur(3, sigma=(0.1, 1.5))], p=settings["blur_probability"]
                ),
                JPEGCompression(settings["jpeg_probability"], settings["jpeg_quality"]),
            ]
        else:
            operations += [
                T.Resize(round(size * 256 / 224), antialias=True),
                T.CenterCrop(size),
            ]
        self.operations = T.Compose([*operations, T.ToTensor(), T.Normalize(MEAN, STD)])

    def __call__(self, image: Image.Image) -> Tensor:
        return self.operations(image)  # type: ignore[no-any-return]


class RGB:
    def __call__(self, image: Image.Image) -> Image.Image:
        return image.convert("RGB")


def cutmix(
    images: Tensor,
    labels: Tensor,
    classes: int,
    *,
    probability: float = 0.5,
    alpha: float = 1.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Mix within a completed logical batch; return original labels and soft targets.

    Lambda uses the actual clipped rectangle area. No class ID is rewritten.
    Call with a distinct deterministic seed per epoch/batch in a future trainer.
    """
    if images.ndim != 4 or labels.ndim != 1 or len(images) != len(labels):
        raise ValueError("CutMix expects BCHW images and B integer class IDs.")
    if not 0 <= probability <= 1 or alpha <= 0:
        raise ValueError("Invalid CutMix probability or alpha.")
    if len(labels) == 0 or bool(torch.any((labels < 0) | (labels >= classes))):
        raise ValueError("CutMix labels must be nonempty valid class IDs.")
    rng = np.random.default_rng(seed)
    permutation = torch.as_tensor(rng.permutation(len(labels)), device=labels.device)
    output = images.clone()
    lam = 1.0
    box = (0, 0, 0, 0)
    if len(labels) > 1 and rng.random() < probability:
        fraction = np.sqrt(1 - rng.beta(alpha, alpha))
        height, width = images.shape[-2:]
        cut_w, cut_h = round(width * fraction), round(height * fraction)
        cx, cy = int(rng.integers(width)), int(rng.integers(height))
        x1, y1 = max(0, cx - cut_w // 2), max(0, cy - cut_h // 2)
        x2, y2 = min(width, cx + (cut_w + 1) // 2), min(height, cy + (cut_h + 1) // 2)
        output[:, :, y1:y2, x1:x2] = images[permutation.to(images.device), :, y1:y2, x1:x2]
        lam = 1 - (x2 - x1) * (y2 - y1) / (height * width)
        box = x1, y1, x2, y2
    targets = torch.nn.functional.one_hot(labels, classes).to(dtype=images.dtype)
    targets = targets * lam + targets[permutation] * (1 - lam)
    return {
        "images": output,
        "targets": targets,
        "labels_a": labels.clone(),
        "labels_b": labels[permutation].clone(),
        "permutation": permutation,
        "lambda": lam,
        "box": box,
    }
