import io

import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision import transforms as T

from src.prepare_data import leaf_box, resize_short

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class RGB:
    def __call__(self, image):
        return image.convert("RGB")


class RandomJPEG:
    def __init__(self, probability, quality):
        self.probability = probability
        self.quality = quality

    def __call__(self, image):
        if torch.rand(()).item() >= self.probability:
            return image
        quality = int(torch.randint(self.quality[0], self.quality[1] + 1, ()).item())
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=quality)
        buffer.seek(0)
        with Image.open(buffer) as encoded:
            return encoded.convert("RGB").copy()


def train_transform(cfg):
    size = cfg["size"]
    return T.Compose([
        RGB(),
        T.RandomResizedCrop(size, scale=tuple(cfg["crop_scale"]), antialias=True),
        T.RandomHorizontalFlip(),
        T.TrivialAugmentWide(),
        T.ColorJitter(brightness=cfg["color_jitter"], contrast=cfg["color_jitter"],
                      saturation=cfg["color_jitter"], hue=0.03),
        T.RandomApply([T.GaussianBlur(3, sigma=(0.1, 1.5))], p=cfg["blur_probability"]),
        RandomJPEG(cfg["jpeg_probability"], cfg["jpeg_quality"]),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])


def eval_transform(size=224):
    return T.Compose([
        RGB(),
        T.Resize(round(size * 256 / 224), antialias=True),
        T.CenterCrop(size),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])


def cutmix(images, labels, num_classes, probability=0.5, alpha=1.0, seed=42):
    rng = np.random.default_rng(seed)
    permutation = torch.as_tensor(rng.permutation(len(labels)), device=labels.device)
    mixed = images.clone()
    lam = 1.0
    if len(labels) > 1 and rng.random() < probability:
        fraction = np.sqrt(1 - rng.beta(alpha, alpha))
        height, width = images.shape[-2:]
        cut_w, cut_h = round(width * fraction), round(height * fraction)
        cx, cy = int(rng.integers(width)), int(rng.integers(height))
        x1, y1 = max(0, cx - cut_w // 2), max(0, cy - cut_h // 2)
        x2, y2 = min(width, cx + (cut_w + 1) // 2), min(height, cy + (cut_h + 1) // 2)
        mixed[:, :, y1:y2, x1:x2] = images[permutation, :, y1:y2, x1:x2]
        lam = 1 - (x2 - x1) * (y2 - y1) / (height * width)
    targets = torch.nn.functional.one_hot(labels, num_classes).to(images.dtype)
    targets = targets * lam + targets[permutation] * (1 - lam)
    return mixed, targets


def prepare_image(image, crop_cfg, size=224, box=None):
    """Same pixels as a cached crop: optional leaf box, short side 256, JPEG95 round trip."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    if box is not None:
        row = dict(zip(["left", "top", "right", "bottom"], box))
        image = image.crop(leaf_box(row, image.width, image.height,
                                    crop_cfg["margin"], crop_cfg["min_size"]))
    image = resize_short(image, crop_cfg["short_side"])
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=crop_cfg["jpeg_quality"], subsampling=0, optimize=False)
    buffer.seek(0)
    with Image.open(buffer) as decoded:
        return torch.as_tensor(eval_transform(size)(decoded.convert("RGB")))
