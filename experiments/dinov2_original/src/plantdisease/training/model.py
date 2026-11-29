"""Explicit 224 DINOv2 construction and head-only/backbone training modes."""

from pathlib import Path
from typing import Any

import torch
from torch import nn

from plantdisease.errors import DataError


def build_model(
    options: dict[str, Any], cache: Path, *, tiny: bool = False, resume: bool = False
) -> nn.Module:
    import timm
    from timm.models.vision_transformer import VisionTransformer

    model: Any
    if tiny:
        model = VisionTransformer(
            img_size=options["input_size"],
            patch_size=14,
            embed_dim=48,
            depth=2,
            num_heads=3,
            num_classes=38,
            drop_path_rate=options["drop_path"],
        )
    else:
        # timm's checkpoint_filter_fn bicubically resamples the pretrained 37x37
        # patch positions to 16x16, preserving the CLS token. No 518 transform defaults.
        model = timm.create_model(
            options["name"],
            pretrained=options["pretrained"] and not resume,
            img_size=224,
            num_classes=38,
            drop_path_rate=options["drop_path"],
            cache_dir=str(cache),
        )
    expected = (options["input_size"] // 14) ** 2 + 1
    if model.pos_embed.shape[1] != expected or model.head.out_features != 38:
        raise DataError("Unexpected positional grid or classification head.")
    return model  # type: ignore[no-any-return]


def set_phase(model: nn.Module, phase: str) -> None:
    if phase not in {"lp", "ft"}:
        raise DataError("Training phase must be lp or ft.")
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(phase == "ft" or name.startswith("head."))
    if phase == "lp":
        model.eval()
        model.get_submodule("head").train()
    else:
        model.train()


def parameter_groups(
    model: nn.Module, phase: str, settings: dict[str, Any]
) -> list[dict[str, Any]]:
    """Include EVERY parameter exactly once, frozen parameters at LR zero in LP."""
    depth = len(model.get_submodule("blocks"))  # type: ignore[arg-type]
    groups: dict[tuple[int, bool], dict[str, Any]] = {}
    for name, parameter in model.named_parameters():
        head = name.startswith("head.")
        layer = depth + 1 if head else 0
        if name.startswith("blocks."):
            layer = int(name.split(".")[1]) + 1
        elif name.startswith(("norm.", "fc_norm.")):
            layer = depth
        decay = parameter.ndim > 1 and name not in {"pos_embed", "cls_token"}
        key = (layer, decay)
        lr = (
            settings["head_lr"]
            if head
            else (settings["backbone_lr"] * settings["layer_decay"] ** (depth - layer))
        )
        if phase == "lp" and not head:
            lr = 0.0
        group = groups.setdefault(
            key,
            {
                "params": [],
                "names": [],
                "lr": lr,
                "weight_decay": settings["weight_decay"] if decay else 0.0,
                "layer": layer,
            },
        )
        group["params"].append(parameter)
        group["names"].append(name)
    result = list(groups.values())
    ids = [id(p) for group in result for p in group["params"]]
    if len(ids) != len(set(ids)) or set(ids) != {id(p) for p in model.parameters()}:
        raise DataError("Optimizer groups must partition all model parameters exactly once.")
    return result


class WarmupCosine:
    """Per-phase schedule in successful optimizer updates; first update has warmup LR."""

    def __init__(self, optimizer: torch.optim.Optimizer, total: int, warmup: int):
        import math

        self.optimizer = optimizer
        self.total, self.warmup, self.completed = max(1, total), warmup, 0
        self.base_lrs = [float(g["lr"]) for g in optimizer.param_groups]
        self._math = math
        self.apply()

    def apply(self) -> None:
        upcoming = self.completed + 1
        if self.warmup and upcoming <= self.warmup:
            factor = upcoming / self.warmup
        else:
            progress = min(
                1.0,
                max(0.0, (upcoming - self.warmup - 1) / max(1, self.total - self.warmup - 1)),
            )
            factor = 0.5 * (1 + self._math.cos(self._math.pi * progress))
        for group, lr in zip(self.optimizer.param_groups, self.base_lrs, strict=True):
            group["lr"] = lr * factor

    def step(self) -> None:
        self.completed += 1
        self.apply()

    def state_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "warmup": self.warmup,
            "completed": self.completed,
            "base_lrs": self.base_lrs,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.total, self.warmup = state["total"], state["warmup"]
        self.completed, self.base_lrs = state["completed"], state["base_lrs"]
        self.apply()
