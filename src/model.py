import math

import timm
import torch


def build_model(cfg, num_classes=38, pretrained=None):
    """DINOv2 ViT-B/14 at 224 px (positional grid resampled from 37x37 to 16x16) with a new head."""
    return timm.create_model(
        cfg["name"],
        pretrained=cfg["pretrained"] if pretrained is None else pretrained,
        img_size=224,
        num_classes=num_classes,
        drop_path_rate=cfg["drop_path"],
    )


def load_model(cfg, checkpoint, device=torch.device("cpu")):
    model = build_model(cfg, pretrained=False)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model.to(device).eval()


def set_phase(model, phase):
    """lp: train only the head on frozen features. ft: train everything."""
    for name, param in model.named_parameters():
        param.requires_grad_(phase == "ft" or name.startswith("head."))
    if phase == "lp":
        model.eval()
        model.head.train()
    else:
        model.train()


def parameter_groups(model, phase, cfg):
    """Layer-wise LR decay; no weight decay on biases, norms, pos_embed and cls_token."""
    depth = len(model.blocks)
    groups = {}
    for name, param in model.named_parameters():
        head = name.startswith("head.")
        layer = depth + 1 if head else 0
        if name.startswith("blocks."):
            layer = int(name.split(".")[1]) + 1
        elif name.startswith(("norm.", "fc_norm.")):
            layer = depth
        decay = param.ndim > 1 and name not in {"pos_embed", "cls_token"}
        if head:
            lr = cfg["head_lr"]
        else:
            lr = cfg["backbone_lr"] * cfg["layer_decay"] ** (depth - layer)
        if phase == "lp" and not head:
            lr = 0.0
        group = groups.setdefault((layer, decay), {
            "params": [], "names": [], "lr": lr,
            "weight_decay": cfg["weight_decay"] if decay else 0.0, "layer": layer,
        })
        group["params"].append(param)
        group["names"].append(name)
    return list(groups.values())


class WarmupCosine:
    """Linear warmup then cosine decay, counted in optimizer updates."""

    def __init__(self, optimizer, total, warmup):
        self.optimizer = optimizer
        self.total = max(1, total)
        self.warmup = warmup
        self.completed = 0
        self.base_lrs = [float(g["lr"]) for g in optimizer.param_groups]
        self.apply()

    def apply(self):
        step = self.completed + 1
        if self.warmup and step <= self.warmup:
            factor = step / self.warmup
        else:
            progress = (step - self.warmup - 1) / max(1, self.total - self.warmup - 1)
            factor = 0.5 * (1 + math.cos(math.pi * min(1.0, max(0.0, progress))))
        for group, lr in zip(self.optimizer.param_groups, self.base_lrs):
            group["lr"] = lr * factor

    def step(self):
        self.completed += 1
        self.apply()

    def state_dict(self):
        return {"total": self.total, "warmup": self.warmup,
                "completed": self.completed, "base_lrs": self.base_lrs}

    def load_state_dict(self, state):
        self.total, self.warmup = state["total"], state["warmup"]
        self.completed, self.base_lrs = state["completed"], state["base_lrs"]
        self.apply()


def make_optimizer(model, phase, cfg, steps):
    set_phase(model, phase)
    optimizer = torch.optim.AdamW(parameter_groups(model, phase, cfg), foreach=False)
    return optimizer, WarmupCosine(optimizer, steps, math.floor(steps * cfg["warmup_fraction"]))
