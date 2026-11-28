"""Train DINOv2 with linear-probe-then-fine-tune and 24 PlantDoc + 8 PlantVillage crops per batch.

python -m src.train
python -m src.train --resume runs/dinov2_field_mix/last.pt
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.amp.grad_scaler import GradScaler
from torch.utils.data import DataLoader

from src.datasets import CropDataset, seed_worker
from src.evaluate import domain_report, predict
from src.model import build_model, make_optimizer, set_phase
from src.sampler import DomainBatchSampler
from src.transforms import cutmix, eval_transform, train_transform
from src.utils import get_device, load_classes, load_config, save_json, set_seed


def train_step(model, optimizer, scaler, images, targets, device, cfg):
    """One update on 32 images, accumulated over micro-batches."""
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0
    smoothing = cfg["label_smoothing"]
    for start in range(0, len(images), cfg["micro_batch"]):
        x = images[start:start + cfg["micro_batch"]].to(device)
        y = targets[start:start + cfg["micro_batch"]].to(device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(x)
            soft = y * (1 - smoothing) + smoothing / y.shape[1]
            loss = -(soft * torch.log_softmax(logits.float(), dim=1)).sum(1).mean()
        if not torch.isfinite(loss):
            optimizer.zero_grad(set_to_none=True)
            return None
        fraction = len(x) / len(images)
        scaler.scale(loss * fraction).backward()
        total_loss += loss.item() * fraction
    scaler.unscale_(optimizer)
    norm = torch.nn.utils.clip_grad_norm_(
        [p for p in model.parameters() if p.requires_grad], cfg["grad_clip"])
    if not torch.isfinite(norm):
        optimizer.zero_grad(set_to_none=True)
        scaler.update()
        return None
    scaler.step(optimizer)
    scaler.update()
    return total_loss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    tcfg = cfg["train"]
    seed = tcfg["seed"]
    set_seed(seed)
    device = get_device(tcfg["device"])
    classes = load_classes(cfg["data"]["label_map"])
    out = Path(tcfg["output"])
    out.mkdir(parents=True, exist_ok=True)
    save_json(out / "config.json", cfg)

    train_data = CropDataset(cfg["data"]["crops"], "train", train_transform(cfg["augment"]))
    val_data = CropDataset(cfg["data"]["crops"], "val", eval_transform(cfg["augment"]["size"]))
    print(f"train crops: {len(train_data)}, val crops: {len(val_data)}, device: {device}")

    model = build_model(cfg["model"], len(classes)).to(device)
    scaler = GradScaler("cuda", init_scale=tcfg["grad_scaler_init_scale"], enabled=device.type == "cuda")
    epochs = tcfg["lp_epochs"] + tcfg["ft_epochs"]
    batches = tcfg["batches_per_epoch"]
    expected = {"pd_train": tcfg["plantdoc_per_batch"], "pv": tcfg["plantvillage_per_batch"]}

    phase = "lp" if tcfg["lp_epochs"] else "ft"
    optimizer, scheduler = make_optimizer(model, phase, tcfg, tcfg[f"{phase}_epochs"] * batches)
    start_epoch, best, history = 0, None, []
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=False)
        phase = state["phase"]
        optimizer, scheduler = make_optimizer(model, phase, tcfg, tcfg[f"{phase}_epochs"] * batches)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start_epoch, best, history = state["epoch"] + 1, state["best"], state["history"]

    for epoch in range(start_epoch, epochs):
        wanted = "lp" if epoch < tcfg["lp_epochs"] else "ft"
        if wanted != phase:
            phase = wanted
            optimizer, scheduler = make_optimizer(model, phase, tcfg, tcfg[f"{phase}_epochs"] * batches)
        set_phase(model, phase)

        sampler = DomainBatchSampler(train_data.rows, tcfg["plantdoc_per_batch"], tcfg["plantvillage_per_batch"],
                                     batches, seed, tcfg["class_balance_power"])
        sampler.set_epoch(epoch)
        loader = DataLoader(
            train_data, batch_sampler=sampler, num_workers=tcfg["workers"], worker_init_fn=seed_worker,
            persistent_workers=False, multiprocessing_context="spawn" if tcfg["workers"] else None,
            generator=torch.Generator().manual_seed(seed + epoch),
        )
        losses, skipped, started = [], 0, time.time()
        for number, batch in enumerate(loader):
            counts = {d: batch["origin"].count(d) for d in expected}
            assert counts == expected, f"batch domain mix changed: {counts}"
            images, targets = cutmix(batch["image"], batch["target"], len(classes),
                                     cfg["augment"]["cutmix_probability"], cfg["augment"]["cutmix_alpha"],
                                     seed=seed + epoch * len(sampler) + number)
            loss = train_step(model, optimizer, scaler, images, targets, device, tcfg)
            if loss is None:
                skipped += 1
                continue
            scheduler.step()
            losses.append(loss)
            if (number + 1) % 50 == 0:
                print(f"epoch {epoch} [{phase}] batch {number + 1}/{batches} loss {np.mean(losses):.4f}")

        logits = predict(model, val_data, device, cfg["evaluate"]["batch_size"], amp=True)
        plantdoc = domain_report(logits, val_data.rows, "pd_train", len(classes), 10)
        plantvillage = domain_report(logits, val_data.rows, "pv", len(classes), 10)
        score = plantdoc["macro_f1_all_classes"]
        improved = best is None or score > best
        best = score if improved else best
        history.append({
            "epoch": epoch, "phase": phase, "train_loss": float(np.mean(losses)) if losses else None,
            "skipped_steps": skipped, "minutes": (time.time() - started) / 60,
            "plantdoc_val_accuracy": plantdoc["accuracy"], "plantdoc_val_macro_f1": score,
            "plantvillage_val_accuracy": plantvillage["accuracy"],
        })
        print(history[-1])
        save_json(out / "history.json", history)
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": epoch, "phase": phase, "best": best, "history": history}, out / "last.pt")
        if improved:
            torch.save(model.state_dict(), out / "best.pt")
            print(f"new best PlantDoc val macro-F1 {score:.4f}, saved best.pt")


if __name__ == "__main__":
    main()
