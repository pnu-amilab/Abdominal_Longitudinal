"""Training loop for the graph models (same recipe for both)."""
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from .data import split_rows
from .graph_model import build_model, collate, predict

# Recipe used for all reported runs ("cos_d3_c10": cosine schedule, dropout 0.3, positive-weight cap 10).
SETTINGS = {"epochs": 50, "patience": 10, "batch_size": 64, "eval_batch_size": 96, "lr": 1e-3, "weight_decay": 1e-4,
            "grad_clip": 1.0, "warmup_epochs": 2, "lr_floor": 0.1, "pos_weight_cap": 10.0, "min_improvement": 1e-5}


def positive_weight(y, mask, cap):
    """Per-target BCE positive weight = (#negative / #positive) on the training rows, clipped to [0.5, cap]."""
    pos = (y * mask).sum(axis=0)
    neg = ((1 - y) * mask).sum(axis=0)
    w = np.where(pos > 0, neg / np.maximum(pos, 1), 1.0)
    return torch.tensor(np.clip(w, 0.5, cap), dtype=torch.float32)


def masked_bce(logits, y, mask, pos_weight):
    """BCE averaged over labelled (mask = 1) cells only."""
    loss = F.binary_cross_entropy_with_logits(logits, y, reduction="none", pos_weight=pos_weight) * mask
    return loss.sum() / mask.sum().clamp(min=1.0)


def cosine_with_warmup(optimizer, epochs, warmup, floor):
    """Linear warm-up for `warmup` epochs, then cosine decay from 1 to `floor` (factor of the base lr, per epoch)."""
    def factor(epoch):
        if epoch < warmup:
            return (epoch + 1) / warmup
        t = (epoch - warmup) / max(epochs - warmup, 1)
        return floor + (1 - floor) / 2 * (1.0 + math.cos(math.pi * t))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def _log(msg):
    print(msg, flush=True)


def train_graph(bundle, name, seed, device, log=_log):
    """Train on the 'train' split, early-stop on the 'validation' loss, return (best_state, predictions, record)."""
    s = SETTINGS
    graphs, samples = bundle["graphs"], bundle["samples"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_model(name, bundle["meta"]["vocab_sizes"], len(bundle["blocks"])).to(device)
    torch.manual_seed(seed)

    train_rows, val_rows = split_rows(samples, "train"), split_rows(samples, "validation")
    y, mask = bundle["y"], bundle["mask"]
    y_t, mask_t = torch.as_tensor(y, device=device), torch.as_tensor(mask, device=device)
    pw = positive_weight(y[train_rows], mask[train_rows], s["pos_weight_cap"]).to(device)

    def step_loss(rows):
        logits = model(collate(graphs, rows, device, model.temporal), len(rows))
        return masked_bce(logits, y_t[rows], mask_t[rows], pw)

    optimizer = torch.optim.AdamW(model.parameters(), lr=s["lr"], weight_decay=s["weight_decay"])
    scheduler = cosine_with_warmup(optimizer, s["epochs"], s["warmup_epochs"], s["lr_floor"])
    best, bad, best_epoch, best_state, history = np.inf, 0, 0, None, []
    t0 = time.time()
    for epoch in range(1, s["epochs"] + 1):
        model.train()
        losses = []
        shuffled = np.random.permutation(train_rows)
        for start in range(0, len(shuffled), s["batch_size"]):
            rows = shuffled[start:start + s["batch_size"]]
            optimizer.zero_grad()
            loss = step_loss(rows)
            if not torch.isfinite(loss):
                raise ValueError("non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), s["grad_clip"])
            optimizer.step()
            losses.append(float(loss.detach()))
        scheduler.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for start in range(0, len(val_rows), s["eval_batch_size"]):
                rows = val_rows[start:start + s["eval_batch_size"]]
                val_loss += float(step_loss(rows)) * len(rows)
        val_loss /= max(len(val_rows), 1)
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "validation_loss": val_loss,
                        "lr": float(optimizer.param_groups[0]["lr"])})
        if val_loss < best - s["min_improvement"]:
            best, bad, best_epoch = val_loss, 0, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if epoch == 1 or epoch % 5 == 0:
            log(f"[{name} seed {seed}] epoch {epoch} train {history[-1]['train_loss']:.4f} "
                f"validation {val_loss:.4f} ({time.time() - t0:.0f}s)")
        if bad >= s["patience"]:
            break

    model.load_state_dict(best_state)
    prob = predict(model, graphs, device, s["eval_batch_size"])
    record = {"model": name, "seed": seed, "best_epoch": best_epoch, "epochs_run": len(history),
              "best_validation_loss": best, "seconds": round(time.time() - t0, 1), "settings": s, "history": history}
    return best_state, prob, record
