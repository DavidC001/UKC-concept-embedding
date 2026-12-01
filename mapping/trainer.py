from __future__ import annotations

import copy
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm

from mapping.utils.config import TrainingConfig, ModelConfig
from mapping.model.mapping_model import build_mapper, contrastive_loss


@torch.no_grad()
def validate(
    model: torch.nn.Module,
    val_set: Subset,
    val_gold: torch.Tensor,
    kge_table: torch.Tensor,
    model_config: ModelConfig,
    device: torch.device,
    chunk: int = 2048,
) -> dict[str, float]:
    """Validation of a mapper: InfoNCE over the whole split (every other concept of the split is a negative), and
    the rank of the gold KGE row (val_gold: its index in kge_table) among all rows of the KGE table (MRR, hits@1,
    hits@10), with the score of the loss (dot or cosine). As in evaluation.topk_neighbors, the gold score is read
    from the same score matrix as the others: computed apart (sum of m*y) it rounds differently, and the gold
    row then often outranks itself (hits@1 0.024 instead of 0.037 on 2026-11-30)."""
    idx = torch.as_tensor(val_set.indices)
    x = val_set.dataset.tensors[0][idx].float().to(device)
    y = val_set.dataset.tensors[1][idx].float().to(device)
    was_training = model.training
    model.eval()
    m = torch.cat([model(x[i:i + chunk]) for i in range(0, len(x), chunk)])
    loss = contrastive_loss(m, y, score=model_config.score, temperature=model_config.temperature).item()
    if model_config.score == "cosine":
        m, y = torch.nn.functional.normalize(m, dim=1), torch.nn.functional.normalize(y, dim=1)
        kge_table = torch.nn.functional.normalize(kge_table, dim=1)
    val_gold = val_gold.to(device)
    ranks = []
    for i in range(0, len(m), chunk):
        scores = m[i:i + chunk] @ kge_table.T
        gold = scores.gather(1, val_gold[i:i + chunk, None])
        ranks.append((scores > gold).sum(1) + 1)
    ranks = torch.cat(ranks).float()
    model.train(was_training)
    return {"loss": loss, "mrr": (1 / ranks).mean().item(),
            "hits@1": (ranks <= 1).float().mean().item(), "hits@10": (ranks <= 10).float().mean().item()}


def train_mapper(
    train_set: Subset,
    val_set: Subset | None,
    val_gold: torch.Tensor | None,
    kge_table: torch.Tensor,
    training_config: TrainingConfig,
    model_config: ModelConfig,
    device: torch.device,
) -> tuple[torch.nn.Module, dict]:
    """Train a mapper with InfoNCE. With a validation split, it is validated every epoch and training stops after
    `patience` epochs without a better validation MRR (at most `epochs`); the best epoch's weights are returned.
    Without one (val_ratio 0), it trains for exactly `epochs`, as before 2026-11-30.

    Returns the model and its history: {"epochs": [{"epoch", "train_loss", "val": {...}}, ...], "best_epoch",
    "best_val", "stopped_early"}.
    """
    dataset = train_set.dataset
    in_dim = dataset.tensors[0].shape[1]
    out_dim = dataset.tensors[1].shape[1]
    kge_table = kge_table.float().to(device)

    train_loader = DataLoader(train_set, batch_size=training_config.mapper_batch_size, shuffle=True)
    model = build_mapper(model_config, in_dim, out_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=training_config.lr, weight_decay=training_config.weight_decay)

    history: dict = {"epochs": [], "best_epoch": None, "best_val": None, "stopped_early": False}
    best_state, since_best = None, 0
    bar = tqdm(range(training_config.epochs), desc="Training mapper")
    for epoch in bar:
        model.train()
        running = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = contrastive_loss(model(xb), yb, score=model_config.score, temperature=model_config.temperature)
            loss.backward()
            optimizer.step()
            running += loss.item() * xb.size(0)
        row = {"epoch": epoch, "train_loss": running / len(train_set)}
        if val_set is not None:
            row["val"] = validate(model, val_set, val_gold, kge_table, model_config, device)
            if history["best_val"] is None or row["val"]["mrr"] > history["best_val"]["mrr"]:
                history["best_epoch"], history["best_val"] = epoch, row["val"]
                best_state, since_best = copy.deepcopy(model.state_dict()), 0
            else:
                since_best += 1
            bar.set_postfix(train=f"{row['train_loss']:.3f}", val_mrr=f"{row['val']['mrr']:.4f}",
                            best=history["best_epoch"])
        history["epochs"].append(row)
        if val_set is not None and since_best >= training_config.patience:
            history["stopped_early"] = True
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    else:
        history["best_epoch"] = len(history["epochs"]) - 1
    print(f"Mapper: {len(history['epochs'])} epochs, best epoch {history['best_epoch']}"
          + (f", val MRR {history['best_val']['mrr']:.4f}" if history["best_val"] else ""))
    return model, history


def save_checkpoint(
    out_path: Path,
    model: torch.nn.Module,
    history: dict,
    in_dim: int,
    out_dim: int,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "in_dim": in_dim,
            "out_dim": out_dim,
            "train_loss": [r["train_loss"] for r in history["epochs"]],
            "history": history,
        },
        out_path,
    )
