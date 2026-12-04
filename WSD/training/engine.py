"""Training loop internals and optimization helpers."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from WSD.config import TrainingConfig
from WSD.data.loaders import move_batch_to_device


@dataclass
class LossSpec:
    candidate_index: Optional[dict] = None
    """Concept id to table row; if set, the softmax is restricted to each word's candidate senses"""
    neg_pool: Optional[torch.Tensor] = None
    """Table rows the sampled negatives are drawn from (training only)"""
    neg_k: int = 0
    """Sampled negatives per example (training only)"""


def build_loss_spec(
    training_config: TrainingConfig,
    candidates_file: Path,
    train_dataset,
    concept_id_to_index: dict,
    num_concepts: int,
) -> LossSpec:
    """
    Resolves the loss settings against the training data. With candidates_only this also gives
    `train_dataset` the candidate senses of `candidates_file`.
    """
    spec = LossSpec()

    # softmax restricted to each word's candidate senses
    if training_config.candidates_only:
        spec.candidate_index = concept_id_to_index
        with open(candidates_file, encoding="utf-8") as f:
            train_candidates = [np.asarray(c, dtype=np.int64) for c in json.load(f)]
        if len(train_candidates) != len(train_dataset):
            raise ValueError(f"{candidates_file} has {len(train_candidates)} rows, train split has {len(train_dataset)}")
        train_dataset.candidates = train_candidates
        mean_size = sum(len(c) for c in train_candidates) / len(train_candidates)
        print(f"Candidate-restricted loss: {mean_size:.2f} candidates per training instance")

    if training_config.negatives > 0:
        if spec.candidate_index is None:
            raise ValueError("--loss-negatives needs --candidates-only")
        spec.neg_k = training_config.negatives
        if training_config.negatives_pool == "seen":
            labels = torch.as_tensor(np.asarray(train_dataset.labels)).long().flatten()
            spec.neg_pool = labels[labels >= 0].unique()
        else:
            spec.neg_pool = torch.arange(num_concepts)
        print(f"Sampled negatives: {spec.neg_k} per example from {training_config.negatives_pool} pool "
              f"({len(spec.neg_pool)} senses)")

    return spec


def _compute_loss(model, selected_scores, gold_targets):
    return F.cross_entropy(selected_scores * model.logit_scale, gold_targets)


def mask_to_candidates(scores, candidates, gold_targets, concept_id_to_index, neg_pool=None, neg_k=0):
    """Keep only each sample's candidate concepts (plus its gold) in the softmax; the rest get -1e9.

    neg_pool / neg_k: also keep neg_k concepts per row drawn uniformly from neg_pool (a LongTensor of concept
    indices), so rows with a single candidate still carry a gradient.

    Finite on purpose: the loss multiplies the scores by a (possibly learned) logit scale, and with -inf its
    gradient picks up 0 * -inf = NaN. -1e9 gives the same softmax (exp underflows to 0) and zero gradient.
    """
    keep = torch.zeros_like(scores, dtype=torch.bool)
    for row, cand_ids in enumerate(candidates):
        idx = [concept_id_to_index[int(c)] for c in cand_ids if int(c) in concept_id_to_index]
        if idx:
            keep[row, torch.as_tensor(idx, device=scores.device, dtype=torch.long)] = True
    if neg_pool is not None and neg_k > 0:
        pick = torch.randint(len(neg_pool), (scores.shape[0], neg_k), device=scores.device)
        keep.scatter_(1, neg_pool.to(scores.device)[pick], True)
    keep[torch.arange(scores.shape[0], device=scores.device), gold_targets] = True
    return scores.masked_fill(~keep, -1e9)


def _masked_loss(model, raw_scores, batch, loss: LossSpec, negatives: bool):
    """Cross-entropy over the rows with a label (-100 = none), restricted to the candidates when the loss says so
    (plus the sampled negatives if `negatives`); None for a batch without labelled rows."""
    labels = batch["labels"]  # (B) gold concept indices in table space, -100 for ignored samples
    sample_idx = (labels != -100).nonzero(as_tuple=False).flatten()
    if sample_idx.numel() == 0:
        return None
    gold_targets = labels[sample_idx]         # (S)
    selected_scores = raw_scores[sample_idx]  # (S, num_concepts)
    if loss.candidate_index is not None:
        sample_candidates = [batch["candidates"][int(i)] for i in sample_idx.tolist()]
        neg_pool, neg_k = (loss.neg_pool, loss.neg_k) if negatives else (None, 0)
        selected_scores = mask_to_candidates(selected_scores, sample_candidates, gold_targets, loss.candidate_index,
                                             neg_pool=neg_pool, neg_k=neg_k)
    return _compute_loss(model, selected_scores, gold_targets)


def run_epoch(model, loader, optimizer, device, loss: LossSpec):
    model.train()
    total_loss = 0.0
    total_steps = 0

    for batch in tqdm(loader, desc="Train", leave=False):
        batch = move_batch_to_device(batch, device)
        batch_loss = _masked_loss(model, model(batch), batch, loss, negatives=True)
        if batch_loss is None:
            continue

        optimizer.zero_grad()
        batch_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += float(batch_loss.item())
        total_steps += 1

    if total_steps == 0:
        return 0.0
    return total_loss / total_steps


def run_validation_loss(model, loader, device, loss: LossSpec):
    """Mean loss over `loader`, without sampled negatives."""
    model.eval()
    total_loss = 0.0
    total_steps = 0

    with torch.no_grad():
        for batch in loader:
            batch = move_batch_to_device(batch, device)
            batch_loss = _masked_loss(model, model(batch), batch, loss, negatives=False)
            if batch_loss is None:
                continue
            total_loss += float(batch_loss.item())
            total_steps += 1

    if total_steps == 0:
        return float("inf")
    return total_loss / total_steps


def is_improved(current_score, best_score):
    """Monitor scores are oriented so that higher is better (resolve_monitor_value)."""
    return best_score is None or current_score > best_score


def resolve_monitor_value(monitor, eval_scores, eval_loss):
    """(score, name) of the monitored quantity, oriented so that higher is better: eval F1, or minus the eval
    loss. With monitor "eval_f1" and no eval F1 (scorer missing or failed) it falls back to minus the eval loss,
    with a warning."""
    if monitor == "eval_f1":
        value = (eval_scores or {}).get("ALL", {}).get("f1")
        if value is not None:
            return float(value), "eval_f1"
        print("WARNING: no eval F1 this epoch (scorer missing or failed): early stopping falls back to the eval loss")
        return -float(eval_loss), "-eval_loss_fallback"

    if monitor == "eval_loss":
        return -float(eval_loss), "-eval_loss"

    raise ValueError("early_stopping.monitor must be one of: eval_f1, eval_loss")
