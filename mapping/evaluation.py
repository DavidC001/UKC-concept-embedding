from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

import torch

from mapping.geodesic import PATHS, run_geodesic_analysis
from mapping.utils.config import PipelineConfig


def _unit(arr: np.ndarray) -> np.ndarray:
    return arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12)


def cosine_and_mse(mapped: np.ndarray, targets: np.ndarray) -> tuple[float, float]:
    """Mean cosine of each mapped vector with its own target, and mean squared error per component of the
    raw vectors."""
    cosine = (_unit(mapped) * _unit(targets)).sum(axis=1).mean()
    mse = ((mapped - targets) ** 2).mean()
    return float(cosine), float(mse)


def ranking_metrics(ranks: np.ndarray, ks: tuple[int, ...] = (1, 10)) -> dict[str, float]:
    """MRR and hits@k from the exact rank of each gold concept among all KGE vectors (rows without a gold,
    rank <= 0, are left out)."""
    r = ranks[ranks > 0].astype(np.float64)
    return {"mrr": float((1.0 / r).mean()), **{f"hits@{k}": float((r <= k).mean()) for k in ks}}


def _resolve_label(raw_id: str, id_to_label: dict[str, str] | None) -> str:
    label = (id_to_label or {}).get(str(raw_id))
    if label is None or not str(label).strip():
        return str(raw_id)
    return str(label)


def topk_neighbors(
    mapped: np.ndarray,
    targets: np.ndarray,
    top_k: int,
    gold_idx: np.ndarray,
    score: str = "dot",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Top-k neighbours of the raw mapped vectors among the raw KGE vectors, in chunks: score="dot" ranks
    by inner product, score="cosine" normalises both sides first. Also returns the 1-based rank of each
    row's gold vector gold_idx among all of them (strictly higher scores + 1; 0 where gold_idx < 0)."""
    if top_k <= 0:
        raise ValueError("top_k must be > 0")
    if score not in ("dot", "cosine"):
        raise ValueError(f"unknown score {score!r}")

    k = min(top_k, targets.shape[0])

    mapped_q = mapped.astype(np.float32, copy=False)
    if score == "cosine":
        mapped_q = _unit(mapped_q)
        targets = _unit(targets.astype(np.float32, copy=False))
    targets_t = np.ascontiguousarray(targets.T, dtype=np.float32)

    out_idx = np.zeros((mapped_q.shape[0], k), dtype=np.int32)
    out_scores = np.zeros((mapped_q.shape[0], k), dtype=np.float32)
    out_ranks = np.zeros(mapped_q.shape[0], dtype=np.int64)

    # never materialize the full (n_mapped x n_rote) similarity matrix
    for start in range(0, mapped_q.shape[0], 1000):
        end = min(start + 1000, mapped_q.shape[0])
        batch_sim = mapped_q[start:end] @ targets_t
        batch_idx = np.argpartition(batch_sim, -k, axis=1)[:, -k:]
        batch_scores = np.take_along_axis(batch_sim, batch_idx, axis=1)
        
        sorted_idx = np.argsort(-batch_scores, axis=1)
        out_idx[start:end] = np.take_along_axis(batch_idx, sorted_idx, axis=1)
        out_scores[start:end] = np.take_along_axis(batch_scores, sorted_idx, axis=1)

        gold = gold_idx[start:end]
        has = gold >= 0
        gold_score = batch_sim[np.arange(end - start), np.where(has, gold, 0)]
        out_ranks[start:end] = np.where(has, 1 + (batch_sim > gold_score[:, None]).sum(axis=1), 0)

    return out_idx, out_scores, out_ranks


def save_topk_report(
    out_path: Path,
    concept_ids: np.ndarray,
    top_idx: np.ndarray,
    top_scores: np.ndarray,
    idx_to_entity: dict[int, str],
    concept_id_to_label: dict[str, str] | None = None,
    entity_id_to_label: dict[str, str] | None = None,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "concept_id",
            "concept_label",
            "rank",
            "rote_index",
            "rote_entity",
            "rote_entity_label",
            "score",
        ])
        for i, concept_id in enumerate(concept_ids):
            concept_id_str = str(concept_id)
            concept_label = _resolve_label(concept_id_str, concept_id_to_label)
            for rank in range(top_idx.shape[1]):
                rote_idx = int(top_idx[i, rank])
                rote_entity = idx_to_entity.get(rote_idx, "")
                rote_entity_label = _resolve_label(rote_entity, entity_id_to_label)
                writer.writerow(
                    [
                        concept_id_str,
                        concept_label,
                        rank + 1,
                        rote_idx,
                        rote_entity,
                        rote_entity_label,
                        float(top_scores[i, rank]),
                    ]
                )


def _map_in_batches(
    model: torch.nn.Module,
    gloss_emb: torch.Tensor,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    if batch_size <= 0:
        raise ValueError("mapping inference batch size must be > 0")

    mapped_chunks: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, gloss_emb.shape[0], batch_size):
            end = min(start + batch_size, gloss_emb.shape[0])
            batch = gloss_emb[start:end].to(device)
            mapped_chunks.append(model(batch).cpu().numpy())
    return np.concatenate(mapped_chunks, axis=0).astype(np.float32, copy=False)


def compute_metrics(
        split: torch.utils.data.Subset, split_name: str, 
        model: torch.nn.Module, device: torch.device,
        aligned_ids: np.ndarray, X: np.ndarray, rote_emb: np.ndarray,
        idx_to_entity: dict[int, str], id_to_label: dict[str, str] | None, entity_id_to_label: dict[str, str] | None,
        cfg: PipelineConfig
    ) -> dict:
    """Compute metrics for a given split using the trained mapper model: cosine and MSE against the KGE
    targets, MRR and hits@k of the gold concept among all KGE vectors, and geodesic distances."""
    indices = np.asarray(split.indices, dtype=np.int64)
    ids = aligned_ids[indices]
    gloss_emb = torch.from_numpy(X[indices])
    targets = split.dataset.tensors[1][indices].numpy()
    
    mapped = _map_in_batches(
        model=model,
        gloss_emb=gloss_emb,
        device=device,
        batch_size=cfg.training.mapper_batch_size,
    )
    cosine, mse = cosine_and_mse(mapped, targets)
    print(f"{split_name.capitalize()} cosine: {cosine:.6f}")
    print(f"{split_name.capitalize()} MSE: {mse:.6e}")

    np.savez_compressed(
        cfg.output_dir / f"mapped_embeddings_{split_name}.npz",
        concept_ids=ids,
        mapped_embeddings=mapped,  # raw mapper outputs; normalise downstream for cosine
    )
    entity_to_idx = {str(ent): idx for idx, ent in idx_to_entity.items()}
    gold_idx = np.array([entity_to_idx.get(str(c), -1) for c in ids], dtype=np.int64)
    top_idx, top_scores, ranks = topk_neighbors(mapped=mapped, targets=rote_emb, top_k=cfg.training.top_k,
                                                gold_idx=gold_idx, score=cfg.model.score)
    save_topk_report(
        out_path=cfg.output_dir / f"topk_neighbors_{split_name}.csv",
        concept_ids=ids,
        top_idx=top_idx,
        top_scores=top_scores,
        idx_to_entity=idx_to_entity,
        concept_id_to_label=id_to_label,
        entity_id_to_label=entity_id_to_label,
    )
    print(f"Saved top-k report: {cfg.output_dir / f'topk_neighbors_{split_name}.csv'}")
    ranking = ranking_metrics(ranks)
    print(f"{split_name.capitalize()} " + " | ".join(f"{k}: {v:.4f}" for k, v in ranking.items()))
    metrics = {"cosine": cosine, "mse": mse, **ranking}
    
    if cfg.training.run_geodesic:
        summary = run_geodesic_analysis(
            concept_ids=ids,
            top1_indices=top_idx[:, 0],
            idx_to_entity=idx_to_entity,
            concept_relations_csv=cfg.data.concept_relations_csv,
            output_dir=cfg.output_dir / split_name,
            seed=cfg.random_seed,
            # every path on test; IS_A only on the much larger train split
            paths=PATHS if split_name == "test" else [p for p in PATHS if p[0] == "isa"],
        )
        if summary is not None:  # {path: {target: {statistic: value}}}
            metrics["geodesic"] = {
                path: rows.set_index("target").drop(columns="path").to_dict("index")
                for path, rows in summary.groupby("path", sort=False)
            }
    return metrics
