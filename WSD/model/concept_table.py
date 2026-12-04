"""The concept table of a run: the KGE vectors (or a baseline in their slot) and the usage centroids."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from WSD.config import ConceptConfig, UsageConfig


@dataclass
class ConceptTable:
    embeddings: torch.Tensor
    """Concept vectors in the KGE slot [num_concepts, dim]"""
    kge_norm: float
    """Mean row norm of the KGE table, the scale of the baselines and of the usage vectors"""
    centroids: torch.Tensor
    """Usage centroids (raw mean training context) in table row order; zero for senses without usage"""
    usage_counts: torch.Tensor
    """Training contexts behind each centroid, in table row order"""


def _in_table_order(z, key: str, concept_id_to_index: dict, num_concepts: int) -> tuple[torch.Tensor, int]:
    """z[key] (per concept_ids entry) in concept-table row order, zero for concepts not in z; and how many rows
    got a value."""
    missing = [k for k in ("concept_ids", key) if k not in z.files]
    if missing:
        raise ValueError(f"npz without {missing} (has {z.files})")
    values = np.asarray(z[key])
    table = torch.zeros((num_concepts, *values.shape[1:]))
    rows, src = [], []
    for i, cid in enumerate(z["concept_ids"].tolist()):
        r = concept_id_to_index.get(int(cid))
        if r is not None:
            rows.append(r)
            src.append(i)
    table[torch.as_tensor(rows, dtype=torch.long)] = torch.as_tensor(values[np.asarray(src, dtype=np.int64)]).float()
    return table, len(rows)


def _load_gloss_table(path: Path, concept_id_to_index: dict, num_concepts: int, z=None) -> torch.Tensor:
    """npz (concept_ids, embeddings) in concept-table row order; rows of concepts not in the file stay zero.
    `z`: the npz already loaded from `path`."""
    table, n = _in_table_order(np.load(path) if z is None else z, "embeddings", concept_id_to_index, num_concepts)
    if n == 0 or not table.abs().sum(dim=1).gt(0).any():
        raise ValueError(f"{path}: no concept of the table has a (non-zero) vector; wrong entity_to_id or file?")
    print(f"{path}: {n}/{num_concepts} concepts have a vector")
    return table


def _baseline_table(config: ConceptConfig, shape, kge_norm: float, concept_id_to_index: dict) -> torch.Tensor:
    """Table without graph information for the KGE slot: same width, same mean row norm."""
    n, d = shape
    if config.table_source == "zeros":
        return torch.zeros(n, d)
    if config.table_source == "random":
        t = torch.randn(n, d)
        return t * (kge_norm / t.norm(dim=1, keepdim=True))
    if config.table_source == "text":
        # unit-norm gloss vectors (as the old *_norm.npz files), then PCA to the KGE width
        G = torch.nn.functional.normalize(_load_gloss_table(config.table_text, concept_id_to_index, n), dim=1)
        missing = G.abs().sum(dim=1) == 0
        mu = G[~missing].mean(dim=0)
        _, _, V = torch.pca_lowrank(G[~missing], q=d, center=True)
        t = (G - mu) @ V
        t = t * (kge_norm / t[~missing].norm(dim=1).mean())
        t[missing] = 0
        return t
    raise ValueError(f"Unknown concept table source: {config.table_source}")


def build_concept_table(
    concept_config: ConceptConfig,
    usage_config: UsageConfig,
    kge_embeddings: torch.Tensor,
    concept_id_to_index: dict,
) -> ConceptTable:
    """The KGE vectors (or the configured baseline) with the usage centroids and their counts in row order."""
    embeddings = kge_embeddings
    kge_norm = float(embeddings.norm(dim=1).mean())
    if concept_config.table_source != "kge":
        embeddings = _baseline_table(concept_config, embeddings.shape, kge_norm, concept_id_to_index)
        print(f"Concept table: {concept_config.table_source} baseline in the KGE slot, dim={embeddings.shape[1]}, "
              f"mean norm {float(embeddings.norm(dim=1).mean()):.3f} (KGE {kge_norm:.3f})")

    num_concepts = int(embeddings.shape[0])
    z = np.load(usage_config.centroids)
    if "counts" not in z.files:
        raise ValueError(f"{usage_config.centroids} has no 'counts': not a usage-centroid file (data_build/build_wsd.py centroids)")
    centroids = _load_gloss_table(usage_config.centroids, concept_id_to_index, num_concepts, z=z)
    counts, _ = _in_table_order(z, "counts", concept_id_to_index, num_concepts)
    print(f"Usage: prior={usage_config.prior} loo={usage_config.loo} hide={usage_config.hide_prob}; "
          f"{int((counts > 0).sum())} senses with usage")
    return ConceptTable(embeddings=embeddings, kge_norm=kge_norm, centroids=centroids, usage_counts=counts)
