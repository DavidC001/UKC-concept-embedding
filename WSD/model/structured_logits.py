"""EWISER-style structured logits (Bevilacqua & Navigli, ACL 2020), one adjacency per UKC relation.

Each concept logit gets a weighted sum of its graph neighbours' logits:  q = z + sum_r beta_r A_r z.
A_r is sparse and row-normalised, with trainable edge values. IS_A is the reference relation, beta = 1; every other
relation has a learned gain beta_r that starts at 0, so training starts from the IS_A-only model and a relation the
embeddings already cover can stay off.
"""

from collections import defaultdict

import pandas as pd
import torch
import torch.nn as nn

from WSD.config import IS_A, StructuredLogitsConfig


def build_structured_adjacency(concept_rel_csv, concept_id_to_index, num_concepts, relation_types, max_incoming):
    """The adjacencies as (indices[2, E], values[E], edge_relation[E]) in embedding-index space.

    Row c of A_r lists the concepts whose logits flow into c through relation r:
    - IS_A (20, src = parent): each child receives its parent's logit (EWISER's hypernym direction);
    - any other relation is added symmetrically.
    Each row of each A_r keeps at most `max_incoming` neighbours and is normalised to sum to 1.
    edge_relation[e] is the position of the edge's relation in `relation_types`.
    """
    relation_types = [int(r) for r in relation_types]
    columns = ["relation_type", "src_con_id", "trg_con_id"]
    # usecols keeps the file's column order: reselect so the unpacking below does not depend on it
    relations_df = pd.read_csv(concept_rel_csv, usecols=columns)[columns].apply(pd.to_numeric, errors="raise")
    relations_df = relations_df[relations_df["relation_type"].isin(relation_types)]

    incoming = {r: defaultdict(set) for r in relation_types}
    for rel, src_cid, trg_cid in relations_df.itertuples(index=False):
        rel = int(rel)
        src_idx = concept_id_to_index.get(int(src_cid))
        trg_idx = concept_id_to_index.get(int(trg_cid))
        if src_idx is None or trg_idx is None or src_idx == trg_idx:
            continue
        incoming[rel][trg_idx].add(src_idx)
        if rel != IS_A:
            incoming[rel][src_idx].add(trg_idx)

    rows, cols, values, edge_rel = [], [], [], []
    for pos, rel in enumerate(relation_types):
        for row_idx, neighbours in incoming[rel].items():
            # neighbours are unweighted, so the max_incoming cut is arbitrary but deterministic
            neighbours = sorted(neighbours)[:max_incoming]
            weight = 1.0 / len(neighbours)
            for col_idx in neighbours:
                rows.append(row_idx)
                cols.append(col_idx)
                values.append(weight)
                edge_rel.append(pos)

    indices = torch.tensor([rows, cols], dtype=torch.long)
    values = torch.tensor(values, dtype=torch.float32)
    edge_rel = torch.tensor(edge_rel, dtype=torch.long)
    if indices.numel() > 0 and int(indices.max().item()) >= num_concepts:
        raise ValueError("Adjacency index out of range of the concept embeddings")
    return indices, values, edge_rel


def build_structured_logits(config: StructuredLogitsConfig, concept_rel_csv, concept_id_to_index, num_concepts):
    """Return a StructuredLogits module, or None if disabled."""
    if not config.enabled:
        return None
    if concept_rel_csv is None:
        raise ValueError("structured logits need the graph's concept relations CSV")

    indices, values, edge_rel = build_structured_adjacency(
        concept_rel_csv=concept_rel_csv,
        concept_id_to_index=concept_id_to_index,
        num_concepts=num_concepts,
        relation_types=config.relations,
        max_incoming=config.max_incoming,
    )
    if values.numel() == 0:
        raise ValueError(f"structured logits: no edge of relations {list(config.relations)} between table concepts "
                         f"in {concept_rel_csv}")
    per_rel = torch.bincount(edge_rel, minlength=len(config.relations)).tolist()
    print(f"Structured logits: {values.numel()} edges over {int(indices[0].unique().numel())} concepts "
          f"(edges per relation {dict(zip(config.relations, per_rel))}, trainable={config.trainable})")
    return StructuredLogits(indices, values, edge_rel, config.relations, trainable=config.trainable)


class StructuredLogits(nn.Module):
    def __init__(self, indices, values, edge_rel, relations, trainable=True):
        super().__init__()
        self.relations = tuple(int(r) for r in relations)
        self.register_buffer("indices", indices.long())
        self.register_buffer("edge_rel", edge_rel.long())
        self.values = nn.Parameter(values.float(), requires_grad=trainable)
        # IS_A: fixed gain 1 (its edge values carry the scale). Others: learned gain from 0, or 1 if nothing is trained
        is_ref = torch.tensor([r == IS_A for r in self.relations])
        self.register_buffer("gain_fixed", is_ref | (not trainable))
        self.gains = nn.Parameter(torch.zeros(len(self.relations)), requires_grad=trainable)

    def relation_gains(self):
        return torch.where(self.gain_fixed, torch.ones_like(self.gains), self.gains)

    def describe(self):
        """{relation type: gain, mean edge value} for the logs."""
        g = self.relation_gains().detach().cpu()
        v = self.values.detach().cpu()
        rel = self.edge_rel.cpu()
        out = {}
        for pos, r in enumerate(self.relations):
            vals = v[rel == pos]
            out[r] = (float(g[pos]), float(vals.mean()) if vals.numel() else float("nan"))
        return out

    def forward(self, logits):
        """logits: (B, num_concepts) -> (B, num_concepts)"""
        # Edge-list message passing instead of torch.sparse.mm: the sparse backward w.r.t. the
        # values materializes a dense (num_concepts x num_concepts) gradient (~45 GiB for the UKC).
        rows, cols = self.indices
        weights = self.values * self.relation_gains()[self.edge_rel]
        messages = logits[:, cols] * weights.to(logits.dtype)  # (B, E)
        return logits.index_add(1, rows, messages)
