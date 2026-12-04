"""Concept ids: KGE checkpoint rows, UKC ids, and labels in concept-table index space."""

import pickle

import pandas as pd
import torch


def load_rote_embeddings(model_path):
    ckpt = torch.load(model_path, map_location="cpu")
    return ckpt["entity.weight"].detach().cpu().float()


def create_bidirectional_mappings(pickle_path):
    with open(pickle_path, "rb") as f:
        entity_to_idx = pickle.load(f)
    concept_id_to_index = {int(k): int(v) for k, v in entity_to_idx.items()}
    index_to_concept_id = {v: k for k, v in concept_id_to_index.items()}
    return concept_id_to_index, index_to_concept_id


def load_uk_id_to_concept_id(csv_path):
    df = pd.read_csv(csv_path)
    id_col = pd.to_numeric(df["id"], errors="coerce")
    uk_col = pd.to_numeric(df["uk_id"], errors="coerce")
    valid = id_col.notna() & uk_col.notna()
    return dict(zip(uk_col[valid].astype("int64"), id_col[valid].astype("int64")))


def remap_labels_to_index_space(labels, concept_id_to_index, num_concepts):
    """Map labels to contiguous model indices; unknown/out-of-range labels become -100."""
    out = labels.copy()
    flat = out.reshape(-1)

    for i in range(flat.shape[0]):
        value = int(flat[i])
        if value == -100:
            continue

        mapped = concept_id_to_index.get(value)
        if mapped is not None:
            idx = int(mapped)
            flat[i] = idx if 0 <= idx < num_concepts else -100
        else:
            flat[i] = -100

    return out
