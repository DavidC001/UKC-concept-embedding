"""Concept ids: KGE checkpoint rows, UKC ids, and labels in concept-table index space."""

import pickle

import numpy as np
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


def remap_labels_to_index_space(labels, concept_id_to_index):
    """Concept-id labels as concept-table rows (same shape); -100 (no label) and ids not in the table become -100."""
    labels = np.asarray(labels)
    flat = np.fromiter((concept_id_to_index.get(int(v), -100) for v in labels.ravel()), dtype=np.int64, count=labels.size)
    return flat.reshape(labels.shape)
