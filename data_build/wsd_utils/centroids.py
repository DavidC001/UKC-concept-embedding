"""Usage-only sense vectors: the mean of each sense's training-context vectors.

Like LMMS stage 1 but with no WordNet / gloss propagation, so they carry observed usage only and no
lexical-semantic structure. Senses that never occur in training get no vector (WSD starts them at the prior).
"""
from pathlib import Path

import numpy as np


def build_usage_centroids(sentence_embeddings: Path, out: Path):
    """npz (concept_ids, embeddings = raw mean of the train vectors, counts) from a sentence-embeddings npz."""
    z = np.load(sentence_embeddings)
    X, y = z["train_embeddings"], z["train_labels"]
    keep = y >= 0
    X, y = X[keep], y[keep]
    ids, inv, counts = np.unique(y, return_inverse=True, return_counts=True)
    S = np.zeros((len(ids), X.shape[1]), dtype=np.float64)
    np.add.at(S, inv, X)
    S /= counts[:, None]
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, concept_ids=ids.astype(np.int64), embeddings=S.astype(np.float32), counts=counts.astype(np.int64))
    print(f"{len(ids)} senses from {len(y)} training contexts (median {int(np.median(counts))} per sense)")
