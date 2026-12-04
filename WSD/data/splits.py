"""The WSD splits on disk: TSV rows (ids, candidates, gold) and the precomputed context vectors."""

import ast
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class SplitData:
    ids: list
    candidates: list
    labels: np.ndarray
    """Gold concept id per row, -100 if none"""
    records: list


def load_tsv_split(tsv_path):
    df = pd.read_csv(tsv_path, sep="\t")
    labels = np.full((len(df),), -100, dtype=np.int64)
    if "answer_id" in df.columns:
        answer_ids = pd.to_numeric(df["answer_id"], errors="coerce")
        for i, value in enumerate(answer_ids.tolist()):
            if pd.notna(value):
                labels[i] = int(value)
    return SplitData(
        ids=df["id"].tolist(),
        candidates=[np.array(ast.literal_eval(c), dtype=np.int64) for c in df["candidates_id"]],
        labels=labels,
        records=df.to_dict(orient="records"),
    )


def load_all_splits(train_tsv, eval_tsv, test_tsv):
    return {"train": load_tsv_split(train_tsv), "eval": load_tsv_split(eval_tsv), "test": load_tsv_split(test_tsv)}


def load_npz_data(npz_file):
    """Precomputed vectors of the three splits (data_build/build_wsd.py embeddings)."""
    if not Path(npz_file).exists():
        raise FileNotFoundError(
            f"{npz_file} not found. Build it with the features of the usage centroids: "
            "python data_build/build_wsd.py embeddings (or kge_runs/jobs/wsd_embed.sh on a GPU node)")
    data = np.load(npz_file)
    print(f"Loading precomputed embeddings from: {npz_file}")
    return {key: data[key] if key.endswith("embeddings") else data[key].astype(np.int64)
            for split in ("train", "eval", "test") for key in (f"{split}_embeddings", f"{split}_labels")}


def validate_precomputed_alignment(npz_data, split_map):
    """Fail fast when the npz rows are not those of the current TSV splits."""
    errors = []
    for split in ("train", "eval", "test"):
        emb, lbl = npz_data[f"{split}_embeddings"], npz_data[f"{split}_labels"]
        rows = len(split_map[split].ids)
        if not len(emb) == len(lbl) == rows:
            errors.append(f"[{split}] embeddings={len(emb)}, labels={len(lbl)}, split rows={rows}")
        if lbl.ndim != 1 or lbl.shape != split_map[split].labels.shape:
            errors.append(f"[{split}] label shape npz={lbl.shape}, split={split_map[split].labels.shape}")
    if errors:
        raise ValueError("Precomputed vectors do not match the TSV splits; rebuild them "
                         "(data_build/build_wsd.py embeddings --force):\n  - " + "\n  - ".join(errors))
