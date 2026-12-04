"""The WSD splits on disk: TSV rows (ids, candidates, gold) and the precomputed context vectors."""

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

SPLITS = ("train", "eval", "test")

# the TSV columns the LoRA encoder reads (data/loaders.py collate_encoder)
ENCODER_COLUMNS = ["sentence_text", "loc"]


@dataclass
class SplitData:
    ids: list
    candidates: list
    labels: np.ndarray
    """Gold concept id per row, -100 if none"""
    records: Optional[list] = None
    """Per-row {sentence_text, loc}; only loaded for the LoRA encoder"""


def load_tsv_split(tsv_path, keep_records: bool = False) -> SplitData:
    df = pd.read_csv(tsv_path, sep="\t")
    labels = np.full((len(df),), -100, dtype=np.int64)
    if "answer_id" in df.columns:
        answer_ids = pd.to_numeric(df["answer_id"], errors="coerce")
        known = answer_ids.notna().to_numpy()
        labels[known] = answer_ids[known].astype(np.int64).to_numpy()
    return SplitData(
        ids=df["id"].tolist(),
        candidates=[np.array(ast.literal_eval(c), dtype=np.int64) for c in df["candidates_id"]],
        labels=labels,
        records=df[ENCODER_COLUMNS].to_dict(orient="records") if keep_records else None,
    )


def load_all_splits(train_tsv, eval_tsv, test_tsv, keep_records: bool = False) -> dict:
    paths = {"train": train_tsv, "eval": eval_tsv, "test": test_tsv}
    return {split: load_tsv_split(paths[split], keep_records=keep_records) for split in SPLITS}


def load_npz_data(npz_file):
    """Precomputed vectors of the three splits (data_build/build_wsd.py embeddings)."""
    if not Path(npz_file).exists():
        raise FileNotFoundError(
            f"{npz_file} not found. Build it with the features of the usage centroids: "
            "python data_build/build_wsd.py embeddings (or kge_runs/jobs/wsd_embed.sh on a GPU node)")
    data = np.load(npz_file)
    print(f"Loading precomputed embeddings from: {npz_file}")
    return {key: data[key] if key.endswith("embeddings") else data[key].astype(np.int64)
            for split in SPLITS for key in (f"{split}_embeddings", f"{split}_labels")}


def validate_precomputed_alignment(npz_data, split_map):
    """Fail fast when the npz rows are not those of the current TSV splits: same row counts and the same gold
    label on every row (both label arrays in the same id space)."""
    errors = []
    for split in SPLITS:
        emb, lbl = npz_data[f"{split}_embeddings"], npz_data[f"{split}_labels"]
        tsv_labels = split_map[split].labels
        if not len(emb) == len(lbl) == len(tsv_labels):
            errors.append(f"[{split}] embeddings={len(emb)}, labels={len(lbl)}, split rows={len(tsv_labels)}")
        elif lbl.shape != tsv_labels.shape:
            errors.append(f"[{split}] label shape npz={lbl.shape}, split={tsv_labels.shape}")
        elif not np.array_equal(lbl, tsv_labels):
            errors.append(f"[{split}] {int((lbl != tsv_labels).sum())} rows have another gold label than the TSV")
    if errors:
        raise ValueError("Precomputed vectors do not match the TSV splits; rebuild them "
                         "(data_build/build_wsd.py embeddings --force):\n  - " + "\n  - ".join(errors))
