"""Torch datasets, collation and dataloaders: precomputed target-word vectors, or raw sentences for the LoRA encoder."""

from functools import partial

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from WSD.data.splits import SPLITS, SplitData


class PrecomputedEmbeddingDataset(Dataset):
    def __init__(self, embeddings, split_data: SplitData):
        self.embeddings = torch.from_numpy(embeddings).float()
        self.labels = torch.from_numpy(split_data.labels).long()
        self.ids = split_data.ids
        self.candidates = split_data.candidates

    def __len__(self):
        return len(self.embeddings)

    def __getitem__(self, idx):
        return {"embedding": self.embeddings[idx], "labels": self.labels[idx], "id": self.ids[idx],
                "candidates": self.candidates[idx]}


class EncoderTextDataset(Dataset):
    def __init__(self, split_data: SplitData, frozen=None):
        # frozen: optional [N, D] precomputed (frozen-encoder) vectors aligned with the records, the vectors that
        # went into the usage centroids (leave-one-out)
        if split_data.records is None:
            raise ValueError("the LoRA encoder needs the split records (load_all_splits(..., keep_records=True))")
        self.frozen = None if frozen is None else torch.as_tensor(np.asarray(frozen), dtype=torch.float32)
        self.records = split_data.records
        self.labels = torch.from_numpy(split_data.labels).long()
        self.ids = split_data.ids
        self.candidates = split_data.candidates

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        out = {"record": self.records[idx], "labels": self.labels[idx], "id": self.ids[idx],
               "candidates": self.candidates[idx]}
        if self.frozen is not None:
            out["x_frozen"] = self.frozen[idx]
        return out


def collate_precomputed(batch):
    return {
        "embedding": torch.stack([b["embedding"] for b in batch]),
        "labels": torch.stack([b["labels"] for b in batch]),
        "id": [b["id"] for b in batch],
        "candidates": [b["candidates"] for b in batch],
    }


_warned_truncation = False


def collate_encoder(batch, tokenizer, max_length):
    global _warned_truncation
    records = [b["record"] for b in batch]
    split_words = [str(rec["sentence_text"]).split() for rec in records]
    tokens = tokenizer(split_words, padding=True, truncation=True, max_length=max_length,
                       return_tensors="pt", is_split_into_words=True)
    # all subwords of the target word. A target truncated away gets CLS (as in the precomputed builder) and is
    # skipped: label -100, no loss and no prediction
    labels = torch.stack([b["labels"] for b in batch]).clone()
    mask = torch.zeros_like(tokens["input_ids"], dtype=torch.bool)
    for i, (enc, rec) in enumerate(zip(tokens.encodings, records)):
        loc = int(rec["loc"])
        pos = [j for j, wid in enumerate(enc.word_ids) if wid == loc]
        mask[i, pos if pos else [0]] = True
        if not pos:
            labels[i] = -100
            if not _warned_truncation:
                print(f"WARNING: target word truncated away at --max-length {max_length} (instance {batch[i]['id']}): "
                      "such instances get no loss and no prediction (reported once)")
                _warned_truncation = True
    out = {
        "input_ids": tokens["input_ids"],
        "attention_mask": tokens["attention_mask"],
        "target_mask": mask,
        "labels": labels,
        "id": [b["id"] for b in batch],
        "candidates": [b["candidates"] for b in batch],
    }
    if "x_frozen" in batch[0]:
        out["x_frozen"] = torch.stack([b["x_frozen"] for b in batch])
    return out


def _loaders(datasets: dict, batch_size, eval_batch_size, collate_fn):
    return {split: DataLoader(ds, batch_size=batch_size if split == "train" else eval_batch_size,
                              shuffle=split == "train", collate_fn=collate_fn)
            for split, ds in datasets.items()}


def build_dataloaders_precomputed(npz_data, split_map, batch_size, eval_batch_size):
    ds = {s: PrecomputedEmbeddingDataset(npz_data[f"{s}_embeddings"], split_map[s]) for s in SPLITS}
    return _loaders(ds, batch_size, eval_batch_size, collate_precomputed)


def build_dataloaders_encoder(split_map, tokenizer, batch_size, eval_batch_size, max_length, train_frozen=None):
    collate_fn = partial(collate_encoder, tokenizer=tokenizer, max_length=max_length)
    ds = {s: EncoderTextDataset(split_map[s], frozen=train_frozen if s == "train" else None) for s in SPLITS}
    return _loaders(ds, batch_size, eval_batch_size, collate_fn)


def move_batch_to_device(batch, device):
    """Every tensor of the batch on `device`; ids, candidates and records stay as they are."""
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
