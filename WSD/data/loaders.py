"""Torch datasets, collation and dataloaders: precomputed target-word vectors, or raw sentences for the LoRA encoder."""

from functools import partial

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from WSD.data.splits import SplitData


class PrecomputedEmbeddingDataset(Dataset):
    def __init__(self, embeddings, labels, split_data: SplitData):
        self.embeddings = torch.from_numpy(embeddings).float()
        self.labels = torch.from_numpy(labels).long()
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


def _word_location(record):
    for key in ("loc", "location", "word_loc", "word_index"):
        if key in record and record[key] is not None:
            return int(record[key])
    raise ValueError("Record is missing target word location (expected one of: loc, location, word_loc, word_index)")


def collate_encoder(batch, tokenizer, max_length):
    records = [b["record"] for b in batch]
    split_words = [str(rec.get("sentence_text", "")).split() for rec in records]
    tokens = tokenizer(split_words, padding=True, truncation=True, max_length=max_length,
                       return_tensors="pt", is_split_into_words=True)
    # all subwords of the target word. A target truncated away gets CLS (as in the precomputed builder) and is
    # skipped: label -100, no loss and no prediction
    labels = torch.stack([b["labels"] for b in batch]).clone()
    mask = torch.zeros_like(tokens["input_ids"], dtype=torch.bool)
    for i, (enc, rec) in enumerate(zip(tokens.encodings, records)):
        loc = _word_location(rec)
        pos = [j for j, wid in enumerate(enc.word_ids) if wid == loc]
        mask[i, pos if pos else [0]] = True
        if not pos:
            labels[i] = -100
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


def _loaders(train_ds, eval_ds, test_ds, batch_size, eval_batch_size, collate_fn):
    return {
        "train": DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn),
        "eval": DataLoader(eval_ds, batch_size=eval_batch_size, shuffle=False, collate_fn=collate_fn),
        "test": DataLoader(test_ds, batch_size=eval_batch_size, shuffle=False, collate_fn=collate_fn),
    }


def build_dataloaders_precomputed(npz_data, split_map, batch_size, eval_batch_size):
    ds = {s: PrecomputedEmbeddingDataset(npz_data[f"{s}_embeddings"], npz_data[f"{s}_labels"], split_map[s])
          for s in ("train", "eval", "test")}
    return _loaders(ds["train"], ds["eval"], ds["test"], batch_size, eval_batch_size, collate_precomputed)


def build_dataloaders_encoder(split_map, tokenizer, batch_size, eval_batch_size, max_length, train_frozen=None):
    collate_fn = partial(collate_encoder, tokenizer=tokenizer, max_length=max_length)
    return _loaders(EncoderTextDataset(split_map["train"], frozen=train_frozen), EncoderTextDataset(split_map["eval"]),
                    EncoderTextDataset(split_map["test"]), batch_size, eval_batch_size, collate_fn)


def move_batch_to_device(batch, device):
    out = dict(batch)
    for key in ["embedding", "labels", "input_ids", "attention_mask", "target_mask", "x_frozen"]:
        if key in out and isinstance(out[key], torch.Tensor):
            out[key] = out[key].to(device)
    return out
