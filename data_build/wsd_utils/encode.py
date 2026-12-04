"""Precomputed target-word vectors of the WSD splits (frozen encoder).

The final features (and those of the usage centroids, and of WSD's LoRA encoder, WSD/model/backbone.py) are:
mean of the last four hidden layers, mean over the target word's subwords, L2-normalised. A target truncated
away by max_length falls back to the CLS token (WSD skips it: label -100).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

LAYERS = (-4, -3, -2, -1)
SUBWORD_POOL = "mean"


def feature_tag(layers, subword_pool) -> str:
    """File-name tag of a feature setting: last4mean for the final one."""
    if tuple(layers) == tuple(range(-len(layers), 0)):
        return f"last{len(layers)}{subword_pool}"
    return "layers" + "_".join(str(l) for l in layers) + subword_pool


def load_split(tsv: Path):
    """sentence text, gold concept id (-100 if none) and target word index of every row."""
    df = pd.read_csv(tsv, sep="\t")
    labels = pd.to_numeric(df["answer_id"], errors="coerce").fillna(-100).astype(np.int64).to_numpy()
    return df["sentence_text"].tolist(), labels, df["loc"].astype(int).tolist()


@torch.no_grad()
def encode_split(sentences, locations, tokenizer, model, device, batch_size=64, max_length=128,
                 layers=LAYERS, subword_pool=SUBWORD_POOL) -> np.ndarray:
    out = []
    for start in tqdm(range(0, len(sentences), batch_size), desc="Encoding"):
        words = [s.split() for s in sentences[start:start + batch_size]]
        locs = locations[start:start + batch_size]
        enc = tokenizer(words, padding=True, truncation=True, max_length=max_length, return_tensors="pt",
                        is_split_into_words=True)
        hs = model(input_ids=enc["input_ids"].to(device), attention_mask=enc["attention_mask"].to(device),
                   output_hidden_states=True, return_dict=True).hidden_states
        hidden = torch.stack([hs[l] for l in layers]).mean(0)
        for i, loc in enumerate(locs):
            idx = [j for j, w in enumerate(enc.encodings[i].word_ids) if w == loc]
            if not idx:
                emb = hidden[i, 0]
            elif subword_pool == "mean":
                emb = hidden[i, idx].mean(0)
            else:
                emb = hidden[i, idx[-1]]
            out.append(emb.float().cpu().numpy())
    X = np.vstack(out)
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def build_sentence_embeddings(splits: dict, out: Path, model_name: str, device=None, batch_size=64,
                              max_length=128, layers=LAYERS, subword_pool=SUBWORD_POOL):
    """npz with {train,eval,test}_embeddings [N, H] and {train,eval,test}_labels [N] (UKC concept ids)."""
    from transformers import AutoModel, AutoTokenizer
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"{model_name} on {device}, layers {tuple(layers)}, subword pool {subword_pool}")
    model = AutoModel.from_pretrained(model_name).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    arrays = {}
    for split, tsv in splits.items():
        sentences, labels, locs = load_split(tsv)
        print(f"{split}: {len(sentences)} rows ({tsv})")
        arrays[f"{split}_embeddings"] = encode_split(sentences, locs, tokenizer, model, device, batch_size,
                                                     max_length, layers, subword_pool)
        arrays[f"{split}_labels"] = labels
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays)
    print("shapes: " + ", ".join(f"{s} {arrays[f'{s}_embeddings'].shape}" for s in splits))
