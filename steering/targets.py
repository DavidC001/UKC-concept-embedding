"""Target steering vectors for the auxiliary objective.

v_c = h_c - mu, where h_c is the residual stream after decoder layer L, mean-pooled over the
concept-span tokens (label/gloss, not the template words) and averaged over TARGET_TEMPLATES,
and mu is the mean of h_c over all cached concepts. Computed once offline: the LLM is frozen,
so the targets never change during training.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from steering.config import SteeringConfig
from steering.data import find_concept, load_concept_table, split_concepts
from steering.model.injection import capture_layer_output
from steering.model.steered_lm import load_llm, resolve_layer

# (template, span format): only the tokens of the span are pooled
TARGET_TEMPLATES = [
    ("Think about {span}.", "{label}: {gloss}"),
    ("Here is a word and its meaning. {span}", "{label}, meaning {gloss}"),
    ("Tell me about {span}.", "{label}"),
]

# generic continuations used to build repeng contrastive pairs
REPENG_SUFFIXES = [
    "I", "The", "Let me tell you", "When I", "It is", "Today", "My favourite", "There was",
    "In the", "People often", "The best", "I think", "Imagine", "Once upon a time", "We should",
    "This is", "Look at", "Yesterday", "Everyone knows", "Here is",
]


@torch.no_grad()
def compute_hidden(
    llm, tokenizer, rows: pd.DataFrame, layer: int, batch_size: int, device: str, max_length: int = 128
) -> np.ndarray:
    """h_c for every row: (N, d_model) float32."""
    d_model = llm.config.hidden_size
    out = np.zeros((len(rows), d_model), dtype=np.float32)
    labels, glosses = rows["label"].tolist(), rows["gloss"].tolist()

    for template, span_fmt in TARGET_TEMPLATES:
        for start in tqdm(range(0, len(rows), batch_size), desc=f"targets[{template[:20]}]"):
            texts, spans = [], []
            for label, gloss in zip(labels[start : start + batch_size], glosses[start : start + batch_size]):
                span = span_fmt.format(label=label, gloss=gloss)
                prefix = template.split("{span}")[0]
                texts.append(template.format(span=span))
                spans.append((len(prefix), len(prefix) + len(span)))

            enc = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=max_length, return_offsets_mapping=True)
            offsets = enc.pop("offset_mapping")
            span_start = torch.tensor([s for s, _ in spans])[:, None]
            span_end = torch.tensor([e for _, e in spans])[:, None]
            mask = (offsets[..., 1] > span_start) & (offsets[..., 0] < span_end) & enc["attention_mask"].bool()

            with capture_layer_output(llm, layer) as store:
                llm(**{k: v.to(device) for k, v in enc.items()})
            hidden = store["hidden"].float().cpu()
            mask = mask.float()[..., None]
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1.0)
            out[start : start + len(texts)] += pooled.numpy() / len(TARGET_TEMPLATES)
    return out


def load_targets(path) -> dict:
    data = np.load(path, allow_pickle=False)
    return {k: data[k] for k in data.files}


def nearest(vectors: np.ndarray, query: np.ndarray, k: int = 6) -> np.ndarray:
    v = vectors / np.linalg.norm(vectors, axis=1, keepdims=True).clip(1e-8)
    q = query / max(np.linalg.norm(query), 1e-8)
    return np.argsort(-(v @ q))[:k]


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-8))


def sanity_check(rows: pd.DataFrame, vectors: np.ndarray) -> None:
    labels = rows["label"].str.lower().tolist()
    for word in ("dog", "animal", "car"):
        if word not in labels:
            continue
        i = labels.index(word)
        print(f"  nearest targets to '{word}': {[labels[j] for j in nearest(vectors, vectors[i])]}")
    if all(w in labels for w in ("animal", "dog", "car")):
        a, d, c = (vectors[labels.index(w)] for w in ("animal", "dog", "car"))
        print(f"  cos(animal, dog)={cosine(a, d):.3f}  cos(animal, car)={cosine(a, c):.3f}")


def repeng_comparison(
    llm, tokenizer, layer: int, labels: list[str], vectors: dict[str, np.ndarray]
) -> pd.DataFrame | None:
    """Train a repeng ControlVector per label and report its cosine with our vectors.

    `vectors` maps a method name to an array (len(labels), d_model) aligned with `labels`.
    """
    try:
        from repeng import ControlVector, DatasetEntry
    except ImportError:
        print("repeng not installed, skipping ControlVector comparison (pip install repeng)")
        return None

    records = []
    for i, label in enumerate(labels):
        dataset = [
            DatasetEntry(
                positive=f"You are thinking about {label}. {s}",
                negative=f"You are not thinking about anything in particular. {s}",
            )
            for s in REPENG_SUFFIXES
        ]
        # repeng's hidden_states[i] is the output of decoder layer i - 1
        cv = ControlVector.train(llm, tokenizer, dataset, hidden_layers=[layer + 1], method="pca_center")
        direction = np.asarray(cv.directions[layer + 1], dtype=np.float32)
        record = {"label": label}
        for name, vecs in vectors.items():
            record[f"cos_repeng_{name}"] = cosine(direction, vecs[i])
        records.append(record)
    df = pd.DataFrame(records)
    print(df.to_string(index=False))
    return df


def run_targets(cfg: SteeringConfig) -> None:
    df, _ = load_concept_table(cfg)
    splits = split_concepts(df, cfg)
    rows = splits["train"] if cfg.targets_split == "train" else pd.concat(splits.values(), ignore_index=True)

    llm, tokenizer = load_llm(cfg)
    layer = resolve_layer(cfg, llm)
    print(f"Computing targets for {len(rows)} concepts at layer {layer} of {cfg.llm_name}")

    hidden = compute_hidden(llm, tokenizer, rows, layer, cfg.targets_batch_size, cfg.device)
    mu = hidden.mean(0)
    vectors = hidden - mu
    if not np.isfinite(vectors).all():
        raise RuntimeError("Non-finite target vectors")

    path = cfg.resolved_targets(layer)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        concept_ids=rows["concept_id"].to_numpy(dtype=str),
        vectors=vectors.astype(np.float16),
        mu=mu,
        layer=np.int64(layer),
        llm_name=np.str_(cfg.llm_name),
        templates=np.asarray([t for t, _ in TARGET_TEMPLATES]),
    )
    norms = np.linalg.norm(vectors, axis=1)
    print(f"Saved {vectors.shape} targets to {path} (norm median={np.median(norms):.2f})")
    sanity_check(rows, vectors)

    present = [l for l in cfg.repeng_labels if (rows["label"].str.lower() == l.lower()).any()]
    if present:
        idx = [int(np.flatnonzero(rows["concept_id"].to_numpy() == find_concept(rows, label=l)["concept_id"])[0]) for l in present]
        repeng_comparison(llm, tokenizer, layer, present, {"target": vectors[idx]})
