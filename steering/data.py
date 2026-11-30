from __future__ import annotations

import random
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
import torch

from mapping.utils.gloss_io import load_concept_glosses, load_concepts
from mapping.utils.load_embeddings import (
    align_concepts_to_rote,
    build_concept_id_to_label,
    load_entity_to_id,
    load_rote_embeddings,
)
from steering.config import SteeringConfig

PLACEHOLDER = "<concept>"

# prompts per (style, injection mode, label written in the text)
PROMPTS = {
    ("define", "soft_token", False): f"Define the concept {PLACEHOLDER}.",
    ("define", "soft_token", True): f"Define the concept {{label}} {PLACEHOLDER}.",
    ("define", "residual", False): "Define the concept you are thinking about.",
    ("define", "residual", True): "Define the concept {label}.",
    ("describe", "soft_token", False): f"Describe {PLACEHOLDER}.",
    ("describe", "soft_token", True): f"Describe {{label}} {PLACEHOLDER}.",
    ("describe", "residual", False): "Describe what you are thinking about.",
    ("describe", "residual", True): "Describe {label}.",
}

# teacher prompt of the representation-matching objective: the word in its UKC neighbourhood
TEACHER_PROMPT = "{relations}Describe {word}."

# (relation_type, side) -> sentence; side "src" is written for the source concept, "trg" for the target
RELATION_TEMPLATES = {
    ("20", "trg"): "{x} is a kind of {y}.",
    ("22", "trg"): "{x} is part of {y}.",
    ("37", "trg"): "{x} is a member of {y}.",
    ("36", "trg"): "{x} is a substance of {y}.",
    ("36", "src"): "{x} is made of {y}.",
    ("20", "src"): "Kinds of {x} include {y}.",
    ("22", "src"): "Parts of {x} include {y}.",
    ("37", "src"): "Members of {x} include {y}.",
    ("34", "src"): "{x} is related to the attribute {y}.",
    ("34", "trg"): "{x} is related to the attribute {y}.",
}
MAX_LIST = 3  # objects listed per "include" sentence
ARTIFICIAL_ROOTS = {"114316", "114317", "114318"}  # verb / adjective / adverb root of the UKC


def load_concept_table(cfg: SteeringConfig) -> tuple[pd.DataFrame, np.ndarray]:
    """Return (rows with concept_id, label, gloss, emb_idx) and the full concept embedding matrix."""
    embeddings = load_rote_embeddings(cfg.concept_checkpoint)
    entity_to_id = load_entity_to_id(cfg.entity_to_id)
    id_to_label = build_concept_id_to_label(load_concepts(cfg.concepts_csv))

    df = load_concept_glosses(cfg.concept_glosses_csv, cfg.concept_relations_csv)
    concept_ids = df["concept_id"].to_numpy(dtype=str)
    indices, mask = align_concepts_to_rote(concept_ids, entity_to_id)
    df = df.assign(emb_idx=indices)[mask].reset_index(drop=True)
    df["label"] = df["concept_id"].map(id_to_label).fillna("").str.replace("_", " ")
    df = df[df["label"].str.strip().ne("")].reset_index(drop=True)
    if cfg.concept_filter is not None:
        df = df[df["concept_id"].isin(set(map(str, load_entity_to_id(cfg.concept_filter))))].reset_index(drop=True)

    print(f"Concepts with gloss, label and embedding: {len(df)} (embedding dim {embeddings.shape[1]})")
    return df, embeddings


def split_concepts(df: pd.DataFrame, cfg: SteeringConfig) -> dict[str, pd.DataFrame]:
    """Deterministic train/val/test split by concept."""
    perm = np.random.default_rng(cfg.random_seed).permutation(len(df))
    if cfg.limit is not None:
        perm = perm[: cfg.limit]
    n_test = int(len(perm) * cfg.test_ratio)
    n_val = int((len(perm) - n_test) * cfg.val_ratio)
    test, val, train = perm[:n_test], perm[n_test : n_test + n_val], perm[n_test + n_val :]
    return {name: df.iloc[idx].reset_index(drop=True) for name, idx in (("train", train), ("val", val), ("test", test))}


def find_concept(df: pd.DataFrame, label: str | None = None, concept_id: str | None = None) -> pd.Series:
    """Look up a concept by id, or by label (lowest id = usually the most common sense)."""
    if concept_id is not None:
        hits = df[df["concept_id"] == str(concept_id)]
    else:
        hits = df[df["label"].str.lower() == str(label).lower()]
        hits = hits.iloc[hits["concept_id"].astype(int).argsort()]
    if hits.empty:
        raise KeyError(f"Concept not found: label={label!r} concept_id={concept_id!r}")
    return hits.iloc[0]


def build_neighbourhoods(cfg: SteeringConfig, concept_ids: set[str]) -> dict[str, str]:
    """One short paragraph of UKC relations per concept, e.g. "dog is a kind of canine. Kinds of dog include puppy, pooch."

    Sentences follow the order of RELATION_TEMPLATES (parents and wholes first) and are capped at cfg.max_relations.
    """
    id_to_label = {k: v.replace("_", " ") for k, v in build_concept_id_to_label(load_concepts(cfg.concepts_csv)).items()}
    rels = pd.read_csv(cfg.concept_relations_csv, usecols=["relation_type", "src_con_id", "trg_con_id"]).astype(str)
    grouped: dict[tuple[str, str, str], list[str]] = {}
    for t, src, trg in rels.itertuples(index=False):
        if src in ARTIFICIAL_ROOTS or trg in ARTIFICIAL_ROOTS:
            continue
        if src in concept_ids and trg in id_to_label:
            grouped.setdefault((src, t, "src"), []).append(id_to_label[trg])
        if trg in concept_ids and src in id_to_label:
            grouped.setdefault((trg, t, "trg"), []).append(id_to_label[src])

    order = list(RELATION_TEMPLATES)
    out: dict[str, list[str]] = {}
    for (cid, t, side), others in sorted(grouped.items(), key=lambda kv: (kv[0][0], order.index(kv[0][1:]) if kv[0][1:] in order else 99)):
        template = RELATION_TEMPLATES.get((t, side))
        label = id_to_label.get(cid)
        if template is None or not label:
            continue
        sents = out.setdefault(cid, [])
        others = list(dict.fromkeys(others))
        if "include" in template:
            sents.append(template.format(x=label, y=", ".join(others[:MAX_LIST])))
        else:
            sents += [template.format(x=label, y=o) for o in others[:MAX_LIST]]
    return {cid: " ".join(sents[: cfg.max_relations]) for cid, sents in out.items()}


@dataclass
class Teacher:
    ids: list[int]
    word_start: int
    word_end: int


def encode_teacher(tokenizer, relations: str, word: str) -> Teacher:
    """Chat prompt "<relations> Describe <word>." with the token span of <word> (tokenized with its leading space)."""
    text = TEACHER_PROMPT.format(relations=f"{relations} " if relations else "", word=PLACEHOLDER)
    full = tokenizer.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=False)
    prefix, suffix = full.split(" " + PLACEHOLDER, 1)
    prefix_ids = tokenizer(prefix, add_special_tokens=False)["input_ids"]
    word_ids = tokenizer(" " + word, add_special_tokens=False)["input_ids"]
    suffix_ids = tokenizer(suffix, add_special_tokens=False)["input_ids"]
    return Teacher(prefix_ids + word_ids + suffix_ids, len(prefix_ids), len(prefix_ids) + len(word_ids))


def pad_teacher(teachers: list[Teacher], pad_id: int) -> dict[str, torch.Tensor]:
    max_len = max(len(t.ids) for t in teachers)
    input_ids = torch.full((len(teachers), max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((len(teachers), max_len), dtype=torch.long)
    for i, t in enumerate(teachers):
        input_ids[i, : len(t.ids)] = torch.tensor(t.ids)
        attention_mask[i, : len(t.ids)] = 1
    return {
        "input_ids": input_ids, "attention_mask": attention_mask,
        "word_start": torch.tensor([t.word_start for t in teachers]), "word_end": torch.tensor([t.word_end for t in teachers]),
    }


def pick_shots(train: pd.DataFrame, relations: dict[str, str], n: int, seed: int) -> pd.DataFrame:
    """n training concepts used as solved examples: glosses of 5-25 words, with UKC relations, one row per label."""
    words = train["gloss"].str.split().str.len()
    pool = train[words.between(5, 25) & train["concept_id"].isin(relations.keys())].drop_duplicates("label")
    return pool.sample(n=min(n, len(pool)), random_state=seed).reset_index(drop=True)


def shot_turns(shots: list | tuple) -> list[dict]:
    """[(question, answer), ...] -> alternating user / assistant chat messages."""
    return [m for q, a in shots for m in ({"role": "user", "content": q}, {"role": "assistant", "content": a})]


def build_prompt(tokenizer, mode: str, label: str | None, style: str = "define", shots: list | tuple = ()) -> tuple[str, str]:
    """Return (prefix, suffix) chat-formatted strings around the soft-token slot; `shots` are earlier solved turns."""
    text = PROMPTS[(style, mode, label is not None)].replace("{label}", label or "")
    if tokenizer.chat_template:
        messages = shot_turns(shots) + [{"role": "user", "content": text}]
        full = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    else:
        full = f"{text}\nDefinition:"
    if PLACEHOLDER in full:
        prefix, suffix = full.split(PLACEHOLDER, 1)
        return prefix, suffix
    return full, ""


@dataclass
class Encoded:
    prefix_ids: list[int]
    n_soft: int
    suffix_ids: list[int]
    target_ids: list[int]


def encode_example(
    tokenizer, mode: str, label: str | None, gloss: str | None, num_soft_tokens: int, max_gloss_tokens: int, style: str = "define",
    shots: list | tuple = (),
    word_slot: bool = False,
) -> Encoded:
    """word_slot: the slots hold the word's own tokens, which carry their leading space (" hot dog"), so the space before
    the slot is dropped and the prompt tokenizes exactly as "Describe hot dog." (TokenFusionProjector)."""
    prefix, suffix = build_prompt(tokenizer, mode, label, style, shots)
    if word_slot:
        prefix = prefix.rstrip(" ")
    target_ids: list[int] = []
    if gloss is not None:
        target_ids = tokenizer(gloss, add_special_tokens=False)["input_ids"][:max_gloss_tokens] + [tokenizer.eos_token_id]
    return Encoded(
        prefix_ids=tokenizer(prefix, add_special_tokens=False)["input_ids"],
        n_soft=num_soft_tokens if mode == "soft_token" else 0,
        suffix_ids=tokenizer(suffix, add_special_tokens=False)["input_ids"] if suffix else [],
        target_ids=target_ids,
    )


def pad_batch(encoded: list[Encoded], pad_id: int, side: str = "right") -> dict[str, torch.Tensor]:
    """Concatenate prefix + soft slots + suffix + target and pad. Soft slots hold pad_id until spliced."""
    seqs, labels, starts = [], [], []
    for e in encoded:
        prompt = e.prefix_ids + [pad_id] * e.n_soft + e.suffix_ids
        seqs.append(prompt + e.target_ids)
        labels.append([-100] * len(prompt) + e.target_ids)
        starts.append(len(e.prefix_ids))

    max_len = max(len(s) for s in seqs)
    input_ids = torch.full((len(seqs), max_len), pad_id, dtype=torch.long)
    label_ids = torch.full((len(seqs), max_len), -100, dtype=torch.long)
    attention_mask = torch.zeros((len(seqs), max_len), dtype=torch.long)
    soft_start = torch.tensor(starts, dtype=torch.long)
    for i, (s, l) in enumerate(zip(seqs, labels)):
        offset = 0 if side == "right" else max_len - len(s)
        input_ids[i, offset : offset + len(s)] = torch.tensor(s)
        label_ids[i, offset : offset + len(s)] = torch.tensor(l)
        attention_mask[i, offset : offset + len(s)] = 1
        soft_start[i] += offset
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": label_ids, "soft_start": soft_start}


def encode_words(tokenizer, labels: list[str], max_tokens: int) -> dict[str, torch.Tensor]:
    """Token ids of " label" (leading space, as in running text), right-padded: word_ids / word_mask (B, n)."""
    ids = [tokenizer(" " + l, add_special_tokens=False)["input_ids"][:max_tokens] or [tokenizer.eos_token_id] for l in labels]
    n = max(len(x) for x in ids)
    word_ids = torch.full((len(ids), n), tokenizer.pad_token_id, dtype=torch.long)
    word_mask = torch.zeros((len(ids), n), dtype=torch.long)
    for i, x in enumerate(ids):
        word_ids[i, : len(x)] = torch.tensor(x)
        word_mask[i, : len(x)] = 1
    return {"word_ids": word_ids, "word_mask": word_mask}


class GlossDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        target_rows: dict[str, int] | None = None,
        relations: dict[str, str] | None = None,
        responses: dict[str, str] | None = None,
    ) -> None:
        self.df = df
        self.target_rows = target_rows or {}
        self.relations = relations
        self.responses = responses

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int) -> dict:
        row = self.df.iloc[i]
        return {
            "label": row["label"],
            "gloss": row["gloss"],
            "emb_idx": int(row["emb_idx"]),
            "target_row": self.target_rows.get(row["concept_id"], -1),
            "relations": self.relations.get(row["concept_id"], "") if self.relations is not None else None,
            "response": self.responses.get(row["concept_id"], "") if self.responses is not None else None,
        }


class Collator:
    """Builds one padded batch per active injection mode, sharing emb_idx and target rows."""

    def __init__(self, tokenizer, cfg: SteeringConfig, train: bool = True) -> None:
        self.tokenizer = tokenizer
        self.cfg = cfg
        self.train = train

    def __call__(self, items: list[dict]) -> dict:
        batch = {
            "emb_idx": torch.tensor([it["emb_idx"] for it in items], dtype=torch.long),
            "target_row": torch.tensor([it["target_row"] for it in items], dtype=torch.long),
            "glosses": [it["gloss"] for it in items],
        }
        if self.cfg.fusion:
            batch["words"] = encode_words(self.tokenizer, [it["label"] for it in items], self.cfg.max_word_tokens)
        for mode in self.cfg.modes:
            encoded = []
            for it in items:
                with_lemma = self.train and random.random() < self.cfg.lemma_in_prompt_prob
                encoded.append(
                    encode_example(
                        self.tokenizer, mode, it["label"] if with_lemma else None, it["gloss"],
                        self.cfg.num_soft_tokens, self.cfg.max_gloss_tokens, self.cfg.prompt_style, self.cfg.shot_examples,
                    )
                )
            batch[mode] = pad_batch(encoded, self.tokenizer.pad_token_id, side="right")
        if items[0]["relations"] is not None and self.cfg.rep_weight > 0:
            teachers = [encode_teacher(self.tokenizer, it["relations"], it["label"]) for it in items]
            batch["teacher"] = pad_teacher(teachers, self.tokenizer.pad_token_id)
        if items[0]["response"] is not None:
            batch["kd_student"], batch["kd_teacher"] = self.kd_batches(items)
        return batch

    def kd_batches(self, items: list[dict]) -> tuple[dict, dict]:
        """Student "Describe <soft>." and teacher "<relations> Describe <word>.", both followed by the same teacher answer."""
        student, teacher = [], []
        for it in items:
            answer = self.tokenizer(it["response"], add_special_tokens=False)["input_ids"][: self.cfg.kd_max_tokens]
            answer = answer + [self.tokenizer.eos_token_id]
            s = encode_example(self.tokenizer, "soft_token", None, None, self.cfg.num_soft_tokens, 0, self.cfg.prompt_style)
            student.append(replace(s, target_ids=answer))
            t = encode_teacher(self.tokenizer, it["relations"], it["label"])
            teacher.append(Encoded(prefix_ids=t.ids, n_soft=0, suffix_ids=[], target_ids=answer))
        pad = self.tokenizer.pad_token_id
        return pad_batch(student, pad, side="right"), pad_batch(teacher, pad, side="right")
