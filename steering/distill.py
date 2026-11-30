"""Output distillation: the frozen LLM reading "<UKC relations> Describe <word>." is the teacher.

--mode teacher generates (greedy) and caches the teacher's answer for every concept, once per LLM.
During training the student "Describe <soft tokens>." is pushed towards the teacher's next-token
distribution at every position of that answer: KL(teacher || student), averaged over answer tokens.
The answer is fixed text, so both forwards are teacher-forced on the same tokens.
"""

from __future__ import annotations

import pandas as pd
import torch
from tqdm import tqdm

from steering.config import SteeringConfig
from steering.data import build_neighbourhoods, encode_teacher, load_concept_table
from steering.model.steered_lm import load_llm


def load_responses(cfg: SteeringConfig) -> dict[str, str]:
    path = cfg.resolved_kd_responses()
    if not path.exists():
        raise FileNotFoundError(f"Missing teacher answers {path}. Run --mode teacher first.")
    df = pd.read_csv(path, dtype={"concept_id": str}, keep_default_na=False)
    return dict(zip(df["concept_id"], df["response"]))


@torch.no_grad()
def run_teacher(cfg: SteeringConfig) -> None:
    df, _ = load_concept_table(cfg)
    if cfg.limit is not None:  # quick runs
        df = df.iloc[: cfg.limit]
    relations = build_neighbourhoods(cfg, set(df["concept_id"]))
    llm, tokenizer = load_llm(cfg)

    teachers = [encode_teacher(tokenizer, relations.get(c, ""), w) for c, w in zip(df["concept_id"], df["label"])]
    order = sorted(range(len(df)), key=lambda i: len(teachers[i].ids))  # similar lengths per batch: less padding
    responses = [""] * len(df)
    bs = cfg.targets_batch_size
    for start in tqdm(range(0, len(order), bs), desc="teacher answers"):
        idx = order[start : start + bs]
        max_len = max(len(teachers[i].ids) for i in idx)
        input_ids = torch.full((len(idx), max_len), tokenizer.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros_like(input_ids)
        for row, i in enumerate(idx):
            ids = teachers[i].ids
            input_ids[row, max_len - len(ids) :] = torch.tensor(ids)
            attention_mask[row, max_len - len(ids) :] = 1
        out = llm.generate(
            input_ids=input_ids.to(cfg.device), attention_mask=attention_mask.to(cfg.device),
            max_new_tokens=cfg.kd_max_tokens, do_sample=False, temperature=None, top_p=None,
            pad_token_id=tokenizer.pad_token_id,
        )
        for i, text in zip(idx, tokenizer.batch_decode(out[:, max_len:], skip_special_tokens=True)):
            responses[i] = text.strip()

    path = cfg.resolved_kd_responses()
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "concept_id": df["concept_id"], "label": df["label"],
        "relations": [relations.get(c, "") for c in df["concept_id"]], "response": responses,
    }).to_csv(path, index=False)
    print(f"Saved {len(df)} teacher answers to {path}")
    for i in range(3):
        print(f"  {df['label'].iloc[i]}: {responses[i][:150]!r}")
