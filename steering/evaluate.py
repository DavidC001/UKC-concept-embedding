"""Evaluation of the steering projector on held-out concepts.

Conditions (per injection mode):
  injected    projector(e_c), concept label absent from the prompt
  shuffled    projector(e_pi(c)), scored against c's gloss (lower bound with real embeddings)
  random      projector(random vector with the embedding table's statistics)
  raw_target  residual only: inject v_c itself (upper bound for residual steering)
Shared baselines: lemma_only (label written, nothing injected) and no_info (neither); with the describe style also
relations_lemma (UKC relations + word as text). With --few-shot N, lemma_only_fewshot / relations_lemma_fewshot prepend N
solved examples (training concepts answered with their gold gloss) as earlier chat turns, so the text baselines see the
expected answer style too. --mode baselines runs only these text baselines (no projector).
Steering test: the prompt names word A while concept B is injected; success = output closer to B's gloss.

With a FusionProjector (--fusion) the word goes through the fusion module, never into the prompt text:
  fused       KGE of c + word of c
  kge_only    KGE of c, word dropped (comparable to `injected` of the plain projector)
  word_only   word of c, KGE replaced by the learned null vector
  shuffled / random   another concept's KGE / a random vector, word dropped
  fused_wrong_kge     word of c + KGE of another concept
  steer_conflict      word of A + KGE of B (success = closer to B's gloss)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from steering.config import SteeringConfig
from steering.data import PROMPTS, TEACHER_PROMPT, build_neighbourhoods, pick_shots, shot_turns, encode_example, encode_teacher, encode_words, find_concept, load_concept_table, pad_batch, split_concepts
from steering.model.steered_lm import SteeredLM, load_steered_lm
from steering.targets import compute_hidden, load_targets, repeng_comparison


def rouge_l(pred: str, ref: str) -> float:
    a, b = pred.lower().split(), ref.lower().split()
    if not a or not b:
        return 0.0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    p, r = lcs / len(a), lcs / len(b)
    return 2 * p * r / (p + r)


def generate(
    model: SteeredLM,
    cfg: SteeringConfig,
    prompt_mode: str,
    labels: list[str | None],
    soft: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    alpha: float = 1.0,
) -> list[str]:
    """Batched generation. prompt_mode='soft_token' requires `soft`; labels are written in the prompt when not None.
    cfg.shot_examples (the projector's training shots) precede the prompt whenever something is injected."""
    shots = cfg.shot_examples if (soft is not None or residual is not None) else ()
    # slots per example: the non-zero rows of `soft` (variable for TokenFusionProjector, k otherwise)
    n_soft = (soft.abs().sum(-1) > 0).sum(1).tolist() if soft is not None else [cfg.num_soft_tokens] * len(labels)
    word_slot = soft is not None and cfg.fusion and cfg.fusion_type.startswith("token_")
    outputs: list[str] = []
    for start in range(0, len(labels), cfg.batch_size):
        end = start + cfg.batch_size
        encoded = [
            encode_example(model.tokenizer, prompt_mode, label, None, n, cfg.max_gloss_tokens, cfg.prompt_style, shots, word_slot)
            for label, n in zip(labels[start:end], n_soft[start:end])
        ]
        batch = pad_batch(encoded, model.tokenizer.pad_token_id, side="left")
        outputs += model.generate(
            batch,
            soft=soft[start:end] if soft is not None else None,
            residual=residual[start:end] if residual is not None else None,
            alpha=alpha,
            max_new_tokens=cfg.max_new_tokens,
        )
    return outputs


@torch.no_grad()
def generate_teacher(model: SteeredLM, cfg: SteeringConfig, rows: pd.DataFrame) -> list[str]:
    """Text upper bound of the representation-matching objective: "<UKC relations> Describe <word>.", nothing injected."""
    relations = build_neighbourhoods(cfg, set(rows["concept_id"]))
    outputs: list[str] = []
    for start in range(0, len(rows), cfg.batch_size):
        chunk = rows.iloc[start : start + cfg.batch_size]
        teachers = [encode_teacher(model.tokenizer, relations.get(c, ""), w) for c, w in zip(chunk["concept_id"], chunk["label"])]
        max_len = max(len(t.ids) for t in teachers)
        input_ids = torch.full((len(teachers), max_len), model.tokenizer.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros_like(input_ids)
        for i, t in enumerate(teachers):
            input_ids[i, max_len - len(t.ids) :] = torch.tensor(t.ids)
            attention_mask[i, max_len - len(t.ids) :] = 1
        outputs += model.generate({"input_ids": input_ids, "attention_mask": attention_mask}, max_new_tokens=cfg.max_new_tokens)
    return outputs


def raw_targets(model: SteeredLM, cfg: SteeringConfig, rows: pd.DataFrame) -> torch.Tensor | None:
    """v_c = h_c - mu for arbitrary rows, using mu from the cached training targets."""
    path = cfg.resolved_targets(model.layer)
    if not path.exists():
        return None
    mu = load_targets(path)["mu"]
    hidden = compute_hidden(model.llm, model.tokenizer, rows, model.layer, cfg.targets_batch_size, cfg.device)
    return torch.from_numpy(hidden - mu).to(model.device)


def lemma_text(cfg: SteeringConfig, label: str) -> str:
    return PROMPTS[(cfg.prompt_style, "residual", True)].replace("{label}", label)


def relations_text(relations: str, label: str) -> str:
    return TEACHER_PROMPT.format(relations=f"{relations} " if relations else "", word=label)


@torch.no_grad()
def generate_chat(llm, tokenizer, cfg: SteeringConfig, texts: list[str], shots: list[tuple[str, str]] = ()) -> list[str]:
    """Greedy answers to `texts`, each asked after the same solved (question, answer) chat turns `shots`."""
    history = shot_turns(shots)
    prompts = [
        tokenizer.apply_chat_template(history + [{"role": "user", "content": t}], add_generation_prompt=True, tokenize=False)
        for t in texts
    ]
    outputs: list[str] = []
    for start in range(0, len(prompts), cfg.batch_size):
        ids = [tokenizer(p, add_special_tokens=False)["input_ids"] for p in prompts[start : start + cfg.batch_size]]
        max_len = max(map(len, ids))
        input_ids = torch.full((len(ids), max_len), tokenizer.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros_like(input_ids)
        for i, x in enumerate(ids):
            input_ids[i, max_len - len(x) :] = torch.tensor(x)
            attention_mask[i, max_len - len(x) :] = 1
        out = llm.generate(
            input_ids=input_ids.to(llm.device), attention_mask=attention_mask.to(llm.device),
            max_new_tokens=cfg.max_new_tokens, do_sample=False, temperature=None, top_p=None, pad_token_id=tokenizer.pad_token_id,
        )
        outputs += [t.strip() for t in tokenizer.batch_decode(out[:, max_len:], skip_special_tokens=True)]
    return outputs


def text_baselines(llm, tokenizer, cfg: SteeringConfig, df: pd.DataFrame, test: pd.DataFrame, add, zero_shot: bool = True) -> list[dict]:
    """Word-in-prompt baselines (lemma_only, relations_lemma) zero-shot and/or with cfg.few_shot solved examples.
    Returns the shots used."""
    labels, golds = test["label"].tolist(), test["gloss"].tolist()
    use_relations = cfg.prompt_style == "describe"
    if zero_shot:
        add("lemma_only", "none", generate_chat(llm, tokenizer, cfg, [lemma_text(cfg, l) for l in labels]), test, golds)
        add("no_info", "none", generate_chat(llm, tokenizer, cfg, [PROMPTS[(cfg.prompt_style, "residual", False)]] * len(test)), test, golds)
    if not (use_relations or cfg.few_shot > 0):
        return []
    train = split_concepts(df, cfg)["train"]
    relations = build_neighbourhoods(cfg, set(test["concept_id"]) | set(train["concept_id"]))
    rel_texts = [relations_text(relations.get(c, ""), l) for c, l in zip(test["concept_id"], labels)]
    if zero_shot and use_relations:
        add("relations_lemma", "none", generate_chat(llm, tokenizer, cfg, rel_texts), test, golds)
    if cfg.few_shot <= 0:
        return []
    shots = pick_shots(train, relations, cfg.few_shot, cfg.random_seed)
    print(f"Few-shot baselines with {len(shots)} solved examples: {shots['label'].tolist()}")
    lemma_shots = [(lemma_text(cfg, l), g) for l, g in zip(shots["label"], shots["gloss"])]
    add("lemma_only_fewshot", "none", generate_chat(llm, tokenizer, cfg, [lemma_text(cfg, l) for l in labels], lemma_shots), test, golds)
    if use_relations:
        rel_shots = [(relations_text(relations[c], l), g) for c, l, g in zip(shots["concept_id"], shots["label"], shots["gloss"])]
        add("relations_lemma_fewshot", "none", generate_chat(llm, tokenizer, cfg, rel_texts, rel_shots), test, golds)
    return shots[["concept_id", "label", "gloss"]].to_dict(orient="records")


def score_generations(results: pd.DataFrame, cfg: SteeringConfig) -> str:
    """Add rougeL_* / emb_cos_* (gold and distractor) and steer_success columns in place; returns the score column prefix."""
    results["rougeL_gold"] = [rouge_l(g, r) for g, r in zip(results["generation"], results["gold"])]
    results["rougeL_distractor"] = [rouge_l(g, r) if r else np.nan for g, r in zip(results["generation"], results["distractor"])]
    score_col = "rougeL"
    if cfg.eval_encoder.lower() != "none":
        score_col = "emb_cos"
        from mapping.model.gloss_encoder import encode_glosses

        texts = results["generation"].tolist() + results["gold"].tolist() + results["distractor"].tolist()
        vecs = encode_glosses(texts, cfg.eval_encoder, batch_size=64, device=cfg.device)
        vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True).clip(1e-8)
        n = len(results)
        gen_v, gold_v, dis_v = vecs[:n], vecs[n : 2 * n], vecs[2 * n :]
        results["emb_cos_gold"] = (gen_v * gold_v).sum(1)
        results["emb_cos_distractor"] = np.where(results["distractor"] != "", (gen_v * dis_v).sum(1), np.nan)
        results.attrs["gen_vecs"] = gen_v
    results["steer_success"] = np.where(
        results["condition"].isin(["steer_conflict", "sense_swap"]),
        results[f"{score_col}_gold"] > results[f"{score_col}_distractor"],
        np.nan,
    )
    return score_col


POS_NAMES = {"1": "noun", "2": "adj", "3": "verb", "4": "adv"}


def summarize(results: pd.DataFrame, by: tuple[str, ...] = ()) -> pd.DataFrame:
    metric_cols = [c for c in results.columns if c.startswith(("rougeL", "emb_cos", "sense_")) or c == "steer_success"]
    g = results.groupby(["mode", "condition", *by])
    return g[metric_cols].mean().round(4).assign(n=g.size())


def concept_pos(cfg: SteeringConfig) -> pd.Series:
    pos = pd.read_csv(cfg.concept_pos_csv, dtype=str)
    return pos.set_index("concept_id")["pos"].map(POS_NAMES)


def add_pos_summary(results: pd.DataFrame, cfg: SteeringConfig, metrics: dict) -> None:
    """Tag each generation with the POS of its concept and add a per-POS summary to metrics."""
    results["pos"] = results["concept_id"].astype(str).map(concept_pos(cfg)).fillna("unknown")
    by_pos = summarize(results, by=("pos",))
    print(by_pos.to_string())
    metrics["by_pos"] = json.loads(by_pos.reset_index().to_json(orient="records"))


def sense_table(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """lowercased label -> its concepts (concept_id, gloss, emb_idx), for labels with >= 2 concepts."""
    key = df["label"].str.lower()
    poly = df.assign(key=key)[key.map(key.value_counts()).ge(2)]
    return {k: g[["concept_id", "gloss", "emb_idx"]] for k, g in poly.groupby("key")}


def add_sense_metrics(results: pd.DataFrame, df: pd.DataFrame, cfg: SteeringConfig) -> None:
    """sense_acc: the generation is closer to the gold concept's gloss than to every other sense of the same label.
    sense_chance = 1 / number of senses. Needs score_generations to have run with an embedding encoder."""
    gen_v = results.attrs.get("gen_vecs")
    if gen_v is None:
        return
    from mapping.model.gloss_encoder import encode_glosses

    senses = sense_table(df)
    keys = results["label"].str.lower()
    used = sorted({k for k in keys if k in senses})
    glosses = pd.concat([senses[k].assign(key=k) for k in used]).reset_index(drop=True)
    vecs = encode_glosses(glosses["gloss"].tolist(), cfg.eval_encoder, batch_size=64, device=cfg.device)
    vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True).clip(1e-8)
    rows = {k: g.index.to_numpy() for k, g in glosses.groupby("key")}
    acc, chance = np.full(len(results), np.nan), np.full(len(results), np.nan)
    for i, (k, cid) in enumerate(zip(keys, results["concept_id"].astype(str))):
        if k not in rows:
            continue
        idx = rows[k]
        best = glosses["concept_id"].iloc[idx[np.argmax(vecs[idx] @ gen_v[i])]]
        acc[i], chance[i] = float(str(best) == cid), 1 / len(idx)
    results["sense_acc"], results["sense_chance"] = acc, chance


def run_sense_swap(model: SteeredLM, cfg: SteeringConfig, df: pd.DataFrame, test: pd.DataFrame, rng, add) -> None:
    """Steering between senses: the word of c with the embedding of another sense c' of the same word.
    Success = output closer to c' gloss than to c's (steer_success), and sense_acc against all senses."""
    senses = sense_table(df)
    a_rows, b_rows = [], []
    for _, row in test.iterrows():
        others = senses[row["label"].lower()]
        others = others[others["concept_id"] != row["concept_id"]]
        b = df[df["concept_id"] == others["concept_id"].iloc[rng.integers(len(others))]].iloc[0]
        a_rows.append(row)
        b_rows.append(b)
    a_rows, b_rows = pd.DataFrame(a_rows).reset_index(drop=True), pd.DataFrame(b_rows).reset_index(drop=True)
    b_emb = model.embed(torch.tensor(b_rows["emb_idx"].to_numpy().astype(np.int64)))
    words = a_rows["label"].tolist()
    soft = model.soft(b_emb, encode_words(model.tokenizer, words, cfg.max_word_tokens))
    print(f"Sense swap: {len(b_rows)} pairs")
    add("sense_swap", "soft_token", generate(model, cfg, "soft_token", [None] * len(b_rows), soft=soft), b_rows,
        b_rows["gloss"].tolist(), a_rows["gloss"].tolist(), words)


def eval_rows(cfg: SteeringConfig) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """(concept table, embeddings, the held-out test concepts every eval run uses).

    cfg.eval_samples random test concepts, or with cfg.eval_per_pos up to that many per part of speech."""
    df, concept_emb = load_concept_table(cfg)
    test = split_concepts(df, cfg)["test"]
    if cfg.eval_polysemous:
        senses = df["label"].str.lower().value_counts()
        test = test[test["label"].str.lower().map(senses).ge(2)]
        print(f"Polysemous test concepts: {len(test)} (labels with >= 2 concepts among {len(df)})")
    if cfg.eval_per_pos > 0:
        test = test.assign(pos=test["concept_id"].astype(str).map(concept_pos(cfg)))
        test = pd.concat([g.sample(n=min(cfg.eval_per_pos, len(g)), random_state=cfg.random_seed)
                          for _, g in test.dropna(subset=["pos"]).groupby("pos")])
        print("Eval concepts per POS:", test["pos"].value_counts().to_dict())
        return df, concept_emb, test.drop(columns="pos").reset_index(drop=True)
    return df, concept_emb, test.sample(n=min(cfg.eval_samples, len(test)), random_state=cfg.random_seed).reset_index(drop=True)


def make_recorder(records: list[dict]):
    def add(condition: str, mode: str, gens: list[str], rows: pd.DataFrame, gold: list[str], distractor: list[str] | None = None, word: list[str] | None = None) -> None:
        for i, g in enumerate(gens):
            records.append({
                "condition": condition, "mode": mode,
                "concept_id": rows["concept_id"].iloc[i], "label": rows["label"].iloc[i],
                "prompt_word": word[i] if word else "", "gold": gold[i],
                "distractor": distractor[i] if distractor else "", "generation": g,
            })
    return add


def run_baselines(cfg: SteeringConfig) -> None:
    """Text baselines only (no projector): lemma_only, no_info, relations_lemma, and their few-shot versions."""
    from steering.model.steered_lm import load_llm

    df, _, test = eval_rows(cfg)
    llm, tokenizer = load_llm(cfg)
    records: list[dict] = []
    shots = text_baselines(llm, tokenizer, cfg, df, test, make_recorder(records))
    del llm
    torch.cuda.empty_cache()
    results = pd.DataFrame(records)
    score_generations(results, cfg)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    summary = summarize(results)
    print(summary.to_string())
    metrics = {"llm_name": cfg.llm_name, "shots": shots, "summary": json.loads(summary.reset_index().to_json(orient="records"))}
    add_pos_summary(results, cfg, metrics)
    results.to_csv(cfg.output_dir / "generations_baselines.csv", index=False)
    with open(cfg.output_dir / "metrics_baselines.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)
    print(f"Saved to {cfg.output_dir}")


def injections(model: SteeredLM, mode: str, emb: torch.Tensor) -> dict:
    if mode == "soft_token":
        return {"soft": model.projector.soft_tokens(emb)}
    return {"residual": model.projector.residual(emb)}


def run_fusion_conditions(model: SteeredLM, cfg: SteeringConfig, df, test, emb, shuffled_emb, random_emb, rng, add) -> None:
    labels, golds = test["label"].tolist(), test["gloss"].tolist()
    none_labels = [None] * len(test)
    words = encode_words(model.tokenizer, labels, cfg.max_word_tokens)
    no_kge = torch.zeros(len(test), dtype=torch.bool)
    conditions = {
        "fused": model.soft(emb, words),
        "kge_only": model.soft(emb),
        "word_only": model.soft(emb, words, kge_keep=no_kge),
        "shuffled": model.soft(shuffled_emb),
        "random": model.soft(random_emb),
        "fused_wrong_kge": model.soft(shuffled_emb, words),
    }
    model.soft(emb, words)
    gate = getattr(model.projector, "last_gate", None)
    if gate is not None:  # gated fusion: weight of the KGE path per soft token on the test concepts
        print(f"Gate (KGE weight) per soft token, fused: {gate.float().mean(0).cpu().numpy().round(3)}")
        test = test.assign(gate_kge=gate.float().mean(1).cpu().numpy())
        test[["concept_id", "label", "gate_kge"]].to_csv(cfg.output_dir / "gates.csv", index=False)
    for condition, soft in conditions.items():
        print(f"Fusion: {condition}")
        add(condition, "soft_token", generate(model, cfg, "soft_token", none_labels, soft=soft), test, golds)

    pairs = []
    for pair in cfg.steer_pairs:
        word, concept = pair.split(":")
        try:
            pairs.append((find_concept(df, label=word), find_concept(df, label=concept)))
        except KeyError as e:
            print(f"  skipping pair {pair}: {e}")
    for _ in range(cfg.num_random_steer_pairs):
        a, b = rng.choice(len(test), size=2, replace=False)
        pairs.append((test.iloc[a], test.iloc[b]))
    a_rows = pd.DataFrame([a for a, _ in pairs]).reset_index(drop=True)
    b_rows = pd.DataFrame([b for _, b in pairs]).reset_index(drop=True)
    b_emb = model.embed(torch.tensor(b_rows["emb_idx"].to_numpy().astype(np.int64)))
    soft = model.soft(b_emb, encode_words(model.tokenizer, a_rows["label"].tolist(), cfg.max_word_tokens))
    gens = generate(model, cfg, "soft_token", [None] * len(pairs), soft=soft)
    add("steer_conflict", "soft_token", gens, b_rows, b_rows["gloss"].tolist(), a_rows["gloss"].tolist(), a_rows["label"].tolist())


@torch.no_grad()
def run_eval(cfg: SteeringConfig) -> None:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    df, concept_emb, test = eval_rows(cfg)
    model = load_steered_lm(cfg, concept_emb)
    rng = np.random.default_rng(cfg.random_seed)

    labels = test["label"].tolist()
    golds = test["gloss"].tolist()
    emb = model.embed(torch.tensor(test["emb_idx"].to_numpy()))
    table = model.concept_emb
    torch.manual_seed(cfg.random_seed)
    random_emb = torch.randn_like(emb) * table.std(0) + table.mean(0)
    shuffled_emb = emb[torch.from_numpy(rng.permutation(len(test)))]
    none_labels = [None] * len(test)

    records: list[dict] = []
    add = make_recorder(records)

    print("Baselines: lemma_only, no_info")
    add("lemma_only", "none", generate(model, cfg, "residual", labels), test, golds)
    add("no_info", "none", generate(model, cfg, "residual", none_labels), test, golds)
    if cfg.prompt_style == "describe":
        print("Baseline: relations_lemma (teacher prompt as text)")
        add("relations_lemma", "none", generate_teacher(model, cfg, test), test, golds)
    shots = text_baselines(model.llm, model.tokenizer, cfg, df, test, add, zero_shot=False) if cfg.few_shot > 0 else []

    v_test = raw_targets(model, cfg, test) if "residual" in cfg.modes else None

    if model.fusion:
        run_fusion_conditions(model, cfg, df, test, emb, shuffled_emb, random_emb, rng, add)
        if cfg.eval_polysemous:
            run_sense_swap(model, cfg, df, test, rng, add)

    for mode in [m for m in cfg.modes if not (model.fusion and m == "soft_token")]:
        print(f"Mode {mode}: injected, shuffled, random")
        alpha = cfg.alpha if mode == "residual" else 1.0
        for condition, e in (("injected", emb), ("shuffled", shuffled_emb), ("random", random_emb)):
            add(condition, mode, generate(model, cfg, mode, none_labels, alpha=alpha, **injections(model, mode, e)), test, golds)
        if mode == "residual" and v_test is not None:
            add("raw_target", mode, generate(model, cfg, mode, none_labels, residual=v_test, alpha=alpha), test, golds)

        # steering test: prompt says A, embedding says B
        pairs = []
        for pair in cfg.steer_pairs:
            word, concept = pair.split(":")
            try:
                pairs.append((find_concept(df, label=word), find_concept(df, label=concept)))
            except KeyError as e:
                print(f"  skipping pair {pair}: {e}")
        for _ in range(cfg.num_random_steer_pairs):
            a, b = rng.choice(len(test), size=2, replace=False)
            pairs.append((test.iloc[a], test.iloc[b]))
        if pairs:
            a_rows = pd.DataFrame([a for a, _ in pairs])
            b_rows = pd.DataFrame([b for _, b in pairs]).reset_index(drop=True)
            b_emb = model.embed(torch.tensor(b_rows["emb_idx"].to_numpy().astype(np.int64)))
            prompt_mode = mode if mode == "soft_token" else "residual"
            gens = generate(model, cfg, prompt_mode, a_rows["label"].tolist(), alpha=alpha, **injections(model, mode, b_emb))
            add("steer_conflict", mode, gens, b_rows, b_rows["gloss"].tolist(), a_rows["gloss"].tolist(), a_rows["label"].tolist())

    results = pd.DataFrame(records)
    score_generations(results, cfg)

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    gen_path = cfg.output_dir / f"generations_{cfg.injection}.csv"

    summary = summarize(results)
    print(summary.to_string())
    metrics = {"summary": json.loads(summary.reset_index().to_json(orient="records")), "alpha": cfg.alpha, "layer": model.layer, "shots": shots}
    if cfg.eval_polysemous:
        add_sense_metrics(results, df, cfg)
        summary = summarize(results)
        print(summary.to_string())
        metrics["summary"] = json.loads(summary.reset_index().to_json(orient="records"))
    add_pos_summary(results, cfg, metrics)
    results.to_csv(gen_path, index=False)

    if "residual" in cfg.modes and cfg.repeng_labels:
        present = [l for l in cfg.repeng_labels if (df["label"].str.lower() == l.lower()).any()]
        rows = pd.DataFrame([find_concept(df, label=l) for l in present]).reset_index(drop=True)
        vectors = {"projector": model.projector.residual(model.embed(torch.tensor(rows["emb_idx"].to_numpy().astype(np.int64)))).float().cpu().numpy()}
        v_rows = raw_targets(model, cfg, rows)
        if v_rows is not None:
            vectors["target"] = v_rows.float().cpu().numpy()
        rep = repeng_comparison(model.llm, model.tokenizer, model.layer, present, vectors)
        if rep is not None:
            metrics["repeng"] = rep.to_dict(orient="records")

    with open(cfg.output_dir / f"metrics_{cfg.injection}.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)
    print(f"Saved generations to {gen_path}")


@torch.no_grad()
def run_generate(cfg: SteeringConfig) -> None:
    """Quick probe: inject one concept (optionally while the prompt names another word)."""
    df, concept_emb = load_concept_table(cfg)
    model = load_steered_lm(cfg, concept_emb)
    row = find_concept(df, label=cfg.label, concept_id=cfg.concept_id)
    print(f"Injecting {row['label']} ({row['concept_id']}): {row['gloss']}")
    if cfg.prompt_label:
        print(f"Prompt names: {cfg.prompt_label}")
    emb = model.embed(torch.tensor([int(row["emb_idx"])]))
    words = [cfg.prompt_label]

    print(f"\n[no injection] {generate(model, cfg, 'residual', words if cfg.prompt_label else [row['label']])[0]}")
    for mode in cfg.modes:
        if mode == "soft_token":
            print(f"[soft_token] {generate(model, cfg, mode, words, **injections(model, mode, emb))[0]}")
        else:
            for alpha in cfg.alphas:
                print(f"[residual a={alpha}] {generate(model, cfg, mode, words, alpha=alpha, **injections(model, mode, emb))[0]}")
