"""Synthetic concepts + a foreign word: what does the gated model write for a new child of P given the word W?

For each pair P:W, a new child of P is built in the frozen KGE by applying the learned has_hyponym transformation to P
(x = Q(e_P, has_hyponym), the optimum of the single constraint (P, has_hyponym, x); see new_concept.py), and a
grandchild by applying it twice. Each vector is decoded by a gated fusion checkpoint with the learned gates and:
  no word, the word of P, the word W
plus the controls e_P + word W (the real parent with the foreign word) and e_W + word W.
Scored against the glosses of P and W (Qwen3-Embedding cosine).

python -m steering.experiments.synthetic_probe --checkpoint steering/outputs/gated_atte256_k4_20261104/projector_soft_token.pt \
    --kge-checkpoint data/KGEmodels/rank256/AttE/model.pt --entity-to-id data/KGEmodels/legacy/RotE/entity_to_id.pickle
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from steering.config import SteeringConfig, project_root
from steering.data import encode_words, find_concept, load_concept_table
from steering.evaluate import generate
from steering.experiments.new_concept import HYPONYM, load_scorer
from steering.model.projector import GatedFusionProjector
from steering.model.steered_lm import load_steered_lm

PAIRS = ["bread:shoe", "shoe:bread", "dog:car", "car:dog", "piano:boat", "apple:computer", "tree:fish", "fish:tree",
         "dog:cat", "oak:pine", "chair:horse", "cake:hat"]


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--kge-checkpoint", type=Path, required=True)
    p.add_argument("--entity-to-id", type=Path, required=True)
    p.add_argument("--relation-to-id", type=Path, default=project_root / "data/KGEmodels/legacy/RotE/relation_to_id.pickle")
    p.add_argument("--pairs", nargs="+", default=PAIRS)
    p.add_argument("--eval-encoder", default="Qwen/Qwen3-Embedding-8B")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    cfg = SteeringConfig(concept_checkpoint=args.kge_checkpoint, entity_to_id=args.entity_to_id, checkpoint=args.checkpoint, device=args.device)
    cfg.injection = "soft_token"
    df, concept_emb = load_concept_table(cfg)
    model = load_steered_lm(cfg, concept_emb)
    if not isinstance(model.projector, GatedFusionProjector):
        raise ValueError("synthetic_probe needs a gated fusion checkpoint")
    kge = load_scorer(args.kge_checkpoint, pd.read_pickle(args.relation_to_id))
    e2i = pd.read_pickle(args.entity_to_id)
    hypo = kge.rid(HYPONYM)
    child_of = lambda v: kge.query_to_entity(v.view(1, -1), hypo)[0]

    rows, vecs, words = [], [], []
    for pair in args.pairs:
        wp, ww = pair.split(":")
        try:
            pc, wc = find_concept(df, label=wp), find_concept(df, label=ww)
        except KeyError as e:
            print(f"skipping {pair}: {e}")
            continue
        e_p, e_w = kge.entity[e2i[pc["concept_id"]]], kge.entity[e2i[wc["concept_id"]]]
        child = child_of(e_p)
        grandchild = child_of(child)
        base = dict(pair=pair, parent=wp, foreign=ww, gloss_p=pc["gloss"], gloss_w=wc["gloss"])
        for vec_name, vec in (("child", child), ("grandchild", grandchild)):
            for word_name, word in (("none", None), ("parent", wp), ("foreign", ww)):
                rows.append({**base, "vector": vec_name, "word": word_name})
                vecs.append(vec)
                words.append(word)
        for vec_name, vec in (("P itself", e_p), ("W itself", e_w)):
            rows.append({**base, "vector": vec_name, "word": "foreign"})
            vecs.append(vec)
            words.append(ww)

    emb = torch.stack([v.float() for v in vecs]).to(model.device)
    soft = torch.empty(len(rows), model.projector.num_soft_tokens, model.projector.d_model, device=model.device)
    has_word = [i for i, w in enumerate(words) if w is not None]
    no_word = [i for i, w in enumerate(words) if w is None]
    if no_word:
        soft[no_word] = model.projector.soft_tokens(emb[no_word]).float()
    if has_word:
        enc = encode_words(model.tokenizer, [words[i] for i in has_word], model.projector.max_word_tokens)
        w_emb = model.llm.get_input_embeddings()(enc["word_ids"].to(model.device))
        soft[has_word] = model.projector.soft_tokens(emb[has_word], w_emb, enc["word_mask"].to(model.device)).float()
    out = pd.DataFrame(rows).assign(generation=generate(model, cfg, "soft_token", [None] * len(rows), soft=soft))
    del model
    torch.cuda.empty_cache()

    if args.eval_encoder.lower() != "none":
        from mapping.model.gloss_encoder import encode_glosses

        texts = out["generation"].tolist() + out["gloss_p"].tolist() + out["gloss_w"].tolist()
        v = encode_glosses(texts, args.eval_encoder, batch_size=64, device=args.device)
        v = v / np.linalg.norm(v, axis=1, keepdims=True).clip(1e-8)
        n = len(out)
        out["cos_p"], out["cos_w"] = (v[:n] * v[n : 2 * n]).sum(1), (v[:n] * v[2 * n :]).sum(1)

    path = args.checkpoint.parent / "synthetic_probe.csv"
    out.to_csv(path, index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 110)
    score = ["cos_p", "cos_w"] if "cos_p" in out else []
    for pair, g in out.groupby("pair", sort=False):
        print(f"\n=== {pair}: new child of {g['parent'].iloc[0]!r}, foreign word {g['foreign'].iloc[0]!r}")
        print(g[["vector", "word"] + score + ["generation"]].round(2).to_string(index=False))
    if score:
        print("\nMean over pairs:")
        print(out.groupby(["vector", "word"], sort=False)[score].mean().round(3).to_string())
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
