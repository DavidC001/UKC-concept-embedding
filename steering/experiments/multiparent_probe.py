"""A new concept with two parents: does the embedding alone blend them?

For each pair A:B a new entity x is fitted in the frozen KGE with both constraints (A, has_hyponym, x) and
(B, has_hyponym, x) (new_concept.AttHScorer.fit). It is decoded by a gated fusion checkpoint with no word, with the word
of A, the word of B, and both words. Controls: the single-parent children of A and of B, their midpoint, e_A and e_B.
Scored against the glosses of A and B (Qwen3-Embedding cosine); blend = min(cos_a, cos_b).
KGE diagnostics for every vector: tail rank of A and of B as its parent, and the label of the nearest entity.

python -m steering.experiments.multiparent_probe --checkpoint steering/outputs/graphs/noroot_atte128_1b/projector_soft_token.pt \
    --kge-checkpoint data/KGEmodels/lexnoroot_r128/AttE/model.pt \
    --entity-to-id data/KGEmodels/lexnoroot_r128/AttE/entity_to_id.pickle \
    --relation-to-id data/graph/UKC_lex_noroot/relation_to_id.pickle
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from steering.config import SteeringConfig
from steering.data import encode_words, find_concept, load_concept_table
from steering.evaluate import generate
from steering.experiments.new_concept import HYPONYM, load_scorer
from steering.model.projector import GatedFusionProjector
from steering.model.steered_lm import load_steered_lm

PAIRS = ["bread:shoe", "dog:car", "piano:boat", "apple:computer", "tree:fish", "cake:hat", "chair:horse",
         "house:boat", "bird:fish", "dog:cat", "oak:pine", "knife:spoon"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--kge-checkpoint", type=Path, required=True)
    p.add_argument("--entity-to-id", type=Path, required=True)
    p.add_argument("--relation-to-id", type=Path, required=True)
    p.add_argument("--pairs", nargs="+", default=PAIRS)
    p.add_argument("--fit-steps", type=int, default=500)
    p.add_argument("--eval-encoder", default="Qwen/Qwen3-Embedding-8B")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    cfg = SteeringConfig(concept_checkpoint=args.kge_checkpoint, entity_to_id=args.entity_to_id, checkpoint=args.checkpoint, device=args.device)
    cfg.injection = "soft_token"
    df, concept_emb = load_concept_table(cfg)
    kge = load_scorer(args.kge_checkpoint, pd.read_pickle(args.relation_to_id))
    e2i = pd.read_pickle(args.entity_to_id)
    i2label = dict(zip(df["emb_idx"].astype(int), df["label"]))
    hypo, hyper = kge.rid(HYPONYM), kge.rid(HYPONYM, inverse=True)

    rows, vecs, words = [], [], []
    for pair in args.pairs:
        wa, wb = pair.split(":")
        try:
            ca, cb = find_concept(df, label=wa), find_concept(df, label=wb)
        except KeyError as e:
            print(f"skipping {pair}: {e}")
            continue
        ia, ib = e2i[ca["concept_id"]], e2i[cb["concept_id"]]
        child_a = kge.query_to_entity(kge.entity[ia : ia + 1], hypo)[0]
        child_b = kge.query_to_entity(kge.entity[ib : ib + 1], hypo)[0]
        both = kge.fit([(HYPONYM, ia), (HYPONYM, ib)], steps=args.fit_steps)
        base = dict(pair=pair, a=wa, b=wb, gloss_a=ca["gloss"], gloss_b=cb["gloss"])
        vectors = {"both parents": both, "midpoint": (child_a + child_b) / 2, "child of A": child_a,
                   "child of B": child_b, "A itself": kge.entity[ia], "B itself": kge.entity[ib]}
        for name, vec in vectors.items():
            x = vec.view(1, -1)
            d = ((kge.entity - x) ** 2).sum(-1)
            d[[ia, ib]] = float("inf") if "itself" not in name else d[[ia, ib]]
            diag = dict(rank_a=kge.tail_rank(x, hyper, ia), rank_b=kge.tail_rank(x, hyper, ib),
                        nearest=i2label.get(int(d.argmin()), "?"))
            word_opts = [None, wa, wb, f"{wa} {wb}"] if name in ("both parents", "midpoint") else [None]
            for w in word_opts:
                rows.append({**base, "vector": name, "word": w or "none", **diag})
                vecs.append(vec)
                words.append(w)
        print(f"{pair}: A={ca['gloss'][:60]!r} B={cb['gloss'][:60]!r}")

    model = load_steered_lm(cfg, concept_emb)
    if not isinstance(model.projector, GatedFusionProjector):
        raise ValueError("multiparent_probe needs a gated fusion checkpoint")
    with torch.no_grad():
        emb = torch.stack([v.float() for v in vecs]).to(model.device)
        soft = torch.empty(len(rows), model.projector.num_soft_tokens, model.projector.d_model, device=model.device)
        has_word = [i for i, w in enumerate(words) if w is not None]
        no_word = [i for i, w in enumerate(words) if w is None]
        soft[no_word] = model.projector.soft_tokens(emb[no_word]).float()
        enc = encode_words(model.tokenizer, [words[i] for i in has_word], model.projector.max_word_tokens)
        w_emb = model.llm.get_input_embeddings()(enc["word_ids"].to(model.device))
        soft[has_word] = model.projector.soft_tokens(emb[has_word], w_emb, enc["word_mask"].to(model.device)).float()
        out = pd.DataFrame(rows).assign(generation=generate(model, cfg, "soft_token", [None] * len(rows), soft=soft))
    del model
    torch.cuda.empty_cache()

    from mapping.model.gloss_encoder import encode_glosses

    texts = out["generation"].tolist() + out["gloss_a"].tolist() + out["gloss_b"].tolist()
    v = encode_glosses(texts, args.eval_encoder, batch_size=64, device=args.device)
    v = v / np.linalg.norm(v, axis=1, keepdims=True).clip(1e-8)
    n = len(out)
    out["cos_a"], out["cos_b"] = (v[:n] * v[n : 2 * n]).sum(1), (v[:n] * v[2 * n :]).sum(1)
    out["blend"] = out[["cos_a", "cos_b"]].min(1)

    path = args.checkpoint.parent / "multiparent_probe.csv"
    out.to_csv(path, index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 100)
    for pair, g in out.groupby("pair", sort=False):
        print(f"\n=== {pair}")
        print(g[["vector", "word", "rank_a", "rank_b", "nearest", "cos_a", "cos_b", "generation"]].round(2).to_string(index=False))
    out["word_role"] = ["none" if w == "none" else "A" if w == a else "B" if w == b else "A B" for w, a, b in zip(out["word"], out["a"], out["b"])]
    print("\nMedian over pairs:")
    print(out.groupby(["vector", "word_role"], sort=False)[["rank_a", "rank_b", "cos_a", "cos_b", "blend"]].median().round(3).to_string())
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
