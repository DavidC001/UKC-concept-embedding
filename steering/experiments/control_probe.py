"""Control probe for the gated fusion projector: can we still decide what a word means through the KGE input?

For each pair WORD:CONCEPT (e.g. dog:car) two dials are swept, always with WORD as the word input:
  kge_mix    the KGE input slides from e(WORD) to e(CONCEPT): (1 - t) e_A + t e_B, learned gates
  gate       the KGE input is e(CONCEPT); the learned gates are scaled from 0 (word only) through 1 (as trained)
             to 2 (KGE only), see GatedFusionProjector.soft_tokens(gate_scale=...)
Each generation is scored by cosine with the gloss of WORD (A) and of CONCEPT (B).

python -m steering.experiments.control_probe --checkpoint steering/outputs/gated_atte256_k4_20261104/projector_soft_token.pt \
    --kge-checkpoint data/KGEmodels/rank256/AttE/model.pt --entity-to-id data/KGEmodels/legacy/RotE/entity_to_id.pickle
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
from steering.model.projector import GatedFusionProjector
from steering.model.steered_lm import load_steered_lm

PAIRS = ["dog:car", "car:dog", "animal:vehicle", "piano:boat", "apple:hammer", "tree:fish", "bread:shoe", "doctor:river"]
STEPS = [0.0, 0.25, 0.5, 0.75, 1.0]
GATES = [0.0, 0.5, 1.0, 1.5, 2.0]


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--kge-checkpoint", type=Path, required=True)
    p.add_argument("--entity-to-id", type=Path, required=True)
    p.add_argument("--pairs", nargs="+", default=PAIRS)
    p.add_argument("--eval-encoder", default="Qwen/Qwen3-Embedding-8B")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output", type=Path, default=None)
    args = p.parse_args()

    cfg = SteeringConfig(concept_checkpoint=args.kge_checkpoint, entity_to_id=args.entity_to_id, checkpoint=args.checkpoint, device=args.device)
    cfg.injection = "soft_token"
    df, concept_emb = load_concept_table(cfg)
    model = load_steered_lm(cfg, concept_emb)
    if not isinstance(model.projector, GatedFusionProjector):
        raise ValueError("control_probe needs a gated fusion checkpoint (--fusion-type gated)")

    rows = []
    for pair in args.pairs:
        word, concept = pair.split(":")
        try:
            a, b = find_concept(df, label=word), find_concept(df, label=concept)
        except KeyError as e:
            print(f"skipping {pair}: {e}")
            continue
        e_a = model.embed(torch.tensor([int(a["emb_idx"])]))
        e_b = model.embed(torch.tensor([int(b["emb_idx"])]))
        words = encode_words(model.tokenizer, [word], cfg.max_word_tokens)
        w_emb = model.llm.get_input_embeddings()(words["word_ids"].to(model.device))
        w_mask = words["word_mask"].to(model.device)
        base = dict(pair=pair, word=word, concept=concept, gloss_a=a["gloss"], gloss_b=b["gloss"])
        for t in STEPS:
            soft = model.projector.soft_tokens((1 - t) * e_a + t * e_b, w_emb, w_mask)
            rows.append({**base, "dial": "kge_mix", "value": t, "gate_kge": float(model.projector.last_gate.mean()), "soft": soft})
        for s in GATES:
            soft = model.projector.soft_tokens(e_b, w_emb, w_mask, gate_scale=s)
            rows.append({**base, "dial": "gate", "value": s, "gate_kge": float(model.projector.last_gate.mean()), "soft": soft})

    soft = torch.cat([r.pop("soft") for r in rows])
    gens = generate(model, cfg, "soft_token", [None] * len(rows), soft=soft)
    out = pd.DataFrame(rows).assign(generation=gens)
    del model
    torch.cuda.empty_cache()

    if args.eval_encoder.lower() != "none":
        from mapping.model.gloss_encoder import encode_glosses

        texts = out["generation"].tolist() + out["gloss_a"].tolist() + out["gloss_b"].tolist()
        v = encode_glosses(texts, args.eval_encoder, batch_size=64, device=args.device)
        v = v / np.linalg.norm(v, axis=1, keepdims=True).clip(1e-8)
        n = len(out)
        out["cos_a"] = (v[:n] * v[n : 2 * n]).sum(1)
        out["cos_b"] = (v[:n] * v[2 * n :]).sum(1)

    path = args.output or args.checkpoint.parent / "control_probe.csv"
    out.to_csv(path, index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 110)
    for pair, g in out.groupby("pair", sort=False):
        print(f"\n=== word {g['word'].iloc[0]!r} + KGE {g['concept'].iloc[0]!r}\n  A: {g['gloss_a'].iloc[0][:100]}\n  B: {g['gloss_b'].iloc[0][:100]}")
        cols = ["dial", "value", "gate_kge"] + (["cos_a", "cos_b"] if "cos_a" in out else []) + ["generation"]
        print(g[cols].round(3).to_string(index=False))
    if "cos_a" in out:
        print("\nMean over pairs (cos_b - cos_a: > 0 = closer to the KGE concept):")
        print(out.assign(b_minus_a=out["cos_b"] - out["cos_a"]).groupby(["dial", "value"])[["gate_kge", "cos_a", "cos_b", "b_minus_a"]].mean().round(3).to_string())
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
