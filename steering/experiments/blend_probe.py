"""Blending probes for the gated fusion projector: what weird concepts can the word + KGE inputs produce?

blend   For WORD:CONCEPT pairs (A:B), a gradual path with word A always given to the fusion module:
          stage 1  KGE = e_A, gate scale 0 -> 1      (word only, then A's own vector fades in)
          stage 2  KGE = (1 - t) e_A + t e_B, t 0 -> 1 (the vector slides from A through (A+B)/2 to B)
          stage 3  KGE = e_B, gate scale 1 -> 2      (the word fades out: B's vector only)
        gate scale: 0 = word only, 1 = learned gates, 2 = KGE only (GatedFusionProjector.soft_tokens(gate_scale=...)).

part    For CONCEPT:PART pairs (e.g. dog:tire), refit the concept in the frozen KGE: x minimises the mean distance
        loss of all the concept's real triples + lam * the loss of the new triple (x, has_part, PART), starting from
        e_CONCEPT. lam sweeps 0 .. 8. KGE diagnostics per lam: rank of PART among has_part tails of x, nearest-entity
        rank of the original concept to x. Decoded with the word (learned gates) and KGE only.

python -m steering.experiments.blend_probe --checkpoint steering/outputs/gated_atte256_k4_20261104/projector_soft_token.pt \
    --kge-checkpoint data/KGEmodels/rank256/AttE/model.pt --entity-to-id data/KGEmodels/legacy/RotE/entity_to_id.pickle
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from steering.config import SteeringConfig, project_root
from steering.data import encode_words, find_concept, load_concept_table, split_concepts
from steering.evaluate import generate
from steering.experiments.new_concept import HAS_PART, load_scorer
from steering.model.projector import GatedFusionProjector
from steering.model.steered_lm import load_steered_lm

BLEND_PAIRS = ["car:dog", "dog:car", "piano:boat", "bread:shoe", "tree:fish", "apple:computer", "house:bird", "guitar:snake"]
PART_PAIRS = ["dog:tire", "dog:wing", "cat:engine", "fish:wheel", "car:tail", "house:fin", "tree:keyboard", "horse:propeller"]
LAMBDAS = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0]


def blend_path() -> list[tuple[str, float, float]]:
    """(stage, t, gate_scale) steps of the blend path."""
    steps = [("1_add_vector", 0.0, s) for s in (0.0, 0.25, 0.5, 0.75, 1.0)]
    steps += [("2_slide", round(t, 2), 1.0) for t in np.arange(0.1, 1.01, 0.1)]
    steps += [("3_drop_word", 1.0, s) for s in (1.25, 1.5, 1.75, 2.0)]
    return steps


def find_part(df: pd.DataFrame, label: str, part_ids: set[str]) -> pd.Series:
    """Prefer a sense that is the part in some has_part triple (tire the wheel covering, not to tire)."""
    hits = df[df["label"].str.lower() == label.lower()]
    parts = hits[hits["concept_id"].isin(part_ids)]
    return find_concept(parts if len(parts) else df, label=label)


def fit_with_part(kge, x0: torch.Tensor, triples: list[tuple[str, int, bool]], part: int, lam: float, steps: int, lr: float) -> torch.Tensor:
    """triples: (relation, other entity, x_is_head). Minimise mean loss over the real triples + lam * loss(x has_part part)."""
    def loss_of(x: torch.Tensor, relation: str, o: int, x_is_head: bool) -> torch.Tensor:
        e_o = kge.entity[o : o + 1]
        if x_is_head:
            return kge.sqdist(x, kge.rid(relation), e_o).sum() + kge.sqdist(e_o, kge.rid(relation, inverse=True), x).sum()
        return kge.sqdist(e_o, kge.rid(relation), x).sum() + kge.sqdist(x, kge.rid(relation, inverse=True), e_o).sum()

    x = x0.clone().view(1, -1).requires_grad_(True)
    opt = torch.optim.Adam([x], lr=lr)
    for _ in range(steps):
        loss = sum(loss_of(x, r, o, h) for r, o, h in triples) / max(len(triples), 1)
        if lam > 0:
            loss = loss + lam * loss_of(x, HAS_PART, part, True)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return x.detach()[0]


@torch.no_grad()
def soft_for(model, vecs: torch.Tensor, words: list[str], gates: list[float]) -> torch.Tensor:
    enc = encode_words(model.tokenizer, words, model.projector.max_word_tokens)
    w_emb = model.llm.get_input_embeddings()(enc["word_ids"].to(model.device))
    w_mask = enc["word_mask"].to(model.device)
    out = [
        model.projector.soft_tokens(vecs[i : i + 1].to(model.device).float(), w_emb[i : i + 1], w_mask[i : i + 1], gate_scale=g)
        for i, g in enumerate(gates)
    ]
    return torch.cat(out)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--kge-checkpoint", type=Path, required=True)
    p.add_argument("--entity-to-id", type=Path, required=True)
    p.add_argument("--relation-to-id", type=Path, default=project_root / "data/KGEmodels/legacy/RotE/relation_to_id.pickle")
    p.add_argument("--blend-pairs", nargs="*", default=BLEND_PAIRS)
    p.add_argument("--part-pairs", nargs="*", default=PART_PAIRS)
    p.add_argument("--random-parts", type=int, default=6, help="extra CONCEPT:PART pairs drawn at random (test nouns x parts)")
    p.add_argument("--fit-steps", type=int, default=300)
    p.add_argument("--eval-encoder", default="Qwen/Qwen3-Embedding-8B")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    rng = np.random.default_rng(args.seed)

    cfg = SteeringConfig(concept_checkpoint=args.kge_checkpoint, entity_to_id=args.entity_to_id, checkpoint=args.checkpoint, device=args.device)
    cfg.injection = "soft_token"
    df, concept_emb = load_concept_table(cfg)
    model = load_steered_lm(cfg, concept_emb)
    if not isinstance(model.projector, GatedFusionProjector):
        raise ValueError("blend_probe needs a gated fusion checkpoint (--fusion-type gated)")
    out_dir = args.checkpoint.parent
    emb_table = torch.from_numpy(np.asarray(concept_emb, dtype=np.float64))

    # ---- blend path ------------------------------------------------------------------------------------------------
    rows, vecs, words, gates = [], [], [], []
    for pair in args.blend_pairs:
        wa, wb = pair.split(":")
        try:
            a, b = find_concept(df, label=wa), find_concept(df, label=wb)
        except KeyError as e:
            print(f"skipping {pair}: {e}")
            continue
        e_a, e_b = emb_table[int(a["emb_idx"])], emb_table[int(b["emb_idx"])]
        for stage, t, g in blend_path():
            rows.append(dict(exp="blend", pair=pair, word=wa, stage=stage, t=t, gate_scale=g, gloss_a=a["gloss"], gloss_b=b["gloss"]))
            vecs.append((1 - t) * e_a + t * e_b)
            words.append(wa)
            gates.append(g)

    # ---- part refit -----------------------------------------------------------------------------------------------
    rel = pd.read_csv(cfg.concept_relations_csv, usecols=["relation_type", "src_con_id", "trg_con_id"]).astype(str)
    relation_to_id = pd.read_pickle(args.relation_to_id)
    rel = rel[rel["relation_type"].isin(relation_to_id.keys())]
    part_ids = set(rel.loc[rel["relation_type"] == HAS_PART, "trg_con_id"])
    e2i = pd.read_pickle(args.entity_to_id)
    kge = load_scorer(args.kge_checkpoint, relation_to_id)

    pairs = list(args.part_pairs)
    test = split_concepts(df, cfg)["test"]
    nouns = test[test["concept_id"].isin(set(rel.loc[rel["relation_type"] == "20", "trg_con_id"])) & ~test["label"].str.contains(" ")]
    part_rows = df[df["concept_id"].isin(part_ids) & ~df["label"].str.contains(" ")]
    for _ in range(args.random_parts):
        pairs.append(f"{nouns.sample(1, random_state=int(rng.integers(1e9)))['label'].iloc[0]}:{part_rows.sample(1, random_state=int(rng.integers(1e9)))['label'].iloc[0]}")

    for pair in pairs:
        wc, wp = pair.split(":")
        try:
            c, part = find_concept(df, label=wc), find_part(df, wp, part_ids)
        except KeyError as e:
            print(f"skipping {pair}: {e}")
            continue
        ci, pi = e2i[c["concept_id"]], e2i[part["concept_id"]]
        triples = [(r, e2i[o], True) for r, o in rel.loc[rel["src_con_id"] == c["concept_id"], ["relation_type", "trg_con_id"]].itertuples(index=False) if o in e2i]
        triples += [(r, e2i[s], False) for r, s in rel.loc[rel["trg_con_id"] == c["concept_id"], ["relation_type", "src_con_id"]].itertuples(index=False) if s in e2i]
        x0 = kge.entity[ci]
        print(f"{pair}: {c['label']} ({len(triples)} triples) + has_part {part['label']}: {part['gloss'][:70]}")
        for lam in LAMBDAS:
            x = fit_with_part(kge, x0, triples, pi, lam, args.fit_steps, 1e-2)
            info = dict(
                exp="part", pair=pair, word=wc, lam=lam, gloss_a=c["gloss"], gloss_b=part["gloss"],
                part_rank=kge.tail_rank(x.view(1, -1), kge.rid(HAS_PART), pi), self_rank=kge.nearest_rank(x, ci),
                moved=float((x - x0).norm() / x0.norm()),
            )
            for cond, g in (("word+kge", 1.0), ("kge_only", 2.0)):
                rows.append({**info, "cond": cond, "gate_scale": g})
                vecs.append(x.float())
                words.append(wc)
                gates.append(g)
            if lam == 0:
                info0 = {**info, "lam": -1.0, "part_rank": kge.tail_rank(x0.view(1, -1), kge.rid(HAS_PART), pi), "self_rank": 1, "moved": 0.0}
                for cond, g in (("word+kge", 1.0), ("kge_only", 2.0)):
                    rows.append({**info0, "cond": cond, "gate_scale": g})  # lam = -1: the original embedding
                    vecs.append(x0.float())
                    words.append(wc)
                    gates.append(g)

    soft = soft_for(model, torch.stack([v.float() for v in vecs]), words, gates)
    out = pd.DataFrame(rows).assign(generation=generate(model, cfg, "soft_token", [None] * len(rows), soft=soft))
    del model
    torch.cuda.empty_cache()
    if args.eval_encoder.lower() != "none":
        from mapping.model.gloss_encoder import encode_glosses

        texts = out["generation"].tolist() + out["gloss_a"].tolist() + out["gloss_b"].tolist()
        v = encode_glosses(texts, args.eval_encoder, batch_size=64, device=args.device)
        v = v / np.linalg.norm(v, axis=1, keepdims=True).clip(1e-8)
        n = len(out)
        out["cos_a"], out["cos_b"] = (v[:n] * v[n : 2 * n]).sum(1), (v[:n] * v[2 * n :]).sum(1)
    out["mentions_b"] = [w.split(":")[1].lower() in g.lower() for w, g in zip(out["pair"], out["generation"])]

    out.to_csv(out_dir / "blend_probe.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 100)
    score = ["cos_a", "cos_b"] if "cos_a" in out else []
    for pair, g in out[out["exp"] == "blend"].groupby("pair", sort=False):
        print(f"\n=== BLEND word {g['word'].iloc[0]!r}, vector {pair.split(':')[0]} -> {pair.split(':')[1]}")
        print(g[["stage", "t", "gate_scale"] + score + ["generation"]].round(2).to_string(index=False))
    for pair, g in out[out["exp"] == "part"].groupby("pair", sort=False):
        print(f"\n=== PART {pair} (lam -1 = original embedding; part_rank = rank of the part among has_part tails)")
        print(g[["lam", "cond", "part_rank", "self_rank", "moved"] + score + ["mentions_b", "generation"]].round(2).to_string(index=False))
    part = out[out["exp"] == "part"]
    print("\nPART summary by lam:")
    print(part.groupby(["cond", "lam"])[["part_rank", "self_rank", "moved"] + score + ["mentions_b"]].median(numeric_only=True).round(3).to_string())
    print(f"\nSaved {out_dir / 'blend_probe.csv'}")


if __name__ == "__main__":
    main()
