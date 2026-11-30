"""Hierarchy-aware interpolation: move the KGE input from concept A to concept B along the UKC instead of a straight line.

Four routes through the (Euclidean) KGE space, all decoded from the embedding only (no word):
  straight   e_A -> e_B, a straight line (reference)
  via_lca    e_A -> e_LCA -> e_B, two straight segments through the lowest common ancestor
  path       through every concept on the is-a path A -> ... -> LCA -> ... -> B (up through hypernyms, then down),
             piecewise linear between neighbours
  triples    at fraction t, x is refit in the frozen KGE to satisfy A's real triples with weight 1 - t and B's with
             weight t (starting from the straight-line point): a concept that is partly A and partly B in relation space
Every route is sampled at the same number of points, evenly by arc length (n = 2 * hops + 1, so on `path` the samples
fall on the nodes and the edge midpoints). Each output is scored against A's gloss, B's gloss and the glosses of the
path concepts: `follows` = the best-matching path concept is within one hop of where the sample is on the path.

python -m steering.experiments.path_probe --checkpoint <projector .pt> --kge-checkpoint ... --entity-to-id ...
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
from steering.experiments.new_concept import load_hierarchy, load_scorer
from steering.model.projector import GatedFusionProjector
from steering.model.steered_lm import load_steered_lm

PAIRS = [
    "dog:car", "piano:boat", "tree:fish", "apple:computer", "guitar:snake", "bread:shoe",  # far apart
    "dog:wolf", "dog:cat", "car:bicycle", "violin:trumpet", "oak:pine", "hammer:saw",  # close
]


def hypernym_path(parents: dict, a: str, b: str) -> tuple[list[str], str]:
    """A up to the lowest common ancestor and down to B, following is-a edges only (the LCA minimises the total hops)."""
    def up(x: str) -> dict[str, tuple[int, str | None]]:
        seen, frontier = {x: (0, None)}, [x]
        while frontier:
            nxt = []
            for c in frontier:
                for par in parents.get(c, []):
                    if par not in seen:
                        seen[par] = (seen[c][0] + 1, c)
                        nxt.append(par)
            frontier = nxt
        return seen

    ua, ub = up(a), up(b)
    common = set(ua) & set(ub)
    if not common:
        raise KeyError(f"no common ancestor for {a} and {b}")
    lca = min(common, key=lambda c: (ua[c][0] + ub[c][0], ua[c][0]))

    def chain(seen: dict, top: str) -> list[str]:  # top -> ... -> start
        out = [top]
        while seen[out[-1]][1] is not None:
            out.append(seen[out[-1]][1])
        return out

    return chain(ua, lca)[::-1] + chain(ub, lca)[1:], lca


def concept_triples(rel: pd.DataFrame, cid: str, e2i: dict) -> list[tuple[str, int, bool]]:
    """(relation, other entity index, concept is head) for every triple of the concept."""
    out = [(r, e2i[o], True) for r, o in rel.loc[rel["src_con_id"] == cid, ["relation_type", "trg_con_id"]].itertuples(index=False) if o in e2i]
    return out + [(r, e2i[s], False) for r, s in rel.loc[rel["trg_con_id"] == cid, ["relation_type", "src_con_id"]].itertuples(index=False) if s in e2i]


@torch.enable_grad()
def fit_mix(kge, x0: np.ndarray, ta: list, tb: list, wb: np.ndarray, steps: int = 300, lr: float = 1e-2) -> np.ndarray:
    """Rows of x (n, d) fitted jointly: row k minimises (1 - wb[k]) * mean loss of A's triples + wb[k] * mean loss of
    B's triples, with x in place of A / B. x0 (n, d) is the starting point of every row."""
    def loss_rows(x, triples):  # (n,)
        tot = torch.zeros(x.shape[0], dtype=x.dtype)
        for relation, o, x_is_head in triples:
            e_o = kge.entity[o : o + 1].expand(x.shape[0], -1)
            if x_is_head:
                tot = tot + kge.sqdist(x, kge.rid(relation), e_o) + kge.sqdist(e_o, kge.rid(relation, inverse=True), x)
            else:
                tot = tot + kge.sqdist(e_o, kge.rid(relation), x) + kge.sqdist(x, kge.rid(relation, inverse=True), e_o)
        return tot / max(len(triples), 1)

    w = torch.tensor(wb, dtype=torch.float64)
    x = torch.tensor(x0, dtype=torch.float64).requires_grad_(True)
    opt = torch.optim.Adam([x], lr=lr)
    for _ in range(steps):
        loss = ((1 - w) * loss_rows(x, ta) + w * loss_rows(x, tb)).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return x.detach().numpy()


def polyline(points: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """n points evenly spaced by arc length along the polyline through `points` (m, d); also the fractional node
    position of each sample (0 .. m-1)."""
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    out, pos = [], []
    for s in np.linspace(0, cum[-1], n):
        i = min(int(np.searchsorted(cum, s, side="right")) - 1, len(seg) - 1)
        f = (s - cum[i]) / seg[i] if seg[i] > 0 else 0.0
        out.append(points[i] + f * (points[i + 1] - points[i]))
        pos.append(i + f)
    return np.stack(out), np.array(pos)


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--kge-checkpoint", type=Path, required=True)
    p.add_argument("--entity-to-id", type=Path, required=True)
    p.add_argument("--pairs", nargs="+", default=PAIRS)
    p.add_argument("--relation-to-id", type=Path, default=Path("data/KGEmodels/legacy/RotE/relation_to_id.pickle"))
    p.add_argument("--min-steps", type=int, default=11)
    p.add_argument("--fit-steps", type=int, default=300)
    p.add_argument("--word", choices=["none", "a", "b"], default="none",
                   help="gated checkpoints: feed the word of A (or B) throughout, with the learned gates, while the KGE input walks")
    p.add_argument("--routes", nargs="+", default=["straight", "via_lca", "path", "triples"])
    p.add_argument("--eval-encoder", default="Qwen/Qwen3-Embedding-8B")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output", type=Path, default=None)
    args = p.parse_args()

    cfg = SteeringConfig(concept_checkpoint=args.kge_checkpoint, entity_to_id=args.entity_to_id, checkpoint=args.checkpoint, device=args.device)
    cfg.injection = "soft_token"
    df, concept_emb = load_concept_table(cfg)
    model = load_steered_lm(cfg, concept_emb)
    table = np.asarray(concept_emb, dtype=np.float64)
    e2i = pd.read_pickle(args.entity_to_id)
    _, parents, _, _ = load_hierarchy(cfg.concept_relations_csv)
    relation_to_id = pd.read_pickle(args.relation_to_id)
    rel = pd.read_csv(cfg.concept_relations_csv, usecols=["relation_type", "src_con_id", "trg_con_id"]).astype(str)
    rel = rel[rel["relation_type"].isin(relation_to_id.keys())]
    kge = load_scorer(args.kge_checkpoint, relation_to_id)
    by_id = df.set_index("concept_id")
    label = lambda c: by_id["label"].get(c, c)
    gloss = lambda c: by_id["gloss"].get(c, "")

    rows, vecs = [], []
    for pair in args.pairs:
        wa, wb = pair.split(":")
        try:
            a, b = find_concept(df, label=wa)["concept_id"], find_concept(df, label=wb)["concept_id"]
            path, lca = hypernym_path(parents, a, b)
        except KeyError as e:
            print(f"skipping {pair}: {e}")
            continue
        path = [c for c in path if c in e2i]
        print(f"{pair}: {' > '.join(label(c) for c in path)}  (LCA {label(lca)}, {len(path) - 1} hops)")
        n = max(2 * (len(path) - 1) + 1, args.min_steps)
        routes = {
            "straight": np.stack([table[e2i[a]], table[e2i[b]]]),
            "via_lca": np.stack([table[e2i[c]] for c in dict.fromkeys([a, lca, b])]),
            "path": np.stack([table[e2i[c]] for c in path]),
        }
        straight_pts, _ = polyline(routes["straight"], n)
        ta, tb = concept_triples(rel, a, e2i), concept_triples(rel, b, e2i)
        routes = {k: v for k, v in routes.items() if k in args.routes}
        if "triples" in args.routes:
            routes["triples"] = fit_mix(kge, straight_pts, ta, tb, np.linspace(0, 1, n), args.fit_steps)
        for route, pts in routes.items():
            samples = pts if route == "triples" else polyline(pts, n)[0]
            _, pos = polyline(np.stack([table[e2i[c]] for c in path]), n)  # where the sample "should" be on the path
            for k, (x, q) in enumerate(zip(samples, pos)):
                at = path[int(round(q))]
                rows.append(dict(pair=pair, word=(wa if args.word == "a" else wb if args.word == "b" else ""), route=route, step=k, t=k / (n - 1), at=at, at_label=label(at), lca=label(lca),
                                 hops=len(path) - 1, path_ids="|".join(path), gloss_a=gloss(a), gloss_b=gloss(b)))
                vecs.append(x)

    emb = torch.tensor(np.stack(vecs), dtype=torch.float32, device=model.device)
    if args.word == "none":
        soft = model.projector.soft_tokens(emb)  # no word given: a gated model uses its KGE path only
    else:
        if not isinstance(model.projector, GatedFusionProjector):
            raise ValueError("--word needs a gated checkpoint")
        enc = encode_words(model.tokenizer, [r["word"] for r in rows], model.projector.max_word_tokens)
        w_emb = model.llm.get_input_embeddings()(enc["word_ids"].to(model.device))
        soft = model.projector.soft_tokens(emb, w_emb, enc["word_mask"].to(model.device))  # learned gates
        print(f"mean KGE gate with the word: {float(model.projector.last_gate.mean()):.3f}")
    out = pd.DataFrame(rows).assign(generation=generate(model, cfg, "soft_token", [None] * len(rows), soft=soft))
    del model
    torch.cuda.empty_cache()

    if args.eval_encoder.lower() != "none":
        from mapping.model.gloss_encoder import encode_glosses

        node_ids = sorted({c for ids in out["path_ids"] for c in ids.split("|")})
        node_gloss = [gloss(c) or label(c) for c in node_ids]
        texts = out["generation"].tolist() + out["gloss_a"].tolist() + out["gloss_b"].tolist() + node_gloss
        v = encode_glosses(texts, args.eval_encoder, batch_size=64, device=args.device)
        v = v / np.linalg.norm(v, axis=1, keepdims=True).clip(1e-8)
        n = len(out)
        g, va, vb, vn = v[:n], v[n : 2 * n], v[2 * n : 3 * n], v[3 * n :]
        node_row = {c: i for i, c in enumerate(node_ids)}
        out["cos_a"], out["cos_b"] = (g * va).sum(1), (g * vb).sum(1)
        best, cos_at, follows = [], [], []
        for i, r in enumerate(out.itertuples()):
            ids = r.path_ids.split("|")
            sims = vn[[node_row[c] for c in ids]] @ g[i]
            j = int(sims.argmax())
            best.append(label(ids[j]))
            cos_at.append(float(sims[ids.index(r.at)]))
            follows.append(abs(j - ids.index(r.at)) <= 1)
        out["best_node"], out["cos_at"], out["follows"] = best, cos_at, follows
        out["b_minus_a"] = out["cos_b"] - out["cos_a"]

    path_out = args.output or args.checkpoint.parent / ("path_probe.csv" if args.word == "none" else f"path_probe_word_{args.word}.csv")
    out.to_csv(path_out, index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 95)
    score = ["cos_a", "cos_b", "cos_at", "best_node"] if "cos_a" in out else []
    for (pair, route), g in out.groupby(["pair", "route"], sort=False):
        print(f"\n=== {pair} [{route}]  LCA {g['lca'].iloc[0]}, {g['hops'].iloc[0]} hops")
        print(g[["t", "at_label"] + score + ["generation"]].round(2).to_string(index=False))
    if "cos_a" in out:
        jumps = out.groupby(["pair", "route"])["b_minus_a"].apply(lambda s: s.diff().abs().max()).rename("max_jump")
        summary = out.groupby(["pair", "route"]).agg(follows=("follows", "mean"), cos_at=("cos_at", "mean"),
                                                     distinct=("generation", "nunique"), steps=("step", "size")).join(jumps)
        print("\nPer pair (follows: output matches the path concept within one hop; max_jump: largest step in cos_b - cos_a):")
        print(summary.round(3).to_string())
        print("\nMean over pairs:")
        print(summary.groupby("route").mean().round(3).to_string())
    print(f"\nSaved {path_out}")


if __name__ == "__main__":
    main()
