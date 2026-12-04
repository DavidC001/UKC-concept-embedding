#!/usr/bin/env python3
"""Path cost from the predicted sense to the gold sense of every WSD test instance.

The "weighted" and "all" (fewest hops) paths of mapping/geodesic.py, walked from the prediction towards the
gold; with several gold senses the cheapest one counts. The question is not accuracy but *how wrong* the
errors are: on the instances a run gets wrong, is its pick closer to the gold than another wrong candidate?

Baseline per instance: the mean cost over the wrong candidates of the lemma (what a uniformly random wrong
pick costs). Only multi-candidate instances whose gold and candidates are all in the graph are used.

Prediction files: <pipeline>/<model>/wsd*/<variant>/<stamp>/run_*/test_predictions{_best,_kge_only,_extras_only}.txt
(UKC concept ids; a plain test_predictions.txt is the last epoch, used, labelled [last epoch], only without _best) plus EWISER key files given with --ewiser name=path (WN 3.0 offsets).
Usage: python WSD/evaluation/path_cost.py <rel_csv> <test tsv> <filtered_gold dir> <pipeline dir> [...]
       [--ewiser name=path ...]   (env OUT)
"""
from __future__ import annotations

import ast
import csv
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mapping.geodesic import PATHS, RelationGraph  # noqa: E402

csv.field_size_limit(10 ** 9)


def read_gold(path):
    return {t[0]: set(t[1:]) for t in (l.split() for l in open(path)) if t}


def read_pred(path):
    return {t[0]: t[1] for t in (l.split() for l in open(path)) if len(t) > 1}


def ewiser_pred(path):
    sys.path.insert(0, str(ROOT))
    from data_build.wsd_utils.wn_map import load
    wn30_to_uk, _ = load()
    from WSD.data.concepts import load_uk_id_to_concept_id
    uk2id = {str(k): str(v) for k, v in load_uk_id_to_concept_id(ROOT / "data/sources/ukc/concepts.csv").items()}
    out = {}
    for t in (l.split() for l in open(path)):
        if len(t) > 1:
            uk = wn30_to_uk.get(t[1][:-1] + "a" if t[1].endswith("s") else t[1])
            if uk is not None and str(uk) in uk2id:
                out[t[0]] = uk2id[str(uk)]
    return out


def main():
    args = sys.argv[1:]
    ew = [a.split("=", 1) for a in args[args.index("--ewiser") + 1:]] if "--ewiser" in args else []
    if "--ewiser" in args:
        args = args[:args.index("--ewiser")]
    rel_csv, tsv, gdir, pipes = Path(args[0]), args[1], Path(args[2]), [Path(p) for p in args[3:]]
    graph = RelationGraph(rel_csv)

    seen, unseen = read_gold(gdir / "UKC.in.test.gold.key.txt"), read_gold(gdir / "UKC.out.test.gold.key.txt")
    gold = {**seen, **unseen}
    cands = {r["id"]: [str(x) for x in ast.literal_eval(r["candidates_id"])]
             for r in csv.DictReader(open(tsv), delimiter="\t")}
    inst = [i for i in gold if i in cands and len(cands[i]) > 1
            and all(c in graph for c in cands[i]) and all(g in graph for g in gold[i])
            and any(c not in gold[i] for c in cands[i])]
    print(f"{len(inst)} multi-candidate instances in graph ({len(gold)} gold)", file=sys.stderr)

    # every (gold, candidate) pair; predictions are always candidates
    pairs = sorted({(g, c) for i in inst for g in gold[i] for c in cands[i]})
    d = graph.distances([g for g, _ in pairs], {"cand": [c for _, c in pairs]},
                        paths=[p for p in PATHS if p[0] in ("weighted", "all")])
    keys = list(zip(d.concept_id, d.cand))
    cost, hops = (dict(zip(keys, np.where(d[col] < 0, np.inf, d[col]))) for col in ("weighted_cand", "all_cand"))
    # per instance: cost of each candidate to its nearest gold
    rows = []
    for i in inst:
        for c in cands[i]:
            mc = min(cost[(g, c)] for g in gold[i])
            hp = min(hops[(g, c)] for g in gold[i])
            rows.append((i, c, c in gold[i], mc, hp))
    cc = pd.DataFrame(rows, columns=["id", "cand", "correct", "cost", "hops"]).replace(np.inf, np.nan)
    base = cc[~cc.correct].groupby("id").agg(rand_cost=("cost", "mean"), rand_le2=("cost", lambda x: (x <= 2).mean()),
                                            rand_hops=("hops", "mean"), n_wrong=("cost", "size"))
    cmap = {(i, c): (k, m, h) for i, c, k, m, h in cc.itertuples(index=False)}
    out_dir = Path(os.environ.get("OUT", ROOT / "kge_runs/pipelines/analysis/wsd_path_cost"))
    out_dir.mkdir(parents=True, exist_ok=True)
    cc.to_csv(out_dir / "candidate_costs.csv", index=False)

    runs = []
    for p in pipes:
        for f in sorted(p.glob(os.environ.get("GLOB", "*/wsd*/*/*/run_*/test_predictions*.txt"))):
            tag = f.stem[len("test_predictions"):].lstrip("_")
            # test_predictions.txt is the LAST epoch; runs since 2026-11-23 also write the best model's
            if tag == "" and (f.parent / "test_predictions_best.txt").exists():
                continue
            label = {"": "[last epoch]", "best": ""}.get(tag, f"[{tag}]")
            v = f.parents[2]
            runs.append((p.name, v.parent.parent.name, f"{v.parent.name}/{v.name}{label}", f.parent.name, read_pred(f)))
    for name, path in ew:
        runs.append(("ewiser", "EWISER", name, "run_01", ewiser_pred(path)))

    per = []
    for pipe, model, var, run, pred in runs:
        for i in inst:
            p = pred.get(i)
            if p is None or (i, p) not in cmap:
                continue
            k, m, h = cmap[(i, p)]
            per.append((pipe, model, var, run, i, i in unseen, bool(k), m, h))
    df = pd.DataFrame(per, columns=["pipe", "model", "variant", "run", "id", "unseen", "correct", "cost", "hops"])
    df = df.join(base, on="id")
    df.to_csv(out_dir / "per_instance.csv", index=False)

    summ = []
    keys = ["pipe", "model", "variant"]
    for subset, m in (("mc", slice(None)), ("mc_unseen", df.unseen)):
        d = df[m] if subset != "mc" else df
        err = d[~d.correct]
        g = err.groupby(keys + ["run"]).agg(
            n=("cost", "size"), err_cost=("cost", "mean"), rand_cost=("rand_cost", "mean"),
            err_le2=("cost", lambda x: (x <= 2).mean()), rand_le2=("rand_le2", "mean"),
            err_hops=("hops", "mean"), rand_hops=("rand_hops", "mean"),
            closer=("cost", lambda x: np.nan))
        # share of errors whose pick is cheaper than the average wrong candidate (ties count half)
        cl = err.assign(c=np.sign(err.rand_cost - err.cost).fillna(0) * .5 + .5).groupby(keys + ["run"]).c.mean()
        g["closer"] = cl
        acc = d.groupby(keys + ["run"]).correct.mean().rename("acc")
        g = g.join(acc).groupby(keys).mean().reset_index()
        g.insert(3, "subset", subset)
        summ.append(g)
    s = pd.concat(summ).sort_values(["subset", "pipe", "model", "variant"])
    s.to_csv(out_dir / "summary.csv", index=False)
    pd.set_option("display.width", 250, "display.max_rows", 500, "display.max_colwidth", 60)
    print(s.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
