"""Helpers for the scrambled control graphs (see build_ukc.py)."""
import collections

import numpy as np
import pandas as pd


SELF_LOOP_SEED = 7  # separate stream, so the repair does not shift the shuffle of later relations


def scramble_tails(df: pd.DataFrame, keep: float, rng: np.random.Generator) -> pd.DataFrame:
    """Per relation, shuffle the tails of a random (1 - keep) share of its triples among themselves.

    Heads, relation sizes and each relation's tail multiset are unchanged, so entity frequencies per
    relation are preserved. The real graphs have no self-loops, so a shuffle that gives a head its
    own concept as tail is repaired by swapping tails within the shuffled set (_drop_self_loops)."""
    df = df.copy()
    fix_rng = np.random.default_rng(SELF_LOOP_SEED)
    for _, idx in df.groupby("relation_type", sort=False).groups.items():
        idx = np.asarray(idx)
        if keep > 0:
            idx = rng.choice(idx, size=int(round(len(idx) * (1 - keep))), replace=False)
        tails = rng.permutation(df.loc[idx, "trg_con_id"].to_numpy())
        df.loc[idx, "trg_con_id"] = _drop_self_loops(df.loc[idx, "src_con_id"].to_numpy(), tails, fix_rng)
    return df


def _drop_self_loops(heads: np.ndarray, tails: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Swap the tail of every self-loop (heads[i] == tails[i]) with the tail of another row j such that
    neither row is a self-loop afterwards. Keeps the tail multiset; touches only the swapped rows."""
    tails = tails.copy()
    for i in np.flatnonzero(heads == tails):
        if heads[i] != tails[i]:  # already fixed by an earlier swap
            continue
        for j in rng.permutation(len(tails)):
            if tails[j] != heads[i] and tails[i] != heads[j]:
                tails[i], tails[j] = tails[j], tails[i]
                break
        else:
            raise ValueError(f"cannot remove the self-loop on {heads[i]}: every tail of the shuffled set is {heads[i]}")
    return tails


def make_filters(arr: np.ndarray, n_rel: int, sym: set) -> dict:
    """to_skip as kg_process.get_filters, with both query directions merged for symmetric relations."""
    lhs, rhs = collections.defaultdict(set), collections.defaultdict(set)
    for h, r, t in arr.tolist():
        if r in sym:
            for a, b in ((h, t), (t, h)):
                rhs[(a, r)].add(b)
                lhs[(a, r)].add(b)
        else:
            rhs[(h, r)].add(t)
            lhs[(t, r + n_rel)].add(h)
    return {"lhs": {k: sorted(v) for k, v in lhs.items()}, "rhs": {k: sorted(v) for k, v in rhs.items()}}
