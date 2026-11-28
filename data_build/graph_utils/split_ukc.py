"""Build a real train/valid/test split of the UKC triples.

The original data/graph/UKC has identical train/valid/test files, so its MRR measures reconstruction.
This script holds out a fraction of the triples while keeping the task transductive:

  * every entity keeps at least one triple in train (73% of UKC entities are leaves with
    a single edge, so only edges between two entities of degree >= 2 can be held out);
  * every relation keeps at least one triple in train;
  * all triples between the same two entities (any relation, either direction) go to the same
    split, so a held-out edge is never answered by its mirror, an inverse relation, or a parallel
    relation on the same pair in train.

Two input formats:
  * --src DIR: a processed dataset (train.pickle + entity_to_id/relation_to_id), ids are kept;
  * --src-tsv FILE: raw "head<TAB>relation<TAB>tail" triples with a header line. Entity ids
    reuse --base-ids (e.g. data/graph/UKC/entity_to_id.pickle) so checkpoints stay compatible with
    the mapping/WSD code; entities missing from it are appended after the largest id.

Filters (to_skip) are computed on all triples, as in kg_process.py.
"""
import collections
import os
import pickle

import numpy as np

from .kg_process import get_filters


def split_ukc(dst, src=None, src_tsv=None, base_ids=None, valid=0.05, test=0.05, seed=0):
    """Split a graph into train/valid/test; src (a graph folder) or src_tsv (a triples file) is the input."""
    if src_tsv:
        with open(src_tsv) as f:
            next(f)
            raw = [tuple(l.rstrip("\n").split("\t")) for l in f if l.strip()]
        ent2id = dict(pickle.load(open(base_ids, "rb"))) if base_ids else {}
        nxt = max(ent2id.values(), default=-1) + 1
        for h, _, t in raw:
            for e in (h, t):
                if e not in ent2id:
                    ent2id[e] = nxt
                    nxt += 1
        rel2id = {r: i for i, r in enumerate(sorted({r for _, r, _ in raw}, key=lambda x: (len(x), x)))}
        triples = np.array([[ent2id[h], rel2id[r], ent2id[t]] for h, r, t in raw], dtype="int64")
    else:
        triples = pickle.load(open(os.path.join(src, "train.pickle"), "rb"))
        ent2id = pickle.load(open(os.path.join(src, "entity_to_id.pickle"), "rb"))
        rel2id = pickle.load(open(os.path.join(src, "relation_to_id.pickle"), "rb"))
    triples = np.unique(triples, axis=0)
    n_rel = len(rel2id)
    rng = np.random.default_rng(seed)

    # one unit per unordered entity pair: mirrors, inverses and parallel relations stay together
    by_pair = collections.defaultdict(list)
    for i, (h, _, t) in enumerate(triples.tolist()):
        by_pair[(min(h, t), max(h, t))].append(i)
    groups = list(by_pair.values())

    deg = collections.Counter(triples[:, 0].tolist() + triples[:, 2].tolist())
    rel_left = collections.Counter(triples[:, 1].tolist())
    # per-relation quota so the held-out sets follow the relation distribution
    quota = {s: {r: int(round(c * frac)) for r, c in rel_left.items()}
             for s, frac in (("valid", valid), ("test", test))}

    assign = np.zeros(len(triples), dtype=np.int8)  # 0 train, 1 valid, 2 test
    for gi in rng.permutation(len(groups)):
        g = groups[gi]
        rels = collections.Counter(triples[g, 1].tolist())
        split = next((s for s in ("valid", "test") if all(quota[s][r] >= c for r, c in rels.items())), None)
        if split is None:
            continue
        # removing the group must leave each endpoint and each relation with >= 1 train edge
        need = collections.Counter()
        for k in g:
            need[triples[k, 0]] += 1
            need[triples[k, 2]] += 1
        if any(deg[e] - c < 1 for e, c in need.items()) or any(rel_left[r] - c < 1 for r, c in rels.items()):
            continue
        for e, c in need.items():
            deg[e] -= c
        for r, c in rels.items():
            rel_left[r] -= c
            quota[split][r] -= c
        assign[g] = 1 if split == "valid" else 2

    splits = {"train": triples[assign == 0], "valid": triples[assign == 1], "test": triples[assign == 2]}

    # sanity checks
    train_ents = set(splits["train"][:, 0].tolist()) | set(splits["train"][:, 2].tolist())
    all_ents = set(triples[:, 0].tolist()) | set(triples[:, 2].tolist())
    assert train_ents == all_ents, "some entity lost all train edges"
    assert set(splits["train"][:, 1].tolist()) == set(range(n_rel))
    assert len(all_ents) <= max(ent2id.values()) + 1
    tr_pairs = {(min(h, t), max(h, t)) for h, _, t in splits["train"].tolist()}
    for s in ("valid", "test"):
        assert not tr_pairs & {(min(h, t), max(h, t)) for h, _, t in splits[s].tolist()}
    # KGDataset sizes the entity table from the largest id in train: pin it to the full id range
    n_ent = max(ent2id.values()) + 1
    if splits["train"][:, [0, 2]].max() < n_ent - 1:
        print(f"note: {n_ent - len(all_ents)} ids in entity_to_id have no triple; the largest "
              f"id {n_ent - 1} is absent from train, so the entity table would be too small")

    os.makedirs(dst, exist_ok=True)
    for s, arr in splits.items():
        pickle.dump(arr.astype("int64"), open(os.path.join(dst, s + ".pickle"), "wb"))
    lhs, rhs = get_filters(triples, n_rel)
    pickle.dump({"lhs": lhs, "rhs": rhs}, open(os.path.join(dst, "to_skip.pickle"), "wb"))
    pickle.dump(ent2id, open(os.path.join(dst, "entity_to_id.pickle"), "wb"))
    pickle.dump(rel2id, open(os.path.join(dst, "relation_to_id.pickle"), "wb"))

    # raw id triples with original names, mirroring data/graph/UKC/{train,valid,test}
    id2e = {v: k for k, v in ent2id.items()}
    id2r = {v: k for k, v in rel2id.items()}
    for s, arr in splits.items():
        with open(os.path.join(dst, s), "w") as f:
            for h, r, t in arr.tolist():
                f.write(f"{id2e[h]}\t{id2r[r]}\t{id2e[t]}\n")

    print(f"total {len(triples)}  " + "  ".join(f"{s} {len(a)} ({len(a)/len(triples):.1%})" for s, a in splits.items()))
    print("per relation (train/valid/test):")
    for r in range(n_rel):
        print(f"  {id2r[r]:>4}: " + " / ".join(str(int((a[:, 1] == r).sum())) for a in splits.values()))
