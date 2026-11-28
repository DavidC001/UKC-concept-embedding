"""Give every UKC relation one stored direction, so the reciprocal triples added at training time
(kg_dataset.py: (t, r + n, h) for every (h, r, t)) mean something.

The UKC stores some relations in both directions and others in one: RELATED_FORM has 49.5% of its
triples mirrored, VALUE_OF 73%, ANTONYM / SIMILAR_TO almost none. With the automatic reciprocals,
a mirrored RELATED_FORM pair ends up as four triples under two relations (r and r^-1) that mean the
same thing. Three cases:

  directed     IS_A, PART_OF, MEMBER_OF, ...: unchanged; r^-1 is the learned inverse.
  symmetric    ANTONYM, SIMILAR_TO, VERB_GROUP, ALSO_SEE, METONYM and every same-POS lexical pair:
               one triple per unordered pair (smaller entity id first). The relation is listed in
               symmetric.pickle, so the reciprocal reuses r instead of r^-1 (kg_dataset.py,
               models/base.py) and the filters merge both directions.
  POS-typed    RELATED_FORM and VALUE_OF across parts of speech: split by POS pair into
               "31:NV", "31:NA", ... and stored in a fixed POS order N < V < A < R, so "31:NV" is
               noun -> verb and its reciprocal r^-1 is verb -> noun.

Also: HAS_ASPECT (3 triples, all IS_A-like: university -> open university) is folded into IS_A, and a
RELATED_FORM triple is dropped when the same pair is linked by any other, more specific relation
(e.g. PERTAINS_TO graphic -> graph already says what RELATED_FORM graph -> graphic says).

The held-out split is kept: split_ukc.py puts every triple of an unordered entity pair in the same
split, so mirrors are merged inside a split and valid/test still hold the same entity pairs.
"""
import collections
import os
import pickle

import numpy as np
import pandas as pd

SYMMETRIC = {"30", "35", "40", "41", "101"}   # ANTONYM, SIMILAR_TO, VERB_GROUP, ALSO_SEE, METONYM
POS_TYPED = {"31", "34"}                      # RELATED_FORM, VALUE_OF
FOLD = {"43": "20"}                           # HAS_ASPECT (3 triples, parent first) -> IS_A
GENERIC = {"31"}                              # RELATED_FORM: dropped on pairs that a more specific
                                              # relation already links (PERTAINS_TO, PERTAINYM_OF, ...)
POS_NAME = {1: "N", 3: "V", 2: "A", 4: "R"}  # concept_pos.csv codes
POS_ORDER = {"N": 0, "V": 1, "A": 2, "R": 3, "X": 4}  # X = unknown POS


def canonicalize(src, dst, concept_pos, full=False) -> None:

    ent2id = pickle.load(open(os.path.join(src, "entity_to_id.pickle"), "rb"))
    rel2id = pickle.load(open(os.path.join(src, "relation_to_id.pickle"), "rb"))
    id2rel = {v: k for k, v in rel2id.items()}
    id2ent = {v: k for k, v in ent2id.items()}
    pos_df = pd.read_csv(concept_pos)
    pos_of = {str(c): POS_NAME.get(p, "X") for c, p in zip(pos_df.concept_id, pos_df.pos)}

    splits = {s: pickle.load(open(os.path.join(src, f"{s}.pickle"), "rb")) for s in ("train", "valid", "test")}

    def canon(h, r, t):
        """(h, r, t) in old ids -> (head, relation name, tail, symmetric?) in canonical form."""
        name = FOLD.get(id2rel[r], id2rel[r])
        if name in POS_TYPED:
            ph, pt = pos_of.get(id2ent[h], "X"), pos_of.get(id2ent[t], "X")
            if POS_ORDER[ph] > POS_ORDER[pt]:
                h, t, ph, pt = t, h, pt, ph
            name = f"{name}:{ph}{pt}"
            if ph == pt:
                return (min(h, t), name, max(h, t), True)
            return (h, name, t, False)
        if name in SYMMETRIC:
            return (min(h, t), name, max(h, t), True)
        return (h, name, t, False)

    # unordered pairs linked by a relation more specific than RELATED_FORM (any split: split_ukc.py
    # keeps every triple of a pair in the same split)
    specific = {frozenset((h, t)) for arr in splits.values() for h, r, t in arr.tolist()
                if id2rel[r] not in GENERIC}
    out, symmetric, stats = {}, set(), collections.Counter()
    dropped = collections.Counter()
    for s, arr in splits.items():
        seen = []
        for h, r, t in arr.tolist():
            if id2rel[r] in GENERIC and frozenset((h, t)) in specific:
                dropped[s] += 1
                continue
            h2, name, t2, sym = canon(h, r, t)
            if sym:
                symmetric.add(name)
            seen.append((h2, name, t2))
        uniq = list(dict.fromkeys(seen))
        stats[s, "in"] = len(arr)
        stats[s, "out"] = len(uniq)
        out[s] = uniq

    names = sorted({n for trip in out.values() for _, n, _ in trip},
                   key=lambda n: (int(n.split(":")[0]), n))
    new_rel2id = {n: i for i, n in enumerate(names)}
    arrays = {s: np.array([(h, new_rel2id[n], t) for h, n, t in trip], dtype="int64") for s, trip in out.items()}
    if full:
        arrays["train"] = np.unique(np.concatenate([arrays["train"], arrays["valid"], arrays["test"]]), axis=0)
    sym_ids = sorted(new_rel2id[n] for n in symmetric)

    os.makedirs(dst, exist_ok=True)
    for s, a in arrays.items():
        pickle.dump(a, open(os.path.join(dst, f"{s}.pickle"), "wb"))
    pickle.dump(ent2id, open(os.path.join(dst, "entity_to_id.pickle"), "wb"))
    pickle.dump(new_rel2id, open(os.path.join(dst, "relation_to_id.pickle"), "wb"))
    pickle.dump(sym_ids, open(os.path.join(dst, "symmetric.pickle"), "wb"))

    # filters over every triple; for a symmetric relation both query directions share the answers
    every = np.unique(np.concatenate([arrays["train"], arrays["valid"], arrays["test"]]), axis=0)
    n_rel = len(new_rel2id)
    sym = set(sym_ids)
    lhs, rhs = collections.defaultdict(set), collections.defaultdict(set)
    for h, r, t in every.tolist():
        if r in sym:
            rhs[(h, r)].add(t); rhs[(t, r)].add(h)
            lhs[(h, r)].add(t); lhs[(t, r)].add(h)
        else:
            rhs[(h, r)].add(t)
            lhs[(t, r + n_rel)].add(h)
    to_skip = {"lhs": {k: sorted(v) for k, v in lhs.items()}, "rhs": {k: sorted(v) for k, v in rhs.items()}}
    pickle.dump(to_skip, open(os.path.join(dst, "to_skip.pickle"), "wb"))

    # human-readable copy
    id2new = {v: k for k, v in new_rel2id.items()}
    rows = [(id2ent[h], id2new[r], id2ent[t]) for h, r, t in every.tolist()]
    pd.DataFrame(rows, columns=["src_concept_id", "relation", "trg_concept_id"]).to_csv(
        os.path.join(dst, "triples.tsv"), sep="\t", index=False)

    counts = collections.Counter(id2new[r] for r in arrays["train"][:, 1].tolist())
    with open(os.path.join(dst, "README"), "w") as f:
        f.write(f"Built by data_build/canonicalize_relations.py from {src}{' (--full)' if full else ''}.\n")
        f.write("Relations: one stored direction each. Symmetric ids (reciprocal reuses r): "
                + ", ".join(id2new[i] for i in sym_ids) + "\n")
        f.write("HAS_ASPECT folded into IS_A. RELATED_FORM triples dropped because the pair has a more "
                "specific relation: " + ", ".join(f"{s} {dropped[s]}" for s in ("train", "valid", "test")) + "\n")
        for s in ("train", "valid", "test"):
            f.write(f"{s}: {stats[s, 'in']} -> {stats[s, 'out']} triples\n")
        f.write("train triples per relation:\n")
        for n in names:
            f.write(f"  {new_rel2id[n]:3d} {n:8s} {counts.get(n, 0):7d}{'  symmetric' if n in symmetric else ''}\n")
    print(open(os.path.join(dst, "README")).read())
