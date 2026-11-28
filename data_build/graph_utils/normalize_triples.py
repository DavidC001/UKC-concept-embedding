"""
Apply the hierarchy normalization of source_tables.py to a raw triples TSV
(head<TAB>relation<TAB>tail with a header, e.g. data/sources/ukc/raw/lexical_relations.tsv).

1. Prune: drop the concepts not connected to entity through hyponym (relation 20) edges (verbs,
   adjectives and adverbs excepted) and every triple, of any relation, touching a pruned concept.
2. Root every POS: inside each POS, concepts without a same-POS hyponym parent are attached
   (relation 20, root -> concept) to that POS's root:
       NOUN -> entity (1), VERB -> 114316, ADJ -> 114317, ADV -> 114318
   The synthetic ids are the ones already in data/sources/ukc/concepts.csv, so the result shares ids
   with data/graph/UKC.
   (skipped with no_roots)
3. Remove islands: concepts still not reachable from a root through hyponym edges (e.g.
   concepts with no POS that only have lexical edges) are dropped with all their triples.
   With no_roots: every connected component (all relations, undirected) except the largest.
"""
from __future__ import annotations

import collections
import os
from collections import defaultdict, deque

import pandas as pd

from .hierarchy import (
    ENTITY_CONCEPT_ID,
    HYPONYM_RELATION_TYPE,
    disconnected_from_entity,
)

POS_ROOTS = {1: ENTITY_CONCEPT_ID, 3: 114316, 2: 114317, 4: 114318}
POS_NAMES = {1: "noun", 2: "adjective", 3: "verb", 4: "adverb"}


def normalize_triples(src, dst, concept_pos="data/sources/ukc/concept_pos.csv", no_roots=False) -> None:

    df = pd.read_csv(src, sep="\t")
    df.columns = ["src_con_id", "relation_type", "trg_con_id"]
    df = df.astype(int).drop_duplicates()
    n0, e0 = len(df), len(set(df.src_con_id) | set(df.trg_con_id))
    print(f"input: {n0} triples, {e0} concepts")

    pos_df = pd.read_csv(concept_pos)
    pos_of = dict(zip(pos_df.concept_id.astype(int), pos_df.pos.astype(int)))

    # 1. prune concepts disconnected from entity
    removed = disconnected_from_entity(df, set(df.src_con_id) | set(df.trg_con_id), pos_of)
    df = df[~df.src_con_id.isin(removed) & ~df.trg_con_id.isin(removed)]
    print(f"prune: -{n0 - len(df)} triples ({len(removed)} concepts not connected to entity)")

    if no_roots:
        drop_islands_by_component(df, pos_of, dst)
        return

    # 2. attach each POS-internal root to its POS root
    ents = set(df.src_con_id) | set(df.trg_con_id)
    hyp = df[df.relation_type == HYPONYM_RELATION_TYPE]
    hyp_edges = set(zip(hyp.src_con_id, hyp.trg_con_id))
    roots = set(POS_ROOTS.values())
    added = []
    for pos_id, root in POS_ROOTS.items():
        members = {e for e in ents if pos_of.get(e) == pos_id} - roots
        has_parent = {t for s, t in hyp_edges if s in members and t in members}
        attach = sorted(c for c in members - has_parent if (root, c) not in hyp_edges)
        added += [(root, HYPONYM_RELATION_TYPE, c) for c in attach]
        print(f"root: {len(attach):6d} {POS_NAMES[pos_id]} concepts attached to {root}")
    df = pd.concat([df, pd.DataFrame(added, columns=df.columns)], ignore_index=True)

    # 3. drop concepts not reachable from a root via hyponym edges
    children = defaultdict(set)
    for s, t in df[df.relation_type == HYPONYM_RELATION_TYPE][["src_con_id", "trg_con_id"]].itertuples(index=False):
        children[s].add(t)
    reach, queue = set(roots), deque(roots)
    while queue:
        for c in children[queue.popleft()]:
            if c not in reach:
                reach.add(c)
                queue.append(c)
    ents = set(df.src_con_id) | set(df.trg_con_id)
    islands = ents - reach
    n1 = len(df)
    df = df[df.src_con_id.isin(reach) & df.trg_con_id.isin(reach)]
    print(f"islands: -{len(islands)} concepts "
          f"({collections.Counter(POS_NAMES.get(pos_of.get(e), 'no-pos') for e in islands)}), -{n1 - len(df)} triples")

    write(df, dst)


def drop_islands_by_component(df: pd.DataFrame, pos_of: dict, dst: str) -> None:
    """Keep only the largest connected component of the graph (any relation, undirected)."""
    parent: dict = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for s, t in zip(df.src_con_id, df.trg_con_id):
        parent[find(s)] = find(t)
    comp = {e: find(e) for e in list(parent)}
    sizes = collections.Counter(comp.values())
    main_root, main_size = sizes.most_common(1)[0]
    keep = {e for e, c in comp.items() if c == main_root}
    islands = set(comp) - keep
    n1 = len(df)
    df = df[df.src_con_id.isin(keep) & df.trg_con_id.isin(keep)]
    print(f"islands: {len(sizes) - 1} components besides the main one ({main_size} concepts); "
          f"-{len(islands)} concepts ({collections.Counter(POS_NAMES.get(pos_of.get(e), 'no-pos') for e in islands)}), "
          f"-{n1 - len(df)} triples")
    write(df, dst)


def write(df: pd.DataFrame, dst: str) -> None:
    ents = set(df.src_con_id) | set(df.trg_con_id)
    print(f"output: {len(df)} triples, {len(ents)} concepts")
    print("per relation:", df.relation_type.value_counts().sort_index().to_dict())
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    df = df.copy()
    df.columns = ["src_concept_id", "relation_type", "trg_concept_id"]
    df.to_csv(dst, sep="\t", index=False)
    print(f"wrote {dst}")
