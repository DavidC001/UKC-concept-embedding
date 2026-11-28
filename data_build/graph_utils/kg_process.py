"""Knowledge-graph dataset helpers: raw triples -> id arrays and filtered-ranking lists.

Adapted from KGEmb's datasets/process.py (formerly ukc_embedding/datasets/process.py).
Used by build_ukc.py and split_ukc.py (graph_utils); the outputs are read by ukc_embedding/datasets/kg_dataset.py.
"""

import collections
import os

import numpy as np

SPLITS = ("train", "valid", "test")


def get_idx(path):
    """Map entities and relations to unique ids (sorted, so ids are deterministic).

    Args:
      path: directory with raw tab-separated train/valid/test triple files

    Returns:
      ent2idx, rel2idx: dicts mapping raw entity / relation names to ids
    """
    entities, relations = set(), set()
    for split in SPLITS:
        with open(os.path.join(path, split), "r") as lines:
            for line in lines:
                lhs, rel, rhs = line.strip().split("\t")
                entities.add(lhs)
                entities.add(rhs)
                relations.add(rel)
    ent2idx = {x: i for (i, x) in enumerate(sorted(entities))}
    rel2idx = {x: i for (i, x) in enumerate(sorted(relations))}
    return ent2idx, rel2idx


def to_np_array(dataset_file, ent2idx, rel2idx):
    """Map a raw split file to an int64 array of shape n_examples x 3 (triples with unknown names are skipped)."""
    examples = []
    with open(dataset_file, "r") as lines:
        for line in lines:
            lhs, rel, rhs = line.strip().split("\t")
            try:
                examples.append([ent2idx[lhs], rel2idx[rel], ent2idx[rhs]])
            except KeyError:
                continue
    return np.array(examples).astype("int64")


def get_filters(examples, n_relations):
    """Create filtering lists for evaluation.

    Args:
      examples: int array n_examples x 3 of KG triples
      n_relations: total number of relations in the KG

    Returns:
      lhs_final: (tail, rel + n_relations) -> sorted true heads
      rhs_final: (head, rel) -> sorted true tails
    """
    lhs_filters = collections.defaultdict(set)
    rhs_filters = collections.defaultdict(set)
    for lhs, rel, rhs in examples:
        rhs_filters[(lhs, rel)].add(rhs)
        lhs_filters[(rhs, rel + n_relations)].add(lhs)
    lhs_final = {k: sorted(v) for k, v in lhs_filters.items()}
    rhs_final = {k: sorted(v) for k, v in rhs_filters.items()}
    return lhs_final, rhs_final


def process_dataset(path):
    """Map the raw train/valid/test files in `path` to id arrays and build the filters.

    Returns:
      examples: split -> int array of triples
      filters: {"lhs": ..., "rhs": ...} for filtered ranking
      ent2idx, rel2idx: name -> id dicts
    """
    ent2idx, rel2idx = get_idx(path)
    examples = {split: to_np_array(os.path.join(path, split), ent2idx, rel2idx) for split in SPLITS}
    all_examples = np.concatenate([examples[split] for split in SPLITS], axis=0)
    lhs_skip, rhs_skip = get_filters(all_examples, len(rel2idx))
    return examples, {"lhs": lhs_skip, "rhs": rhs_skip}, ent2idx, rel2idx
