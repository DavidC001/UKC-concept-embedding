"""Hyponym-hierarchy helpers shared by the UKC normalisation scripts."""
from __future__ import annotations

from collections import defaultdict, deque
from typing import Dict, Iterable, Set

import pandas as pd

HYPONYM_RELATION_TYPE = 20
ENTITY_CONCEPT_ID = 1
NON_NOUN_POS = (2, 3, 4)  # adjective, verb, adverb: attached to synthetic POS roots, not to entity


def build_children_map(relations_df: pd.DataFrame) -> Dict[int, Set[int]]:
    """Build a mapping from parent concept ID to set of child concept IDs for hyponym relations."""
    children: Dict[int, Set[int]] = defaultdict(set)
    hyponym_df = relations_df[relations_df["relation_type"] == HYPONYM_RELATION_TYPE]
    for row in hyponym_df.itertuples(index=False):
        children[int(row.src_con_id)].add(int(row.trg_con_id))
    return children


def collect_descendants(children_map: Dict[int, Set[int]], root_ids: Iterable[int]) -> Set[int]:
    """Collect all descendant concept IDs reachable from the given root IDs using the children map."""
    removed: Set[int] = set(int(x) for x in root_ids)
    queue: deque[int] = deque(int(x) for x in root_ids)

    while queue:
        current = queue.popleft()
        for child in children_map.get(current, set()):
            if child not in removed:
                removed.add(child)
                queue.append(child)

    return removed


def disconnected_from_entity(
    relations_df: pd.DataFrame, concept_ids: Iterable[int], pos_of: Dict[int, int]
) -> Set[int]:
    """Concepts to drop: not reachable from 'entity' via hyponym edges and not a verb/adjective/adverb.

    Verbs, adjectives and adverbs are never under 'entity'; they are attached to their synthetic POS root
    later. Any other concept outside the entity hierarchy (noun or unknown POS) is disconnected."""
    reachable = collect_descendants(build_children_map(relations_df), [ENTITY_CONCEPT_ID])
    return {
        int(c) for c in concept_ids
        if int(c) not in reachable and pos_of.get(int(c)) not in NON_NOUN_POS
    }
