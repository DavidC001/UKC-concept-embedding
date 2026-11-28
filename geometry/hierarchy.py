"""Concept selection helpers (the hierarchy graph and category sets: data_build/geom_utils/)."""

from typing import Dict, List

import networkx as nx
import pandas as pd


def load_concepts(concepts_csv: str) -> pd.DataFrame:
    return pd.read_csv(concepts_csv, usecols=["id", "label"])


def descendant_indices(root: int, hgraph: nx.DiGraph, ent2idx: Dict[str, int], max_depth: int = -1) -> List[int]:
    if max_depth < 0:
        nodes = list(nx.descendants(hgraph, root) | {root})
    else:
        nodes = [n for n, depth in nx.single_source_shortest_path_length(hgraph, root, cutoff=max_depth).items() if depth <= max_depth]
    return [ent2idx[str(n)] for n in nodes if str(n) in ent2idx]


def find_child_by_label(hgraph: nx.DiGraph, concepts_df: pd.DataFrame, parent_id: int, label: str) -> int:
    id_to_label = dict(zip(concepts_df["id"].astype(int), concepts_df["label"].str.lower()))
    for child in hgraph.successors(parent_id):
        if id_to_label.get(int(child), "") == label.lower():
            return int(child)

    rows = concepts_df[concepts_df["label"].str.lower() == label.lower()]
    if rows.empty:
        raise ValueError(f"Could not find concept '{label}'")
    return int(rows.sort_values("id").iloc[0]["id"])
