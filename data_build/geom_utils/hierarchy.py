"""Hierarchy graph of one relation of a KGE dataset, and the concept sets of its categories."""
from typing import Dict, List

import networkx as nx
import pandas as pd


def build_hierarchy_graph(relations_csv, relation_type: int = 20, inverse: bool = False) -> nx.DiGraph:
    rel = pd.read_csv(relations_csv, usecols=["relation_type", "src_con_id", "trg_con_id"])
    rel = rel[rel["relation_type"] == relation_type]

    # relation_type=20 is has_hyponym: src is parent, trg is child.
    g = nx.DiGraph()
    if inverse:
        g.add_edges_from(rel[["trg_con_id", "src_con_id"]].itertuples(index=False, name=None))
    else:
        g.add_edges_from(rel[["src_con_id", "trg_con_id"]].itertuples(index=False, name=None))
    return g


def graph_roots(g: nx.DiGraph) -> List[int]:
    return [n for n in g.nodes if g.in_degree(n) == 0]


def build_node_sets_for_directions(
    g: nx.DiGraph,
    node: int,
    min_size: int,
) -> Dict[int, List[int]]:
    out: Dict[int, List[int]] = {}
    for n in nx.descendants(g, node) | {node}:
        members = list(nx.descendants(g, n) | {n})
        if len(members) >= min_size:
            out[n] = members
    return out
