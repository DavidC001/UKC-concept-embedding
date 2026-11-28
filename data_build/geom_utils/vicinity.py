"""Vicinity (shortest-path proximity) matrix between the categories of a hierarchy."""
from typing import List

import networkx as nx
import numpy as np
from scipy.sparse.csgraph import shortest_path

BATCH = 256


def hop_matrix(g: nx.DiGraph, nodes: List[int]) -> np.ndarray:
    """Undirected hop distances between `nodes` inside the subgraph they induce (int16, -1 = unreachable)."""
    out = np.full((len(nodes), len(nodes)), -1, dtype=np.int16)
    if not nodes:
        return out
    adj = nx.to_scipy_sparse_array(g.subgraph(nodes).to_undirected(), nodelist=nodes, weight=None, format="csr")
    for start in range(0, len(nodes), BATCH):
        sources = np.arange(start, min(start + BATCH, len(nodes)))
        dist = shortest_path(adj, method="D", directed=False, unweighted=True, indices=sources)
        reached = np.isfinite(dist)
        out[sources] = np.where(reached, dist, -1).astype(np.int16)
    return out


def proximity(hops: np.ndarray) -> np.ndarray:
    """1 / (1 + hops), 0 for unreachable pairs."""
    prox = (1.0 / (1.0 + hops.astype(np.float32).clip(min=0))).astype(np.float32)
    prox[hops < 0] = 0.0
    return prox
