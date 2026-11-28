#!/usr/bin/env python3
"""Precompute everything geometry/run.py needs that depends only on the graph, one file per
(dataset, hierarchy relation, direction, minimum category size):

  data/geometry/<DATASET>/rel<R>[_inverse]_min<N>.npz
    categories, offsets, members   concepts of every category (a node with >= N concepts in its subtree)
    nodes, hops                    vicinity matrix: undirected hop distances between the categories
                                   inside the subgraph they induce (geom_utils/vicinity.py)
    source_sha256                  hash of data/graph/<DATASET>/concept_relations.csv; a rebuilt graph
                                   makes the file stale and geometry/run.py refuses it

Usage:
  python data_build/build_geom.py --dataset UKC_lex_noroot_canon
  python data_build/build_geom.py --dataset UKC UKC_noroot --min-category-size 10 --inverse
  python data_build/build_geom.py --all
Up-to-date files are kept unless --force.
"""
import argparse

from tqdm import tqdm

from geom_utils.hierarchy import build_hierarchy_graph, build_node_sets_for_directions, graph_roots
from geom_utils.store import (GRAPH_ROOT, GraphGeometry, geometry_path, load_geometry, relations_csv,
                              save_geometry)
from geom_utils.vicinity import hop_matrix

MIN_MEMBERS_FOR_DIRECTION = 3  # geometry/metrics.py estimate_dirs


def compute_geometry(dataset: str, relation_type: int, inverse: bool, min_size: int) -> GraphGeometry:
    hgraph = build_hierarchy_graph(relations_csv(dataset), relation_type=relation_type, inverse=inverse)
    node_members = {}
    for root in tqdm(graph_roots(hgraph), desc="Building hierarchy node sets"):
        node_members.update(build_node_sets_for_directions(hgraph, root, min_size=min_size))
    nodes = sorted(n for n, m in node_members.items() if len(m) >= MIN_MEMBERS_FOR_DIRECTION)
    print(f"vicinity matrix over {len(nodes)} categories", flush=True)
    return GraphGeometry(node_members, nodes, hop_matrix(hgraph, nodes))


def is_current(dataset: str, relation_type: int, inverse: bool, min_size: int) -> bool:
    if not geometry_path(dataset, relation_type, inverse, min_size).is_file():
        return False
    try:
        load_geometry(dataset, relation_type, inverse, min_size)
    except SystemExit:
        return False
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--dataset", nargs="+", help="folders of data/graph")
    which.add_argument("--all", action="store_true", help="every folder of data/graph with a concept_relations.csv "
                                                          "(benchmarks/ and legacy/ are not searched)")
    ap.add_argument("--relation-type", type=int, default=20, help="hierarchy relation (20 = IS_A)")
    ap.add_argument("--inverse", action="store_true", help="invert the hierarchy edges (run.py --inverse_relation)")
    ap.add_argument("--min-category-size", nargs="+", type=int, default=[10, 25],
                    help="one file per size (kge_runs launchers use 10, geometry/run.py defaults to 25)")
    ap.add_argument("--force", action="store_true", help="recompute files that are already up to date")
    args = ap.parse_args()

    datasets = args.dataset or sorted(p.parent.name for p in GRAPH_ROOT.glob("*/concept_relations.csv"))
    missing = [d for d in datasets if not relations_csv(d).is_file()]
    if missing:
        ap.error(f"no concept_relations.csv for {missing} under {GRAPH_ROOT} (build with data_build/build_ukc.py)")

    for dataset in datasets:
        for min_size in args.min_category_size:
            key = (dataset, args.relation_type, args.inverse, min_size)
            path = geometry_path(*key)
            if not args.force and is_current(*key):
                print(f"skip {path}: up to date (use --force)")
                continue
            print(f"\n=== {path}", flush=True)
            save_geometry(path, compute_geometry(*key), relations_csv(dataset))
            print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
