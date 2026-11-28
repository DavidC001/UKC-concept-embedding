"""On-disk format of the precomputed geometry files: data/geometry/<DATASET>/<hierarchy tag>.npz."""
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
GRAPH_ROOT = ROOT / "data" / "graph"
GEOM_ROOT = ROOT / "data" / "geometry"
FORMAT_VERSION = 1


@dataclass
class GraphGeometry:
    node_members: Dict[int, List[int]]  # category -> its concepts (itself + descendants), >= min_size of them
    nodes: List[int]                    # categories with a direction (>= 3 concepts), sorted: rows of `hops`
    hops: np.ndarray                    # (len(nodes), len(nodes)) int16 hop distances, -1 = unreachable


def relations_csv(dataset: str) -> Path:
    return GRAPH_ROOT / dataset / "concept_relations.csv"


def geometry_path(dataset: str, relation_type: int, inverse: bool, min_size: int) -> Path:
    direction = "_inverse" if inverse else ""
    return GEOM_ROOT / dataset / f"rel{relation_type}{direction}_min{min_size}.npz"


def build_command(dataset: str, relation_type: int, inverse: bool, min_size: int, force: bool = False) -> str:
    cmd = (f"python data_build/build_geom.py --dataset {dataset} --min-category-size {min_size} "
           f"--relation-type {relation_type}")
    return cmd + (" --inverse" if inverse else "") + (" --force" if force else "")


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_geometry(path: Path, geom: GraphGeometry, source_csv: Path):
    cats = list(geom.node_members)  # dict and member order are kept: the train/test splits depend on them
    sizes = [len(geom.node_members[c]) for c in cats]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        format_version=FORMAT_VERSION,
        source_sha256=file_hash(source_csv),
        categories=np.asarray(cats, dtype=np.int64),
        offsets=np.concatenate([[0], np.cumsum(sizes, dtype=np.int64)]),
        members=np.asarray([m for c in cats for m in geom.node_members[c]], dtype=np.int64),
        nodes=np.asarray(geom.nodes, dtype=np.int64),
        hops=geom.hops,
    )
    tmp.replace(path)


def load_geometry(dataset: str, relation_type: int = 20, inverse: bool = False, min_size: int = 25) -> GraphGeometry:
    """Precomputed geometry of a dataset; exits with the command to run if it is missing or out of date."""
    csv = relations_csv(dataset)
    if not csv.is_file():
        raise SystemExit(f"ERROR: no graph {csv}.\nBuild it first:\n  python data_build/build_ukc.py --only {dataset}")
    path = geometry_path(dataset, relation_type, inverse, min_size)
    if not path.is_file():
        raise SystemExit(f"ERROR: missing precomputed geometry file {path}.\nGenerate it (from the repository root) with:\n"
                         f"  {build_command(dataset, relation_type, inverse, min_size)}")
    with np.load(path) as data:
        if int(data["format_version"]) != FORMAT_VERSION or str(data["source_sha256"]) != file_hash(csv):
            raise SystemExit(f"ERROR: {path} is out of date ({csv} or the file format changed).\nRegenerate it with:\n"
                             f"  {build_command(dataset, relation_type, inverse, min_size, force=True)}")
        offsets, members = data["offsets"], data["members"].tolist()
        node_members = {c: members[offsets[i]:offsets[i + 1]] for i, c in enumerate(data["categories"].tolist())}
        return GraphGeometry(node_members, data["nodes"].tolist(), data["hops"])
