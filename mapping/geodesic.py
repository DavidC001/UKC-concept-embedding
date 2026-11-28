"""Distance between each concept and its top-1 mapped concept (and a random one) along the paths of PATHS.

The cost of a path is the sum of its edge costs, walked from the mapped concept towards the true one. With
unit costs it is the number of hops. -2 means no path (different components, or no walkable edge).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

# relation id -> (cost walking src -> trg, cost walking trg -> src). IS_A rows are parent -> child.
WEIGHTS = {
    20: (1.0, 3.0),   # IS_A: down 1, up 3
    35: (0.5, 0.5),   # SIMILAR_TO
    40: (0.5, 0.5),   # VERB_GROUP
    31: (0.5, 0.5),   # RELATED_FORM
    33: (0.5, 0.5),   # PERTAINS_TO
    46: (0.5, 0.5),   # PERTAINYM_OF
    32: (0.5, 0.5),   # PARTICIPLE_OF_VERB
    41: (1.0, 1.0),   # ALSO_SEE
    34: (1.0, 1.0),   # VALUE_OF
    43: (1.0, 1.0),   # HAS_ASPECT
    101: (1.5, 1.5),  # METONYM
    38: (1.5, 1.5),   # CAUSE_OF
    39: (1.5, 1.5),   # LEXICAL ENTAILMENT
    22: (2.0, 2.0),   # PART_OF
    37: (2.0, 2.0),   # MEMBER_OF
    36: (2.0, 2.0),   # SUBSTANCE_OF
    30: (4.0, 4.0),   # ANTONYM
}
HOP = (1.0, 1.0)

# Every path computed: (name, plot title, {relation id: costs}). A relation not listed cannot be walked.
PATHS = [
    ("isa", "IS_A hops", {20: HOP}),
    ("no_antonym", "hops over all relations except ANTONYM", {r: HOP for r in WEIGHTS if r != 30}),
    ("all", "hops over all relations", {r: HOP for r in WEIGHTS}),
    ("weighted", "weighted path cost", WEIGHTS),
]
TARGETS = ("mapped", "random")
BATCH = 256


class RelationGraph:
    """Concept graph of a concept_relations.csv (columns relation_type, src_con_id, trg_con_id)."""

    def __init__(self, rel_csv: Path):
        self.rels = pd.read_csv(rel_csv, dtype={"src_con_id": str, "trg_con_id": str})
        unknown = sorted(set(self.rels.relation_type) - set(WEIGHTS))
        if unknown:
            raise ValueError(f"{rel_csv}: add relation types {unknown} to WEIGHTS in {__file__}")
        nodes = sorted(set(self.rels.src_con_id) | set(self.rels.trg_con_id))
        self.idx = {c: i for i, c in enumerate(nodes)}

    def __contains__(self, concept) -> bool:
        return str(concept) in self.idx

    def reversed_matrix(self, costs: dict[int, tuple[float, float]]) -> csr_matrix:
        """Entry [a, b] is the cost of walking b -> a, so a search from a gives the costs of the paths into a."""
        r = self.rels[self.rels.relation_type.isin(list(costs))]
        s, t = r.src_con_id.map(self.idx).to_numpy(), r.trg_con_id.map(self.idx).to_numpy()
        forward = r.relation_type.map(lambda x: costs[x][0]).to_numpy(dtype=float)
        backward = r.relation_type.map(lambda x: costs[x][1]).to_numpy(dtype=float)
        edges = pd.DataFrame({"a": np.r_[t, s], "b": np.r_[s, t], "cost": np.r_[forward, backward]})
        edges = edges.groupby(["a", "b"], as_index=False).cost.min()  # parallel edges: the cheapest one
        n = len(self.idx)
        return csr_matrix((edges.cost, (edges.a, edges.b)), shape=(n, n))

    def distances(self, sources, targets: dict[str, list], paths=PATHS) -> pd.DataFrame:
        """Cost of the cheapest path targets[key][i] -> sources[i], in columns <path name>_<key>.

        Pairs with a concept outside the graph are dropped."""
        df = pd.DataFrame({"concept_id": sources, **targets}).astype(str)
        df = df[df.apply(lambda col: col.isin(self.idx)).all(axis=1)].reset_index(drop=True)
        # one search per unique source concept, shared by all targets
        uniq, row = np.unique(df.concept_id.map(self.idx).to_numpy(dtype=int), return_inverse=True)
        cols = {key: df[key].map(self.idx).to_numpy(dtype=int) for key in targets}
        for name, _, costs in paths:
            graph = self.reversed_matrix(costs)
            out = {key: np.empty(len(df)) for key in targets}
            for start in range(0, len(uniq), BATCH):
                d = dijkstra(graph, directed=True, indices=uniq[start:start + BATCH])
                sel = (row >= start) & (row < start + BATCH)
                for key in targets:
                    out[key][sel] = d[row[sel] - start, cols[key][sel]]
            for key, d in out.items():
                d[np.isinf(d)] = -2
                df[f"{name}_{key}"] = d.astype(int) if np.all(d == np.round(d)) else d
            print(f"  geodesic {name}: {len(uniq)} concepts done", flush=True)
        return df


def summarize(df: pd.DataFrame, paths=PATHS) -> pd.DataFrame:
    """no_path / exact / within-cost-2 rates and mean / median cost per path and target."""
    rows = []
    for name, _, _ in paths:
        for key in TARGETS:
            d = df[f"{name}_{key}"]
            ok = d[d >= 0]
            rows.append({"path": name, "target": key, "n": len(d), "no_path": (d < 0).mean(),
                         "exact": (d == 0).mean(), "le2": ((d >= 0) & (d <= 2)).mean(),
                         "mean": ok.mean(), "median": ok.median()})
    return pd.DataFrame(rows)


def plot(df: pd.DataFrame, out_dir: Path, paths=PATHS) -> None:
    """geodesic_<path>.png: mapped top-1 vs random baseline histograms (-2 = no path)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for name, title, _ in paths:
        hi = int(max(df[f"{name}_{key}"].max() for key in TARGETS))
        bins = np.arange(-2, max(hi, 0) + 2)
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for key, color in zip(TARGETS, ("#2f7f7f", "#ad6a3d")):
            d = df[f"{name}_{key}"]
            ax.hist(d, bins=bins, alpha=0.55, color=color, edgecolor="black",
                    label=f"{key} (median {d[d >= 0].median():.1f})")
        ticks = np.arange(0, max(hi, 0) + 1, max(1, hi // 15))
        ax.set_xticks(np.r_[-1.5, ticks + 0.5], ["no\npath", *map(str, ticks)])
        ax.set_title(f"{title}: true concept vs target (n={len(df)})")
        ax.set_xlabel("Path cost")
        ax.set_ylabel("Count")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / f"geodesic_{name}.png", dpi=160)
        plt.close(fig)


def run_geodesic_analysis(
    concept_ids: np.ndarray,
    top1_indices: np.ndarray,
    idx_to_entity: dict[int, str],
    concept_relations_csv: Path,
    output_dir: Path,
    seed: int,
    paths=PATHS,
) -> pd.DataFrame | None:
    """Writes geodesic_relsets.csv (per concept), geodesic_relsets_summary.csv and geodesic_<path>.png.

    Returns the summary, or None if the analysis was skipped."""
    if not concept_relations_csv.exists():
        print(f"Skipping geodesic analysis: {concept_relations_csv} not found")
        return
    graph = RelationGraph(concept_relations_csv)
    mapped = [idx_to_entity[int(i)] for i in top1_indices]
    pool = [e for e in idx_to_entity.values() if e in graph]
    if len(concept_ids) == 0 or not pool:
        print("Skipping geodesic analysis: no concepts")
        return
    random = np.random.default_rng(seed).choice(pool, size=len(concept_ids))
    df = graph.distances(concept_ids, {"mapped": mapped, "random": random}, paths)
    if df.empty:
        print("Skipping geodesic analysis: no concept pair in the graph")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_dir / "geodesic_relsets.csv", index=False)
    summary = summarize(df, paths)
    summary.to_csv(output_dir / "geodesic_relsets_summary.csv", index=False)
    print(summary.to_string(index=False))
    plot(df, output_dir, paths)

    return summary
