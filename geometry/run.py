"""Entry point for hierarchy geometry analysis on RoTE embeddings."""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import seaborn as sns
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_build.geom_utils.hierarchy import build_hierarchy_graph, graph_roots  # noqa: E402
from data_build.geom_utils.store import load_geometry, relations_csv  # noqa: E402
from data_build.geom_utils.vicinity import proximity  # noqa: E402

from hierarchy import (
    descendant_indices,
    find_child_by_label,
    load_concepts,
)
from load_rotre_embeddings import (
    build_vocab_list,
    load_embeddings,
    load_entity_to_index,
    whiten_embeddings,
)
from metrics import (
    compute_orthogonality_metrics,
    compute_projection_feature_stats,
    concept_cosine,
    cosine_matrix_from_dirs,
    estimate_dirs,
    offdiag_spearman,
    offdiag_values,
    save_json,
)
from visualizations import (
    plot_heatmaps,
    plot_orthogonality_curves,
    plot_projection_feature_figure,
    run_visual_2d,
    run_visual_3d,
)


sns.set_theme(context="paper", style="white", palette="colorblind", font="DejaVu Sans")


def _mean(values: list) -> float | None:
    return float(np.mean(values)) if values else None


def main(args: argparse.Namespace) -> None:
    # fails here, before any work, if data_build/build_geom.py has not been run for this graph
    geom = load_geometry(args.dataset, args.hierarchy_relation_type, args.inverse_relation, args.min_category_size)

    out_dir = Path(args.output_dir)
    panel_dir = out_dir / "panels"
    summary_path = out_dir / "metrics_summary.json"
    experiments = {
        experiment.strip().lower()
        for experiment in args.experiments.split(",")
        if experiment.strip()
    }
    run_all = "all" in experiments
    plot_tag = "_inverse" if args.inverse_relation else ""

    # what the numbers were computed from; a run of some experiments only adds to a summary with the same
    provenance = {
        "dataset": args.dataset,
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "hierarchy_relation_type": args.hierarchy_relation_type,
        "inverse_relation": bool(args.inverse_relation),
        "min_category_size": args.min_category_size,
        "seed": args.seed,
    }
    previous = {}
    if not run_all and summary_path.exists():
        previous = json.loads(summary_path.read_text())
        differing = [k for k, v in provenance.items() if previous.get(k) != v]
        if differing:
            raise SystemExit(f"ERROR: {summary_path} was computed with a different (or unrecorded) {differing}.\n"
                             "Run --experiments all, or choose another --output_dir.")
    os.makedirs(out_dir, exist_ok=True)

    print("Loading embeddings and hierarchy...")
    ent2idx = load_entity_to_index(args.entity_to_id)
    emb = load_embeddings(args.checkpoint, map_location="cpu")
    g_whitened, _, _ = whiten_embeddings(emb)

    # compute permutated version to have a baseline where no correlation structure is preserved, but the distribution of values is the same
    perm = torch.randperm(g_whitened.shape[0], generator=torch.Generator().manual_seed(args.seed))
    g_shuffled = g_whitened[perm]

    concepts_df = load_concepts(args.concepts_csv)
    hgraph = build_hierarchy_graph(relations_csv(args.dataset), relation_type=args.hierarchy_relation_type, inverse=args.inverse_relation)
    roots = graph_roots(hgraph)
    
    # print number of roots
    print(f"Found {len(roots)} roots in the hierarchy graph.")
    print("Root IDs and labels:")
    for r in roots:
        label = concepts_df.loc[concepts_df.id == r, "label"].values
        label_str = label[0] if len(label) > 0 else "Unknown"
        print(f" - ID: {r}, Label: {label_str}")

    # take subtrees of the animal and plant roots for focused analysis and visualization
    animal_root =  args.animal_root_id
    plant_root = args.plant_root_id


    node_members = geom.node_members
    print(f"Loaded node sets for {len(node_members)} nodes in the hierarchy with at least {args.min_category_size} members.")

    dirs_original = estimate_dirs(g_whitened, ent2idx, node_members)
    dirs_shuffled = estimate_dirs(g_shuffled, ent2idx, node_members)

    kept_nodes = sorted([n for n in node_members.keys() if n in dirs_original and n in dirs_shuffled])

    summary = {
        **previous,
        **provenance,
        "num_total_nodes_with_members": len(node_members),
        "num_nodes_with_dirs_original": len(dirs_original),
        "num_nodes_used_for_metrics": len(kept_nodes),
        "animal_root": int(animal_root),
        "plant_root": int(plant_root),
    }

    """
    Compute the heatmap of cosine similarities between category directions, and compare it to the proximity in the hierarchy (shortest path distance).
    """
    if run_all or "heatmap" in experiments:
        cos_lda_original = cosine_matrix_from_dirs(kept_nodes, dirs_original, version="lda")
        cos_lda_shuffled = cosine_matrix_from_dirs(kept_nodes, dirs_shuffled, version="lda")
        row = {n: i for i, n in enumerate(geom.nodes)}
        rows = [row[n] for n in kept_nodes]
        dist_prox = proximity(geom.hops[np.ix_(rows, rows)])

        plot_heatmaps(
            out_dir / f"heatmap_hierarchy_lda{plot_tag}.png",
            [dist_prox, cos_lda_original, cos_lda_shuffled],
            ["Hierarchy: shortest-path proximity", "Hierarchy: cosine original", "Hierarchy: cosine shuffled"],
            panel_path=panel_dir / f"heatmap{plot_tag}.png",
        )

        # the same comparison for the category concepts' own embeddings, as trained and mean-centred
        own = [i for i, n in enumerate(kept_nodes) if str(n) in ent2idx]
        own_emb = emb.double()[[ent2idx[str(kept_nodes[i])] for i in own]]
        own_prox = dist_prox[np.ix_(own, own)]
        cos_raw = concept_cosine(own_emb)
        cos_centred = concept_cosine(own_emb - emb.double().mean(0, keepdim=True))

        summary["heatmap"] = {
            "n_categories": len(kept_nodes),
            "rho_isa": offdiag_spearman(dist_prox, cos_lda_original),
            "rho_isa_shuffled": offdiag_spearman(dist_prox, cos_lda_shuffled),
            "rho_isa_raw": offdiag_spearman(own_prox, cos_raw),
            "rho_isa_centred": offdiag_spearman(own_prox, cos_centred),
            "mean_cos_raw": float(offdiag_values(cos_raw).mean()),
        }
        plot_heatmaps(
            out_dir / f"heatmap_direct_cosine{plot_tag}.png",
            [own_prox, cos_raw, cos_centred],
            [
                "Hierarchy: shortest-path proximity",
                f"cosine of embeddings, raw (rho {summary['heatmap']['rho_isa_raw']:.2f})",
                f"cosine, mean removed (rho {summary['heatmap']['rho_isa_centred']:.2f})",
            ],
        )


    """
    Compute orthogonality metrics for category directions, comparing original vs shuffled embeddings, and parent vs random parent.
    """
    if run_all or "orthogonality" in experiments:
        metrics = compute_orthogonality_metrics(
            hgraph=hgraph,
            sorted_nodes=kept_nodes,
            dirs_original=dirs_original,
            dirs_shuffled=dirs_shuffled,
            version="lda",
            seed=args.seed,
        )

        plot_orthogonality_curves(
            out_dir / f"hier_orthogonality_b{plot_tag}.png",
            metrics,
            key="b",
            title=r"cos(l_w - l_parent, l_parent)",
        )
        plot_orthogonality_curves(
            out_dir / f"hier_orthogonality_e{plot_tag}.png",
            metrics,
            key="e",
            title=r"cos(l_w - l_parent, l_parent - l_grandparent)",
        )
        summary["orthogonality"] = {
            key: {name: _mean(values) for name, values in metrics[key].items()} for key in ("b", "e")
        }


    """
    Compute and plot metrics on binary features
    """
    if run_all or "feature_projection" in experiments:
        proj_stats = compute_projection_feature_stats(
            g_whitened=g_whitened,
            g_shuffled=g_shuffled,
            ent2idx=ent2idx,
            node_members=node_members,
            feature_nodes=kept_nodes,
            seed=args.seed,
            train_ratio=args.feature_train_ratio,
            random_sample_size=args.feature_random_sample_size,
        )
        plot_projection_feature_figure(
            out_dir / f"feature_projection{plot_tag}.png", proj_stats, panel_path=panel_dir / f"featproj{plot_tag}.png"
        )
        summary["feature_projection"] = {
            "num_features": len(proj_stats["nodes"]),
            **{
                f"{space}_{split}_mean_global": _mean(proj_stats[space][f"{split}_mean"])
                for space in ("original", "shuffled")
                for split in ("train", "test", "random")
            },
        }


    """
    Plot 2D and 3D visualizations of the animal and plant subtrees, highlighting the positions of the category directions for the main categories 
    (animal, plant, mammal, bird, fish, reptile).
    """
    if run_all or "visualization" in experiments:
        print("Running 2D and 3D visualizations of the animal and plant subtrees...")
        id_to_label = {str(int(r.id)): str(r.label).lower() for r in concepts_df.itertuples(index=False)}
        vocab_list = build_vocab_list(emb.shape[0], ent2idx, id_to_label=id_to_label)

        mammals_id = find_child_by_label(hgraph, concepts_df, animal_root, "mammal")
        birds_id = find_child_by_label(hgraph, concepts_df, animal_root, "bird")
        fish_id = find_child_by_label(hgraph, concepts_df, animal_root, "fish")
        reptile_id = find_child_by_label(hgraph, concepts_df, animal_root, "reptile")

        ids = {
            "animal": animal_root,
            "plant": plant_root,
            "mammal": mammals_id,
            "bird": birds_id,
            "fish": fish_id,
            "reptile": reptile_id,
        }

        summary.update(mammal_node=mammals_id, bird_node=birds_id, fish_node=fish_id, reptile_node=reptile_id)

        missing = [k for k, v in ids.items() if v not in dirs_original]
        if missing:
            print(
                "Missing directional estimates for: " + ", ".join(missing) +
                ". Try lowering --min_category_size."
            )
        else:
            idx_sets = {
                name: descendant_indices(node, hgraph, ent2idx, max_depth=5) for name, node in ids.items()
            }

            run_visual_2d(
                out_dir / f"three_2d_plots_rotre_hierarchy{plot_tag}.png",
                g_whitened,
                vocab_list,
                idx_sets,
                dirs_original,
                ids,
                panel_path=panel_dir / f"hier2d{plot_tag}.png",
            )

            run_visual_3d(
                out_dir / f"two_3d_plots_rotre_hierarchy{plot_tag}.png",
                g_whitened,
                idx_sets,
                dirs_original,
                ids,
            )

    save_json(summary_path, summary)

    print("Saved outputs to:", out_dir)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="data/KGEmodels/legacy/RotE/model.pt")
    parser.add_argument("--entity_to_id", type=str, default="data/KGEmodels/legacy/RotE/entity_to_id.pickle")
    
    parser.add_argument("--concepts_csv", type=str, default="data/sources/ukc/concepts.csv")
    parser.add_argument("--dataset", type=str, required=True,
                        help="graph to analyse, a folder of data/graph; needs data_build/build_geom.py run for it")
    
    parser.add_argument("--hierarchy_relation_type", type=int, default=20)
    parser.add_argument("--inverse_relation", action="store_true", help="If set, will invert the hierarchy relation type for analysis.")
    
    parser.add_argument("--animal_root_id", type=int, default=37)
    parser.add_argument("--plant_root_id", type=int, default=38)
    
    parser.add_argument("--min_category_size", type=int, default=25)
    parser.add_argument("--feature_train_ratio", type=float, default=0.7)
    parser.add_argument("--feature_random_sample_size", type=int, default=20000)
    
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--output_dir", type=str, default="kge_runs/pipelines/geometry/outputs")
    
    # what experiments to run, for example, "all" or "heatmap,orthogonality,feature_projection,visualization"
    parser.add_argument("--experiments", type=str, default="all")
    
    return parser


if __name__ == "__main__":
    main(build_parser().parse_args())
