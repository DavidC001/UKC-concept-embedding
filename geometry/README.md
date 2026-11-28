## Geometry visualizations

```bash
python data_build/build_geom.py --dataset UKC_lex_noroot_canon                   # once per graph
python geometry/run.py --dataset UKC_lex_noroot_canon --checkpoint <model.pt> --entity_to_id <entity_to_id.pickle>
```

`--dataset` (a folder of `data/graph`) is required: it selects both the hierarchy and the precomputed category
sets and vicinity matrix in `data/geometry/<NAME>/` ([data_build/README.md](../data_build/README.md)).

This folder contains intrinsic evaluations and diagnostic plots for the concept embeddings. The plots are created by [run.py](run.py) and saved under the output directory configured in the script.

### 1. `heatmap_hierarchy_lda.png`

This figure compares three matrices over the same set of hierarchy nodes: the shortest-path proximity in the hierarchy, the cosine similarity of the learned category directions on the original embeddings, and the cosine similarity of the same directions on shuffled embeddings.

The hierarchy matrix is computed from graph distance on the concept graph and converted into a proximity score. The cosine matrices are built by estimating one direction per node and then taking pairwise dot products between the normalized directions. The original embeddings should show stronger block structure than the shuffled baseline if the hierarchy is encoded geometrically.

`heatmap_direct_cosine.png` makes the same comparison with the cosine of the category concepts' own embeddings,
as trained and with the mean entity vector removed. Only the hierarchy (IS_A) proximity is used.

### 2. `hier_orthogonality_b.png`

This plot measures the angle between a child-to-parent difference vector and the parent direction for every valid hierarchy edge. For each edge, the code computes `cos(l_w - l_parent, l_parent)` for the original embeddings, for a random-parent baseline, and for shuffled embeddings.

Values near zero indicate that the child-parent displacement is close to orthogonal to the parent direction. The random-parent and shuffled curves are controls: they should not preserve the same regularity as the original curve if the hierarchy is genuinely reflected in the embedding space.

### 3. `hier_orthogonality_e.png`

This plot measures a second-order consistency relation along two consecutive hierarchy edges. For each child-parent-grandparent chain, the code computes `cos(l_w - l_parent, l_parent - l_grandparent)` and compares it against random-parent and shuffled baselines.

This checks whether the direction from grandparent to parent is aligned with the direction from parent to child. Again, the random and shuffled curves are the controls.

### 4. `feature_projection.png`

This figure reproduces the feature-projection experiment for binary hierarchy features. For each feature node, the members are split into train and test subsets, an LDA direction is fitted on the train subset, and the embeddings are projected onto that direction.

The plot shows the mean and standard deviation of the projections for train, test, and random samples, for both the original and shuffled embeddings. The y-axis is the normalized projection `g(y)^T \bar{\ell}_w / ||\bar{\ell}_w||^2`. If a feature is well represented, the test projections should stay close to the train projections, while the random baseline should be near zero.

### 5. `three_2d_plots_rotre_hierarchy.png`

This figure contains three 2D geometric views of selected animal/plant subtrees. It projects the whitened embeddings into low-dimensional subspaces spanned by learned LDA directions and shows both the concept directions and the descendant embeddings.

The panels visualize: `animal vs mammal`, `animal vs mammal -> bird`, and `plant -> animal vs mammal -> bird`. The purpose is to make the local hierarchy geometry interpretable, not to compute a new metric.

### 6. `two_3d_plots_rotre_hierarchy.png`

This figure shows two 3D views of the same hierarchy region. The first panel uses the directions for `mammal`, `bird`, and `fish` with `animal` as the higher-level direction; the second panel adds `reptile` and visualizes the simplex-like relation among the four directions.

The 3D views are a geometric illustration of how the learned concept directions are arranged relative to one another and how the corresponding embedding clouds sit around those directions.

### Output summary

`metrics_summary.json` is the only source of geometry numbers for other scripts:

- what it was computed from: `dataset`, `checkpoint`, `hierarchy_relation_type`, `inverse_relation`, `min_category_size`, `seed`;
- `heatmap`: Spearman correlation between hierarchy proximity and cosine over all category pairs (`rho_isa`: category
  directions, `rho_isa_shuffled`; `rho_isa_raw` / `rho_isa_centred`: concept embeddings), and `mean_cos_raw`;
- `orthogonality` (`b`, `e`) and `feature_projection`: the means of the values in the figures.

A run with only some `--experiments` adds its blocks to an existing summary computed from the same inputs.

`panels/{heatmap,featproj,hier2d}.png` hold single panels (cosine of the original embeddings, original feature
projection, `plant -> animal vs mammal -> bird`) for side-by-side comparisons.
