"""Geometry of the KGE path of trained projectors: how each one maps concept embeddings into soft-token space.

For a sample of held-out concepts (stratified by POS), with X the KGE embeddings (128-d) and Y the KGE-path soft tokens
(the 4 unit-normalised tokens concatenated, 4*d_model), it reports per projector:
  - linear_r2: held-out R^2 of the best affine map X -> Y (ridge, fitted on training concepts); 1 = the map is affine
  - similarity_r2 / dist_corr: how much of Y's pairwise geometry a rotation + uniform scaling of X explains
    (Pearson of pairwise distances; a similarity transform gives 1), and ratio_cv = std/mean of d_Y/d_X (0 = conformal)
  - knn_overlap@10, trustworthiness@10, triplet_flip: neighbour swaps (does the order of who is closer change?)
  - eff_dim: participation ratio of the singular values; mean_cos: mean pairwise cosine (cone / anisotropy)
  - jacobian: on the pre-normalisation output, spread of the local linear map across concepts (cos to the mean
    Jacobian, 1 = globally linear) and the anisotropy of its singular values (condition number of the top-128)
  - word: cosine between the KGE-path token and the concept's own word-path token, and with the nearest vocabulary
    embedding (how far the embedding's tokens sit from where the word lives)
  - silhouette by POS and by coarse noun category (animal, plant, person, ...), in X and in Y
Plots: t-SNE and PCA of X and of each Y, coloured by category, plus a t-SNE of each Y coloured by the position of the
concept in the t-SNE of X (smooth colours = neighbourhoods kept; speckle = concepts swapped places).

python -m steering.experiments.projector_geometry --runs MLP=steering/outputs/graphs/noroot_atte128_1b ...
"""

from __future__ import annotations

import argparse
import json
from collections import deque
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.manifold import TSNE, trustworthiness
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors

from steering.config import SteeringConfig
from steering.data import encode_words, load_concept_table, split_concepts
from steering.evaluate import concept_pos
from steering.model.projector import GatedFusionProjector

CATEGORIES = {  # lowest-id UKC concept per WordNet-like top category; first match up the IS_A chain wins
    "animal": 37, "plant": 38, "person": 36, "food": 41, "artifact": 42, "location": 50, "substance": 40,
    "feeling": 49, "act": 58, "event": 56, "communication": 63, "cognition": 45, "group": 59, "attribute": 47,
}
HYPONYM = 20


def noun_categories(relations_csv: Path, concept_ids: list[str]) -> dict[str, str]:
    r = pd.read_csv(relations_csv, usecols=["relation_type", "src_con_id", "trg_con_id"])
    r = r[r.relation_type == HYPONYM]
    parents: dict[int, list[int]] = {}
    for s, t in zip(r.src_con_id, r.trg_con_id):
        parents.setdefault(int(t), []).append(int(s))
    rank = {v: i for i, v in enumerate(CATEGORIES.values())}
    name = {v: k for k, v in CATEGORIES.items()}
    out = {}
    for cid in concept_ids:
        seen, q, hits = set(), deque([int(cid)]), []
        while q:
            x = q.popleft()
            if x in rank:
                hits.append(x)
            for p in parents.get(x, []):
                if p not in seen:
                    seen.add(p)
                    q.append(p)
        if hits:
            out[cid] = name[min(hits, key=rank.get)]
    return out


def load_projector(path: Path) -> tuple[GatedFusionProjector, dict]:
    ck = torch.load(path, map_location="cpu")
    sd = ck["projector"]
    d_model = sd["word_pos"].shape[1]
    p = GatedFusionProjector(ck["in_dim"], d_model, ck["num_soft_tokens"], ck["projector_hidden"],
                             max_word_tokens=ck["fusion"]["max_word_tokens"], linear=ck.get("projector_linear", False),
                             linear_norm=ck.get("projector_linear_norm", False), no_bias=ck.get("projector_no_bias", False))
    p.load_state_dict(sd)
    return p.eval(), ck


def kge_path(p, x):
    """Pre-normalisation output (B, k, d) and the unit-normalised soft tokens."""
    raw = p.soft_head(p.backbone(x)).view(x.shape[0], p.num_soft_tokens, p.d_model)
    return raw, F.normalize(raw, dim=-1)


def pdist_sample(a, b, n_pairs, rng):
    i, j = rng.integers(0, len(a), n_pairs), rng.integers(0, len(a), n_pairs)
    keep = i != j
    i, j = i[keep], j[keep]
    return np.linalg.norm(a[i] - a[j], axis=1), np.linalg.norm(b[i] - b[j], axis=1)


def geometry(X, Y, rng, k=10):
    Xc, Yc = X - X.mean(0), Y - Y.mean(0)
    dx, dy = pdist_sample(Xc, Yc, 200_000, rng)
    ratio = dy / np.clip(dx, 1e-8, None)
    # similarity transform: best rotation + uniform scale of X into Y (orthogonal Procrustes on the top-dims of Y)
    U, S, Vt = np.linalg.svd(Xc.T @ Yc, full_matrices=False)
    R = U @ Vt
    s = S.sum() / (Xc ** 2).sum()
    sim_r2 = 1 - ((Yc - s * Xc @ R) ** 2).sum() / (Yc ** 2).sum()
    nx = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X, return_distance=False)[:, 1:]
    ny = NearestNeighbors(n_neighbors=k + 1).fit(Y).kneighbors(Y, return_distance=False)[:, 1:]
    overlap = np.mean([len(set(a) & set(b)) / k for a, b in zip(nx, ny)])
    a, b, c = (rng.integers(0, len(X), 100_000) for _ in range(3))
    flip = np.mean(np.sign(np.linalg.norm(X[a] - X[b], axis=1) - np.linalg.norm(X[a] - X[c], axis=1))
                   != np.sign(np.linalg.norm(Y[a] - Y[b], axis=1) - np.linalg.norm(Y[a] - Y[c], axis=1)))
    sv = np.linalg.svd(Yc, compute_uv=False)
    Yn = Y / np.linalg.norm(Y, axis=1, keepdims=True)
    cos = Yn @ Yn.T
    return dict(similarity_r2=float(sim_r2), dist_corr=float(np.corrcoef(dx, dy)[0, 1]),
                ratio_cv=float(ratio.std() / ratio.mean()), **{f"knn_overlap@{k}": float(overlap)},
                **{f"trustworthiness@{k}": float(trustworthiness(X, Y, n_neighbors=k))},
                triplet_flip=float(flip), eff_dim=float(sv.sum() ** 2 / (sv ** 2).sum()),
                mean_cos=float(cos[np.triu_indices(len(Y), 1)].mean()))


def jacobian_stats(p, x, n=100):
    Js = []
    f = lambda e: p.soft_head(p.backbone(e[None]))[0]
    for e in x[:n]:
        Js.append(torch.autograd.functional.jacobian(f, e, vectorize=True, strategy="forward-mode").reshape(-1))  # (k*d*in,)
    J = torch.stack(Js).detach()
    mean = J.mean(0, keepdim=True)
    cos_mean = F.cosine_similarity(J, mean).numpy()
    conds = []
    for j in J[:30]:
        sv = torch.linalg.svdvals(j.view(-1, x.shape[1]))
        conds.append(float(sv[0] / sv[-1].clamp(min=1e-8)))
    norms = J.norm(dim=1)
    return dict(jac_cos_to_mean=float(cos_mean.mean()), jac_cos_to_mean_min=float(cos_mean.min()),
                jac_norm_cv=float(norms.std() / norms.mean()), jac_condition=float(np.median(conds)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="NAME=run_dir (with projector_soft_token.pt)")
    ap.add_argument("--kge-checkpoint", type=Path, default=Path("data/KGEmodels/lexnoroot_r128/AttE/model.pt"))
    ap.add_argument("--entity-to-id", type=Path, default=Path("data/KGEmodels/lexnoroot_r128/AttE/entity_to_id.pickle"))
    ap.add_argument("--concept-filter", type=Path, default=Path("data/KGEmodels/legacy/RotE/entity_to_id.pickle"))
    ap.add_argument("--per-pos", type=int, default=1000)
    ap.add_argument("--fit-n", type=int, default=20000, help="training concepts for the affine fit")
    ap.add_argument("--output-dir", type=Path, default=Path("steering/outputs/graphs/projector_geometry"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    cfg = SteeringConfig(concept_checkpoint=args.kge_checkpoint, entity_to_id=args.entity_to_id, device=args.device)
    cfg.concept_filter = args.concept_filter
    df, emb = load_concept_table(cfg)
    split = split_concepts(df, cfg)
    test = split["test"].assign(pos=lambda d: d.concept_id.astype(str).map(concept_pos(cfg))).dropna(subset=["pos"])
    test = pd.concat([g.sample(n=min(args.per_pos, len(g)), random_state=0) for _, g in test.groupby("pos")]).reset_index(drop=True)
    cats = noun_categories(cfg.concept_relations_csv, test.concept_id.astype(str).tolist())
    test["category"] = [cats.get(str(c), "other") if p == "noun" else p for c, p in zip(test.concept_id, test.pos)]
    print(test.pos.value_counts().to_dict(), test.category.value_counts().to_dict())
    fit = split["train"].sample(n=args.fit_n, random_state=0)
    X = torch.tensor(emb[test.emb_idx.to_numpy()], dtype=torch.float32)
    Xfit = torch.tensor(emb[fit.emb_idx.to_numpy()], dtype=torch.float32)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    projs = {}
    for spec in args.runs:
        name, d = spec.split("=", 1)
        projs[name] = load_projector(Path(d) / "projector_soft_token.pt")
    llm_name = next(iter(projs.values()))[1]["llm_name"]
    tok = AutoTokenizer.from_pretrained(llm_name)
    tok.pad_token = tok.pad_token or tok.eos_token
    vocab = AutoModelForCausalLM.from_pretrained(llm_name, torch_dtype=torch.float32).get_input_embeddings().weight.detach()
    vocab_n = F.normalize(vocab, dim=-1).to(args.device)
    enc = encode_words(tok, test.label.tolist(), 8)
    wemb = vocab[enc["word_ids"]]
    m = enc["word_mask"][..., None].float()
    w = (wemb * m).sum(1) / m.sum(1)

    Xn = X.numpy()
    spaces, metrics = {"KGE input": Xn}, {}
    for name, (p, ck) in projs.items():
        with torch.no_grad():
            _, Yt = kge_path(p, X)
            _, Yfit = kge_path(p, Xfit)
            word = F.normalize(w[:, None] + p.word_out(w)[:, None] + p.word_pos, dim=-1)
            g = torch.sigmoid(p.gate(torch.cat([p.backbone(X), p.word_norm(w)], -1)))
            cos_word = (Yt * word).sum(-1).mean(1)
            near_vocab = torch.cat([(Yt[i : i + 256].to(args.device) @ vocab_n.T).amax(-1).cpu() for i in range(0, len(Yt), 256)]).mean(1)
        Y = Yt.reshape(len(X), -1).numpy()
        r = Ridge(alpha=1e-2).fit(Xfit.numpy(), Yfit.reshape(len(Xfit), -1).numpy())
        res = Y - r.predict(Xn)
        lin_r2 = 1 - (res ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum()
        mt = dict(linear_r2=float(lin_r2), **geometry(Xn, Y, rng), **jacobian_stats(p, X),
                  cos_kge_token_to_word_token=float(cos_word.mean()), max_cos_to_vocab=float(near_vocab.mean()),
                  gate_mean=float(g.mean()))
        for col in ["pos", "category"]:
            lab = test[col].to_numpy() if col == "pos" else test.category.to_numpy()
            sel = test.pos.to_numpy() == "noun" if col == "category" else np.ones(len(test), bool)
            sel &= lab != "other"
            mt[f"silhouette_{col}"] = float(silhouette_score(Y[sel], lab[sel], metric="cosine"))
        for pos in ["noun", "adj", "verb", "adv"]:
            s = test.pos.to_numpy() == pos
            mt[f"cos_word_{pos}"] = float(cos_word[s].mean())
        metrics[name] = mt
        spaces[name] = Y
        print(name, json.dumps({k: round(v, 3) for k, v in mt.items()}))
    lab = test.category.to_numpy()
    sel = (test.pos.to_numpy() == "noun") & (lab != "other")
    metrics["KGE input"] = dict(silhouette_pos=float(silhouette_score(Xn, test.pos, metric="cosine")),
                                silhouette_category=float(silhouette_score(Xn[sel], lab[sel], metric="cosine")),
                                eff_dim=float((lambda sv: sv.sum() ** 2 / (sv ** 2).sum())(np.linalg.svd(Xn - Xn.mean(0), compute_uv=False))))
    json.dump(metrics, open(args.output_dir / "metrics.json", "w"), indent=1)

    # 2D embeddings
    coords = {}
    for name, Z in spaces.items():
        Zp = PCA(n_components=50, random_state=0).fit_transform(Z)
        coords[name] = dict(tsne=TSNE(perplexity=30, init="pca", random_state=0, n_jobs=-1).fit_transform(Zp),
                            pca=Zp[:, :2])
        print("2D done", name)
    out = test[["concept_id", "label", "pos", "category"]].copy()
    for name, c in coords.items():
        for kind, v in c.items():
            out[f"{name}|{kind}|x"], out[f"{name}|{kind}|y"] = v[:, 0], v[:, 1]
    out.to_csv(args.output_dir / "coords.csv", index=False)

    names = list(spaces)
    palette = dict(zip(sorted(set(test.category)), plt.cm.tab20.colors))
    for kind in ["tsne", "pca"]:
        fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 4.4))
        for ax, name in zip(axes, names):
            v = coords[name][kind]
            for c, col in palette.items():
                s = test.category.to_numpy() == c
                ax.scatter(v[s, 0], v[s, 1], s=2, color=col, label=c, alpha=0.7, rasterized=True)
            ax.set_title(name, fontsize=10)
            ax.set_xticks([]); ax.set_yticks([])
        axes[-1].legend(markerscale=5, fontsize=7, bbox_to_anchor=(1.02, 1), loc="upper left")
        fig.tight_layout()
        fig.savefig(args.output_dir / f"{kind}_category.png", dpi=130)
        plt.close(fig)
    # colour by position in the KGE t-SNE
    base = coords["KGE input"]["tsne"]
    b = (base - base.min(0)) / (base.max(0) - base.min(0))
    col = np.stack([b[:, 0], 0.5 * np.ones(len(b)), b[:, 1]], 1)
    fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 4.4))
    for ax, name in zip(axes, names):
        v = coords[name]["tsne"]
        ax.scatter(v[:, 0], v[:, 1], s=2, c=col, rasterized=True)
        ax.set_title(name, fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(args.output_dir / "tsne_kge_position.png", dpi=130)
    plt.close(fig)
    print("Saved", args.output_dir)


if __name__ == "__main__":
    main()
