"""Usage-centroid WSD classifier over a frozen KGE concept table.

The context vector p = projector(x) is split into a KGE part p_k and a usage part p_e. A sense c scores

    s(c) = <p_k, k_c> + <p_e, a_c (W u_c + b) + (1 - a_c) g(k_c)>,    a_c = n_c / (n_c + tau)

k_c: frozen KGE vector (or a baseline table in its slot); u_c: unit-norm usage centroid, the mean training context
of c (n_c contexts); g: zero-init MLP from the KGE vector, the usage the graph predicts for a sense with little or no
usage. With prior "none", a_c = [n_c > 0] and there is no g (the plain sum).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from WSD.config import ModelConfig, UsageConfig
from WSD.model.concept_table import ConceptTable

# initial logit scale of a learned temperature
INIT_LOGIT_SCALE = 10.0


class Projector(nn.Module):
    """[norm] -> (layers - 1) x [Linear(hidden) -> Dropout -> swish] -> Linear(out) -> Dropout -> swish.
    One layer with BatchNorm is EWISER's head (Bevilacqua & Navigli 2020). The norm acts on the context features
    only; the KGE table never passes through the projector."""
    NORMS = {"batch": nn.BatchNorm1d, "layer": nn.LayerNorm}

    def __init__(self, input_dim, output_dim, layers=1, hidden_dim=1024, norm="batch", dropout=0.2):
        super().__init__()
        if layers < 1:
            raise ValueError("projector layers must be >= 1")
        if norm not in (*self.NORMS, "none"):
            raise ValueError(f"projector norm must be batch, layer or none, got {norm}")
        mods = [self.NORMS[norm](input_dim)] if norm != "none" else []
        dim = input_dim
        for _ in range(layers - 1):
            mods += [nn.Linear(dim, hidden_dim), nn.Dropout(dropout), nn.SiLU()]
            dim = hidden_dim
        mods += [nn.Linear(dim, output_dim), nn.Dropout(dropout), nn.SiLU()]
        self.net = nn.Sequential(*mods)

    def forward(self, x):
        return self.net(x)


class UsageClassifier(nn.Module):
    """Classifier with a frozen KGE table and a usage-centroid table, optionally with a learned usage prior."""
    PARTS = ("all", "kge", "usage")

    def __init__(
        self,
        table: ConceptTable,
        input_dim: int,
        model_config: ModelConfig,
        usage_config: UsageConfig,
        loo_dim=None,
        encoder_backbone=None,
        structured_logits=None,
    ):
        """loo_dim: width of the vectors the leave-one-out removes from the centroids (must be theirs)."""
        super().__init__()
        kge = table.embeddings
        num_concepts, self.kge_dim = int(kge.shape[0]), int(kge.shape[1])
        usage_dim = int(usage_config.dim)
        centroid_dim = int(table.centroids.shape[1])
        if usage_config.loo and loo_dim != centroid_dim:
            raise ValueError(f"leave-one-out removes {loo_dim}-d context vectors from {centroid_dim}-d usage centroids: "
                             "build the centroids and --data-file with the same encoder features")
        self.encoder_backbone = encoder_backbone
        self.structured_logits = structured_logits
        self.projector = Projector(
            input_dim, self.kge_dim + usage_dim,
            layers=model_config.projector_layers, hidden_dim=model_config.hidden_dim,
            norm=model_config.norm, dropout=model_config.dropout,
        )
        # the graph: never trained
        self.concept_embeddings = nn.Parameter(kge, requires_grad=False)

        # usage centroids: a frozen Parameter, not a buffer, so stage 2 can train it (EWISER trains its table there)
        if table.centroids.shape[0] != num_concepts:
            raise ValueError(f"centroids have {table.centroids.shape[0]} rows, the concept table {num_concepts}")
        self.gloss_emb = nn.Parameter(table.centroids.float(), requires_grad=False)
        self.gloss_proj = nn.Linear(centroid_dim, usage_dim)
        # the KGE rows' mean norm, so a zero baseline table still gets scaled usage vectors
        self._init_gloss_proj_pca(target_norm=table.kge_norm)
        self.register_buffer("usage_n", table.usage_counts.float())

        self.usage_loo = bool(usage_config.loo)
        self.usage_hide_prob = float(usage_config.hide_prob)
        self.usage_drop_prob = float(usage_config.drop_prob)
        self.kge_drop_prob = float(usage_config.kge_drop_prob)
        if usage_config.prior not in ("none", "mlp"):
            raise ValueError(f"Unknown usage prior: {usage_config.prior}")
        self.usage_prior = None
        if usage_config.prior == "mlp":
            k = self.kge_dim
            self.usage_prior = nn.Sequential(nn.Linear(k, 2 * k), nn.SiLU(), nn.Linear(2 * k, usage_dim))
            nn.init.zeros_(self.usage_prior[2].weight)
            nn.init.zeros_(self.usage_prior[2].bias)
            self.log_tau = nn.Parameter(torch.tensor(float(usage_config.tau_init)).log())

        # log of the logit scale; fixed at 0 (scale 1, EWISER) unless learned
        init = math.log(INIT_LOGIT_SCALE) if model_config.learned_temperature else 0.0
        self.temperature = nn.Parameter(torch.tensor(init), requires_grad=model_config.learned_temperature)

        # which part of the score to use (diagnostics on the best model; training always uses "all")
        self.parts = "all"

    # --- setup -------------------------------------------------------------------------------------------------

    @torch.no_grad()
    def _init_gloss_proj_pca(self, target_norm):
        """W, b such that W u + b = the top-k principal components of the centroids, rescaled so the usage rows
        have the KGE rows' mean norm. Rows without a centroid (all zero) are set to the mean first."""
        G = self.gloss_emb
        missing = G.abs().sum(dim=1) == 0
        mu = G[~missing].mean(dim=0)
        G[missing] = mu
        k = self.gloss_proj.out_features
        _, _, V = torch.pca_lowrank(G, q=k, center=True)          # V: [g, k]
        proj = (G - mu) @ V
        scale = target_norm / proj[~missing].norm(dim=1).mean().clamp_min(1e-12)
        self.gloss_proj.weight.copy_(scale * V.t())
        self.gloss_proj.bias.copy_(-scale * (mu @ V))
        print(f"Usage centroids: {int(missing.sum())} concepts without usage start at the mean; PCA init to norm {target_norm:.3f}")

    @torch.no_grad()
    def unfreeze_centroids(self):
        """Stage 2: train the centroid table. A frozen copy keeps the leave-one-out exact: the context's own
        contribution is removed from the original mean, and the learned shift U - U0 is added on top."""
        # not persistent: the best weights may come from stage 1, whose state dict has no such entry
        self.register_buffer("centroids0", self.gloss_emb.detach().clone(), persistent=False)
        self.gloss_emb.requires_grad_(True)

    @property
    def logit_scale(self):
        return self.temperature.exp()

    # --- scoring -----------------------------------------------------------------------------------------------

    def encode(self, batch):
        if "embedding" in batch:
            return batch["embedding"]
        if self.encoder_backbone is None:
            raise RuntimeError("batch has no precomputed embedding and the model has no encoder")
        return self.encoder_backbone(batch["input_ids"], batch["attention_mask"], batch["target_mask"])

    def _usage_scores(self, pe, x, labels):
        """<p_e, usage vector of c> for every concept [B, N], with leave-one-out / hiding of the gold in training."""
        W, b, G, n = self.gloss_proj.weight, self.gloss_proj.bias, self.gloss_emb, self.usage_n
        # obs[i, c] = <pe_i, W u_c + b> with u_c the unit-norm centroid
        peW = pe @ W                                            # [B, g]
        pb = pe @ b                                             # [B]
        obs = peW @ F.normalize(G, dim=1).t() + pb[:, None]     # observed-usage scores [B, N]
        has = (n > 0).float()
        if self.parts == "usage":
            return obs * has                                    # observed usage only, no graph prior
        if self.usage_prior is None:
            tau, prior = None, None
            extra = has * obs
        else:
            tau = self.log_tau.exp()
            alpha = n / (n + tau)
            prior = pe @ self.usage_prior(self.concept_embeddings).t()   # [B, N]
            extra = alpha * obs + (1 - alpha) * prior

        if self.training and labels is not None and (self.usage_loo or self.usage_hide_prob > 0):
            bi = torch.nonzero(labels >= 0, as_tuple=True)[0]
            if bi.numel():
                j = labels[bi]
                extra = extra.index_put((bi, j), self._gold_usage_scores(bi, j, peW, pb, obs, prior, tau, x))
        return extra

    def _gold_usage_scores(self, bi, j, peW, pb, obs, prior, tau, x):
        """Usage score of the gold sense j of each labelled row bi as if this context were not in training: its
        count drops by one (leave-one-out) and, with probability hide_prob, to zero (unseen sense)."""
        G, nj = self.gloss_emb, self.usage_n[j]
        nnew = nj - 1 if self.usage_loo else nj.clone()
        if self.usage_hide_prob > 0:
            nnew = torch.where(torch.rand_like(nnew) < self.usage_hide_prob, torch.zeros_like(nnew), nnew)
        nnew = nnew.clamp_min(0)

        if self.usage_loo:
            # centroid without this context: (n u - x) / (n - 1); in stage 2 from the original means, plus the
            # learned shift of the table
            G0 = getattr(self, "centroids0", None)
            base = G[j] if G0 is None else G0[j]
            u = (nj[:, None] * base - x[bi]) / nnew.clamp_min(1)[:, None]
            if G0 is not None:
                u = u + (G[j] - G0[j])
            obs_j = (peW[bi] * F.normalize(u, dim=1)).sum(1) + pb[bi]
        else:
            obs_j = obs[bi, j]

        if prior is None:
            return (nnew > 0).float() * obs_j
        a = nnew / (nnew + tau)
        return a * obs_j + (1 - a) * prior[bi, j]

    def score(self, batch):
        x = self.encode(batch)
        p = self.projector(x)

        if self.training and (self.usage_drop_prob > 0 or self.kge_drop_prob > 0):
            # zero the usage (or the KGE) part of the context vector for some examples: with a dot product this
            # scores those examples against the other part only
            r = torch.rand(p.shape[0], 1, device=p.device)
            drop_usage = r < self.usage_drop_prob
            drop_kge = (r >= self.usage_drop_prob) & (r < self.usage_drop_prob + self.kge_drop_prob)
            scale = torch.ones_like(p)
            scale[:, self.kge_dim:] = (~drop_usage).to(p.dtype)
            scale[:, :self.kge_dim] = (~drop_kge).to(p.dtype)
            p = p * scale

        pk, pe = p[:, :self.kge_dim], p[:, self.kge_dim:]
        if self.parts == "kge":
            pe = torch.zeros_like(pe)                           # the usage term is then exactly 0
        usage = self._usage_scores(pe, batch.get("x_frozen", x), batch.get("labels"))
        if self.parts == "usage":
            return usage
        return pk @ self.concept_embeddings.t() + usage

    def forward(self, batch):
        if self.parts not in self.PARTS:
            raise ValueError(f"parts must be one of {self.PARTS}")
        scores = self.score(batch)
        if self.structured_logits is not None:
            # linear in the scores, so it commutes with the logit scale applied in the loss
            scores = self.structured_logits(scores)
        return scores
