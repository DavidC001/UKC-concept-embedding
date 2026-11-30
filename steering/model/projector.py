from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConceptProjector(nn.Module):
    """Shared MLP backbone mapping a KGE concept embedding into the LLM, with two heads.

    Head outputs are unit directions times a learned scalar norm, so the per-concept
    information lives in the direction and the magnitude stays in a sane range.
    """

    def __init__(
        self,
        in_dim: int,
        d_model: int,
        num_soft_tokens: int = 4,
        hidden: int = 1024,
        soft_init_norm: float = 1.0,
        residual_init_norm: float = 1.0,
        linear: bool = False,
        linear_norm: bool = False,
        no_bias: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_soft_tokens = num_soft_tokens
        if no_bias and linear:  # --projector-linear --projector-no-bias: soft tokens = normalize(M e), scale-invariant in e
            self.backbone = nn.Sequential(nn.Linear(in_dim, hidden, bias=False))
        elif no_bias and not linear_norm:  # --projector-no-bias alone: the MLP with no bias anywhere (LayerNorm included)
            self.backbone = nn.Sequential(
                nn.LayerNorm(in_dim, bias=False),
                nn.Linear(in_dim, hidden, bias=False),
                nn.GELU(),
                nn.Linear(hidden, hidden, bias=False),
                nn.GELU(),
            )
        elif no_bias:
            raise ValueError("--projector-no-bias is not implemented with --projector-linear-norm")
        elif linear_norm:  # --projector-linear-norm: the MLP backbone without its GELUs (LayerNorm, then affine)
            self.backbone = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, hidden), nn.Linear(hidden, hidden))
        elif linear:  # --projector-linear: backbone + head compose to one affine map of the KGE embedding
            self.backbone = nn.Sequential(nn.Linear(in_dim, hidden))
        else:
            self.backbone = nn.Sequential(
                nn.LayerNorm(in_dim),
                nn.Linear(in_dim, hidden),
                nn.GELU(),
                nn.Linear(hidden, hidden),
                nn.GELU(),
            )
        self.soft_head = nn.Linear(hidden, num_soft_tokens * d_model, bias=not no_bias)
        self.residual_head = nn.Linear(hidden, d_model)
        self.soft_log_norm = nn.Parameter(torch.tensor(float(soft_init_norm)).log())
        self.residual_log_norm = nn.Parameter(torch.tensor(float(residual_init_norm)).log())

    def soft_tokens(self, emb: torch.Tensor) -> torch.Tensor:
        """(B, in_dim) -> (B, num_soft_tokens, d_model)"""
        out = self.soft_head(self.backbone(emb)).view(emb.shape[0], self.num_soft_tokens, self.d_model)
        return F.normalize(out, dim=-1) * self.soft_log_norm.exp()

    def residual_direction(self, emb: torch.Tensor) -> torch.Tensor:
        """(B, in_dim) -> (B, d_model), unit norm (used by the auxiliary cosine loss)."""
        return F.normalize(self.residual_head(self.backbone(emb)), dim=-1)

    def residual(self, emb: torch.Tensor) -> torch.Tensor:
        """(B, in_dim) -> (B, d_model) steering vector added to the residual stream."""
        return self.residual_direction(emb) * self.residual_log_norm.exp()


class FusionProjector(ConceptProjector):
    """Soft tokens from the KGE embedding *and* the concept's word, mixed by a small transformer.

    The word arrives as the frozen LLM input embeddings of its tokens (" word", padded), never as text in the prompt.
    k query tokens (learned + a projection of the KGE backbone output) attend jointly over themselves and the word
    tokens; their outputs become the soft tokens. Either input can be dropped (per example):
      - KGE dropped: the backbone output is replaced by a learned null vector,
      - word dropped: all word tokens are masked; a learned null token keeps the attention well defined.
    Dropping during training (modality dropout) keeps both paths useful and gives word-only / KGE-only ablations at test time.
    The residual head of ConceptProjector is kept unchanged.
    """

    def __init__(
        self,
        in_dim: int,
        d_model: int,
        num_soft_tokens: int = 4,
        hidden: int = 1024,
        soft_init_norm: float = 1.0,
        residual_init_norm: float = 1.0,
        layers: int = 2,
        heads: int = 8,
        max_word_tokens: int = 8,
    ) -> None:
        super().__init__(in_dim, d_model, num_soft_tokens, hidden, soft_init_norm, residual_init_norm)
        del self.soft_head  # replaced by the fusion path
        self.hidden = hidden
        self.max_word_tokens = max_word_tokens
        self.null_kge = nn.Parameter(torch.zeros(hidden))
        self.query_base = nn.Parameter(torch.randn(num_soft_tokens, hidden) * 0.02)
        self.query_head = nn.Linear(hidden, num_soft_tokens * hidden)
        self.word_in = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, hidden))
        self.word_pos = nn.Parameter(torch.randn(max_word_tokens, hidden) * 0.02)
        self.null_word = nn.Parameter(torch.randn(1, hidden) * 0.02)
        # type embeddings: 0 query, 1 word, 2 null word
        self.type_emb = nn.Parameter(torch.randn(3, hidden) * 0.02)
        layer = nn.TransformerEncoderLayer(hidden, heads, dim_feedforward=4 * hidden, dropout=0.1, activation="gelu", batch_first=True, norm_first=True)
        self.fusion = nn.TransformerEncoder(layer, layers)
        self.out_norm = nn.LayerNorm(hidden)
        self.out = nn.Linear(hidden, d_model)

    def soft_tokens(
        self,
        emb: torch.Tensor,
        word_embeds: torch.Tensor | None = None,
        word_mask: torch.Tensor | None = None,
        kge_keep: torch.Tensor | None = None,
        word_keep: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """emb (B, in_dim); word_embeds (B, n, d_model) with word_mask (B, n) (1 = real token); keep masks (B,) bool.
        No word given = word dropped for every example. Returns (B, k, d_model)."""
        b, k = emb.shape[0], self.num_soft_tokens
        kge = self.backbone(emb)
        if kge_keep is not None:
            kge = torch.where(kge_keep[:, None], kge, self.null_kge.to(kge.dtype).expand_as(kge))
        queries = self.query_base + self.query_head(kge).view(b, k, self.hidden) + self.type_emb[0]

        null = (self.null_word + self.type_emb[2]).expand(b, 1, self.hidden)
        parts, pad = [queries, null], [torch.zeros(b, k + 1, dtype=torch.bool, device=emb.device)]
        if word_embeds is not None:
            n = min(word_embeds.shape[1], self.max_word_tokens)
            words = self.word_in(word_embeds[:, :n].float()) + self.word_pos[:n] + self.type_emb[1]
            masked = ~word_mask[:, :n].bool()
            if word_keep is not None:
                masked = masked | ~word_keep[:, None]
            parts.append(words)
            pad.append(masked)
        h = self.fusion(torch.cat(parts, dim=1), src_key_padding_mask=torch.cat(pad, dim=1))
        out = self.out(self.out_norm(h[:, :k]))
        return F.normalize(out, dim=-1) * self.soft_log_norm.exp()


class GatedFusionProjector(ConceptProjector):
    """Soft tokens as a gated sum of a KGE path and a word path (--fusion-type gated).

      kge_j  = soft_head(backbone(e))_j                                (the plain ConceptProjector soft tokens)
      word_j = w + word_out(w) + word_pos_j,  w = mean of the word's frozen LLM input embeddings
               (word_out and word_pos start at zero, so at init every word token is the word's own embedding)
      g_j    = sigmoid(gate([backbone(e); LN(w)]))_j                   (one scalar per soft token, 0.5 at init)
      soft_j = normalize(g_j * n(kge_j) + (1 - g_j) * n(word_j)) * soft_norm

    Dropping an input sets the gate: KGE dropped -> g = 0 (word only), word dropped or absent -> g = 1 (KGE only).
    The parameters of the plain projector keep their names, so a trained ConceptProjector can initialise the KGE path.
    `last_gate` holds the gates of the last call (B, k), for analysis.
    """

    def __init__(
        self,
        in_dim: int,
        d_model: int,
        num_soft_tokens: int = 4,
        hidden: int = 1024,
        soft_init_norm: float = 1.0,
        residual_init_norm: float = 1.0,
        max_word_tokens: int = 8,
        linear: bool = False,
        linear_norm: bool = False,
        no_bias: bool = False,
        **_: object,
    ) -> None:
        super().__init__(in_dim, d_model, num_soft_tokens, hidden, soft_init_norm, residual_init_norm, linear, linear_norm, no_bias)
        self.max_word_tokens = max_word_tokens
        self.word_out = nn.Linear(d_model, d_model)
        nn.init.zeros_(self.word_out.weight)
        nn.init.zeros_(self.word_out.bias)
        self.word_pos = nn.Parameter(torch.zeros(num_soft_tokens, d_model))
        self.word_norm = nn.LayerNorm(d_model)
        self.gate = nn.Linear(hidden + d_model, num_soft_tokens)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        self.last_gate: torch.Tensor | None = None
        self.word_mix = 1.0  # training schedule (not saved): 0 = KGE only, 1 = learned gates; see train.word_mix_at

    def soft_tokens(
        self,
        emb: torch.Tensor,
        word_embeds: torch.Tensor | None = None,
        word_mask: torch.Tensor | None = None,
        kge_keep: torch.Tensor | None = None,
        word_keep: torch.Tensor | None = None,
        gate_scale: float | None = None,
    ) -> torch.Tensor:
        """gate_scale (analysis only): KGE weights become g * gate_scale for gate_scale <= 1, g + (1 - g)(gate_scale - 1)
        above, i.e. 0 = word only, 1 = learned gates, 2 = KGE only."""
        b, k = emb.shape[0], self.num_soft_tokens
        feats = self.backbone(emb)
        kge = F.normalize(self.soft_head(feats).view(b, k, self.d_model), dim=-1)
        if word_embeds is None:
            self.last_gate = torch.ones(b, k, device=emb.device)
            return kge * self.soft_log_norm.exp()

        n = min(word_embeds.shape[1], self.max_word_tokens)
        m = word_mask[:, :n, None].float()
        w = (word_embeds[:, :n].float() * m).sum(1) / m.sum(1).clamp(min=1)  # (B, d)
        word = F.normalize(w[:, None] + self.word_out(w)[:, None] + self.word_pos, dim=-1)  # (B, k, d)
        g = torch.sigmoid(self.gate(torch.cat([feats, self.word_norm(w)], dim=-1)))  # (B, k)
        if kge_keep is not None:
            g = torch.where(kge_keep[:, None], g, torch.zeros_like(g))
        if word_keep is not None:
            g = torch.where(word_keep[:, None], g, torch.ones_like(g))
        if gate_scale is None and self.word_mix < 1:
            gate_scale = 2.0 - self.word_mix
        if gate_scale is not None:
            g = g * gate_scale if gate_scale <= 1 else g + (1 - g) * (gate_scale - 1)
        self.last_gate = g.detach()
        out = g[..., None] * kge + (1 - g[..., None]) * word
        return F.normalize(out, dim=-1) * self.soft_log_norm.exp()


class TokenFusionProjector(ConceptProjector):
    """The concept is fused into the word's own token embeddings (--fusion-type token_last / token_pos), so the prompt
    holds exactly the word's tokens ("Describe hot dog.") and no extra slots.

      k_i  = normalize(soft_head(backbone(e))_i)    one vector (token_last) or one per word position i (token_pos)
      g_i  = sigmoid(gate([backbone(e); LN(t_i)])_i) 0.5 at init
      t_i' = normalize(g_i * k_i + (1 - g_i) * normalize(t_i)) * |t_i|   (the fused token keeps the word token's norm)

    token_last fuses only the word's last token (the others stay the raw word tokens); token_pos fuses every token, each
    position with its own head and gate. No word (dropped or absent): a single token normalize(k_0) * soft_norm.
    KGE dropped: g = 0, i.e. exactly the word's tokens, the same as writing the word in the prompt.
    Rows past a word's length are exactly zero: splice_soft_tokens skips them, and prompts get one slot per real row.
    """

    def __init__(
        self,
        in_dim: int,
        d_model: int,
        num_soft_tokens: int = 4,
        hidden: int = 1024,
        soft_init_norm: float = 1.0,
        residual_init_norm: float = 1.0,
        max_word_tokens: int = 8,
        position: str = "last",
        **_: object,
    ) -> None:
        if position not in ("last", "pos"):
            raise ValueError(f"position must be 'last' or 'pos', got {position!r}")
        heads = 1 if position == "last" else max_word_tokens
        super().__init__(in_dim, d_model, heads, hidden, soft_init_norm, residual_init_norm)
        self.position = position
        self.max_word_tokens = max_word_tokens
        self.word_norm = nn.LayerNorm(d_model)
        self.gate = nn.Linear(hidden + d_model, heads)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        self.last_gate: torch.Tensor | None = None
        self.word_mix = 1.0  # training schedule (not saved), as GatedFusionProjector

    def soft_tokens(
        self,
        emb: torch.Tensor,
        word_embeds: torch.Tensor | None = None,
        word_mask: torch.Tensor | None = None,
        kge_keep: torch.Tensor | None = None,
        word_keep: torch.Tensor | None = None,
        gate_scale: float | None = None,
    ) -> torch.Tensor:
        """Returns (B, n, d): the (fused) word tokens, zero-padded to the longest word; (B, 1, d) without a word."""
        b, d = emb.shape[0], self.d_model
        feats = self.backbone(emb)
        k = F.normalize(self.soft_head(feats).view(b, self.num_soft_tokens, d), dim=-1)
        null = k[:, :1] * self.soft_log_norm.exp()
        if word_embeds is None:
            self.last_gate = torch.ones(b, 1, device=emb.device)
            return null

        n = min(word_embeds.shape[1], self.max_word_tokens)
        t = word_embeds[:, :n].float()
        m = word_mask[:, :n].bool()
        idx = torch.arange(n, device=emb.device)
        logits = self.gate(torch.cat([feats[:, None].expand(b, n, -1), self.word_norm(t)], dim=-1))  # (B, n, heads)
        if self.position == "last":
            fuse = idx[None] == (m.sum(1) - 1)[:, None]
            kk, g = k.expand(b, n, d), torch.sigmoid(logits[..., 0])
        else:
            fuse = m
            kk, g = k[:, :n], torch.sigmoid(torch.diagonal(logits[..., :n], dim1=1, dim2=2))
        if kge_keep is not None:
            g = torch.where(kge_keep[:, None], g, torch.zeros_like(g))
        if gate_scale is None and self.word_mix < 1:
            gate_scale = 2.0 - self.word_mix
        if gate_scale is not None:
            g = g * gate_scale if gate_scale <= 1 else g + (1 - g) * (gate_scale - 1)
        fused = F.normalize(g[..., None] * kk + (1 - g[..., None]) * F.normalize(t, dim=-1), dim=-1) * t.norm(dim=-1, keepdim=True)
        out = torch.where(fuse[..., None], fused, t) * m[..., None]
        self.last_gate = ((g * fuse).sum(1) / fuse.sum(1).clamp(min=1))[:, None].detach()
        if word_keep is not None:
            no_word = torch.zeros_like(out)
            no_word[:, :1] = null
            out = torch.where(word_keep[:, None, None], out, no_word)
            self.last_gate = torch.where(word_keep[:, None], self.last_gate, torch.ones_like(self.last_gate))
        return out
