from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from steering.config import SteeringConfig
from steering.model.injection import get_decoder_layers, residual_hook, splice_soft_tokens
from steering.model.projector import ConceptProjector, FusionProjector, GatedFusionProjector, TokenFusionProjector


def load_llm(cfg: SteeringConfig):
    """Load the frozen causal LM and its tokenizer."""
    tokenizer = AutoTokenizer.from_pretrained(cfg.llm_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.bfloat16 if cfg.device.startswith("cuda") else torch.float32
    llm = AutoModelForCausalLM.from_pretrained(cfg.llm_name, torch_dtype=dtype).to(cfg.device)
    llm.eval()
    llm.requires_grad_(False)
    return llm, tokenizer


def resolve_layer(cfg: SteeringConfig, llm: nn.Module | None = None) -> int:
    """Injection layer: cfg.inject_layer, or a third of the depth (read from the HF config if no model is given)."""
    if cfg.inject_layer is not None:
        return cfg.inject_layer
    if llm is not None:
        return len(get_decoder_layers(llm)) // 3
    return AutoConfig.from_pretrained(cfg.llm_name).num_hidden_layers // 3


def pool_span(hidden_states: tuple, layers: list[int], start: torch.Tensor, end: torch.Tensor, pool: str) -> torch.Tensor:
    """Outputs of decoder `layers` (hidden_states[l + 1]) pooled over [start, end) per row: (B, len(layers), d) float32."""
    h = torch.stack([hidden_states[l + 1] for l in layers], dim=1).float()  # (B, L, T, d)
    rows = torch.arange(h.shape[0], device=h.device)
    if pool == "last":
        return h[rows, :, end - 1]
    positions = torch.arange(h.shape[2], device=h.device)
    mask = ((positions[None] >= start[:, None]) & (positions[None] < end[:, None])).float()  # (B, T)
    return torch.einsum("bltd,bt->bld", h, mask) / mask.sum(1).clamp(min=1)[:, None, None]


class SteeredLM(nn.Module):
    """Frozen LLM + trainable ConceptProjector. Concept embeddings are a frozen buffer."""

    def __init__(self, llm, tokenizer, projector: ConceptProjector, concept_emb: np.ndarray, layer: int) -> None:
        super().__init__()
        self.llm = llm
        self.tokenizer = tokenizer
        self.projector = projector
        self.layer = layer
        self.register_buffer("concept_emb", torch.from_numpy(np.asarray(concept_emb, dtype=np.float32)), persistent=False)

    @property
    def device(self) -> torch.device:
        return self.concept_emb.device

    def embed(self, emb_idx: torch.Tensor) -> torch.Tensor:
        return self.concept_emb[emb_idx.to(self.device)]

    @property
    def fusion(self) -> bool:
        return isinstance(self.projector, (FusionProjector, GatedFusionProjector, TokenFusionProjector))

    def soft(
        self, emb: torch.Tensor, words: dict | None = None,
        kge_keep: torch.Tensor | None = None, word_keep: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Soft tokens for a batch. With a FusionProjector, `words` ({"word_ids", "word_mask"}, see data.encode_words)
        is embedded with the frozen LLM input embeddings and mixed with the KGE; None = no word."""
        if not self.fusion:
            return self.projector.soft_tokens(emb)
        word_embeds = word_mask = None
        if words is not None:
            word_embeds = self.llm.get_input_embeddings()(words["word_ids"].to(self.device))
            word_mask = words["word_mask"].to(self.device)
        keep = lambda m: m.to(self.device) if m is not None else None
        return self.projector.soft_tokens(emb, word_embeds, word_mask, keep(kge_keep), keep(word_keep))

    def ce_loss(
        self, batch: dict, mode: str, emb: torch.Tensor, rep_layers: list[int] | None = None, rep_pool: str = "last",
        soft: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """CE on the gloss tokens with the concept injected.

        Returns (loss, extra): extra is the residual vector in residual mode, or, in soft_token mode with
        rep_layers, the pooled hidden states at the soft-token positions (B, len(rep_layers), d).
        """
        input_ids = batch["input_ids"].to(self.device)
        attention_mask = batch["attention_mask"].to(self.device)
        labels = batch["labels"].to(self.device)

        if mode == "soft_token":
            embeds = self.llm.get_input_embeddings()(input_ids)
            embeds = splice_soft_tokens(embeds, batch["soft_start"], soft if soft is not None else self.projector.soft_tokens(emb))
            if rep_layers is None:
                # logits only where a gloss token is predicted: same loss as llm(labels=...), without the (B, T, vocab)
                # tensor, which dominates memory once few-shot turns make the prompt long
                hidden = self.llm.base_model(inputs_embeds=embeds, attention_mask=attention_mask).last_hidden_state
                predicts = labels[:, 1:] != -100
                logits = self.llm.get_output_embeddings()(hidden[:, :-1][predicts])
                return F.cross_entropy(logits.float(), labels[:, 1:][predicts]), None
            out = self.llm(inputs_embeds=embeds, attention_mask=attention_mask, labels=labels, output_hidden_states=True)
            start = batch["soft_start"].to(self.device)
            states = pool_span(out.hidden_states, rep_layers, start, start + self.projector.num_soft_tokens, rep_pool)
            return out.loss, states

        vec = self.projector.residual(emb)
        with residual_hook(self.llm, self.layer, vec):
            out = self.llm(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        return out.loss, vec

    def answer_logits(self, batch: dict, soft: torch.Tensor | None = None) -> torch.Tensor:
        """Logits predicting each answer token (positions where labels != -100), flattened over the batch: (N, vocab).

        Only the gathered positions go through the LM head, so the full (B, T, vocab) tensor is never built.
        """
        input_ids = batch["input_ids"].to(self.device)
        attention_mask = batch["attention_mask"].to(self.device)
        if soft is not None:
            embeds = splice_soft_tokens(self.llm.get_input_embeddings()(input_ids), batch["soft_start"], soft)
            hidden = self.llm.base_model(inputs_embeds=embeds, attention_mask=attention_mask).last_hidden_state
        else:
            hidden = self.llm.base_model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        predicts = batch["labels"].to(self.device)[:, 1:] != -100  # position t predicts token t + 1
        return self.llm.get_output_embeddings()(hidden[:, :-1][predicts])

    def kd_loss(self, student: dict, teacher: dict, emb: torch.Tensor, soft: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """KL(teacher || student) per answer token, averaged; plus the top-1 agreement as a diagnostic."""
        with torch.no_grad():
            t_logp = torch.log_softmax(self.answer_logits(teacher).float(), dim=-1)
        s_logp = torch.log_softmax(self.answer_logits(student, soft if soft is not None else self.projector.soft_tokens(emb)).float(), dim=-1)
        kl = (t_logp.exp() * (t_logp - s_logp)).sum(-1).mean()
        top1 = (s_logp.argmax(-1) == t_logp.argmax(-1)).float().mean().detach()
        return kl, top1

    @torch.no_grad()
    def teacher_states(self, teacher: dict, rep_layers: list[int], rep_pool: str = "last") -> torch.Tensor:
        """Pooled hidden states of the word in the teacher prompt (B, len(rep_layers), d), no injection."""
        out = self.llm(
            input_ids=teacher["input_ids"].to(self.device),
            attention_mask=teacher["attention_mask"].to(self.device),
            output_hidden_states=True,
        )
        return pool_span(out.hidden_states, rep_layers, teacher["word_start"].to(self.device), teacher["word_end"].to(self.device), rep_pool)

    @torch.no_grad()
    def generate(
        self,
        batch: dict,
        soft: torch.Tensor | None = None,
        residual: torch.Tensor | None = None,
        alpha: float = 1.0,
        max_new_tokens: int = 48,
    ) -> list[str]:
        """Greedy generation from a left-padded prompt batch.

        `soft` (B, k, d) fills the soft-token slots (prompt must have been built in soft_token mode);
        `residual` (B, d) is added at self.layer with weight alpha. Either can be None.
        """
        input_ids = batch["input_ids"].to(self.device)
        attention_mask = batch["attention_mask"].to(self.device)
        kwargs = dict(
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        if soft is not None:
            embeds = splice_soft_tokens(self.llm.get_input_embeddings()(input_ids), batch["soft_start"], soft)
            kwargs["inputs_embeds"] = embeds
        else:
            kwargs["input_ids"] = input_ids

        if residual is not None:
            with residual_hook(self.llm, self.layer, residual, alpha):
                out = self.llm.generate(**kwargs)
        else:
            out = self.llm.generate(**kwargs)

        # with inputs_embeds only new tokens are returned, with input_ids the prompt is included
        if soft is None:
            out = out[:, input_ids.shape[1] :]
        return [t.strip() for t in self.tokenizer.batch_decode(out, skip_special_tokens=True)]


def build_steered_lm(
    cfg: SteeringConfig,
    concept_emb: np.ndarray,
    residual_init_norm: float | None = None,
) -> SteeredLM:
    llm, tokenizer = load_llm(cfg)
    layer = resolve_layer(cfg, llm)
    soft_init_norm = float(llm.get_input_embeddings().weight.float().norm(dim=-1).mean())
    kwargs = dict(
        in_dim=concept_emb.shape[1],
        d_model=llm.config.hidden_size,
        num_soft_tokens=cfg.num_soft_tokens,
        hidden=cfg.projector_hidden,
        soft_init_norm=soft_init_norm,
        residual_init_norm=residual_init_norm or soft_init_norm,
    )
    if cfg.projector_no_bias:
        kwargs["no_bias"] = True
    if cfg.projector_linear or cfg.projector_linear_norm:
        if cfg.fusion and cfg.fusion_type != "gated":
            raise ValueError("--projector-linear(-norm) supports the plain and gated projectors only")
        kwargs["linear"], kwargs["linear_norm"] = cfg.projector_linear, cfg.projector_linear_norm
    if cfg.fusion and cfg.fusion_type.startswith("token_"):
        projector = TokenFusionProjector(**kwargs, max_word_tokens=cfg.max_word_tokens, position=cfg.fusion_type.removeprefix("token_"))
    elif cfg.fusion and cfg.fusion_type == "gated":
        projector = GatedFusionProjector(**kwargs, max_word_tokens=cfg.max_word_tokens)
    elif cfg.fusion:
        projector = FusionProjector(**kwargs, layers=cfg.fusion_layers, heads=cfg.fusion_heads, max_word_tokens=cfg.max_word_tokens)
    else:
        projector = ConceptProjector(**kwargs)
    return SteeredLM(llm, tokenizer, projector, concept_emb, layer).to(cfg.device)


def save_projector(path: Path, model: SteeredLM, cfg: SteeringConfig, extra: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "projector": model.projector.state_dict(),
            "in_dim": model.concept_emb.shape[1],
            "llm_name": cfg.llm_name,
            "layer": model.layer,
            "injection": cfg.injection,
            "num_soft_tokens": cfg.num_soft_tokens,
            "projector_hidden": cfg.projector_hidden,
            "projector_linear": cfg.projector_linear,
            "projector_linear_norm": cfg.projector_linear_norm,
            "projector_no_bias": cfg.projector_no_bias,
            "prompt_style": cfg.prompt_style,
            "shot_examples": [list(x) for x in cfg.shot_examples],
            "fusion": {"type": cfg.fusion_type, "layers": cfg.fusion_layers, "heads": cfg.fusion_heads, "max_word_tokens": cfg.max_word_tokens} if cfg.fusion else None,
            "concept_checkpoint": str(cfg.concept_checkpoint),
            **(extra or {}),
        },
        path,
    )


def load_steered_lm(cfg: SteeringConfig, concept_emb: np.ndarray) -> SteeredLM:
    """Rebuild the SteeredLM from a projector checkpoint (architecture taken from the checkpoint)."""
    path = cfg.resolved_checkpoint()
    ckpt = torch.load(path, map_location="cpu")
    if ckpt["in_dim"] != concept_emb.shape[1]:
        raise ValueError(f"{path} expects {ckpt['in_dim']}-d concept embeddings, got {concept_emb.shape[1]}-d")
    cfg.llm_name = ckpt["llm_name"]
    cfg.inject_layer = ckpt["layer"]
    cfg.num_soft_tokens = ckpt["num_soft_tokens"]
    cfg.projector_hidden = ckpt["projector_hidden"]
    cfg.projector_linear = ckpt.get("projector_linear", False)
    cfg.projector_linear_norm = ckpt.get("projector_linear_norm", False)
    cfg.projector_no_bias = ckpt.get("projector_no_bias", False)
    cfg.prompt_style = ckpt.get("prompt_style", "define")
    cfg.shot_examples = ckpt.get("shot_examples", [])
    fusion = ckpt.get("fusion")
    cfg.fusion = fusion is not None
    if fusion:
        cfg.fusion_layers, cfg.fusion_heads, cfg.max_word_tokens = fusion["layers"], fusion["heads"], fusion["max_word_tokens"]
        cfg.fusion_type = fusion.get("type", "attn")
    model = build_steered_lm(cfg, concept_emb)
    model.projector.load_state_dict(ckpt["projector"])
    model.eval()
    print(f"Loaded projector from {path} (llm={cfg.llm_name}, layer={model.layer}, injection={ckpt['injection']})")
    return model
