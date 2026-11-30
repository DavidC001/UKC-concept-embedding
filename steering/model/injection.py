from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import torch
import torch.nn as nn


def get_decoder_layers(model: nn.Module) -> nn.ModuleList:
    """Decoder layer list of a HF causal LM, independent of the architecture."""
    try:
        from repeng.control import model_layer_list

        return model_layer_list(model)
    except ImportError:
        pass
    for path in ("model.layers", "model.model.layers", "transformer.h", "gpt_neox.layers", "model.language_model.layers"):
        obj = model
        try:
            for attr in path.split("."):
                obj = getattr(obj, attr)
        except AttributeError:
            continue
        if isinstance(obj, nn.ModuleList):
            return obj
    raise ValueError(f"Cannot find decoder layers of {type(model).__name__}")


def splice_soft_tokens(
    embeds: torch.Tensor, soft_start: torch.Tensor, soft_tokens: torch.Tensor
) -> torch.Tensor:
    """Write soft_tokens (B, k, d) into embeds (B, T, d) at positions soft_start .. soft_start + k.
    All-zero rows are padding (variable-length slots, TokenFusionProjector) and are not written."""
    batch, k = soft_tokens.shape[:2]
    positions = soft_start.to(embeds.device)[:, None] + torch.arange(k, device=embeds.device)
    rows = torch.arange(batch, device=embeds.device)[:, None].expand(batch, k)
    valid = soft_tokens.detach().abs().sum(-1) > 0
    embeds = embeds.clone()
    embeds[rows[valid], positions[valid]] = soft_tokens[valid].to(embeds.dtype)
    return embeds


@contextmanager
def residual_hook(model: nn.Module, layer: int, vectors: torch.Tensor, alpha: float = 1.0) -> Iterator[None]:
    """Add alpha * vectors (B, d) to the output of decoder layer `layer` at every position.

    Stays active for every forward call inside the block, so it also steers `generate`.
    """

    def hook(_module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        hidden = hidden + alpha * vectors[:, None, :].to(hidden.dtype)
        return (hidden, *output[1:]) if isinstance(output, tuple) else hidden

    handle = get_decoder_layers(model)[layer].register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


@contextmanager
def capture_layer_output(model: nn.Module, layer: int) -> Iterator[dict]:
    """Record the output hidden states (B, T, d) of decoder layer `layer` in store['hidden']."""
    store: dict = {}

    def hook(_module, _inputs, output):
        store["hidden"] = output[0] if isinstance(output, tuple) else output

    handle = get_decoder_layers(model)[layer].register_forward_hook(hook)
    try:
        yield store
    finally:
        handle.remove()
