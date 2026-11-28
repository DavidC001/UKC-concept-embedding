from __future__ import annotations

import torch
import torch.nn as nn

from mapping.utils.config import ModelConfig


class LinearMapper(nn.Module):
    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.net = nn.Linear(in_dim, out_dim)
        # self.net = nn.Sequential(
        #     nn.Linear(in_dim, 1024),
        #     nn.SiLU(),
        #     nn.Dropout(0.1),
        #     nn.Linear(1024, out_dim),
        # )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MLPMapper(nn.Module):
    """LayerNorm -> [Linear -> GELU] x depth -> Linear: an up/down projection for depth=1."""

    def __init__(self, in_dim: int, out_dim: int, hidden: int = 1024, dropout: float = 0.0, depth: int = 1) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.LayerNorm(in_dim)]
        d = in_dim
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.GELU(), nn.Dropout(dropout)]
            d = hidden
        layers.append(nn.Linear(d, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_mapper(model_config: ModelConfig, in_dim: int, out_dim: int) -> nn.Module:
    """
    Builds a mapper model based on the provided configuration.
    
    Args:
        model_config (ModelConfig): Configuration for the mapper model.
        in_dim (int): Input dimension of the mapper.
        out_dim (int): Output dimension of the mapper.
        
    Returns:
        nn.Module: The built mapper model.
    """
    kind = model_config.mapper
    # kind: str, in_dim: int, out_dim: int, hidden: int = 1024, dropout: float = 0.0, depth: int = 1) -> nn.Module:
    if kind == "linear":
        return LinearMapper(in_dim, out_dim)
    if kind == "mlp":
        return MLPMapper(
            in_dim, out_dim, 
            hidden=model_config.mapper_hidden,
            dropout=model_config.mapper_dropout, 
            depth=model_config.mapper_depth
        )
    raise ValueError(f"unknown mapper {kind!r}")


DEFAULT_TEMPERATURE = {"dot": 1.0, "cosine": 0.07}


def contrastive_loss(x: torch.Tensor, y: torch.Tensor, score: str = "dot", temperature: float | None = None) -> torch.Tensor:
    """
    InfoNCE over the batch, aligning mapped glosses with their KGE embeddings.
    
    Args:
        x (torch.Tensor): Mapped gloss embeddings.
        y (torch.Tensor): Target KGE embeddings.
        score (str): Similarity measure to use ("dot" or "cosine").
        temperature (float | None): Temperature for the contrastive loss.

    Returns:
        torch.Tensor: The computed contrastive loss.
    """
    if score == "cosine":
        x = nn.functional.normalize(x, dim=1)
        y = nn.functional.normalize(y, dim=1)
    elif score != "dot":
        raise ValueError(f"unknown score {score!r}")
    t = DEFAULT_TEMPERATURE[score] if temperature is None else temperature
    logits = x @ y.T / t
    labels = torch.arange(x.size(0), device=x.device)
    return nn.CrossEntropyLoss()(logits, labels)
