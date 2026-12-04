"""Classifier factory."""

from __future__ import annotations

from typing import Optional

import torch.nn as nn

from WSD.config import ModelConfig, UsageConfig
from WSD.data.load import WSDData
from WSD.model.classifier import UsageClassifier
from WSD.model.concept_table import ConceptTable
from WSD.model.structured_logits import StructuredLogits


def build_classifier(
    model_config: ModelConfig,
    usage_config: UsageConfig,
    table: ConceptTable,
    data: WSDData,
    structured_logits: Optional[StructuredLogits],
    encoder_backbone: Optional[nn.Module],
    device: str,
) -> UsageClassifier:
    """The classifier on `device`; `data` gives the context width and the leave-one-out vectors' width."""
    return UsageClassifier(
        table=table,
        input_dim=data.input_dim,
        loo_dim=data.loo_dim,
        model_config=model_config,
        usage_config=usage_config,
        encoder_backbone=encoder_backbone,
        structured_logits=structured_logits,
    ).to(device)
