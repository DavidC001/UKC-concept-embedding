"""Everything a training run reads: concept ids and graph, KGE table, splits and context vectors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch

from WSD.config import ConceptConfig, DataConfig, EncoderConfig, TrainingConfig
from WSD.data.concepts import (create_bidirectional_mappings, load_rote_embeddings, load_uk_id_to_concept_id,
                               remap_labels_to_index_space)
from WSD.data.loaders import build_dataloaders_encoder, build_dataloaders_precomputed
from WSD.data.splits import load_all_splits, load_npz_data, validate_precomputed_alignment
from WSD.model.backbone import EncoderBackbone

SPLITS = ("train", "eval", "test")


@dataclass
class WSDData:
    loaders: dict
    """DataLoader of each split"""
    kge_embeddings: torch.Tensor
    """KGE concept vectors [num_concepts, dim]"""
    concept_id_to_index: dict
    index_to_concept_id: dict
    uk_id_to_concept_id: dict
    input_dim: int
    """Width of the context vectors"""
    encoder_backbone: Optional[EncoderBackbone]
    """None with precomputed embeddings"""


def load_data(
    data_config: DataConfig,
    encoder_config: EncoderConfig,
    concept_config: ConceptConfig,
    training_config: TrainingConfig,
    dropout: float,
    needs_frozen: bool,
) -> WSDData:
    """
    Loads the splits with their labels in concept-table index space, and builds the dataloaders.

    Args:
        data_config (DataConfig): Paths to the splits and embeddings.
        encoder_config (EncoderConfig): Encoder configuration.
        concept_config (ConceptConfig): Concept table configuration.
        training_config (TrainingConfig): Training configuration.
        dropout (float): LoRA dropout of the encoder.
        needs_frozen (bool): In "lora" mode, also give the training batches the precomputed frozen-encoder
            vectors (leave-one-out of the usage centroids).
    """
    concept_id_to_index, index_to_concept_id = create_bidirectional_mappings(concept_config.entity_to_id)
    uk_id_to_concept_id = load_uk_id_to_concept_id(data_config.concepts_csv)
    kge_embeddings = load_rote_embeddings(concept_config.kge_checkpoint)
    num_concepts = int(kge_embeddings.shape[0])
    # every table row must map back to a concept id (predictions), and every mapped id to a row
    if sorted(index_to_concept_id) != list(range(num_concepts)):
        raise ValueError(f"{concept_config.entity_to_id} ({len(index_to_concept_id)} entities) does not index the "
                         f"{num_concepts} rows of {concept_config.kge_checkpoint} as 0..{num_concepts - 1}")

    def remap(labels):
        return remap_labels_to_index_space(labels, concept_id_to_index=concept_id_to_index, num_concepts=num_concepts)

    split_map = load_all_splits(data_config.train_tsv, data_config.eval_tsv, data_config.test_tsv)
    for split in SPLITS:
        split_map[split].labels = remap(split_map[split].labels)

    encoder_backbone = None
    if encoder_config.mode == "precomputed":
        npz_data = load_npz_data(data_config.sentence_embeddings)
        for split in SPLITS:
            npz_data[f"{split}_labels"] = remap(npz_data[f"{split}_labels"])

        validate_precomputed_alignment(npz_data, split_map)
        loaders = build_dataloaders_precomputed(
            npz_data=npz_data,
            split_map=split_map,
            batch_size=training_config.batch_size,
            eval_batch_size=training_config.eval_batch_size,
        )
        input_dim = int(npz_data["train_embeddings"].shape[1])

    elif encoder_config.mode == "lora":
        encoder_backbone = EncoderBackbone(encoder_config, lora_dropout=dropout)
        train_frozen = None
        if needs_frozen:
            # leave-one-out must remove the vector that went into the centroid (frozen encoder), not the
            # fine-tuned one
            npz = np.load(data_config.sentence_embeddings)
            labels = remap(npz["train_labels"].astype(np.int64))
            if len(labels) != len(split_map["train"].labels) or not np.array_equal(labels, np.asarray(split_map["train"].labels)):
                raise ValueError("--data-file train rows do not align with the train split (needed for LOO)")
            train_frozen = npz["train_embeddings"]
            print(f"LOO uses frozen vectors from {data_config.sentence_embeddings}")
        loaders = build_dataloaders_encoder(
            split_map=split_map,
            tokenizer=encoder_backbone.tokenizer,
            batch_size=training_config.batch_size,
            eval_batch_size=training_config.eval_batch_size,
            max_length=encoder_config.max_length,
            train_frozen=train_frozen,
        )
        input_dim = encoder_backbone.hidden_size

    else:
        raise ValueError("encoder mode must be one of: precomputed, lora")

    return WSDData(
        loaders=loaders,
        kge_embeddings=kge_embeddings,
        concept_id_to_index=concept_id_to_index,
        index_to_concept_id=index_to_concept_id,
        uk_id_to_concept_id=uk_id_to_concept_id,
        input_dim=input_dim,
        encoder_backbone=encoder_backbone,
    )
