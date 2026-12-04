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
from WSD.data.splits import SPLITS, load_all_splits, load_npz_data, validate_precomputed_alignment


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
    loo_dim: Optional[int]
    """Width of the vectors the leave-one-out removes from the usage centroids (None: no leave-one-out vectors)"""


def load_data(
    data_config: DataConfig,
    encoder_config: EncoderConfig,
    concept_config: ConceptConfig,
    training_config: TrainingConfig,
    needs_frozen: bool,
    encoder_backbone=None,
) -> WSDData:
    """
    Loads the splits with their labels in concept-table index space, and builds the dataloaders.

    Args:
        data_config (DataConfig): Paths to the splits and embeddings.
        encoder_config (EncoderConfig): Encoder configuration.
        concept_config (ConceptConfig): Concept table configuration.
        training_config (TrainingConfig): Training configuration.
        needs_frozen (bool): In "lora" mode, also give the training batches the precomputed frozen-encoder
            vectors (leave-one-out of the usage centroids).
        encoder_backbone: The LoRA encoder (model/backbone.py) in "lora" mode: its tokenizer and width.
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
        return remap_labels_to_index_space(labels, concept_id_to_index)

    split_map = load_all_splits(data_config.train_tsv, data_config.eval_tsv, data_config.test_tsv,
                                keep_records=encoder_config.mode == "lora")
    for split in SPLITS:
        split_map[split].labels = remap(split_map[split].labels)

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
        # the context vectors are the frozen-encoder vectors, so leave-one-out removes them
        input_dim = loo_dim = int(npz_data["train_embeddings"].shape[1])

    elif encoder_config.mode == "lora":
        if encoder_backbone is None:
            raise ValueError('encoder mode "lora" needs the encoder backbone')
        train_frozen, loo_dim = None, None
        if needs_frozen:
            # leave-one-out must remove the vector that went into the centroid (frozen encoder), not the
            # fine-tuned one
            npz = np.load(data_config.sentence_embeddings)
            labels = remap(npz["train_labels"].astype(np.int64))
            if not np.array_equal(labels, split_map["train"].labels):
                raise ValueError("--data-file train rows do not align with the train split (needed for LOO)")
            train_frozen = npz["train_embeddings"]
            loo_dim = int(train_frozen.shape[1])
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
        loo_dim=loo_dim,
    )
