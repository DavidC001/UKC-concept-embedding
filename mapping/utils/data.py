from mapping.utils.config import DataConfig

from mapping.utils.gloss_io import (
    load_concept_glosses, 
    load_concepts,
    save_embeddings_npz,
)
from mapping.utils.load_embeddings import (
    load_rote_embeddings,
    load_entity_to_id,
    build_concept_id_to_label,
    align_concepts_to_rote,
)

from mapping.model.gloss_encoder import encode_glosses

import numpy as np
from pathlib import Path
import os


def load_data(
    data_config: DataConfig,
    output_dir: Path,
    device: str,
)-> tuple[
    np.ndarray, np.ndarray, np.ndarray, dict[str, str], dict[str, str], dict[str, str], np.ndarray
]:
    """
    Loads and prepares the data for training and evaluation.
    
    Args:
        data_config (DataConfig): Configuration for the data.
        output_dir (Path): Directory to save/load embeddings.
        device (str): Device used to encode the glosses.
        
    Returns:
        tuple: A tuple containing:
            - X (np.ndarray): Raw gloss embeddings.
            - Y (np.ndarray): RotE embeddings aligned with X.
            - aligned_ids (np.ndarray): Concept IDs aligned with embeddings.
            - idx_to_entity (dict): Mapping from index to entity ID.
            - id_to_label (dict): Mapping from concept ID to label.
            - entity_id_to_label (dict): Mapping from entity ID to label.
            - rote_emb (np.ndarray): RotE embeddings for all entities.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    gloss_df = load_concept_glosses(
        csv_path = data_config.concept_glosses_csv, 
        concept_relations_csv = data_config.concept_relations_csv
    )
    concept_ids = gloss_df["concept_id"].to_numpy(dtype=str)
    
    # only the raw encodings are cached: contrastive_loss and topk_neighbors normalise under --score cosine
    raw_path = output_dir / f"{data_config.model_name}_raw.npz"
    if os.path.exists(raw_path):
        print("Found existing embeddings, skipping encoding")
        raw_emb = np.load(raw_path)["embeddings"]
    else:
        glosses = gloss_df["gloss"].tolist()

        print(f"Loaded gloss rows: {len(gloss_df)}")
        raw_emb = encode_glosses(
            glosses=glosses,
            model_name=data_config.model_name,
            batch_size=data_config.embedding_batch_size,
            device=device,
        )
        save_embeddings_npz(raw_path, concept_ids, raw_emb)

    rote_emb = load_rote_embeddings(data_config.rote_checkpoint)

    # load concept_id to matrix idx mapping from entity_to_id.pickle
    entity_to_id = load_entity_to_id(data_config.entity_to_id)
    idx_to_entity = {idx: ent for ent, idx in entity_to_id.items()}

    concepts_df = load_concepts(data_config.concepts_csv)
    # build concept_id to label mapping from concepts.csv
    id_to_label = build_concept_id_to_label(concepts_df)
    entity_id_to_label = {ent_id: id_to_label.get(ent_id, "NONE") for ent_id in entity_to_id.keys()}
    
    paired_idx, aligned_mask = align_concepts_to_rote(concept_ids, entity_to_id, id_to_label)
    matched = int(aligned_mask.sum())
    print(f"Aligned concepts: {matched}/{len(concept_ids)}")
    if matched == 0:
        raise RuntimeError("No concepts from concept_glosses.csv aligned to RotE entities")

    # raw gloss inputs and raw KGE targets for both scores: under cosine the loss and the retrieval normalise
    X = raw_emb[aligned_mask]
    Y = rote_emb[paired_idx[aligned_mask]]
    aligned_ids = concept_ids[aligned_mask]

    return (
        X, Y, rote_emb, aligned_ids, 
        idx_to_entity, id_to_label, entity_id_to_label
    )