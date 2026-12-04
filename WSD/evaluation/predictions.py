"""Prediction extraction and serialization helpers."""

import torch


def evaluate_with_candidates(scores, candidates, labels, ids, concept_id_to_index, index_to_concept_id):
    """(id, concept id) of the best-scoring candidate of every instance with a label (-100 = skipped); an instance
    without known candidates takes the best concept overall. index_to_concept_id covers every table row
    (checked in data.load)."""
    preds = []
    for i in range(len(ids)):
        if int(labels[i]) == -100:
            continue

        cand_indices = [concept_id_to_index[int(c)] for c in candidates[i] if int(c) in concept_id_to_index]
        if not cand_indices:
            pred_idx = int(scores[i].argmax().item())
        else:
            cand_tensor = torch.tensor(cand_indices, device=scores.device, dtype=torch.long)
            cand_scores = scores[i, cand_tensor]
            pred_idx = int(cand_tensor[int(cand_scores.argmax().item())].item())

        preds.append((ids[i], index_to_concept_id[pred_idx]))
    return preds


def save_predictions(predictions, filepath):
    with open(filepath, "w") as f:
        for sample_id, concept_id in predictions:
            f.write(f"{sample_id} {concept_id}\n")
