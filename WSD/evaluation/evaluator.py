"""Predict a split with a model and score the predictions against its gold standard."""

from __future__ import annotations

import os

import torch
from tqdm import tqdm

from WSD.config import DataConfig
from WSD.data.load import WSDData
from WSD.data.loaders import move_batch_to_device
from WSD.evaluation.predictions import evaluate_with_candidates, save_predictions
from WSD.evaluation.report import print_scores_table, scores_table_lines
from WSD.evaluation.scorer import compile_scorer_if_needed, evaluate_with_gold_standard


class Evaluator:
    def __init__(self, data_config: DataConfig, data: WSDData, device: str) -> None:
        self.data = data
        self.device = device
        self.scorer_dir = compile_scorer_if_needed(data_config.scorer_java)
        # split -> (gold directory, TSV)
        self.gold = {
            "eval": (data_config.eval_gold_dir, data_config.eval_tsv),
            "test": (data_config.test_gold_dir, data_config.test_tsv),
        }

    def predict(self, model, split: str, output_file: str) -> int:
        """Write the best candidate of every instance of `split` to `output_file`; returns their number."""
        model.eval()
        all_preds = []

        with torch.no_grad():
            for batch in tqdm(self.data.loaders[split], desc="Eval", leave=False):
                batch = move_batch_to_device(batch, self.device)
                scores = model(batch)

                all_preds.extend(
                    evaluate_with_candidates(
                        scores=scores,
                        candidates=batch["candidates"],
                        labels=batch["labels"],
                        ids=batch["id"],
                        concept_id_to_index=self.data.concept_id_to_index,
                        index_to_concept_id=self.data.index_to_concept_id,
                    )
                )

        save_predictions(all_preds, output_file)
        return len(all_preds)

    def score(self, predictions_file: str, split: str) -> dict:
        """Per-subset scores of a predictions file of `split`."""
        gold_dir, tsv_file = self.gold[split]
        return evaluate_with_gold_standard(
            predictions_file=predictions_file,
            gold_dir=gold_dir,
            scorer_dir=self.scorer_dir,
            concept_id_to_index=self.data.concept_id_to_index,
            uk_id_to_concept_id=self.data.uk_id_to_concept_id,
            tsv_file=tsv_file,
            split=split,
        )

    def score_parts(self, model, run_dir: str) -> dict:
        """How much each part carries: the test set scored with the KGE term only and with the observed usage
        only. The names (kge_only / extras_only) are the ones the result collectors read.

        Returns {"test_<name>": per-subset scores}."""
        results = {}
        for part, tag, title in (("kge", "kge_only", "KGE term only (best model, usage zeroed)"),
                                 ("usage", "extras_only", "observed usage only (best model, KGE and prior zeroed)")):
            part_file = os.path.join(run_dir, f"test_predictions_{tag}.txt")
            model.parts = part
            try:
                self.predict(model, "test", part_file)
            finally:
                model.parts = "all"
            part_scores = self.score(part_file, "test")
            results[f"test_{tag}"] = part_scores
            if part_scores:
                print_scores_table(f"Test Set, {title}", part_scores)
                with open(os.path.join(run_dir, f"{tag}_test_report.txt"), "w", encoding="utf-8") as f:
                    f.write("\n".join(scores_table_lines(f"Test Set, {title}", part_scores)) + "\n")
        return results
