"""Epoch loop with early stopping and the optional second EWISER stage."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from typing import Optional

import torch

from WSD.config import EarlyStoppingConfig, Stage2Config, TrainingConfig
from WSD.evaluation.evaluator import Evaluator
from WSD.evaluation.report import append_evaluation_report, print_scores_table, scores_to_wandb_dict
from WSD.training.engine import LossSpec, run_epoch, run_validation_loss


def monitor_value(monitor, eval_scores, eval_loss):
    """(score, name) of the monitored quantity, oriented so that higher is better: eval F1, or minus the eval
    loss. With monitor "eval_f1" and no eval F1 (scorer missing or failed) it falls back to minus the eval loss,
    with a warning."""
    if monitor == "eval_f1":
        value = (eval_scores or {}).get("ALL", {}).get("f1")
        if value is not None:
            return float(value), "eval_f1"
        print("WARNING: no eval F1 this epoch (scorer missing or failed): early stopping falls back to the eval loss")
        return -float(eval_loss), "-eval_loss_fallback"
    if monitor == "eval_loss":
        return -float(eval_loss), "-eval_loss"
    raise ValueError("early_stopping.monitor must be one of: eval_f1, eval_loss")


@dataclass
class TrainResult:
    best_epoch: int = 0
    """Best epoch number (1-indexed)"""
    best_monitor_value: Optional[float] = None
    """Monitor score of the best epoch, oriented so that higher is better (eval F1, or minus the eval loss)"""
    best_state_dict: Optional[dict] = None
    """Weights of the best epoch, on the CPU"""
    best_eval_scores: dict = field(default_factory=dict)
    """Scores of the best epoch on the eval set"""
    best_test_scores: dict = field(default_factory=dict)
    """Scores of the best epoch on the test set"""
    num_eval: int = 0
    """Number of eval predictions of the last epoch"""
    num_test: int = 0
    """Number of test predictions of the last epoch"""
    eval_file: str = ""
    """File with the last epoch's eval predictions"""
    test_file: str = ""
    """File with the last epoch's test predictions"""


def start_stage2(model, best_state_dict, training_config: TrainingConfig, stage2_config: Stage2Config):
    """EWISER stage 2: restart from the best stage-1 weights, also train the usage-centroid table (the KGE table
    stays frozen), and return the new optimizer."""
    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)
    model.unfreeze_centroids()
    trainable = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.AdamW(trainable, lr=stage2_config.lr, weight_decay=training_config.weight_decay)


def train_model(
    model,
    loaders: dict,
    evaluator: Evaluator,
    loss: LossSpec,
    training_config: TrainingConfig,
    early_stopping_config: EarlyStoppingConfig,
    stage2_config: Stage2Config,
    run_dir: str,
    report_file: str,
    device: str,
    save_checkpoints: bool,
    wandb_run=None,
) -> TrainResult:
    """
    Trains the model, scoring the eval and test splits after every epoch, and keeps the best epoch.

    Args:
        model: The model to train.
        loaders (dict): DataLoaders for the splits.
        evaluator (Evaluator): Evaluator for scoring the predictions.
        loss (LossSpec): Loss of the training and validation passes.
        training_config (TrainingConfig): Training configuration.
        early_stopping_config (EarlyStoppingConfig): Early stopping configuration.
        stage2_config (Stage2Config): Stage 2 configuration.
        run_dir (str): Receives predictions, the best report and (with save_checkpoints) best_model.pt.
        report_file (str): Evaluation report the epoch tables are appended to.
        device (str): Device to run the model on.
        save_checkpoints (bool): Whether to save the best model's weights.
        wandb_run: Optional Weights & Biases run for logging.

    Returns:
        TrainResult: Best epoch with its weights and scores. The model is left at the last epoch.
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=training_config.lr, weight_decay=training_config.weight_decay)

    print("Training parameters:")
    for name, param in model.named_parameters():
        if param.requires_grad:
            print(f"  {name}: {param.shape}")

    result = TrainResult()

    def train_stage(stage: int, first_epoch: int, max_epochs: int, optimizer, patience: int) -> int:
        """Trains one stage, updating `result`. Returns the last epoch run: either the stage's last one, or the
        one where early stopping triggered."""
        epochs_without_improvement = 0
        last_epoch = first_epoch + max_epochs - 1

        for epoch in range(first_epoch, last_epoch + 1):
            train_loss = run_epoch(model=model, loader=loaders["train"], optimizer=optimizer, device=device, loss=loss)
            print(f"Epoch {epoch}: train_loss={train_loss:.4f}")
            # one wandb.log per epoch (each call advances the step)
            epoch_log = {
                "epoch": epoch,
                "train/stage": stage,
                "train/loss": float(train_loss),
                "train/lr": float(optimizer.param_groups[0]["lr"]),
            }

            result.eval_file = os.path.join(run_dir, "eval_predictions.txt")
            result.test_file = os.path.join(run_dir, "test_predictions.txt")
            result.num_eval = evaluator.predict(model, "eval", result.eval_file)
            result.num_test = evaluator.predict(model, "test", result.test_file)
            eval_loss = run_validation_loss(model=model, loader=loaders["eval"], device=device, loss=loss)
            eval_scores = evaluator.score(result.eval_file, "eval")
            test_scores = evaluator.score(result.test_file, "test")

            if eval_scores:
                print_scores_table("Eval Set Coverage & Scores", eval_scores)
            if test_scores:
                print_scores_table("Test Set Coverage & Scores", test_scores)
            append_evaluation_report(report_file, epoch, eval_scores, test_scores)

            epoch_log.update(
                {
                    "eval/num_predictions": int(result.num_eval),
                    "test/num_predictions": int(result.num_test),
                    "eval/loss": float(eval_loss),
                    **scores_to_wandb_dict("eval", eval_scores),
                    **scores_to_wandb_dict("test", test_scores),
                }
            )

            score, monitor_name = monitor_value(early_stopping_config.monitor, eval_scores, eval_loss)

            if result.best_monitor_value is None or score > result.best_monitor_value:
                result.best_monitor_value = score
                result.best_epoch = epoch
                epochs_without_improvement = 0
                result.best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                result.best_eval_scores = eval_scores
                result.best_test_scores = test_scores
                if save_checkpoints:
                    torch.save(result.best_state_dict, os.path.join(run_dir, "best_model.pt"))

                # save current evaluation report table in a separate file for the best epoch
                shutil.copy(report_file, os.path.join(run_dir, "best_evaluation_report.txt"))

                print(f"New best checkpoint at epoch {epoch} ({monitor_name}={score:.4f})")
            else:
                epochs_without_improvement += 1
                print(
                    f"No improvement in {monitor_name} for {epochs_without_improvement} epoch(s) "
                    f"(best epoch={result.best_epoch}, best={result.best_monitor_value:.4f})"
                )

            if wandb_run is not None:
                epoch_log.update(
                    {
                        "early_stopping/monitor": float(score),
                        "early_stopping/best_monitor": float(result.best_monitor_value),
                        "early_stopping/best_epoch": int(result.best_epoch),
                        "early_stopping/epochs_without_improvement": int(epochs_without_improvement),
                    }
                )
                wandb_run.log(epoch_log)

            if early_stopping_config.enabled and epochs_without_improvement >= patience:
                print(f"Early stopping triggered at epoch {epoch} (patience={patience}, monitor={monitor_name})")
                return epoch

        return last_epoch

    last_epoch = train_stage(1, 1, training_config.epochs, optimizer, early_stopping_config.patience)

    if stage2_config.epochs > 0:
        first_epoch = last_epoch + 1
        optimizer = start_stage2(model, result.best_state_dict, training_config, stage2_config)
        print(f"Starting stage 2 at epoch {first_epoch}: training the usage centroids too, lr={optimizer.param_groups[0]['lr']}")
        patience = stage2_config.patience or early_stopping_config.patience
        train_stage(2, first_epoch, stage2_config.epochs, optimizer, patience)

    return result
