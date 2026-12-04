"""A training run end to end: data, concept table, model, training, final scoring, reports over the seeds."""

import json
import os
import random
from datetime import datetime

import numpy as np
import torch

try:
    import wandb

    HAS_WANDB = True
except Exception:
    HAS_WANDB = False

from WSD.config import PipelineConfig, cfg_asdict
from WSD.data.load import load_data
from WSD.evaluation.evaluator import Evaluator
from WSD.evaluation.report import (aggregate_scores_to_wandb_dict, append_aggregate_report, print_aggregate_scores_table,
                                   scores_to_wandb_dict, write_metrics_summary, write_report_header)
from WSD.model.build import build_classifier
from WSD.model.concept_table import build_concept_table
from WSD.model.structured_logits import build_structured_logits
from WSD.training.engine import build_loss_spec
from WSD.training.trainer import train_model


def save_run_config(cfg: PipelineConfig, run_dir: str, run_seed: int) -> None:
    """config.json of a run, for reproducibility."""
    path = os.path.join(run_dir, "config.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({**cfg_asdict(cfg), "run_seed": int(run_seed)}, f, indent=4)
    print(f"Saved config: {path}")


def init_wandb(cfg: PipelineConfig, name: str, **extra):
    """A wandb run with the config (and `extra` entries), or None if wandb is off or not installed."""
    if not cfg.use_wandb:
        return None
    if not HAS_WANDB:
        print("Warning: use_wandb=True but wandb is not installed. Install with: pip install wandb")
        return None
    try:
        return wandb.init(project=cfg.wandb_project, name=name, config={**cfg_asdict(cfg), **extra})
    except Exception as e:  # auth / network: log nothing rather than lose the run
        print(f"WARNING: wandb.init failed ({e!r}); continuing without wandb")
        return None


def _seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _train_single_run(cfg: PipelineConfig, run_dir: str, run_name: str, run_seed: int)-> dict:
    """Train a single run with the given configuration, directory, name, and seed. Returns the best model's scores.
    
    Args:
        cfg (PipelineConfig): The configuration for the training run.
        run_dir (str): The directory where the run's outputs will be saved.
        run_name (str): The name of the run, used for logging and reporting.
        run_seed (int): The random seed for reproducibility.
        
    Returns:
        dict: The run's record of metrics_summary.json (see write_metrics_summary).
    """
    # the seed fixes the init / shuffle / sampling stream; CUDA index_add (structured logits) and cuBLAS are not
    # bit-deterministic, so reruns of a seed differ slightly
    _seed_everything(run_seed)
    os.makedirs(run_dir, exist_ok=True)
    report_file = os.path.join(run_dir, "evaluation_report.txt")
    write_report_header(report_file, run_name, cfg, {"Seed": run_seed})
    save_run_config(cfg, run_dir, run_seed)

    wandb_run = init_wandb(cfg, run_name, run_seed=int(run_seed))
    if wandb_run is not None:
        # plot everything against the epoch
        wandb_run.define_metric("epoch")
        wandb_run.define_metric("*", step_metric="epoch")

    # load the data, concept table, model, loss, and evaluator
    encoder_backbone = None
    if cfg.encoder.mode == "lora":
        from WSD.model.backbone import EncoderBackbone  # peft / transformers only when the encoder is fine-tuned
        encoder_backbone = EncoderBackbone(cfg.encoder, lora_dropout=cfg.model.dropout)
    data = load_data(
        data_config=cfg.data,
        encoder_config=cfg.encoder,
        concept_config=cfg.concepts,
        training_config=cfg.training,
        needs_frozen=cfg.usage.loo,
        encoder_backbone=encoder_backbone,
    )
    table = build_concept_table(
        concept_config=cfg.concepts,
        usage_config=cfg.usage,
        kge_embeddings=data.kge_embeddings,
        concept_id_to_index=data.concept_id_to_index,
    )
    num_concepts = int(table.embeddings.shape[0])
    structured_logits = build_structured_logits(
        cfg.structured_logits, cfg.data.concept_rel_csv, data.concept_id_to_index, num_concepts
    )
    model = build_classifier(
        model_config=cfg.model,
        usage_config=cfg.usage,
        table=table,
        data=data,
        structured_logits=structured_logits,
        encoder_backbone=encoder_backbone,
        device=cfg.device,
    )
    loss = build_loss_spec(
        training_config=cfg.training,
        candidates_file=cfg.data.train_candidates,
        train_dataset=data.loaders["train"].dataset,
        concept_id_to_index=data.concept_id_to_index,
        num_concepts=num_concepts,
    )
    evaluator = Evaluator(cfg.data, data, cfg.device)

    # train the model and get the best eval/test scores
    result = train_model(
        model=model,
        loaders=data.loaders,
        evaluator=evaluator,
        loss=loss,
        training_config=cfg.training,
        early_stopping_config=cfg.early_stopping,
        stage2_config=cfg.stage2,
        run_dir=run_dir,
        report_file=report_file,
        device=cfg.device,
        save_checkpoints=cfg.save_checkpoints,
        wandb_run=wandb_run,
    )

    # from here on the model is the best epoch's (with save_checkpoints, the trainer wrote it to best_model.pt)
    if result.best_state_dict is not None:
        model.load_state_dict(result.best_state_dict)
    # test_predictions.txt holds the last epoch; the best model's predictions go here
    evaluator.predict(model, "test", os.path.join(run_dir, "test_predictions_best.txt"))

    part_scores = evaluator.score_parts(model, run_dir)
    # learned parameters worth reporting, saved with the scores (metrics_summary.json, runs[i]["learned"])
    learned = {}
    if model.structured_logits is not None:
        learned["structured_logits"] = {}
        for rel, (gain, mean_value) in model.structured_logits.describe().items():
            print(f"Structured logits, relation {rel}: gain {gain:.4f}, mean edge value {mean_value:.4f}")
            learned["structured_logits"][str(rel)] = {"gain": float(gain), "mean_edge_value": float(mean_value)}
    if model.temperature.requires_grad:
        print(f"Learned logit scale: {model.logit_scale.item():.3f}")
        learned["logit_scale"] = float(model.logit_scale.item())

    if cfg.save_checkpoints:
        print(f"Saved model (best epoch): {os.path.join(run_dir, 'best_model.pt')}")
    print(f"Saved eval predictions ({result.num_eval}): {result.eval_file}")
    print(f"Saved test predictions ({result.num_test}): {result.test_file}")
    print(f"Saved evaluation report: {report_file}")

    if wandb_run is not None:
        # the scores of the selected (best) epoch, as run summary values (runs table / bar charts)
        wandb_run.summary.update(
            {
                "best_epoch": int(result.best_epoch),
                **scores_to_wandb_dict("best/eval", result.best_eval_scores),
                **scores_to_wandb_dict("best/test", result.best_test_scores),
            }
        )
        wandb_run.finish()

    return {
        "seed": int(run_seed),
        "best_epoch": int(result.best_epoch),
        "eval": result.best_eval_scores,
        "test": result.best_test_scores,
        **part_scores,
        "learned": learned,
    }


def train(cfg: PipelineConfig) -> str:
    """Train the model according to the given configuration, possibly multiple runs with different seeds.
    
    Args:
        cfg (PipelineConfig): The configuration for the training pipeline.
    
    Returns:
        str: The directory where the runs' outputs are saved.
    """
    # timestamped run name, with suffixes for the concept table source, structured logits, and stage2
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    table_suffix = "" if cfg.concepts.table_source == "kge" else f"_{cfg.concepts.table_source}"
    structured_suffix = "_sl" if cfg.structured_logits.enabled else ""
    stage2_suffix = "_2stage" if cfg.stage2.epochs > 0 else ""
    run_name = f"{timestamp}_{cfg.encoder.mode}{table_suffix}{structured_suffix}{stage2_suffix}"
    
    # create the parent run directory, which will contain subdirectories for each run (if num_runs > 1)
    os.makedirs(cfg.output_dir, exist_ok=True)
    parent_run_dir = os.path.join(cfg.output_dir, run_name)
    os.makedirs(parent_run_dir, exist_ok=True)

    runs = []
    report_file = os.path.join(parent_run_dir, "evaluation_report.txt")

    if cfg.num_runs == 1:
        # train a single run and collect its scores
        runs.append(_train_single_run(cfg, parent_run_dir, run_name, cfg.random_seed))
    else:
        write_report_header(report_file, run_name, cfg, {"Num runs": cfg.num_runs, "Base seed": cfg.random_seed})

        for run_index in range(cfg.num_runs):
            run_seed = cfg.random_seed + run_index
            run_suffix = f"run_{run_index + 1:02d}"
            run_dir = os.path.join(parent_run_dir, run_suffix)
            # train the run and collect its scores
            runs.append(_train_single_run(cfg, run_dir, f"{run_name}_{run_suffix}", run_seed))

    eval_scores_list = [run["eval"] for run in runs]
    test_scores_list = [run["test"] for run in runs]

    print_aggregate_scores_table("Aggregate Eval Set Coverage & Scores", eval_scores_list)
    print_aggregate_scores_table("Aggregate Test Set Coverage & Scores", test_scores_list)
    append_aggregate_report(report_file, "Aggregate Eval Set Coverage & Scores", eval_scores_list)
    append_aggregate_report(report_file, "Aggregate Test Set Coverage & Scores", test_scores_list)
    print(f"Saved metrics summary: {write_metrics_summary(parent_run_dir, runs)}")

    summary_run = init_wandb(cfg, f"{run_name}_summary")
    if summary_run is not None:
        # mean/std over the seeds of the best-epoch scores; std is the spread across seeds, not an F1
        agg = {
            **aggregate_scores_to_wandb_dict("eval", eval_scores_list),
            **aggregate_scores_to_wandb_dict("test", test_scores_list),
        }
        summary_run.log(agg)
        summary_run.summary.update({**agg, "num_runs": cfg.num_runs})
        summary_run.finish()

    return parent_run_dir
