#!/usr/bin/env python3
from __future__ import annotations

import json
import random
from pathlib import Path
import sys

import numpy as np
import torch

from torch.utils.data import Subset, TensorDataset, random_split

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from mapping.utils.config import parse_args
from mapping.evaluation import (
   compute_metrics
)
from mapping.trainer import save_checkpoint, train_mapper

from mapping.utils.data import load_data


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

def main() -> None:
    cfg = parse_args()
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(cfg.random_seed)
        
    (
        X, Y, rote_emb, aligned_ids, 
        idx_to_entity, id_to_label, entity_id_to_label,
    ) = load_data(
        data_config=cfg.data,
        output_dir=cfg.output_dir,
        device=cfg.device,
    )
    
    # train/test split, the same as every earlier run (same seed, same call); the validation split of early stopping
    # is then carved out of train only, so the test concepts never take part in any choice
    dataset = TensorDataset(torch.from_numpy(X), torch.from_numpy(Y))
    generator = torch.Generator().manual_seed(cfg.random_seed)
    train_split = 1.0  - cfg.training.test_ratio
    train_full, _, test_set = random_split(
        dataset,
        [train_split, 0.0, cfg.training.test_ratio],
        generator=generator,
    )
    train_set, val_set, val_gold = train_full, None, None
    if cfg.training.val_only and cfg.training.val_ratio <= 0:
        raise SystemExit("--val-only needs a validation split (--val-ratio > 0)")
    if cfg.training.val_ratio > 0:
        n_val = int(round(len(train_full) * cfg.training.val_ratio))
        perm = torch.randperm(len(train_full), generator=torch.Generator().manual_seed(cfg.random_seed + 1)).tolist()
        base = train_full.indices
        val_set = Subset(dataset, [base[i] for i in perm[:n_val]])
        train_set = Subset(dataset, [base[i] for i in perm[n_val:]])
        # row of each validation concept's own vector in the KGE table, for its rank among all rows
        entity_to_idx = {str(ent): idx for idx, ent in idx_to_entity.items()}
        val_gold = torch.tensor([entity_to_idx[str(c)] for c in aligned_ids[val_set.indices]])
    print(f"Split: train {len(train_set)}, val {len(val_set) if val_set else 0}, test {len(test_set)}")

    model, history = train_mapper(
        train_set=train_set,
        val_set=val_set,
        val_gold=val_gold,
        kge_table=torch.from_numpy(rote_emb),
        model_config=cfg.model,
        training_config=cfg.training,
        device=cfg.device,
    )

    save_checkpoint(
        out_path=cfg.output_dir / "linear_mapper_qwen_to_rote.pt",
        model=model,
        history=history,
        in_dim=X.shape[1],
        out_dim=Y.shape[1],
    )

    # --val-only (model selection, e.g. the KGE finalists of kge_runs/launch/campaign.sh): only the validation
    # curves; neither train nor test is scored, so the test split plays no part in any choice
    metrics = {} if cfg.training.val_only else {
        split_name: compute_metrics(
            split, split_name, model, cfg.device,
            aligned_ids=aligned_ids, X=X, rote_emb=rote_emb,
            idx_to_entity=idx_to_entity, id_to_label=id_to_label, entity_id_to_label=entity_id_to_label,
            cfg=cfg
        )
        for split_name, split in (("train", train_set), ("test", test_set))
    }
    # the summary scripts read this file; "training" holds the per-epoch train loss and validation curves
    metrics["training"] = {
        "train_size": len(train_set), "val_size": len(val_set) if val_set else 0, "test_size": len(test_set),
        "batch_size": cfg.training.mapper_batch_size, "max_epochs": cfg.training.epochs,
        "patience": cfg.training.patience, **history,
    }
    (cfg.output_dir / "metrics_summary.json").write_text(json.dumps(metrics, indent=2))
    print(f"Pipeline completed. Outputs in: {cfg.output_dir}")

if __name__ == "__main__":
    main()
