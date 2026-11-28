#!/usr/bin/env python3
from __future__ import annotations

import json
import random
from pathlib import Path
import sys

import numpy as np
import torch

from torch.utils.data import TensorDataset, random_split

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
    
    # split into train/val/test sets
    dataset = TensorDataset(torch.from_numpy(X), torch.from_numpy(Y))
    generator = torch.Generator().manual_seed(cfg.random_seed)
    train_split = 1.0  - cfg.training.test_ratio
    train_set, _, test_set = random_split(
        dataset,
        [train_split, 0.0, cfg.training.test_ratio],
        generator=generator,
    )

    model, train_loss = train_mapper(
        train_set=train_set,
        model_config=cfg.model,
        training_config=cfg.training,
        device=cfg.device,
    )

    save_checkpoint(
        out_path=cfg.output_dir / "linear_mapper_qwen_to_rote.pt",
        model=model,
        train_loss=train_loss,
        in_dim=X.shape[1],
        out_dim=Y.shape[1],
    )

    metrics = {
        split_name: compute_metrics(
            split, split_name, model, cfg.device,
            aligned_ids=aligned_ids, X=X, rote_emb=rote_emb,
            idx_to_entity=idx_to_entity, id_to_label=id_to_label, entity_id_to_label=entity_id_to_label,
            cfg=cfg
        )
        for split_name, split in (("train", train_set), ("test", test_set))
    }
    # the summary scripts read this file
    (cfg.output_dir / "metrics_summary.json").write_text(json.dumps(metrics, indent=2))
    print(f"Pipeline completed. Outputs in: {cfg.output_dir}")

if __name__ == "__main__":
    main()
