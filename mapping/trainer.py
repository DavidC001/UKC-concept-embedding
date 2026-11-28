from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

import torch
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm

from mapping.utils.config import TrainingConfig, ModelConfig
from mapping.model.mapping_model import build_mapper, contrastive_loss



def train_mapper(
    train_set: TensorDataset,
    training_config: TrainingConfig,
    model_config: ModelConfig,
    device: torch.device,
) -> Tuple[torch.nn.Module, list[float]]:
    """
    Train a mapper model using the provided training and test datasets.
    
    Args:
        train_set (TensorDataset): The training dataset.
        training_config (TrainingConfig): Configuration for training parameters.
        model_config (ModelConfig): Configuration for the model architecture.
        device (torch.device): The device to run the training on (CPU or GPU).
    
    Returns:
    """
    # Handle both TensorDataset and Subset cases
    dataset = train_set.dataset
    in_dim = dataset.tensors[0].shape[1]
    out_dim = dataset.tensors[1].shape[1]

    train_loader = DataLoader(train_set, batch_size=training_config.mapper_batch_size, shuffle=True)
    
    model = build_mapper(model_config, in_dim, out_dim).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), 
        lr=training_config.lr, weight_decay=training_config.weight_decay
    )

    train_loss_hist: list[float] = []

    for _ in tqdm(range(training_config.epochs), desc="Training mapper"):
        model.train()
        running = 0.0
        
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            
            optimizer.zero_grad()
            
            out = model(xb)
            loss = contrastive_loss(
                out, yb, 
                score=model_config.score, 
                temperature=model_config.temperature
            )
            
            loss.backward()
            optimizer.step()
            
            running += loss.item() * xb.size(0)
        train_epoch = running / len(train_set)
        train_loss_hist.append(train_epoch)

    return model, train_loss_hist


def save_checkpoint(
    out_path: Path,
    model: torch.nn.Module,
    train_loss: list[float],
    in_dim: int,
    out_dim: int,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "in_dim": in_dim,
            "out_dim": out_dim,
            "train_loss": train_loss,
        },
        out_path,
    )
