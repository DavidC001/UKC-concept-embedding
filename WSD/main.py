"""Main entry point for WSD training."""

from WSD.config import PipelineConfig, cfg_replace, parse_args
from WSD.pipeline import train


def _quick(cfg: PipelineConfig) -> PipelineConfig:
    """One epoch with small batches."""
    return cfg_replace(cfg, {
        "training.epochs": 1,
        "training.batch_size": min(cfg.training.batch_size, 8),
        "training.eval_batch_size": min(cfg.training.eval_batch_size, 8),
    })


def main():
    cfg = parse_args()
    train(_quick(cfg) if cfg.mode == "quick" else cfg)


if __name__ == "__main__":
    main()
