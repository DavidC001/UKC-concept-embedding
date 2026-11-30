#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from steering.config import parse_args


def main() -> None:
    cfg = parse_args()
    if cfg.mode == "targets":
        from steering.targets import run_targets

        run_targets(cfg)
    elif cfg.mode == "teacher":
        from steering.distill import run_teacher

        run_teacher(cfg)
    elif cfg.mode == "train":
        from steering.train import run_train

        run_train(cfg)
    elif cfg.mode == "eval":
        from steering.evaluate import run_eval

        run_eval(cfg)
    elif cfg.mode == "baselines":
        from steering.evaluate import run_baselines

        run_baselines(cfg)
    elif cfg.mode == "generate":
        from steering.evaluate import run_generate

        run_generate(cfg)


if __name__ == "__main__":
    main()
