"""Configuration and CLI parsing for WSD training. The defaults are the final setup: only the KGE checkpoint, its
entity_to_id and its graph's relations CSV have to be given."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Optional, Sequence

project_root = Path(__file__).resolve().parents[1]

# UKC relation types the structured logits may use (ANTONYM, 30, is refused: positive propagation is wrong for it)
IS_A = 20
ANTONYM = 30


@dataclass
class DataConfig:
    # WSD corpora
    train_tsv: Path = project_root / "data/sources/wsd/train"
    """Training split TSV"""
    eval_tsv: Path = project_root / "data/sources/wsd/eval"
    """Evaluation split TSV"""
    test_tsv: Path = project_root / "data/sources/wsd/test"
    """Test split TSV"""
    sentence_embeddings: Path = project_root / "data/map_emb/sentences/sentence_embeddings_bert-large-cased_last4mean.npz"
    """npz of precomputed target-word vectors (data_build/build_wsd.py embeddings). The context input with
    encoder "precomputed"; with "lora", the frozen vectors the leave-one-out removes from the centroids"""
    train_candidates: Path = project_root / "data/sources/wsd/train_candidates.json"
    """Per-row candidate concept ids for the training split (data_build/build_wsd.py candidates); the train TSV lists only the gold"""

    # Concept graph
    concepts_csv: Path = project_root / "data/sources/ukc/concepts.csv"
    """Concept metadata CSV"""
    concept_rel_csv: Optional[Path] = None
    """Relations CSV of the KGE checkpoint's graph (data/graph/<dataset>/concept_relations.csv); required"""

    # Scoring
    eval_gold_dir: Path = project_root / "data/sources/wsd/eval-gold-standard"
    """Gold standard of the evaluation split"""
    test_gold_dir: Path = project_root / "data/sources/wsd/test-gold-standard"
    """Gold standard of the test split"""
    scorer_java: Path = project_root / "WSD/evaluation/Scorer.java"
    """Java scorer script"""


@dataclass
class EncoderConfig:
    mode: str = "precomputed"
    """"precomputed" reads data.sentence_embeddings; "lora" runs the encoder with LoRA adapters. Both give the
    usage centroids' feature space: mean of the last 4 layers, mean over the target's subwords, unit norm"""
    model_name: str = "bert-large-cased"
    """Encoder of the "lora" mode; must be the one the centroids and the precomputed vectors were built with"""
    max_length: int = 128
    """Maximum length of the input sequences"""
    lora_r: int = 8
    """LoRA rank"""
    lora_alpha: int = 16
    """LoRA alpha"""


@dataclass
class ConceptConfig:
    kge_checkpoint: Optional[Path] = None
    """KGE checkpoint providing the concept vectors; required"""
    entity_to_id: Optional[Path] = None
    """entity_to_id pickle matching the KGE checkpoint; required"""
    table_source: str = "kge"
    """Content of the (frozen) KGE slot, same width and mean row norm as the KGE table: "kge", "zeros" (no graph
    information), "random" (random rows) or "text" (table_text gloss embeddings, PCA to the KGE width)"""
    table_text: Optional[Path] = None
    """npz (concept_ids, embeddings) for table_source "text" """


@dataclass
class UsageConfig:
    centroids: Path = project_root / "data/map_emb/senses/usage_semcor_bert-large-cased_last4mean.npz"
    """npz of usage centroids (concept_ids, embeddings = mean training context, counts; data_build/build_wsd.py centroids)"""
    dim: int = 128
    """Width of the usage part of the context vector"""
    prior: str = "mlp"
    """Graph prior of a sense's usage vector: "mlp" (map from its KGE vector, gated by n / (n + tau)) or "none"
    (the plain sum: usage term only for senses seen in training)"""
    loo: bool = True
    """In training, score the gold sense against its centroid without the current context"""
    hide_prob: float = 0.13
    """In training, treat the gold sense as unseen for this share of the examples"""
    tau_init: float = 1.0
    """Initial tau of the evidence weight n / (n + tau)"""
    drop_prob: float = 0.25
    """Training-time share of the examples scored with the KGE part alone (usage part zeroed)"""
    kge_drop_prob: float = 0.25
    """Training-time share of the examples scored with the usage part alone (KGE part zeroed)"""


@dataclass
class ModelConfig:
    projector_layers: int = 1
    """Linear layers of the projector; 1 is EWISER's head"""
    hidden_dim: int = 1024
    """Hidden width of the projector (projector_layers > 1)"""
    norm: str = "batch"
    """Normalisation of the projector input: batch (BatchNorm, EWISER), layer (LayerNorm: per example, no batch
    statistics) or none"""
    learned_temperature: bool = False
    """Learn a logit scale (initialised at 10); off = fixed at 1, as in EWISER"""
    dropout: float = 0.2
    """Dropout of the projector and of the LoRA adapters"""


@dataclass
class StructuredLogitsConfig:
    enabled: bool = True
    """Propagate concept logits over the UKC graph (EWISER structured logits: q = z + sum_r beta_r A_r z)"""
    relations: tuple = (IS_A,)
    """UKC relation types, one adjacency each. IS_A (20) feeds parent logits to children; the others are symmetric"""
    trainable: bool = True
    """Whether the edge weights and the per-relation gains are trained"""
    max_incoming: int = 5
    """Maximum number of incoming neighbours per concept and relation"""


@dataclass
class TrainingConfig:
    epochs: int = 40
    """Maximum number of stage-1 epochs"""
    batch_size: int = 16
    """Training batch size"""
    eval_batch_size: int = 32
    """Evaluation batch size"""
    lr: float = 1e-4
    """Learning rate"""
    weight_decay: float = 1e-4
    """Weight decay"""
    candidates_only: bool = True
    """Restrict the training softmax to each word's candidate senses; off = softmax over all concepts"""
    negatives: int = 32
    """With candidates_only: also add this many uniformly sampled non-candidate senses per example to the softmax,
    so single-candidate examples still give a gradient"""
    negatives_pool: str = "seen"
    """Where the sampled negatives come from: "seen" (senses that occur as a training label; never-seen senses are
    not pushed down) or "all" (every concept)"""


@dataclass
class EarlyStoppingConfig:
    enabled: bool = True
    """Whether to stop early"""
    patience: int = 3
    """Epochs without improvement before stopping"""
    monitor: str = "eval_f1"
    """Monitored quantity: "eval_f1" (higher is better) or "eval_loss" (lower is better); also selects the best
    epoch. The direction follows from the monitor"""


@dataclass
class Stage2Config:
    epochs: int = 0
    """If > 0, a second stage (EWISER's) of at most this many epochs that also trains the usage-centroid table,
    starting from the best stage-1 weights. The KGE table always stays frozen"""
    lr: float = 1e-5
    """Learning rate of the second stage"""
    patience: int = 0
    """Early-stopping patience inside stage 2 (0 = same as stage 1)"""


@dataclass
class PipelineConfig:
    output_dir: Path = project_root / "WSD/outputs"
    """Directory of the run folders"""
    mode: str = "train"
    """Execution mode: "train" or "quick" (1 epoch, small batches)"""

    num_runs: int = 1
    """Number of seeds, to report mean and standard deviation"""
    random_seed: int = 42
    """Base random seed; run i uses random_seed + i"""
    device: str = "cuda"
    """Device to train and evaluate on"""

    save_checkpoints: bool = True
    """Save the best epoch's weights (best_model.pt) for every run"""
    use_wandb: bool = True
    """Log to Weights & Biases"""
    wandb_project: str = "wsd-unified"
    """Weights & Biases project"""

    data: DataConfig = field(default_factory=DataConfig)
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    concepts: ConceptConfig = field(default_factory=ConceptConfig)
    usage: UsageConfig = field(default_factory=UsageConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    structured_logits: StructuredLogitsConfig = field(default_factory=StructuredLogitsConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    early_stopping: EarlyStoppingConfig = field(default_factory=EarlyStoppingConfig)
    stage2: Stage2Config = field(default_factory=Stage2Config)


def _optional_path(value: str) -> Optional[Path]:
    return Path(value) if value else None


def _flag(parser, name, default, help=None):
    """--name / --no-name boolean switch."""
    parser.add_argument(f"--{name}", action=argparse.BooleanOptionalAction, default=default, help=help)


def parse_args(argv: Optional[Sequence[str]] = None) -> PipelineConfig:
    d = PipelineConfig()
    data, encoder, concepts, usage, model = d.data, d.encoder, d.concepts, d.usage, d.model
    logits, training, stopping, stage2 = d.structured_logits, d.training, d.early_stopping, d.stage2

    parser = argparse.ArgumentParser(description="WSD trainer (usage-centroid head over a frozen KGE table)")

    # === Pipeline ===
    parser.add_argument("--mode", choices=["train", "quick"], default=d.mode)
    parser.add_argument("--output-dir", type=Path, default=d.output_dir)
    parser.add_argument("--num-runs", type=int, default=d.num_runs)
    parser.add_argument("--seed", type=int, default=d.random_seed)
    parser.add_argument("--device", default=d.device)
    parser.add_argument("--no-save-checkpoints", action="store_false", dest="save_checkpoints", default=d.save_checkpoints,
                        help="Only write reports and predictions, no model weights")

    # === Data and graph ===
    parser.add_argument("--data-file", type=Path, default=data.sentence_embeddings, help="npz of precomputed target-word vectors")
    parser.add_argument("--concept-rel-csv", type=Path, required=True, help="relations CSV of --kge-checkpoint's graph")
    parser.add_argument("--kge-checkpoint", type=Path, required=True)
    parser.add_argument("--entity-to-id", type=Path, required=True, help="entity_to_id pickle matching --kge-checkpoint")

    # === Encoder ===
    parser.add_argument("--encoder", choices=["precomputed", "lora"], default=encoder.mode)
    parser.add_argument("--encoder-model", default=encoder.model_name)
    parser.add_argument("--max-length", type=int, default=encoder.max_length)
    parser.add_argument("--lora-r", type=int, default=encoder.lora_r)
    parser.add_argument("--lora-alpha", type=int, default=encoder.lora_alpha)

    # === KGE slot ===
    parser.add_argument("--concept-table", choices=["kge", "zeros", "random", "text"], default=concepts.table_source,
                        help="content of the KGE slot (baselines)")
    parser.add_argument("--concept-table-text", type=_optional_path, default=concepts.table_text)

    # === Usage part ===
    parser.add_argument("--usage-centroids", type=Path, default=usage.centroids)
    parser.add_argument("--usage-dim", type=int, default=usage.dim)
    parser.add_argument("--usage-prior", choices=["mlp", "none"], default=usage.prior)
    _flag(parser, "usage-loo", usage.loo)
    parser.add_argument("--usage-hide-prob", type=float, default=usage.hide_prob)
    parser.add_argument("--usage-tau-init", type=float, default=usage.tau_init)
    parser.add_argument("--usage-drop-prob", type=float, default=usage.drop_prob)
    parser.add_argument("--kge-drop-prob", type=float, default=usage.kge_drop_prob)

    # === Projector ===
    parser.add_argument("--projector-layers", type=int, default=model.projector_layers)
    parser.add_argument("--hidden-dim", type=int, default=model.hidden_dim)
    parser.add_argument("--projector-norm", choices=["batch", "layer", "none"], default=model.norm)
    _flag(parser, "learned-temperature", model.learned_temperature)
    parser.add_argument("--dropout", type=float, default=model.dropout)

    # === Structured logits ===
    _flag(parser, "structured-logits", logits.enabled)
    parser.add_argument("--structured-logits-relations", type=int, nargs="+", default=list(logits.relations))
    parser.add_argument("--structured-logits-fixed", action="store_false", dest="structured_logits_trainable", default=logits.trainable)
    parser.add_argument("--structured-logits-max-incoming", type=int, default=logits.max_incoming)

    # === Training ===
    parser.add_argument("--epochs", type=int, default=training.epochs)
    parser.add_argument("--batch-size", type=int, default=training.batch_size)
    parser.add_argument("--eval-batch-size", type=int, default=training.eval_batch_size)
    parser.add_argument("--lr", type=float, default=training.lr)
    parser.add_argument("--weight-decay", type=float, default=training.weight_decay)
    _flag(parser, "candidates-only", training.candidates_only)
    parser.add_argument("--loss-negatives", type=int, default=training.negatives)
    parser.add_argument("--loss-negatives-pool", choices=["seen", "all"], default=training.negatives_pool)

    # === Early stopping ===
    _flag(parser, "early-stopping", stopping.enabled)
    parser.add_argument("--early-stopping-patience", type=int, default=stopping.patience)
    parser.add_argument("--early-stopping-monitor", choices=["eval_f1", "eval_loss"], default=stopping.monitor)
    parser.add_argument("--early-stopping-mode", choices=["max", "min"], default=None,
                        help="deprecated: implied by the monitor (eval_f1: max, eval_loss: min); a contradicting value is an error")

    # === Stage 2 ===
    parser.add_argument("--stage2-epochs", type=int, default=stage2.epochs)
    parser.add_argument("--stage2-lr", type=float, default=stage2.lr)
    parser.add_argument("--stage2-patience", type=int, default=stage2.patience)

    args = parser.parse_args(argv)
    if ANTONYM in args.structured_logits_relations:
        parser.error("--structured-logits-relations: ANTONYM (30) would push antonyms up, not down")
    if args.concept_table == "text" and args.concept_table_text is None:
        parser.error("--concept-table text needs --concept-table-text")
    for flag in ("usage_drop_prob", "kge_drop_prob", "usage_hide_prob"):
        if not 0 <= getattr(args, flag) < 1:
            parser.error(f"--{flag.replace('_', '-')} must be in [0, 1)")
    if args.usage_drop_prob + args.kge_drop_prob >= 1:
        parser.error("--usage-drop-prob + --kge-drop-prob must be < 1")
    if args.structured_logits_max_incoming < 1:
        parser.error("--structured-logits-max-incoming must be >= 1")
    if len(set(args.structured_logits_relations)) != len(args.structured_logits_relations):
        parser.error("--structured-logits-relations: a relation is listed twice (its propagation would be doubled)")
    implied_mode = {"eval_f1": "max", "eval_loss": "min"}[args.early_stopping_monitor]
    if args.early_stopping_mode not in (None, implied_mode):
        parser.error(f"--early-stopping-mode {args.early_stopping_mode} contradicts --early-stopping-monitor "
                     f"{args.early_stopping_monitor} ({implied_mode})")
    if args.device.startswith("cuda"):
        import torch
        if not torch.cuda.is_available():
            parser.error(f"--device {args.device}, but CUDA is not available (use --device cpu)")
    if args.loss_negatives > 0 and not args.candidates_only:
        print("--no-candidates-only: the softmax is over all concepts, so no sampled negatives")
        args.loss_negatives = 0

    config = PipelineConfig(
        output_dir=args.output_dir,
        mode=args.mode,
        num_runs=args.num_runs,
        random_seed=args.seed,
        device=args.device,
        save_checkpoints=args.save_checkpoints,
        data=DataConfig(sentence_embeddings=args.data_file, concept_rel_csv=args.concept_rel_csv),
        encoder=EncoderConfig(
            mode=args.encoder,
            model_name=args.encoder_model,
            max_length=args.max_length,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
        ),
        concepts=ConceptConfig(
            kge_checkpoint=args.kge_checkpoint,
            entity_to_id=args.entity_to_id,
            table_source=args.concept_table,
            table_text=args.concept_table_text,
        ),
        usage=UsageConfig(
            centroids=args.usage_centroids,
            dim=args.usage_dim,
            prior=args.usage_prior,
            loo=args.usage_loo,
            hide_prob=args.usage_hide_prob,
            tau_init=args.usage_tau_init,
            drop_prob=args.usage_drop_prob,
            kge_drop_prob=args.kge_drop_prob,
        ),
        model=ModelConfig(
            projector_layers=args.projector_layers,
            hidden_dim=args.hidden_dim,
            norm=args.projector_norm,
            learned_temperature=args.learned_temperature,
            dropout=args.dropout,
        ),
        structured_logits=StructuredLogitsConfig(
            enabled=args.structured_logits,
            relations=tuple(args.structured_logits_relations),
            trainable=args.structured_logits_trainable,
            max_incoming=args.structured_logits_max_incoming,
        ),
        training=TrainingConfig(
            epochs=args.epochs,
            batch_size=args.batch_size,
            eval_batch_size=args.eval_batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            candidates_only=args.candidates_only,
            negatives=args.loss_negatives,
            negatives_pool=args.loss_negatives_pool,
        ),
        early_stopping=EarlyStoppingConfig(
            enabled=args.early_stopping,
            patience=args.early_stopping_patience,
            monitor=args.early_stopping_monitor,
        ),
        stage2=Stage2Config(epochs=args.stage2_epochs, lr=args.stage2_lr, patience=args.stage2_patience),
    )

    print("Pipeline configuration:")
    print(config)
    return config


def cfg_replace(cfg: PipelineConfig, overrides: dict[str, Any]) -> PipelineConfig:
    """Copy of `cfg` with the given fields replaced; keys are "field" or "section.field"."""
    for key, value in overrides.items():
        section, _, name = key.rpartition(".")
        if section:
            cfg = replace(cfg, **{section: replace(getattr(cfg, section), **{name: value})})
        else:
            cfg = replace(cfg, **{name: value})
    return cfg


def cfg_asdict(cfg: PipelineConfig) -> dict[str, Any]:
    """Nested dict of the config with Paths as strings, for config.json and wandb."""
    def plain(value):
        if isinstance(value, dict):
            return {k: plain(v) for k, v in value.items()}
        return str(value) if isinstance(value, Path) else value

    return plain(asdict(cfg))
