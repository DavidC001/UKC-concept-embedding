from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

project_root = Path(__file__).resolve().parents[1]


@dataclass
class SteeringConfig:
    project_root: Path = project_root
    """Root directory of the project, used to resolve relative paths"""
    mode: str = "train"
    """Execution mode: targets, teacher, train, eval, baselines (text baselines only, no projector) or generate"""

    # data
    concept_checkpoint: Path = Path(project_root / "data/KGEmodels/standalone/05_23/UKC/RotE_16_39_44/model_checkpoint/model_20260523_163944_best.pt")
    """KGE checkpoint holding the concept embeddings (input dim is read from it)"""
    entity_to_id: Path = Path(project_root / "data/graph/UKC/entity_to_id.pickle")
    """Entity-to-index pickle the KGE checkpoint was trained with"""
    concept_filter: Optional[Path] = None
    """Another entity_to_id pickle: keep only concepts also in it, so KGEs trained on different graphs share one split"""
    concepts_csv: Path = Path(project_root / "data/sources/ukc/concepts.csv")
    """Concept metadata CSV (id, label, ...)"""
    concept_glosses_csv: Path = Path(project_root / "data/sources/ukc/concept_glosses.csv")
    """CSV with columns: concept_id, gloss"""
    concept_relations_csv: Path = Path(project_root / "data/sources/ukc/concept_relations.csv")
    """Concept graph CSV"""
    test_ratio: float = 0.1
    """Fraction of concepts held out for evaluation"""
    val_ratio: float = 0.02
    """Fraction of the training concepts used for early stopping"""
    limit: Optional[int] = None
    """Optional cap on the number of concepts (for quick runs)"""

    # model
    llm_name: str = "meta-llama/Llama-3.2-1B-Instruct"
    """HF causal LM to steer (kept frozen)"""
    injection: str = "both"
    """soft_token, residual or both (shared projector backbone)"""
    num_soft_tokens: int = 4
    """Number of soft tokens produced by the soft-token head"""
    inject_layer: Optional[int] = None
    """Decoder layer whose output receives the residual vector (default: num_layers // 3)"""
    projector_hidden: int = 1024
    """Hidden size of the projector backbone"""
    projector_linear: bool = False
    """KGE path is a purely linear map (one Linear, no LayerNorm / GELU); output normalisation and gates unchanged"""
    projector_linear_norm: bool = False
    """KGE path is the MLP backbone without GELUs: LayerNorm -> Linear -> Linear -> head (only LayerNorm is nonlinear)"""
    projector_no_bias: bool = False
    """No bias terms in the KGE path. With --projector-linear: soft tokens = normalize(M e); alone: the MLP without biases (LayerNorm too)"""
    prompt_shots: int = 0
    """Solved examples ("Describe <word>." -> gold gloss, training concepts) written as earlier chat turns before the
    injected prompt, in training and at inference, so the soft tokens only carry the concept and not the answer style"""
    shot_examples: list = field(default_factory=list)
    """[question, answer] pairs actually used (filled by train from --prompt-shots, restored from the checkpoint)"""
    lemma_in_prompt_prob: float = 0.0
    """Probability of also writing the concept label in the training prompt"""
    max_gloss_tokens: int = 64
    """Gloss tokens used as generation target"""
    prompt_style: str = "define"
    """Instruction wording: define ("Define the concept ...") or describe ("Describe ...")"""
    ce_weight: float = 1.0
    """Weight of the CE loss on the gold gloss (0 = train on the representation target only)"""

    # fusion of the KGE embedding with the concept's word (soft-token head)
    fusion: bool = False
    """Soft tokens from a transformer mixing the KGE embedding with the word's input embeddings (FusionProjector)"""
    fusion_type: str = "attn"
    """attn: transformer mixing (FusionProjector); gated: gated sum of KGE and word soft tokens (GatedFusionProjector);
    token_last / token_pos: the KGE is fused into the word's own token embeddings, last token only or each position with its
    own head (TokenFusionProjector); the prompt holds exactly the word's tokens"""
    init_projector: Optional[Path] = None
    """Projector checkpoint whose matching weights initialise the new projector (e.g. the KGE path of a gated fusion)"""
    word_ramp: Optional[list[float]] = None
    """Gated fusion: [start, end] as fractions of the training steps. The word is off (KGE only) before start, fades in
    linearly until end, then the learned gates act freely. Checkpoints are only kept once the ramp has ended."""
    fusion_layers: int = 2
    fusion_heads: int = 8
    max_word_tokens: int = 8
    """Word tokens fed to the fusion module (the word is never written in the prompt)"""
    drop_kge_prob: float = 0.25
    """Training: probability of replacing the KGE input by a learned null vector"""
    drop_word_prob: float = 0.25
    """Training: probability of masking the word (exclusive with dropping the KGE)"""

    # representation-matching objective (soft-token head)
    rep_weight: float = 0.0
    """Weight of the loss matching the soft tokens' hidden states to the word's in a relations-rich teacher prompt"""
    rep_layers: list[int] = field(default_factory=lambda: [3, 7, 11, 15])
    """Decoder layers whose outputs are matched"""
    rep_pool: str = "last"
    """last: last word token vs last soft token; mean: mean over the word span vs mean over the soft tokens"""
    max_relations: int = 8
    """Neighbourhood sentences written in the teacher prompt"""

    # output distillation (soft-token head): match the teacher's next-token distributions along its own answer
    kd_weight: float = 0.0
    """Weight of KL(teacher || student) on the teacher's answer to "<relations> Describe <word>." """
    kd_responses: Optional[Path] = None
    """Cached teacher answers (default: steering/outputs/teacher/{llm}_responses.csv), written by --mode teacher"""
    kd_max_tokens: int = 64
    """Length of the generated teacher answers"""

    # auxiliary objective
    aux_weight: float = 1.0
    """Weight of the cosine loss between the residual head and the target steering vector"""
    targets_path: Optional[Path] = None
    """Cached target steering vectors (default: output_dir/targets/{llm}_L{layer}.npz)"""
    targets_split: str = "train"
    """Concepts to compute targets for: train or all"""
    targets_batch_size: int = 128
    """Batch size for target extraction"""

    # training
    epochs: int = 1
    batch_size: int = 16
    lr: float = 1e-4
    weight_decay: float = 1e-2
    log_every: int = 50
    eval_every: int = 1000
    """Steps between validation passes"""
    patience: int = 3
    """Validation passes without improvement before stopping"""
    use_wandb: bool = False
    wandb_project: str = "ukc-steering"

    # generation / evaluation
    alpha: float = 1.0
    """Multiplier for the residual vector at inference"""
    alphas: list[float] = field(default_factory=lambda: [0.0, 1.0, 2.0, 4.0])
    """Alphas swept in generate mode for residual injection"""
    max_new_tokens: int = 48
    eval_samples: int = 200
    eval_per_pos: int = 0
    eval_polysemous: bool = False
    """Evaluate on test concepts whose label names >= 2 concepts; adds sense_acc and the sense_swap steering test"""
    """If > 0, evaluate on up to this many test concepts per part of speech (noun/adj/verb/adv) instead of eval_samples"""
    concept_pos_csv: Path = Path(project_root / "data/sources/ukc/concept_pos.csv")
    """concept_id -> pos (1 noun, 2 adjective, 3 verb, 4 adverb; see data_build/graph_utils/normalize_triples.py POS_ROOTS)"""
    """Held-out concepts used in eval mode"""
    few_shot: int = 5
    """Solved examples (training concepts, gold gloss as the answer) prepended to the text baselines; 0 = zero-shot only"""
    steer_pairs: list[str] = field(default_factory=lambda: ["car:dog", "dog:car", "vehicle:animal", "animal:vehicle", "tree:fish"])
    """WORD:CONCEPT pairs: prompt mentions WORD while CONCEPT is injected"""
    num_random_steer_pairs: int = 100
    eval_encoder: str = "Qwen/Qwen3-Embedding-8B"
    """SentenceTransformer used to compare generations with glosses ('none' to skip)"""
    repeng_labels: list[str] = field(default_factory=lambda: ["animal", "vehicle", "dog", "food"])
    """Concepts for which a repeng ControlVector is trained for comparison"""

    # generate mode
    label: Optional[str] = None
    """Concept label to inject in generate mode"""
    concept_id: Optional[str] = None
    """Concept id to inject in generate mode (overrides label)"""
    prompt_label: Optional[str] = None
    """Word written in the prompt in generate mode (conflict test)"""

    checkpoint: Optional[Path] = None
    """Projector checkpoint (default: output_dir/projector_{injection}.pt)"""
    output_dir: Path = Path(project_root / "steering/outputs")
    random_seed: int = 42
    device: str = "cuda"

    @property
    def modes(self) -> list[str]:
        return ["soft_token", "residual"] if self.injection == "both" else [self.injection]

    def resolved_checkpoint(self) -> Path:
        return self.checkpoint or self.output_dir / f"projector_{self.injection}.pt"

    def resolved_kd_responses(self) -> Path:
        if self.kd_responses is not None:
            return self.kd_responses
        return self.project_root / "steering/outputs/teacher" / f"{self.llm_name.replace('/', '_')}_responses.csv"

    def resolved_targets(self, layer: int) -> Path:
        if self.targets_path is not None:
            return self.targets_path
        return self.output_dir / "targets" / f"{self.llm_name.replace('/', '_')}_L{layer}.npz"


def cfg_asdict(cfg: SteeringConfig) -> dict[str, Any]:
    return {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()}


def parse_args() -> SteeringConfig:
    d = SteeringConfig()
    p = argparse.ArgumentParser(description="Steer a frozen LLM with UKC concept embeddings")
    p.add_argument("--mode", choices=["targets", "teacher", "train", "eval", "baselines", "generate"], default=d.mode)

    p.add_argument("--concept-checkpoint", type=Path, default=d.concept_checkpoint)
    p.add_argument("--entity-to-id", type=Path, default=d.entity_to_id)
    p.add_argument("--concept-filter", type=Path, default=d.concept_filter)
    p.add_argument("--concepts-csv", type=Path, default=d.concepts_csv)
    p.add_argument("--concept-glosses-csv", type=Path, default=d.concept_glosses_csv)
    p.add_argument("--concept-relations-csv", type=Path, default=d.concept_relations_csv)
    p.add_argument("--test-ratio", type=float, default=d.test_ratio)
    p.add_argument("--val-ratio", type=float, default=d.val_ratio)
    p.add_argument("--limit", type=int, default=d.limit)

    p.add_argument("--llm-name", default=d.llm_name)
    p.add_argument("--injection", choices=["soft_token", "residual", "both"], default=d.injection)
    p.add_argument("--num-soft-tokens", type=int, default=d.num_soft_tokens)
    p.add_argument("--inject-layer", type=int, default=d.inject_layer)
    p.add_argument("--projector-hidden", type=int, default=d.projector_hidden)
    p.add_argument("--projector-linear", action="store_true", default=d.projector_linear)
    p.add_argument("--projector-linear-norm", action="store_true", default=d.projector_linear_norm)
    p.add_argument("--projector-no-bias", action="store_true", default=d.projector_no_bias)
    p.add_argument("--prompt-shots", type=int, default=d.prompt_shots)
    p.add_argument("--lemma-in-prompt-prob", type=float, default=d.lemma_in_prompt_prob)
    p.add_argument("--max-gloss-tokens", type=int, default=d.max_gloss_tokens)
    p.add_argument("--prompt-style", choices=["define", "describe"], default=d.prompt_style)
    p.add_argument("--ce-weight", type=float, default=d.ce_weight)
    p.add_argument("--fusion", action="store_true", default=d.fusion)
    p.add_argument("--fusion-type", choices=["attn", "gated", "token_last", "token_pos"], default=d.fusion_type)
    p.add_argument("--init-projector", type=Path, default=d.init_projector)
    p.add_argument("--word-ramp", type=float, nargs=2, default=d.word_ramp, metavar=("START", "END"))
    p.add_argument("--fusion-layers", type=int, default=d.fusion_layers)
    p.add_argument("--fusion-heads", type=int, default=d.fusion_heads)
    p.add_argument("--max-word-tokens", type=int, default=d.max_word_tokens)
    p.add_argument("--drop-kge-prob", type=float, default=d.drop_kge_prob)
    p.add_argument("--drop-word-prob", type=float, default=d.drop_word_prob)

    p.add_argument("--rep-weight", type=float, default=d.rep_weight)
    p.add_argument("--rep-layers", type=int, nargs="+", default=d.rep_layers)
    p.add_argument("--rep-pool", choices=["last", "mean"], default=d.rep_pool)
    p.add_argument("--max-relations", type=int, default=d.max_relations)
    p.add_argument("--kd-weight", type=float, default=d.kd_weight)
    p.add_argument("--kd-responses", type=Path, default=d.kd_responses)
    p.add_argument("--kd-max-tokens", type=int, default=d.kd_max_tokens)

    p.add_argument("--aux-weight", type=float, default=d.aux_weight)
    p.add_argument("--targets-path", type=Path, default=d.targets_path)
    p.add_argument("--targets-split", choices=["train", "all"], default=d.targets_split)
    p.add_argument("--targets-batch-size", type=int, default=d.targets_batch_size)

    p.add_argument("--epochs", type=int, default=d.epochs)
    p.add_argument("--batch-size", type=int, default=d.batch_size)
    p.add_argument("--lr", type=float, default=d.lr)
    p.add_argument("--weight-decay", type=float, default=d.weight_decay)
    p.add_argument("--log-every", type=int, default=d.log_every)
    p.add_argument("--eval-every", type=int, default=d.eval_every)
    p.add_argument("--patience", type=int, default=d.patience)
    p.add_argument("--use-wandb", action="store_true", default=d.use_wandb)
    p.add_argument("--wandb-project", default=d.wandb_project)

    p.add_argument("--alpha", type=float, default=d.alpha)
    p.add_argument("--alphas", type=float, nargs="+", default=d.alphas)
    p.add_argument("--max-new-tokens", type=int, default=d.max_new_tokens)
    p.add_argument("--eval-samples", type=int, default=d.eval_samples)
    p.add_argument("--eval-per-pos", type=int, default=d.eval_per_pos)
    p.add_argument("--eval-polysemous", action="store_true", default=d.eval_polysemous)
    p.add_argument("--concept-pos-csv", type=Path, default=d.concept_pos_csv)
    p.add_argument("--few-shot", type=int, default=d.few_shot)
    p.add_argument("--steer-pairs", nargs="*", default=d.steer_pairs)
    p.add_argument("--num-random-steer-pairs", type=int, default=d.num_random_steer_pairs)
    p.add_argument("--eval-encoder", default=d.eval_encoder)
    p.add_argument("--repeng-labels", nargs="*", default=d.repeng_labels)

    p.add_argument("--label", default=d.label)
    p.add_argument("--concept-id", default=d.concept_id)
    p.add_argument("--prompt-label", default=d.prompt_label)

    p.add_argument("--checkpoint", type=Path, default=d.checkpoint)
    p.add_argument("--output-dir", type=Path, default=d.output_dir)
    p.add_argument("--random-seed", type=int, default=d.random_seed)
    p.add_argument("--device", default=d.device)

    args = p.parse_args()
    return SteeringConfig(**{k: v for k, v in vars(args).items()})
