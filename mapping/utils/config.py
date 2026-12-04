from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
import yaml

project_root = Path(__file__).resolve().parents[2]


@dataclass
class DataConfig:
    # Graph Data paths
    concept_glosses_csv: Path = Path(project_root / "data/sources/ukc/concept_glosses.csv")
    """CSV with columns: concept_id, gloss"""
    concepts_csv: Path = Path(project_root / "data/sources/ukc/concepts.csv")
    """Optional concept metadata CSV"""
    concept_relations_csv: Path = Path(project_root / "data/sources/ukc/concept_relations.csv")
    """Concept graph CSV used for geodesic analysis"""
    
    # KGE embedding paths
    rote_checkpoint: Path = Path(project_root / "data/KGEmodels/legacy/RotE/model.pt")
    """RotE checkpoint path"""
    entity_to_id: Path = Path(project_root / "data/KGEmodels/legacy/RotE/entity_to_id.pickle")
    """Entity-to-index pickle used to align concept ids"""
    
    # Gloss encoding model
    model_name: str = "Qwen/Qwen3-Embedding-8B"
    """SentenceTransformer model name for gloss encoding"""
    embedding_batch_size: int = 512
    """Batch size for encoding glosses into embeddings"""
    
@dataclass
class ModelConfig:
    mapper: str = "linear"
    """Mapper architecture: linear, or mlp (LayerNorm + 2 GELU hidden layers, as in steering)"""
    mapper_hidden: int = 1024
    """Hidden width of the mlp mapper"""
    mapper_depth: int = 1
    """Hidden layers of the mlp mapper (1 = up/down projection)"""
    mapper_dropout: float = 0.0
    """Dropout after each GELU of the mlp mapper"""
    score: str = "dot"
    """Similarity of the contrastive loss and of the neighbour retrieval: dot (raw KGE vectors, the norm counts)
    or cosine (unit vectors, the norm is discarded)"""
    temperature: float | None = None
    """InfoNCE temperature; None = 1.0 for dot, 0.07 for cosine"""
    
@dataclass
class TrainingConfig:
    mapper_batch_size: int = 4096
    """Batch size for training the mapper (the validation curves of 2026-11-30: 4096 reaches the plateau of
    40000 in the same number of optimizer steps, in ~10x less time)"""
    epochs: int = 1000
    """Maximum number of training epochs (with a validation split, early stopping usually ends training first)"""
    val_ratio: float = 0.1
    """Fraction of the train split held out for validation and early stopping (0 = no validation: train for
    exactly `epochs`, the behaviour before 2026-11-30). The test split is never used for any choice."""
    patience: int = 30
    """Epochs without a better validation MRR before training stops; the best epoch's weights are kept"""
    val_only: bool = False
    """Score only the validation split (model selection): metrics_summary.json holds just the training curves"""
    lr: float = 1e-3
    """Learning rate"""
    weight_decay: float = 1e-2
    """Weight decay for mapper optimizer"""
    test_ratio: float = 0.3
    """Ratio of training data to use for testing"""
    top_k: int = 10
    """Number of nearest neighbors to retrieve during evaluation"""
    run_geodesic: bool = True
    """Whether to run geodesic distance analysis after mapping evaluation"""

@dataclass
class PipelineConfig:
    project_root: Path = project_root
    """Root directory of the project, used to resolve relative paths"""
    output_dir: Path = Path(project_root / "kge_runs/pipelines/legacy/mapping/outputs")
    """Output directory"""
    
    random_seed: int = 42
    """Random seed for reproducibility"""
    device: str = "cuda"
    """Device to run training and inference on"""
    
    data: DataConfig = field(default_factory=DataConfig)
    """Data configuration"""
    
    model: ModelConfig = field(default_factory=ModelConfig)
    """Model configuration"""
    
    training: TrainingConfig = field(default_factory=TrainingConfig)
    """Training configuration"""

def parse_args() -> PipelineConfig:
    defaults = PipelineConfig()

    parser = argparse.ArgumentParser( description="Encode concept glosses and train a mapper into RotE embedding space" )
    
    # === Data arguments ===
    parser.add_argument( "--concept-glosses-csv", type=Path, default=defaults.data.concept_glosses_csv, help="CSV with columns: concept_id, gloss" )
    parser.add_argument( "--concepts-csv", type=Path, default=defaults.data.concepts_csv, help="Optional concept metadata CSV" )
    parser.add_argument( "--concept-relations-csv", type=Path, default=defaults.data.concept_relations_csv, help="Concept graph CSV used for geodesic analysis" )
    parser.add_argument( "--rote-checkpoint", type=Path, default=defaults.data.rote_checkpoint, help="RotE checkpoint path" )
    parser.add_argument( "--entity-to-id", type=Path, default=defaults.data.entity_to_id, help="Entity-to-index pickle used to align concept ids" )
    parser.add_argument( "--model-name", type=str, default=defaults.data.model_name, help="SentenceTransformer model name for gloss encoding" )
    parser.add_argument( "--embedding-batch-size",  type=int,  default=defaults.data.embedding_batch_size )
    
    # === Training arguments ===
    parser.add_argument( "--mapper-batch-size",  type=int,  default=defaults.training.mapper_batch_size )
    parser.add_argument( "--epochs",  type=int,  default=defaults.training.epochs, help="maximum epochs" )
    parser.add_argument( "--val-ratio",  type=float,  default=defaults.training.val_ratio, help="validation fraction of the train split (0 = none, fixed epochs)" )
    parser.add_argument( "--val-only", action="store_true", help="score only the validation split (for model selection; train and test are not scored)" )
    parser.add_argument( "--patience",  type=int,  default=defaults.training.patience, help="epochs without a better validation MRR before stopping" )
    parser.add_argument( "--lr",  type=float,  default=defaults.training.lr )
    parser.add_argument( "--weight-decay",  type=float,  default=defaults.training.weight_decay )
    parser.add_argument( "--test-ratio",  type=float,  default=defaults.training.test_ratio )
    parser.add_argument( "--top-k",  type=int,  default=defaults.training.top_k )
    parser.add_argument( "--no-geodesic", action="store_true", help="Disable geodesic distance analysis" )

    # === Model arguments ===
    parser.add_argument( "--mapper",  choices=["linear", "mlp"],  default=defaults.model.mapper )
    parser.add_argument( "--mapper-hidden",  type=int,  default=defaults.model.mapper_hidden )
    parser.add_argument( "--mapper-depth",  type=int,  default=defaults.model.mapper_depth )
    parser.add_argument( "--mapper-dropout",  type=float,  default=defaults.model.mapper_dropout )
    parser.add_argument( "--score",  choices=["dot", "cosine"],  default=defaults.model.score, help="dot keeps the scale of the KGE vectors, cosine normalises them")
    parser.add_argument( "--temperature",  type=float,  default=defaults.model.temperature, help="InfoNCE temperature (default 1.0 for dot, 0.07 for cosine)" )

    # === Pipeline arguments ===
    parser.add_argument( "--output-dir", type=Path, default=defaults.output_dir, help="Output directory" )
    parser.add_argument( "--random-seed",  type=int,  default=defaults.random_seed )
    parser.add_argument( "--device", type=str, default=defaults.device, help="auto, cuda, mps, cpu" )

    args = parser.parse_args()

    config = PipelineConfig(
        output_dir=args.output_dir,
        data=DataConfig(
          concept_glosses_csv=args.concept_glosses_csv,
          concepts_csv=args.concepts_csv,
          concept_relations_csv=args.concept_relations_csv,
          rote_checkpoint=args.rote_checkpoint,
          entity_to_id=args.entity_to_id,  
          model_name=args.model_name,
          embedding_batch_size=args.embedding_batch_size,
        ),
        model=ModelConfig(
            mapper=args.mapper,
            mapper_hidden=args.mapper_hidden,
            mapper_depth=args.mapper_depth,
            mapper_dropout=args.mapper_dropout,
            temperature=args.temperature,
            score=args.score,
        ),
        training=TrainingConfig(
            mapper_batch_size=args.mapper_batch_size,
            epochs=args.epochs,
            val_ratio=args.val_ratio,
            patience=args.patience,
            val_only=args.val_only,
            lr=args.lr,
            weight_decay=args.weight_decay,
            test_ratio=args.test_ratio,
            top_k=args.top_k,
            run_geodesic=not args.no_geodesic,
        ),
        
        random_seed=args.random_seed,
        device=args.device,
    )

    # print config for debugging
    print("Pipeline configuration:")
    print(config)
    
    return config
