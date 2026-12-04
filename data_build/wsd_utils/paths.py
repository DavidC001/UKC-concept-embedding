"""Where the WSD artefacts live (see data_build/README.md)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
WSD_SOURCES = DATA / "sources" / "wsd"
SPLITS = {s: WSD_SOURCES / s for s in ("train", "eval", "test")}
TRAIN_CANDIDATES = WSD_SOURCES / "train_candidates.json"
CONCEPTS_CSV = DATA / "sources" / "ukc" / "concepts.csv"
WN_MAP = DATA / "sources" / "wn_map"
SENTENCES = DATA / "map_emb" / "sentences"
SENSES = DATA / "map_emb" / "senses"

DEFAULT_ENCODER = "bert-large-cased"


def sentence_embeddings_path(model_name: str, tag: str) -> Path:
    """data/map_emb/sentences/sentence_embeddings_<model>_<tag>.npz (tag names the features, e.g. last4mean)."""
    return SENTENCES / f"sentence_embeddings_{model_name.replace('/', '_')}_{tag}.npz"


def usage_centroids_path(sentence_embeddings: Path) -> Path:
    """data/map_emb/senses/usage_semcor_<model>_<tag>.npz, named after the vectors they average."""
    name = Path(sentence_embeddings).stem.removeprefix("sentence_embeddings_")
    return SENSES / f"usage_semcor_{name}.npz"
