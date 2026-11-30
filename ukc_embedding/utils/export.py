"""model.pt of a trained run, as geometry, mapping and WSD read it (run.py --export_dir).

1. `entity.weight` must hold the trained entity embeddings. The complex models (ComplEx, RotatE) train
   `embeddings.0.weight` instead and leave the `entity` table inherited from KGModel at its random init, so for
   them the trained table is copied over it.
2. Datasets built by data_build/build_ukc.py share the UKC id space, so concepts absent from their graph (pruned,
   islands, ...) still have a row in the entity table, left at its random init; geometry and mapping scan every
   row, so those rows would act as noise neighbours. When the dataset's triples do not cover every entity, the
   entity-indexed tensors keep only the concepts that occur in them, and a matching entity_to_id.pickle
   re-indexed to 0..n-1 is written next to model.pt.
"""
import logging
import pickle
from pathlib import Path

import numpy as np
import torch


def export(sd: dict) -> dict:
    if "embeddings.0.weight" in sd:
        sd["entity.weight"] = sd["embeddings.0.weight"].clone()
        logging.info("\t complex model: entity.weight <- embeddings.0.weight")
    return sd


def present_entities(data_dir: Path) -> np.ndarray:
    present = set()
    for split in ("train", "valid", "test"):
        arr = pickle.load(open(data_dir / f"{split}.pickle", "rb"))
        present.update(arr[:, 0].tolist())
        present.update(arr[:, 2].tolist())
    return np.array(sorted(present), dtype=np.int64)


def compact(sd: dict, data_dir: Path, keep: np.ndarray) -> tuple[dict, dict]:
    ent2id = pickle.load(open(data_dir / "entity_to_id.pickle", "rb"))
    n_ent = sd["entity.weight"].shape[0]
    idx = torch.from_numpy(keep)
    for k, v in list(sd.items()):
        if torch.is_tensor(v) and v.dim() >= 1 and v.shape[0] == n_ent and k != "rel.weight":
            sd[k] = v.index_select(0, idx).clone()
    old_to_new = {int(o): i for i, o in enumerate(keep)}
    logging.info(f"\t compact checkpoint: {len(keep)}/{n_ent} entities kept")
    return sd, {ent: old_to_new[i] for ent, i in ent2id.items() if i in old_to_new}


def write_model(sd: dict, data_dir, out_dir) -> Path:
    """Write out_dir/model.pt (and out_dir/entity_to_id.pickle when the table is compacted)."""
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sd = export({k: v.detach().cpu() for k, v in sd.items()})
    keep = present_entities(data_dir)
    if len(keep) < sd["entity.weight"].shape[0]:
        sd, ent2id = compact(sd, data_dir, keep)
        pickle.dump(ent2id, open(out_dir / "entity_to_id.pickle", "wb"))
    torch.save(sd, out_dir / "model.pt")
    logging.info(f"\t Exported {out_dir / 'model.pt'}")
    return out_dir / "model.pt"
