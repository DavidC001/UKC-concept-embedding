"""Files every built variant folder gets (concept_relations.csv, README) and folder comparison."""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd


def write_concept_relations(d: Path):
    """id,relation_type,src_con_id,trg_con_id of every triple (train + valid + test, deduplicated).

    relation_type is the UKC relation id; POS-typed relations ("31:NV") map back to 31."""
    ent2id = pickle.load(open(d / "entity_to_id.pickle", "rb"))
    rel2id = pickle.load(open(d / "relation_to_id.pickle", "rb"))
    id2ent = {v: int(k) for k, v in ent2id.items()}
    id2type = {v: int(str(k).split(":")[0]) for k, v in rel2id.items()}
    arr = np.unique(np.concatenate([pickle.load(open(d / f"{s}.pickle", "rb")) for s in ("train", "valid", "test")]), axis=0)
    df = pd.DataFrame({"relation_type": [id2type[r] for r in arr[:, 1]],
                       "src_con_id": [id2ent[h] for h in arr[:, 0]],
                       "trg_con_id": [id2ent[t] for t in arr[:, 2]]})
    df = df.sort_values(["relation_type", "src_con_id", "trg_con_id"]).drop_duplicates().reset_index(drop=True)
    df.insert(0, "id", range(len(df)))
    df.to_csv(d / "concept_relations.csv", index=False)
    return df


def write_readme(d: Path, name: str, log: list, rels: pd.DataFrame):
    tr, va, te = (len(pickle.load(open(d / f"{s}.pickle", "rb"))) for s in ("train", "valid", "test"))
    sym = pickle.load(open(d / "symmetric.pickle", "rb")) if (d / "symmetric.pickle").exists() else []
    prev = (d / "README").read_text() if (d / "README").exists() else ""
    text = [f"{name}: built by data_build/build_ukc.py", "Steps:"] + [f"  - {l}" for l in log]
    text += [f"train {tr}, valid {va}, test {te} triples; {rels[['src_con_id', 'trg_con_id']].stack().nunique()} concepts",
             f"concept_relations.csv: {len(rels)} edges, per relation_type {rels.relation_type.value_counts().sort_index().to_dict()}",
             f"symmetric relation ids: {sym}" if sym else "no symmetric relations (every reciprocal is r^-1)"]
    if prev:
        text += ["", prev]
    (d / "README").write_text("\n".join(text) + "\n")


def compare(a: Path, b: Path) -> list[str]:
    """Differences between two variant folders (pickles compared by content)."""
    diffs = []
    for f in ("train.pickle", "valid.pickle", "test.pickle", "entity_to_id.pickle", "relation_to_id.pickle",
              "to_skip.pickle", "symmetric.pickle"):
        pa, pb = a / f, b / f
        if not pa.exists() and not pb.exists():
            continue
        if pa.exists() != pb.exists():
            diffs.append(f"{f}: only in {'new' if pa.exists() else 'old'}")
            continue
        x, y = pickle.load(open(pa, "rb")), pickle.load(open(pb, "rb"))
        if isinstance(x, np.ndarray):
            if not np.array_equal(x, y):
                same = set(map(tuple, x.tolist())) == set(map(tuple, y.tolist()))
                diffs.append(f"{f}: {'same triples, different order' if same else f'different ({len(x)} vs {len(y)})'}")
        elif x != y:
            diffs.append(f"{f}: different")
    return diffs
