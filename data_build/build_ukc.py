#!/usr/bin/env python3
"""Build every UKC dataset variant used in the experiments, from the raw inputs in data/sources/ukc/.

Each variant is a self-contained folder <out>/<NAME>/ with
  train.pickle valid.pickle test.pickle to_skip.pickle   KGE training data (ukc_embedding/run.py)
  entity_to_id.pickle relation_to_id.pickle              id maps (UKC concept id -> row, relation -> id)
  [symmetric.pickle]                                     relations whose reciprocal reuses r
  concept_relations.csv                                  id,relation_type,src_con_id,trg_con_id of every
                                                         triple: the graph geometry/mapping/WSD read
  README                                                 how it was built

Variants (split = 90/5/5 held-out pairs; full = every triple in train, valid/test = the split's
held-out triples, so MRR measures memorisation):

  relations   roots            split                     full
  UKC         POS roots        UKC_SPLIT                 UKC (legacy: valid = test = train)
  UKC         none             UKC_noroot                UKC_noroot_full
  UKC + lex   POS roots        UKC_lex_norm              UKC_lex_norm_full
  UKC + lex   none             UKC_lex_noroot            UKC_lex_noroot_full
  cleaned     none             UKC_lex_noroot_canon      UKC_lex_noroot_canon_full

  UKC relations : 20 IS_A, 22 PART_OF, 34 VALUE_OF, 36 SUBSTANCE_OF, 37 MEMBER_OF (43 HAS_ASPECT dropped)
  lex           : + ANTONYM, RELATED_FORM, PERTAINS_TO, SIMILAR_TO, ... (data/sources/ukc/raw/lexical_relations.tsv)
  POS roots     : graph_utils/normalize_triples.py attach every
                  POS-internal root to a synthetic POS root (noun -> entity)
  none          : normalize_triples(no_roots=True) (prune, keep the largest connected component)
  cleaned       : graph_utils/canonicalize_relations.py (one stored direction per relation, symmetric
                  relations, RELATED_FORM split by POS, HAS_ASPECT -> IS_A, RELATED_FORM dropped where
                  a more specific relation links the pair)

Inputs (data/ is not in git):
  data/sources/ukc/concept_relations.csv          UKC relations after graph_utils/source_tables.py (POS roots)
  data/sources/ukc/raw/concept_relations.csv raw UKC relations
  data/sources/ukc/raw/lexical_relations.tsv raw UKC export with the lexical relations (src, type, trg)
  data/sources/ukc/concepts.csv, data/sources/ukc/concept_pos.csv

Entity ids: UKC's (sorted concept ids) are reused by every other variant (split_ukc's base_ids), so
checkpoints of different variants index the same concept with the same row.

Usage:
  python data_build/build_ukc.py                      # all variants into data/graph/
  python data_build/build_ukc.py --only UKC_lex_noroot_canon UKC_lex_noroot_canon_full
  python data_build/build_ukc.py --normalize-sources  # first regenerate data/sources/ukc from raw/ (also done when missing)
  python data_build/build_ukc.py --out /tmp/x --compare data/graph   # build elsewhere and diff against data/graph
  python data_build/build_ukc.py --scramble-base UKC_lex_noroot_canon --scramble-keep 0 0.3 0.7
      # scrambled controls: per relation, (1 - keep) of the tails shuffled -> UKC_lex_noroot_canon_keep0/30/70
      # (UKC with keep 0 is the legacy UKC_RANDOM)
Existing folders are not overwritten unless --force.
"""
from __future__ import annotations

import argparse
import pickle
import shutil
import tempfile
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from graph_utils import kg_process
from graph_utils.canonicalize_relations import canonicalize
from graph_utils.normalize_triples import normalize_triples
from graph_utils.outputs import compare, write_concept_relations, write_readme
from graph_utils.scramble import make_filters, scramble_tails
from graph_utils.source_tables import normalize_sources
from graph_utils.split_ukc import split_ukc

ROOT = Path(__file__).resolve().parents[1]
DS = ROOT / "data" / "sources" / "ukc"

UKC_RELATIONS = [20, 22, 34, 36, 37]
SPLIT = {"valid": 0.05, "test": 0.05, "seed": 0}
SCRAMBLE_SEED = 42
HAS_ASPECT = 43
SOURCE_FILES = ("concepts.csv", "concept_glosses.csv", "concept_relations.csv", "concept_pos.csv")


# ---------------------------------------------------------------- source tables
def ensure_sources(force: bool):
    """data/sources/ukc/*.csv are the raw export without disconnected concepts and with synthetic POS roots;
    they are (re)generated from raw/ when missing or when force is set."""
    if force or any(not (DS / f).exists() for f in SOURCE_FILES):
        print("=== normalizing data/sources/ukc from raw/", flush=True)
        normalize_sources(DS / "raw", DS)


# ---------------------------------------------------------------- raw triples
def labelled(df: pd.DataFrame) -> pd.DataFrame:
    """Keep triples whose two concepts have a label in data/sources/ukc/concepts.csv."""
    ids = set(pd.read_csv(DS / "concepts.csv", usecols=["id", "label"]).dropna().id)
    return df[df.src_con_id.isin(ids) & df.trg_con_id.isin(ids)]


def write_tsv(df: pd.DataFrame, path: Path) -> Path:
    df = df[["src_con_id", "relation_type", "trg_con_id"]].copy()
    df.columns = ["src_concept_id", "relation_type", "trg_concept_id"]
    df.to_csv(path, sep="\t", index=False)
    return path


# ---------------------------------------------------------------- builders
# Every builder has the signature (dst, src, out, log): dst = folder to create, src = its source variant's
# folder (or None), out = folder holding all variants, log = lines for the README.


def build_ukc_root(dst: Path, src: Path | None, out: Path, log: list):
    """Legacy UKC: kg_process.py (formerly ukc_embedding/datasets/process.py).

    Every labelled triple of data/sources/ukc/concept_relations.csv except HAS_ASPECT, shuffled with seed 42,
    written to train; valid and test are copies of train."""
    rel = pd.read_csv(DS / "concept_relations.csv", usecols=["relation_type", "src_con_id", "trg_con_id"])
    df = labelled(rel)[["src_con_id", "relation_type", "trg_con_id"]]
    df = df[df.relation_type != HAS_ASPECT].sample(frac=1, random_state=42).reset_index(drop=True)
    dst.mkdir(parents=True)
    for s in ("train", "valid", "test"):
        df.to_csv(dst / s, sep="\t", index=False, header=False)
    examples, filters, ent2idx, rel2idx = kg_process.process_dataset(str(dst))
    for s in ("train", "valid", "test"):
        pickle.dump(examples[s], open(dst / f"{s}.pickle", "wb"))
        (dst / s).unlink()
    pickle.dump(filters, open(dst / "to_skip.pickle", "wb"))
    pickle.dump(ent2idx, open(dst / "entity_to_id.pickle", "wb"))
    pickle.dump(rel2idx, open(dst / "relation_to_id.pickle", "wb"))
    log.append("data/sources/ukc/concept_relations.csv (POS roots), labelled concepts, HAS_ASPECT dropped, "
               "shuffled (seed 42); valid = test = train (legacy). Ids: sorted concept ids.")


def build_split(dst: Path, src: Path, out: Path, log: list):
    split_ukc(dst, src=src, **SPLIT)
    log.append(f"split_ukc(src={src.name}, {SPLIT})")


def _split_triples(triples: Path, dst: Path, out: Path, log: list):
    """Split a normalised triples TSV, reusing UKC's entity ids so every variant indexes a concept alike."""
    split_ukc(dst, src_tsv=triples, base_ids=out / "UKC" / "entity_to_id.pickle", **SPLIT)
    shutil.copy(triples, dst / "triples.tsv")
    log.append(f"split_ukc(src_tsv=triples.tsv, base_ids=UKC/entity_to_id.pickle, {SPLIT})")


def build_noroot_ukc(dst: Path, src: Path | None, out: Path, log: list):
    with tempfile.TemporaryDirectory() as tmp:
        raw = pd.read_csv(DS / "raw" / "concept_relations.csv")
        raw = labelled(raw[raw.relation_type.isin(UKC_RELATIONS)])
        raw_tsv = write_tsv(raw, Path(tmp) / "raw.tsv")
        normalize_triples(raw_tsv, Path(tmp) / "triples.tsv", DS / "concept_pos.csv", no_roots=True)
        log.append("data/sources/ukc/raw/concept_relations.csv, relations 20/22/34/36/37, labelled concepts; "
                   "normalize_triples(no_roots=True)")
        _split_triples(Path(tmp) / "triples.tsv", dst, out, log)


def build_lex(dst: Path, src: Path | None, out: Path, log: list, roots: bool):
    with tempfile.TemporaryDirectory() as tmp:
        normalize_triples(DS / "raw" / "lexical_relations.tsv", Path(tmp) / "triples.tsv",
                          DS / "concept_pos.csv", no_roots=not roots)
        log.append(f"data/sources/ukc/raw/lexical_relations.tsv; normalize_triples(no_roots={not roots})")
        _split_triples(Path(tmp) / "triples.tsv", dst, out, log)


def build_full(dst: Path, src: Path, out: Path, log: list):
    """train = every triple of src; valid/test, filters and id maps copied from src."""
    shutil.copytree(src, dst)
    tr = [pickle.load(open(src / f"{s}.pickle", "rb")) for s in ("train", "valid", "test")]
    pickle.dump(np.unique(np.concatenate(tr), axis=0), open(dst / "train.pickle", "wb"))
    for f in ("README", "concept_relations.csv"):
        (dst / f).unlink(missing_ok=True)
    log.append(f"{src.name} with train = train + valid + test (valid/test unchanged: MRR = memorisation)")


def build_canon(dst: Path, src: Path, out: Path, log: list, full: bool):
    canonicalize(src, dst, DS / "concept_pos.csv", full=full)
    log.append(f"canonicalize(src={src.name}, full={full}) (details above)")


def build_scramble(dst: Path, src: Path, out: Path, log: list, keep: float = 0.0):
    """Scrambled control of a variant: train = every triple with (1 - keep) of each relation's tails
    shuffled; valid = test = train (MRR = memorisation of the scrambled graph). Entity and relation
    ids are the base variant's. With base UKC and keep 0 this is the legacy UKC_RANDOM, except that the
    self-loops the shuffle creates are swapped away (graph_utils/scramble.py; 10 of 131,460 rows differ)."""
    rng = np.random.default_rng(SCRAMBLE_SEED)
    ent2id = pickle.load(open(src / "entity_to_id.pickle", "rb"))
    rel2id = pickle.load(open(src / "relation_to_id.pickle", "rb"))
    sym = set(pickle.load(open(src / "symmetric.pickle", "rb"))) if (src / "symmetric.pickle").exists() else set()
    if src.name == "UKC":
        # same rows and order as the former triplets_cut_split_control.py (keep 0 = UKC_RANDOM up to the self-loop repair)
        rel = pd.read_csv(DS / "concept_relations.csv")
        df = labelled(rel)
        df = df[df.relation_type != HAS_ASPECT]
        df = scramble_tails(df, keep, rng)[["src_con_id", "relation_type", "trg_con_id"]]
        df = df.sample(frac=1, random_state=SCRAMBLE_SEED).reset_index(drop=True)
        arr = np.array([[ent2id[str(h)], rel2id[str(r)], ent2id[str(t)]] for h, r, t in df.values], dtype="int64")
    else:
        base = np.unique(np.concatenate([pickle.load(open(src / f"{s}.pickle", "rb")) for s in ("train", "valid", "test")]), axis=0)
        df = pd.DataFrame(base, columns=["src_con_id", "relation_type", "trg_con_id"])
        df = scramble_tails(df, keep, rng).sample(frac=1, random_state=SCRAMBLE_SEED).reset_index(drop=True)
        arr = df.to_numpy().astype("int64")
    dst.mkdir(parents=True)
    for s in ("train", "valid", "test"):
        pickle.dump(arr, open(dst / f"{s}.pickle", "wb"))
    if src.name == "UKC":
        # legacy: kg_process filters over train + valid + test (three copies of the same triples)
        lhs, rhs = kg_process.get_filters(np.concatenate([arr, arr, arr]), len(rel2id))
        pickle.dump({"lhs": lhs, "rhs": rhs}, open(dst / "to_skip.pickle", "wb"))
    else:
        pickle.dump(make_filters(arr, len(rel2id), sym), open(dst / "to_skip.pickle", "wb"))
    for f in ("entity_to_id.pickle", "relation_to_id.pickle", "symmetric.pickle"):
        if (src / f).exists():
            shutil.copy(src / f, dst / f)
    log.append(f"{src.name}, all triples; per relation {round((1 - keep) * 100)}% of the tails shuffled "
               f"among themselves, {round(keep * 100)}% kept (seed {SCRAMBLE_SEED}); valid = test = train. "
               f"concept_relations.csv is the scrambled graph; the true graph is {src.name}/concept_relations.csv")


# ---------------------------------------------------------------- variants
# name -> (builder, source variant or None)
VARIANTS = {
    "UKC": (build_ukc_root, None),
    "UKC_SPLIT": (build_split, "UKC"),
    "UKC_noroot": (build_noroot_ukc, None),
    "UKC_noroot_full": (build_full, "UKC_noroot"),
    "UKC_lex_norm": (partial(build_lex, roots=True), None),
    "UKC_lex_norm_full": (build_full, "UKC_lex_norm"),
    "UKC_lex_noroot": (partial(build_lex, roots=False), None),
    "UKC_lex_noroot_full": (build_full, "UKC_lex_noroot"),
    "UKC_lex_noroot_canon": (partial(build_canon, full=False), "UKC_lex_noroot"),
    "UKC_lex_noroot_canon_full": (partial(build_canon, full=True), "UKC_lex_noroot"),
    "UKC_RANDOM": (partial(build_scramble, keep=0.0), "UKC"),  # legacy control: every UKC tail shuffled
}
# builders that read UKC's entity ids from <out>/UKC
NEEDS_UKC = (build_noroot_ukc, build_lex)


def scramble_name(base: str, keep: float) -> str:
    return "UKC_RANDOM" if base == "UKC" and keep == 0 else f"{base}_keep{round(keep * 100)}"


def needs_ukc(builder) -> bool:
    return getattr(builder, "func", builder) in NEEDS_UKC


def build_order(wanted: list[str], out: Path) -> list[str]:
    """wanted plus the variants they derive from (or need UKC's ids from) that are not built yet."""
    order: list[str] = []

    def add(name: str):
        builder, src = VARIANTS[name]
        for dep in ([src] if src else []) + (["UKC"] if needs_ukc(builder) else []):
            if dep not in order and not (out / dep).exists():
                add(dep)
        if name not in order:
            order.append(name)

    for name in wanted:
        add(name)
    return order


def build_variant(name: str, out: Path, force: bool):
    dst = out / name
    if dst.exists():
        if not force:
            print(f"skip {name}: {dst} exists (use --force)")
            return
        shutil.rmtree(dst)
    builder, src = VARIANTS[name]
    print(f"\n=== {name} ({getattr(builder, 'func', builder).__name__})", flush=True)
    log: list[str] = []
    builder(dst, out / src if src else None, out, log)
    write_readme(dst, name, log, write_concept_relations(dst))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "graph")
    ap.add_argument("--only", nargs="*", help=f"variants to build (default: all of {list(VARIANTS)})")
    ap.add_argument("--scramble-base", nargs="*", default=[], help="variants to build scrambled controls of")
    ap.add_argument("--scramble-keep", nargs="*", type=float, default=[0.0],
                    help="share of each relation's triples left untouched, e.g. 0 0.3 0.7 -> <base>_keep0/30/70")
    ap.add_argument("--force", action="store_true", help="overwrite existing variant folders")
    ap.add_argument("--normalize-sources", action="store_true",
                    help="regenerate data/sources/ukc from raw/ first (done anyway when its files are missing)")
    ap.add_argument("--compare", type=Path, help="after building, diff every variant against this folder")
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    ensure_sources(args.normalize_sources)

    wanted = args.only or ([] if args.scramble_base else list(VARIANTS))
    for base in args.scramble_base:
        for keep in args.scramble_keep:
            if not 0 <= keep < 1:
                ap.error("--scramble-keep must be in [0, 1)")
            name = scramble_name(base, keep)
            VARIANTS[name] = (partial(build_scramble, keep=keep), base)
            wanted.append(name)
    unknown = [n for n in wanted if n not in VARIANTS]
    if unknown:
        ap.error(f"unknown variants {unknown}; known: {list(VARIANTS)}")

    for name in build_order(wanted, out):
        build_variant(name, out, args.force)

    if args.compare:
        print("\n=== compare with", args.compare)
        for name in wanted:
            old = args.compare / name
            if not old.exists():
                print(f"{name:28s} new (no existing folder)")
                continue
            d = compare(out / name, old)
            print(f"{name:28s} {'identical' if not d else '; '.join(d)}")


if __name__ == "__main__":
    main()
