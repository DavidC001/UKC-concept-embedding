#!/usr/bin/env python3
"""Build the WSD inputs that are derived from data/sources/wsd (the train/eval/test TSVs):

  candidates   data/sources/wsd/train_candidates.json    candidate senses of each training row (WordNet 3.0 via
                                                         nltk + data/sources/wn_map); the train TSV lists only the gold
  embeddings   data/map_emb/sentences/sentence_embeddings_<encoder>_<features>.npz
                                                         frozen-encoder target-word vectors of the three splits
                                                         (WSD --data-file)
  centroids    data/map_emb/senses/usage_semcor_<encoder>_<features>.npz
                                                         mean training vector of each sense (WSD --usage-centroids)
  all          the three above with the final features (bert-large-cased, last-4-layer mean, subword mean)

Usage:
  python data_build/build_wsd.py all                                   # GPU for the embeddings
  python data_build/build_wsd.py candidates --check data/sources/wsd/test
  python data_build/build_wsd.py embeddings --model bert-large-cased
  python data_build/build_wsd.py embeddings --model FacebookAI/xlm-roberta-large --layers -1 --subword-pool last \\
      --out data/map_emb/sentences/sentence_embeddings_FacebookAI_xlm-roberta-large.npz
  python data_build/build_wsd.py centroids --embeddings data/map_emb/sentences/sentence_embeddings_bert-large-cased_last4mean.npz
Existing outputs are kept unless --force. The features of the embeddings and the centroids must match those of
WSD's LoRA encoder (WSD/model/backbone.py imports LAYERS from wsd_utils/encode.py).
"""
import argparse
import json
from pathlib import Path

from wsd_utils import paths
from wsd_utils.encode import LAYERS, SUBWORD_POOL, feature_tag


def _skip(out: Path, force: bool) -> bool:
    if out.exists() and not force:
        print(f"skip {out}: exists (use --force)")
        return True
    print(f"\n=== {out}", flush=True)
    return False


def build_candidates(out: Path, check=None, force=False):
    from wsd_utils.candidates import CandidateLookup, check_against, train_candidates
    if _skip(out, force):
        return
    lookup = CandidateLookup(paths.CONCEPTS_CSV)
    if check:
        print(check_against(lookup, Path(check)))
    cands = train_candidates(lookup, paths.SPLITS["train"])
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(cands, open(out, "w"))


def build_embeddings(model, out=None, layers=LAYERS, subword_pool=SUBWORD_POOL, batch_size=64, max_length=128,
                     device=None, force=False) -> Path:
    from wsd_utils.encode import build_sentence_embeddings
    out = Path(out) if out else paths.sentence_embeddings_path(model, feature_tag(layers, subword_pool))
    if not _skip(out, force):
        build_sentence_embeddings(paths.SPLITS, out, model, device, batch_size, max_length, layers, subword_pool)
    return out


def build_centroids(embeddings: Path, out=None, force=False):
    from wsd_utils.centroids import build_usage_centroids
    out = Path(out) if out else paths.usage_centroids_path(embeddings)
    if not _skip(out, force):
        build_usage_centroids(embeddings, out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("candidates", help="train_candidates.json")
    c.add_argument("--out", type=Path, default=paths.TRAIN_CANDIDATES)
    c.add_argument("--check", help="a split with real candidate lists (eval/test), to measure agreement")

    e = sub.add_parser("embeddings", help="precomputed target-word vectors")
    e.add_argument("--model", default=paths.DEFAULT_ENCODER, help="HF encoder")
    e.add_argument("--out", type=Path, help="default sentence_embeddings_<model>_<features>.npz in map_emb/sentences")
    e.add_argument("--layers", type=int, nargs="+", default=list(LAYERS), help="hidden layers averaged")
    e.add_argument("--subword-pool", choices=["mean", "last"], default=SUBWORD_POOL)
    e.add_argument("--batch-size", type=int, default=64)
    e.add_argument("--max-length", type=int, default=128)
    e.add_argument("--device")

    u = sub.add_parser("centroids", help="usage centroids from a sentence-embeddings npz")
    u.add_argument("--embeddings", type=Path,
                   default=paths.sentence_embeddings_path(paths.DEFAULT_ENCODER, feature_tag(LAYERS, SUBWORD_POOL)))
    u.add_argument("--out", type=Path, help="default usage_semcor_<model>_<features>.npz in map_emb/senses")

    a = sub.add_parser("all", help="candidates + final-feature embeddings + their centroids")
    a.add_argument("--model", default=paths.DEFAULT_ENCODER)
    a.add_argument("--device")

    for p in (c, e, u, a):
        p.add_argument("--force", action="store_true", help="rebuild outputs that exist")
    args = ap.parse_args()

    if args.cmd == "candidates":
        build_candidates(args.out, args.check, args.force)
    elif args.cmd == "embeddings":
        build_embeddings(args.model, args.out, tuple(args.layers), args.subword_pool, args.batch_size,
                         args.max_length, args.device, args.force)
    elif args.cmd == "centroids":
        if not args.embeddings.is_file():
            ap.error(f"{args.embeddings} not found (build it with: build_wsd.py embeddings)")
        build_centroids(args.embeddings, args.out, args.force)
    else:
        build_candidates(paths.TRAIN_CANDIDATES, force=args.force)
        emb = build_embeddings(args.model, device=args.device, force=args.force)
        build_centroids(emb, force=args.force)


if __name__ == "__main__":
    main()
