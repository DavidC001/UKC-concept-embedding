# Data

Everything the experiments read or produce as a reusable artefact lives in `data/` at the repository root
(not in git). Results (geometry, mapping and WSD scores, plots) stay in `kge_runs/pipelines/<pipe>/<Model>/`.

```
data/
  sources/
    ukc/            concepts.csv, concept_glosses.csv, concept_pos.csv, concept_relations.csv (POS roots,
                    graph_utils/source_tables.py); raw/ = the UKC export (+ lexical_relations.tsv)
    wn_map/         UKC <-> WordNet id maps (WSD candidates, EWISER)
    wsd/            train/eval/test corpora, *-gold-standard/, *.complete.data.json, train_candidates.json
  graph/<NAME>/     KGE datasets (this file); benchmarks/ (FB15K, FB237, WN, WN18RR, YAGO3-10);
                    legacy/ (UKC_lex, UKC_fake, UKC_old, UKC_RANDOM_OLD; not rebuilt)
  geometry/<NAME>/  precomputed graph-only inputs of geometry/run.py (below)
  KGEmodels/
    <pipe>/<Model>/ model.pt, entity_to_id.pickle (compact checkpoints), embedding/ (training log,
                    summary.json, full checkpoint); written by kge_runs/jobs/embed.sh
    legacy/         older single checkpoints (RotE = the AttH-100 used by early steering/WSD runs, ...)
  map_emb/
    sentences/      WSD target-word embeddings (sentence_embeddings_<encoder>_<features>.npz)
    senses/         WSD usage centroids (usage_semcor_<encoder>_<features>.npz); EWISER's sense vectors
    glosses/        concept-gloss embeddings (<encoder>_raw.npz), linked into each mapping run
  attic/            backups and stale files (dataset/*.bak.*, the 37k entity_to_id.pickle, ...)
```

# KGE datasets (`data/graph`)

Every UKC folder is self-contained and built by one script:

```bash
python data_build/build_ukc.py                     # every variant below into data/graph (existing folders are kept)
python data_build/build_ukc.py --only UKC_lex_noroot_canon UKC_lex_noroot_canon_full --force
python data_build/build_ukc.py --out /tmp/check --compare data/graph   # rebuild elsewhere and diff
```

## Variants

| relations | roots | split (held-out 5% / 5%) | full (every triple in train) |
|---|---|---|---|
| UKC (IS_A, PART_OF, VALUE_OF, SUBSTANCE_OF, MEMBER_OF) | POS roots | `UKC_SPLIT` | `UKC` (legacy: valid = test = train) |
| UKC | none | `UKC_noroot` | `UKC_noroot_full` |
| UKC + lexical (ANTONYM, RELATED_FORM, PERTAINS_TO, ...) | POS roots | `UKC_lex_norm` | `UKC_lex_norm_full` |
| UKC + lexical | none | `UKC_lex_noroot` | `UKC_lex_noroot_full` |
| cleaned (below) | none | `UKC_lex_noroot_canon` | `UKC_lex_noroot_canon_full` |

* **POS roots**: every root inside a part of speech is attached to a synthetic POS root (noun → entity,
  verb 114316, adjective 114317, adverb 114318). **none**: no synthetic roots; only the largest
  connected component is kept (`graph_utils/normalize_triples.py`, `no_roots=True`).
* **full**: train = train + valid + test of the split; valid/test are the same held-out triples, so MRR
  measures memorisation of the graph.
* **cleaned** (`graph_utils/canonicalize_relations.py`): one stored direction per relation, so the reciprocal
  triples added at training time mean something. Symmetric relations (ANTONYM, SIMILAR_TO, VERB_GROUP,
  ALSO_SEE, METONYM, same-POS RELATED_FORM / VALUE_OF) keep one triple per pair and their reciprocal
  reuses the relation (`symmetric.pickle`). RELATED_FORM and VALUE_OF across parts of speech are
  split by POS pair (`31:NV` = noun → verb). HAS_ASPECT is folded into IS_A, and RELATED_FORM is dropped
  where a more specific relation links the same pair.

All variants share UKC's entity ids (`graph_utils/split_ukc.py`, `base_ids`), so the same concept has the same row
in every checkpoint. The split keeps every triple of an unordered entity pair in the same split.

### Scrambled controls

```bash
python data_build/build_ukc.py --scramble-base UKC UKC_lex_noroot_canon --scramble-keep 0 0.3 0.7
```

For each relation, a random (1 − keep) share of its triples gets its tails shuffled among themselves
(heads, relation sizes and each relation's tail frequencies are unchanged); the rest stay true edges.
Output `<base>_keep<percent>` with valid = test = train. `UKC` with keep 0 is the legacy `UKC_RANDOM`. Shuffles never create self-loops: a head that draws itself swaps tails with another row of the same relation (`graph_utils/scramble.py`), since the real graphs have none.
Their `concept_relations.csv` is the scrambled graph; evaluate against the base variant's for the true one.

## Folder contents

| file | used by |
|---|---|
| `train/valid/test.pickle`, `to_skip.pickle` | KGE training and evaluation (`ukc_embedding/run.py --dataset NAME`) |
| `entity_to_id.pickle`, `relation_to_id.pickle` | id maps (UKC concept id → row, relation → id) |
| `symmetric.pickle` | cleaned variants only: relations whose reciprocal reuses the same id |
| `concept_relations.csv` | `id,relation_type,src_con_id,trg_con_id` of every triple: the graph geometry, mapping (geodesic distances) and WSD read |
| `README` | how the folder was built, sizes, relation counts |

## Inputs (`data/sources/ukc`)

| file | content |
|---|---|
| `raw/concept_relations.csv` | raw UKC relations |
| `concept_relations.csv` | UKC relations after `graph_utils/source_tables.py` (POS roots) |
| `raw/lexical_relations.tsv` | raw UKC export including the lexical relations (copied from the old `UKC_lex/train.tsv`) |
| `concepts.csv`, `concept_pos.csv` | labels and parts of speech |

# Precomputed geometry files (`data/geometry`)

`geometry/run.py` does not compute the parts that depend only on the graph; build them once per graph:

```bash
python data_build/build_geom.py --dataset UKC_lex_noroot_canon          # category sizes 10 and 25, IS_A
python data_build/build_geom.py --all                                   # every folder of data/graph
python data_build/build_geom.py --dataset UKC --min-category-size 10 --relation-type 20 --inverse
```

`data/geometry/<NAME>/rel<R>[_inverse]_min<N>.npz` holds the concepts of every category (nodes of relation `R`
with at least `N` concepts in their subtree) and the vicinity matrix between categories: undirected hop
distances inside the subgraph they induce (the heatmap plots `1 / (1 + hops)`). The code is in
`data_build/geom_utils/`. Each file records the hash of the graph's `concept_relations.csv`; if the file is
missing or the graph was rebuilt, `geometry/run.py` stops and prints the command to run.

# WSD inputs (`data/sources/wsd`, `data/map_emb/{sentences,senses}`)

The train/eval/test TSVs (`data/sources/wsd/{train,eval,test}`: SemCor, the dev set semeval2007 and the
concatenated test sets, with UKC concept ids) are source data and are not rebuilt here. Everything WSD derives
from them is built by one script (code in `data_build/wsd_utils/`):

```bash
python data_build/build_wsd.py all            # the three below with the final features (GPU for the embeddings)
python data_build/build_wsd.py candidates --check data/sources/wsd/test
python data_build/build_wsd.py embeddings --model bert-large-cased        # or kge_runs/jobs/wsd_embed.sh via sbatch
python data_build/build_wsd.py centroids  --embeddings data/map_emb/sentences/sentence_embeddings_bert-large-cased_last4mean.npz
```

| output | content | read by |
|---|---|---|
| `sources/wsd/train_candidates.json` | candidate concept ids of each training row: lemma + POS → WordNet 3.0 synsets (nltk) → UKC (`sources/wn_map`, `wsd_utils/wn_map.py`), gold always included. The train TSV lists only the gold; eval/test ship their own lists (agreement with test: 6194/6727 identical) | WSD (`DataConfig.train_candidates`, no flag) |
| `map_emb/sentences/sentence_embeddings_<enc>_<features>.npz` | `{train,eval,test}_embeddings` (frozen-encoder vector of the target word, L2-normalised) and `{split}_labels` (gold concept id, -100 if none) | WSD `--data-file` |
| `map_emb/senses/usage_semcor_<enc>_<features>.npz` | `concept_ids`, `embeddings` (raw mean of each sense's training vectors), `counts`; senses unseen in training have no row | WSD `--usage-centroids` |

**Features.** The final setting, `last4mean` (bert-large-cased), is the mean of the last four hidden layers and the
mean over the target word's subwords; a target truncated away by `--max-length 128` falls back to CLS (WSD skips
it). The embeddings and the centroids must share it, and so must WSD's LoRA encoder, which imports `LAYERS` from
`wsd_utils/encode.py`. Other settings are named by their tag (`--layers -1 --subword-pool last` →
`last1last`); the older xlm-roberta file used that setting under its old name (pass `--out`). Existing outputs are
kept unless `--force`.

# Using a dataset in `kge_runs/`

Every launcher and job needs `DATASET` (a folder name of `data/graph`); there is no default, so a run can
never train on one graph and evaluate on another:

```bash
DATASET=UKC_lex_noroot_canon bash kge_runs/launch/pipeline.sh <pipeline>
```

`require_dataset` (in `kge_runs/common.sh`) checks the folder and sets
`REL_CSV=data/graph/$DATASET/concept_relations.csv`; an inherited `REL_CSV` is ignored. To evaluate a model
against another graph (a scrambled control against its true base) set `EVAL_DATASET=<folder>`.
`ukc_embedding/run.py --dataset NAME` reads `$DATA_PATH/NAME` with `DATA_PATH=data/graph` (`activate_env` in `kge_runs/common.sh`), so a
benchmark is `--dataset benchmarks/WN18RR`.

Checkpoints: `model_dir <results dir>` (common.sh) and `model_store()` (`kge_runs/kge_paths.py`) map
`kge_runs/pipelines/<pipe>/<Model>` to `data/KGEmodels/<pipe>/<Model>`.
