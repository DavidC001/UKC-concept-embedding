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
  KGEmodels/
    <pipe>/<Model>/ model.pt, entity_to_id.pickle (compact checkpoints), embedding/ (training log,
                    summary.json, full checkpoint); written by kge_runs/jobs/embed.sh
    legacy/         older single checkpoints (RotE = the AttH-100 used by early steering/WSD runs, ...)
  map_emb/
    sentences/      WSD target-word embeddings (sentence_embeddings_<encoder>.npz)
    glosses/        concept-gloss embeddings (<encoder>_{raw,norm}.npz), linked into each mapping run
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

## Using a dataset in `kge_runs/`

Every launcher and job needs `DATASET` (a folder name of `data/graph`); there is no default, so a run can
never train on one graph and evaluate on another:

```bash
DATASET=UKC_lex_noroot_canon bash kge_runs/launch/pipeline_array.sh ...
```

`require_dataset` (in `kge_runs/common.sh`) checks the folder and sets
`REL_CSV=data/graph/$DATASET/concept_relations.csv`; an inherited `REL_CSV` is ignored. To evaluate a model
against another graph (a scrambled control against its true base) set `EVAL_DATASET=<folder>`.
`ukc_embedding/run.py --dataset NAME` reads `$DATA_PATH/NAME` with `DATA_PATH=data/graph` (`set_env.sh`), so a
benchmark is `--dataset benchmarks/WN18RR`.

Checkpoints: `model_dir <results dir>` (common.sh) and `model_store()` (`kge_runs/kge_paths.py`) map
`kge_runs/pipelines/<pipe>/<Model>` to `data/KGEmodels/<pipe>/<Model>`.
