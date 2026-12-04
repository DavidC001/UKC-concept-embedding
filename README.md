# Knowledge-Based Concept Embeddings
In this paper, we explored the development of knowledge-based concept token embeddings to bridge the gap between structured knowledge and LLM representations. We then evaluated the embeddings to verify their ability to reconstruct lexical relations and to assess the feasibility of integrating them with LLMs. The results are promising, ensuring the potential for expanding this methodology.

## Repository Structure
```
anlp/
├── data/              # every input and checkpoint (not in git), see data_build/README.md
│   ├── sources/       #   ukc/ (concepts, glosses, POS, relations; raw/ = UKC export), wn_map/, wsd/ (corpora)
│   ├── graph/         #   KGE datasets: UKC variants, benchmarks/, legacy/
│   ├── KGEmodels/     #   checkpoints: <pipeline>/<Model>/{model.pt, entity_to_id.pickle, embedding/}, legacy/
│   ├── map_emb/       #   text-encoder embeddings: sentences/ (WSD targets), glosses/ (concept glosses)
│   └── attic/         #   backups and stale files
├── data_build/        # building data/graph from data/sources
├── ukc_embedding/     # training KGE models on the UKC dataset
├── kge_runs/          # Slurm launchers + result readers (not in git), see kge_runs/README.md
├── geometry/          # evaluating hierarchical structure in embeddings
├── mapping/           # training mapper between sentence and concept embeddings
├── WSD/               # model training for the WSD task
└── steering/          # steering a frozen LLM with concept embeddings
```

### How to use

##### 1. Generate UKC triplets dataset

```bash
# every KGE dataset variant into data/graph (see data_build/README.md); add --normalize-sources to first
# regenerate data/sources/ukc from the raw export (done anyway when those files are missing)
python data_build/build_ukc.py
```

##### 2. Train KGE model on UKC dataset

```bash
cd ukc_embedding
# --export_dir: model.pt (+ entity_to_id.pickle of the compacted table) for geometry, mapping and WSD
DATA_PATH=../data/graph LOG_DIR=../data/KGEmodels/standalone python run.py --dataset UKC_lex_noroot_canon \
    --results_file <out dir>/summary.json --export_dir <out dir>
```
On the cluster, a sweep and full pipelines (embedding → geometry → mapping → WSD) are launched from
`kge_runs/` (`kge_runs/README.md`).

##### 3. Evaluation of the hierarchy in the concept embeddings

```bash
# once per graph: category sets and vicinity matrix into data/geometry/<NAME>/
python data_build/build_geom.py --dataset UKC
python geometry/run.py --dataset UKC
```

##### 4. Training mapper MLP between gloss embedding and concept embedding

```bash
cd mapping
python main.py
```

##### 5. Training and evaluating a WSD

```bash
python data_build/build_wsd.py all          # candidates, precomputed context vectors, usage centroids
DATASET=UKC_lex_noroot_canon_full MODELS="<pipeline>/<Model>" VARIANTS="final" bash kge_runs/launch/wsd_grid.sh
```

`WSD/main.py`'s defaults are the final setup; it needs `--kge-checkpoint`, `--entity-to-id` and `--concept-rel-csv`.
Code: `config.py` (CLI), `pipeline.py` (a run end to end), `data/` (inputs), `model/`, `training/`, `evaluation/`.

##### 6. Steering an LLM with the concept embeddings

A projector (shared MLP backbone, input dim read from the KGE checkpoint) maps a concept embedding into a
frozen LLM, either as soft tokens in the prompt or as a vector added to the residual stream at layer `L`
(`--injection soft_token|residual|both`). It is trained to make the LLM generate the concept's gloss, plus an
auxiliary cosine loss pulling the residual vector towards a precomputed steering vector of the concept.

```bash
# target steering vectors (once per LLM / layer), then training and evaluation
python -m steering.main --mode targets
python -m steering.main --mode train --injection both
python -m steering.main --mode eval --injection both
# probe: inject "dog" while the prompt asks about "car"
python -m steering.main --mode generate --label dog --prompt-label car
```

`steering/sbatch_steering.sh` runs the three steps on the cluster. Change the LLM with `--llm-name` and the
embeddings with `--concept-checkpoint` / `--entity-to-id`.

### Notice

The datasets used in this project are not uploaded to the repository