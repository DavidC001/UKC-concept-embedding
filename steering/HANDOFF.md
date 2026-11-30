# Handoff: steering a frozen LLM with UKC concept embeddings

Read this first if you are picking up the `steering/` work.

## Goal
Inject a UKC concept embedding (RotE 500-d by default; AttH 100-d also works) into a **frozen** LLM and check
that it steers generation. Experiment 1, which is the current one: ask the model for the definition of the concept whose
embedding is injected. Later experiments: ask for related concepts, then **edit the UKC** (e.g. make `dog` a child of `car`),
retrain the KGE, and check whether the model's answers follow the edited embedding.

## How it works (code map)
| File | Role |
|---|---|
| `config.py` | `SteeringConfig` dataclass + CLI. All defaults (paths, LLM, hyperparameters) live here. |
| `data.py` | Loads concepts (`concept_id, label, gloss, emb_idx`), deterministic train/val/test split **by concept** (seeded), the prompts (`PROMPTS`), tokenisation and padding. |
| `model/projector.py` | `ConceptProjector`: shared MLP backbone. The soft-token head gives `k` vectors in embedding space and the residual head gives 1 vector. Outputs are unit directions × a learned scalar norm. |
| `model/injection.py` | Model-agnostic decoder-layer lookup, soft-token splicing into `inputs_embeds`, residual-stream forward hooks. |
| `model/steered_lm.py` | `SteeredLM` = frozen LLM + projector; `ce_loss`, `generate`, save and load of the projector checkpoint. |
| `targets.py` | `--mode targets`: offline target steering vectors for the auxiliary loss (residual head only), plus an optional `repeng` comparison. |
| `train.py` | `--mode train`: trains only the projector. Loss is CE on the gold gloss, plus `aux_weight·(1−cos)` when the residual head is active. |
| `evaluate.py` | `--mode eval` (held-out metrics) and `--mode generate` (single-concept probe). |
| `sbatch_steering_step.sh` | One pipeline step on SLURM; every argument is passed through to `steering.main`. |
| `sbatch_steering.sh` | The full residual/both pipeline (targets → train → eval). |

Prompts (chat template of the LLM; Llama adds a system line with "Today Date"):
- soft_token: `Define the concept <concept>.`, where `<concept>` is replaced by the k=4 soft tokens. The label is **not** in the prompt.
- residual / no injection: `Define the concept you are thinking about.`
- with a label (baselines and the conflict test): `Define the concept {label} <concept>.` / `Define the concept {label}.`

## Current run (submitted 2026-10-29): soft-token only
- Train job **1537903** (`steer-train`). Eval job **1537904** (`steer-eval`, `afterok` dependency, requests an `a100.80` GPU because the
  eval encoder Qwen3-Embedding-8B is loaded in fp32).
- Output dir: `steering/outputs/soft_token_20261029/`
- Logs: `logs/steering-1537903.out` (train), `logs/steering-1537904.out` (eval).
- Commands, as submitted from the repo root:
  ```bash
  RUN=steering/outputs/soft_token_20261029
  COMMON="--injection soft_token --output-dir $RUN --random-seed 42"
  sbatch -J steer-train steering/sbatch_steering_step.sh --mode train $COMMON --epochs 3 --batch-size 32 --lr 5e-4 --eval-every 1000 --patience 3
  sbatch -J steer-eval --gres=gpu:a100.80:1 --dependency=afterok:<train id> steering/sbatch_steering_step.sh --mode eval $COMMON --batch-size 32 --eval-samples 200 --num-random-steer-pairs 100
  ```
- Defaults in effect: LLM `meta-llama/Llama-3.2-1B-Instruct`. Embeddings `data/KGEmodels/standalone/05_23/UKC/RotE_16_39_44/model_checkpoint/model_20260523_163944_best.pt`
  with `data/graph/UKC/entity_to_id.pickle`. Split: 10% test, 2% of the rest for validation, seed 42 (~110k concepts with gloss + label + embedding).
  `num_soft_tokens=4`, `lemma_in_prompt_prob=0`, `max_gloss_tokens=64`, greedy decoding with `max_new_tokens=48`.
- Check status with `squeue -u $USER` and `sacct -j 1537903,1537904 --format=JobID,JobName,State,Elapsed`.
  If train fails, eval stays `DependencyNeverSatisfied`: `scancel` it and resubmit both.

## Reading the results
All files are in the run's `--output-dir`.

**Training**
- `logs/steering-<train id>.out`: tqdm postfix shows `ce_soft_token`, `soft_norm`, and so on every 50 steps. Validation lines look like
  `[step N] val_ce_soft_token=... val_total=...` every 1000 steps. The run ends with `Best val_total=...`.
- `history_soft_token.json`: list of validation dicts (`val_ce_soft_token`, `val_total`, `step`). The checkpoint is saved at the best `val_total`.
- `config_soft_token.json`: the full config of the run.
- `projector_soft_token.pt`: projector weights + `llm_name`, `layer`, `num_soft_tokens`, `in_dim`, `step`, `val`.
  `load_steered_lm` rebuilds the model from it, so you don't need to pass architecture flags again.
- Reference point: the frozen LLM needs to beat its own "no information" baseline. In tiny CPU smoke tests val CE was ~4.2 after 14 steps.
  On the full run, expect it to fall clearly below that. A plateau near the start value means the soft tokens carry no information.

**Evaluation**
- Printed table at the end of `logs/steering-<eval id>.out`, also stored in `metrics_soft_token.json["summary"]`. It has one row per `(mode, condition)`:
  | condition | meaning | expectation if steering works |
  |---|---|---|
  | `none / lemma_only` | label written in the prompt, nothing injected | reference: what the LLM knows from the word |
  | `none / no_info` | no label, nothing injected | floor |
  | `soft_token / injected` | projector(e_c), no label | **≫ no_info, ≫ shuffled/random**; ideally close to lemma_only |
  | `soft_token / shuffled` | another concept's embedding, scored against c's gloss | ≈ floor |
  | `soft_token / random` | random vector with the embedding table's mean/std | ≈ floor |
  | `soft_token / steer_conflict` | prompt names word A, concept B injected | `steer_success` = fraction of outputs closer to B's gloss than to A's |
- Metric columns: `rougeL_gold` (token LCS F1 against the gold gloss) and `emb_cos_gold` (cosine with Qwen3-Embedding-8B; the main metric).
  `*_distractor` columns are the same scores against word A's gloss, and are only filled for `steer_conflict`.
  `steer_success` uses `emb_cos` when the encoder ran, otherwise ROUGE-L. On `steer_conflict`, 0.5 means the embedding and the
  word are equally influential. Values near 0 mean the written word dominates; values near 1 mean the embedding dominates.
- `generations_soft_token.csv`: one row per generation, with columns
  `condition, mode, concept_id, label, prompt_word, gold, distractor, generation, rougeL_*, emb_cos_*, steer_success`.
  **Read the actual generations**, especially the named pairs `car:dog, dog:car, vehicle:animal, animal:vehicle, tree:fish`
  (the first 5 `steer_conflict` rows). The remaining conflict rows are 100 random pairs of test concepts.
  ```python
  import pandas as pd
  d = pd.read_csv("steering/outputs/soft_token_20261029/generations_soft_token.csv")
  d[d.condition == "steer_conflict"].head(5)[["prompt_word", "label", "generation"]]
  d.groupby(["mode", "condition"])[["emb_cos_gold", "rougeL_gold", "steer_success"]].mean()
  ```
- Quick qualitative probe (the GPU node needs the same args):
  `python -m steering.main --mode generate --injection soft_token --output-dir steering/outputs/soft_token_20261029 --label dog [--prompt-label car]`

### Results (both jobs COMPLETED; train 20 min, eval 7 min)
- Training ran all 3 epochs (9117 steps) with no early stop. Val CE went 3.00 → 2.65 and was still creeping down at the end.
- Eval on 200 held-out concepts (`emb_cos_gold` = Qwen3-Embedding-8B cosine with the gold gloss):

  | condition | emb_cos_gold | rougeL_gold |
  |---|---|---|
  | no_info | 0.232 | 0.074 |
  | lemma_only | 0.528 | 0.106 |
  | **injected** | **0.617** | **0.220** |
  | shuffled | 0.413 | 0.096 |
  | random | 0.418 | 0.116 |
  | steer_conflict | 0.617 (vs distractor 0.467) | — |

  Per concept, injected beats shuffled for 90% of concepts and random for 88.5%.
  `steer_success` = 0.77 overall: 5/5 named pairs and 0.76 on the random pairs.
  Named pairs, e.g. prompt "car" + dog embedding → "any of various carnivorous mammals of the family Canidae".
- How to read it:
  - **The fair comparison is injected vs shuffled/random (+0.20 cos)**, not vs no_info. Shuffled and random already score 0.41 because the
    projector teaches the model to answer in WordNet-gloss style, which the encoder rewards on its own.
  - Injected > lemma_only (68% of concepts) is mostly format plus sense. lemma_only gives long chat answers with the
    dominant sense (e.g. "band" = music group, while the gold is "strip of material"). It doesn't mean the embedding knows more than the word.
  - Injected outputs usually land in the **right neighbourhood but not on the exact concept** (dhu'l-hijja → "the seventh month of the Islamic
    calendar"; bleat → "utter a sound like a cat"). That fits KGE embeddings encoding hierarchy position more than identity,
    which is what the dog-under-car experiment needs.
  - The conflict test is partly confounded: training never showed the label in the prompt (`lemma_in_prompt_prob=0`), so the model
    may simply have learned to ignore the written word. Rerun with `--lemma-in-prompt-prob 0.5` to make the conflict test meaningful.

## Caveats
- Everything was smoke-tested end to end only on CPU with ~100 concepts and a few dozen steps, in two environments: base python
  (transformers 4.51) and the `ANLP` conda env (transformers 5.14, used by the sbatch). The full run is the first real one.
- `torch_dtype` deprecation warning under transformers 5: harmless.
- Several UKC concepts share a label (e.g. 4 × `car`). `find_concept` picks the lowest concept id, which is usually the most common sense.
- Soft-token training has no auxiliary loss. `aux_weight` only applies to the residual head, and validation never includes it,
  because targets are computed for training concepts only.
- `repeng` is not installed in `ANLP` (`pip install repeng`); without it the ControlVector comparison is skipped.
  I didn't verify the repeng layer indexing (`hidden_states[L+1]` = output of decoder layer `L`) against the installed version.
- In the earlier tiny "both" smoke run, the learned norms and `aux_cos` barely moved. Gradients were verified to reach all projector
  parameters, so this was probably just too few steps. Watch `residual_norm` and `aux_cos` in the first real residual run.

## Next steps
1. **Analyse this run** against the table above. If `injected` ≈ `shuffled`, try `--lr 1e-3`, more soft tokens (`--num-soft-tokens 8`),
   or more epochs before touching anything else.
2. **Residual / both run** (needs targets first, ~110k concepts × 3 templates of forward passes):
   `sbatch steering/sbatch_steering.sh --output-dir steering/outputs/both_<date>`, which runs targets → train → eval with `--injection both`.
   Tune `--alpha` at eval (the residual multiplier) and `--inject-layer`. Targets are cached per (LLM, layer) at
   `<output-dir>/targets/{llm}_L{layer}.npz`.
3. **Other embeddings / LLMs**: `--concept-checkpoint` + `--entity-to-id` (the input dim is read from the checkpoint), and `--llm-name` for any HF causal LM
   whose decoder layers `injection.get_decoder_layers` can find.
4. **Related-concepts task**: add a prompt and training target in `data.py` (e.g. parent/children labels from `data/sources/ukc/concept_relations.csv`,
   relation type 20 = has_hyponym) next to the gloss target.
5. **UKC edit experiment (dog under car)**: edit the triples, retrain the KGE (`ukc_embedding/run.py`), then point `--concept-checkpoint` at the new
   model with the **same projector** and rerun `--mode generate --label dog` and `--label car`. Compare with the original embeddings.
   Keep `entity_to_id` consistent between the two KGE runs, or the projector input won't line up.

## AttH projector + new-concept experiment (2026-10-30)
- Soft-token projector on **AttH 100-d** (`data/KGEmodels/legacy/RotE/model.pt`, `data/KGEmodels/legacy/RotE/entity_to_id.pickle`), with the same hyperparameters as the RotE run.
  Train job 1538047, output `steering/outputs/soft_token_atth_20261030/`. Val CE went 3.01 → 2.643, essentially the same as RotE (2.65).
  No `--mode eval` has been run on it yet.
- `steering/experiments/new_concept.py` (job 1538082, output `steering/outputs/new_concept_atth/{results.csv,summary.json}`):
  - `AttHScorer` reimplements the AttH query in float64. A *new* entity is fitted as the tangent vector minimising the AttH squared
    distance of its triples (forward and reciprocal) with the KGE frozen. The fitted vector is then decoded with the projector, and the
    generation is mapped to its nearest UKC gloss (Qwen3-Embedding-8B).
  - **exp1 new_child** (50 random parents P with 3–200 descendants): fit `(P, has_hyponym, new)`.
    - The nearest gloss falls in subtree(P) 28% of the time (parent's own vector: 20%, real child: 24%, random: 0%).
    - Median 3 is-a hops to P; cos(gen, gloss P) is 0.716 (real child 0.712, random 0.407).
    - It beats random on 98% of cases. In 56% of cases the generation is *identical* to that of a random real child, so the
      new point decodes as a "typical child of P", not as a novel concept.
  - **exp2 part_of** (44 held-out test concepts c with parent P and whole W): fit with is-a only, part-of only, both, vs the true embedding.
    - Adding part_of moves the fitted point to c: median KGE rank of c goes 6 → 1, and it improves on 78% of cases.
    - Generations improve too: cos to c's gloss 0.714 → 0.744 (p=0.027, Wilcoxon), median gloss-retrieval rank 65 → 21, and cos to W's gloss 0.61 → 0.66.
      isa+part generations equal the true-embedding generation in 44% of cases (isa only: 14%).
- **Rerun on common concepts** (jobs 1538096 and 1538097; outputs `steering/outputs/new_concept_atth_depth7{,_common}/`).
  - Only nouns ≤ 7 is-a hops below `entity` (`--max-depth 7`, parents at depth 3–6). `_common` also requires a single-token label (`--common-words`).
  - Text baselines give the LLM the word: `word_parent`, `word_child`, `word`, and the textual analogues `text_new_child` and `text_isa+part`.
    They are prompted for a one-sentence dictionary definition, but the answers are still chat-style ("X is …"), so their `cos_*` is
    penalised by style. `rank_target` and `subtree_hit` are less affected by style.
  - The depth cap barely changes the injected results. In exp1 the new child is still on par with a real child and decodes identically to it 44–54% of the time.
  - exp2: in the KGE, part_of still pins the target (median rank 10–12 → 1). In the generations the gain shrinks:
    - depth7: cos 0.683 → 0.702 (p=0.08), rank 124 → 46.
    - _common: no gain (rank 80 → 103, p=0.36).
  - The word oracle ranks c better (median rank 28 and 70 vs 80 and 103 for the true embedding), but it often picks the wrong
    sense (ward → hospital ward, tongue → mouth organ, erg → ergonomics). The embedding gets the sense right but stays in the neighbourhood (ward → city district).
  - Depth is a weak proxy for commonness in the UKC (dog is at depth 12, poodle at 13, many rare verbs at ≤ 4).

## Residual (steering-vector) runs (2026-11-02, array job 1538331, `steering/sbatch_residual_array.sh`, `%1`)
- Task 0: steering targets for **all** 110,253 concepts at layer 5 → `steering/outputs/targets/meta-llama_Llama-3.2-1B-Instruct_L5.npz`
  (median norm 1.83). Sanity: the neighbours of dog are dog/cat/puppy/canine; cos(animal, dog) = 0.40 > cos(animal, car) = 0.23.
- Tasks 1–2: `--injection residual` projectors (CE + aux cosine), RotE → `residual_20261102/`, AttH → `residual_atth_20261102/`.
  Val CE 2.83 / 2.84 (soft-token: 2.65). `val_aux_cos` 0.73 / 0.74, i.e. cosine to the target is only ~0.27. Learned residual norm 3.06.
- Tasks 3–4, held-out eval (alpha 1):

  | | RotE residual | AttH residual | RotE soft-token |
  |---|---|---|---|
  | injected | 0.609 | 0.617 | 0.617 |
  | shuffled / random | 0.414 / 0.417 | 0.416 / 0.427 | 0.413 / 0.418 |
  | raw_target (mean-diff v_c, α=1) | 0.347 | 0.347 | – |
  | steer_success | 0.53 | 0.40 | 0.77 |

  - The injected definitions match the soft-token ones.
  - The conflict test is much weaker. The residual prompt contains the written word ("Define the concept car."), and a vector added
    mid-stream competes with it, while soft tokens replace the slot. The named pairs still mostly follow the embedding with RotE (car + dog → "a domesticated carnivorous mammal of the family Canidae").
  - The raw mean-diff vectors at α=1 are too weak: the LLM answers "I'm thinking of a concept like…" with an unrelated topic. They would need α ≫ 1.
    So the `raw_*` conditions below are **not** a valid upper bound yet.
- Tasks 5–8, new-concept experiments with the residual head (`new_concept_atth_residual_{all,depth7,depth7_common}/`). Task 8 reran the soft-token "all" variant on the
  same sample (`new_concept_atth_all/`; the first `new_concept_atth/` run used a different sample).
  - exp1: same picture as with soft tokens. The new child beats random in 94–100% of cases and decodes identically to a real child 40–52% of the time.
  - exp2: part_of still helps. cos to c: depth7 0.644 → 0.681 (p=0.006), common 0.656 → 0.676 (p=0.19), all 0.672 → 0.680 (p=0.64).
    Absolute scores are a bit lower than soft-token (true embedding 0.675 vs 0.698 on depth7; residual < soft on the "all" sample, p=0.04).

## Representation matching (2026-11-02, array 1538349, `steering/sbatch_repmatch_array.sh`)
- Idea: the teacher is the frozen LLM on "<UKC relations> Describe <word>." (`data.build_neighbourhoods` verbalises relations; no gloss).
  The student is "Describe <4 soft tokens>.". Loss = ‖s − t‖²/‖t‖² between the last word token and the last soft token at decoder layers 3/7/11/15
  (`--rep-weight`, `--rep-layers`, `--rep-pool`, `--ce-weight`, `--prompt-style describe`). AttH embeddings. Outputs in `steering/outputs/repmatch_atth_20261102/{ce,rep,ce_rep}/`.
- Training (val): ce CE 2.64. rep: rep_mse 0.49, cos 0.71, in-batch retrieval 0.60 (batch 32), CE on gloss 5.04.
  ce_rep: CE 2.67, rep_mse 0.55, retrieval 0.64.
- Held-out eval (emb_cos_gold): ce 0.631, ce_rep 0.621, **rep 0.330** (shuffled 0.24, random 0.27).
  Text baselines: relations + word 0.564, word 0.524. steer_success: ce 0.70, ce_rep 0.66, rep 0.13.
- New concepts (depth ≤ 7): ce and ce_rep behave like the earlier soft-token runs. rep is near random (cos to P 0.39 vs random 0.24).
- Why rep-only fails: the LLM reads the unconstrained soft tokens as word pieces ("The word 'describe' is a verb…", "A descale tool…").
  Also, in the teacher the answer attends to the relation sentences, not just to the word's position, so matching one position cannot carry them.
  Candidate fixes: match every soft token (k=1, or mean pooling); centre the states per layer; or distil the teacher's output distribution (KL on its continuation) instead of hidden states.

## Output distillation, k=1 (2026-11-03, array 1538398, `steering/sbatch_distill_array.sh`, code `steering/distill.py`)
- Task 0 cached the greedy teacher answers to "<relations> Describe <word>." (64 tokens, all 110,253 concepts):
  `steering/outputs/teacher/meta-llama_Llama-3.2-1B-Instruct_responses.csv`.
  The student "Describe <1 soft token>." is trained with KL(teacher‖student) on that answer (teacher-forced). Outputs in `steering/outputs/distill_atth_20261103/{ce,kd,kd_ce}/`.
- Val: kd KL 0.33/token, top-1 agreement 0.84 (CE on gloss 4.93). kd_ce KL 0.44, top-1 0.81, CE 2.81. ce (k=1) CE 2.75 (k=4: 2.64).
- Held-out emb_cos_gold: ce 0.605, kd_ce 0.604, **kd 0.376** (shuffled 0.23, random 0.24). steer_success: ce 0.51, kd_ce 0.21, kd 0.15.
  ROUGE-L against the teacher answer: kd 0.21 vs 0.16 shuffled. The kd student names the concept's own label in only 1.5% of outputs.
- The kd student writes in the teacher's style and **names a neighbouring concept** (screw key → "A socket wrench is…", Norwegian elkhound → "The Foxhound…",
  dhu'l-hijja → "…Muharram…", erg → "A kilogram is a unit of mass"). This is the same "right neighbourhood, wrong member" ceiling, now made explicit.
- New concepts (depth ≤ 7): k=1 hurts compared with k=4 (subtree hit 0.08 vs 0.20–0.28). kd: cos to P 0.43 vs random 0.24. part_of is not significant for any k=1 variant.

## AttH 256-d, k=4 distillation (array 1538513) and Llama-3.1-8B scaling (array 1538515), 2026-11-03

KGE: `data/KGEmodels/rank256/AttH/model.pt` (hits@1 0.945 vs 0.878 for the 100-d one used before). k=4, prompt "describe".
Held-out (200), emb_cos_gold injected / steer_success:
- 1B ce 0.633 / 0.68, kd 0.393 / 0.24, kd_ce 0.642 / 0.31 (100-d k=4 ce was 0.631 / 0.70: dimension 100 -> 256 changes nothing).
- Best = ce (kd_ce within 0.01 on cosine, much worse on the conflict test). `sbatch_scale8b_array.sh` picks it automatically.
- 8B ce (layer 10, batch 16): val CE 2.13 vs 2.63 for 1B, but emb_cos_gold 0.635, steer_success 0.67 -> same as 1B.
  8B text baselines rise a little (word 0.539, relations+word 0.583), so the margin of injection over text shrinks (+0.068 -> +0.052).
- New concepts depth7 (n=50): new_child subtree hit 0.28 for both 1B and 8B; part_of isa+part subtree hit 0.52 (1B) vs 0.62 (8B), within noise.
Conclusion: neither KGE dimension nor LLM size moves the definition score; the 8B writes more fluent glosses with the same
"right neighbourhood, wrong member" errors (hickory -> "trees of the genus Juglans").

## KGE geometry at 256-d: AttE, RefE, RefH vs AttH (arrays 1538772, 1538774), 2026-11-04

Same setup as the AttH-256 ce run (1B, k=4, describe, CE only). new_concept.py now has AttE/RefE/RefH scorers (picked from checkpoint keys).
emb_cos_gold injected / shuffled / steer_success / val CE:
AttH 0.633 / 0.414 / 0.68 / 2.627; AttE 0.637 / 0.420 / 0.78 / 2.622; RefE 0.632 / 0.414 / 0.70 / 2.618; RefH 0.623 / 0.417 / 0.75 / 2.623.
Paired Wilcoxon vs AttH: AttE p=0.73, RefE p=0.88, RefH p=0.26. Generations differ across the four KGEs for 99% of concepts.
New child subtree hit (depth7, n=50): AttH 0.28, AttE 0.36, RefE 0.24, RefH 0.30 (noise level). Better gloss->KGE alignment (RefH/RefE) does not carry over.

## Few-shot text baselines (2026-11-04, job 1538897)

`--mode baselines` runs only the text baselines (no projector). `--few-shot N` (default 5; it is also applied in `--mode eval`) adds `lemma_only_fewshot` / `relations_lemma_fewshot`. Each prepends N training concepts, asked with the same prompt and answered with their gold gloss, as earlier chat turns. The 5 shots are common lilac, genus genipa, ersatz, relieve and elastoplast. Same 200 test concepts. Outputs: `steering/outputs/fewshot_baselines_20261104/{llama1b,llama8b}`. Script: `steering/sbatch_fewshot_baselines.sh` (edu-medium, account fausto.giunchiglia.edu, A30).

| emb_cos_gold | 1B | 8B |
|---|---|---|
| word, zero-shot | 0.526 | 0.541 |
| word, 5-shot | 0.637 | 0.685 |
| relations + word, zero-shot | 0.564 | 0.582 |
| relations + word, 5-shot | 0.673 | 0.711 |
| injected (AttE-256 1B / AttH-256 8B, CE, k=4) | 0.637 | 0.635 |

Paired Wilcoxon of few-shot vs injected: 1B word −0.0005 (p=0.85), 1B relations +0.036 (p=0.003); 8B word +0.051 (p=6e-5), 8B relations +0.077 (p=1e-10).

The injected embedding's lead over zero-shot text came from answer style. With examples, the word alone ties it on 1B, and on 8B the text beats it. Where the KGE still helps is choosing the sense: on jam and bleat, the word picks the most frequent sense. The fusion run (1538850) tests whether word + KGE combine.

## Few-shot prompt for the projector (2026-11-04, job 1538914) — RESULTS PENDING

`--prompt-shots N` puts N solved examples before "Describe <soft>.", in training and at inference. Each example is "Describe <word>." answered with the gold gloss, the same 5 shots as the few-shot baselines. The soft tokens then only carry the concept, not the answer style. The shots are removed from the training data, stored in the checkpoint (`shot_examples`), and reused by eval and new_concept. They are only applied when something is injected.

The soft-token CE now computes logits only at gloss positions (`SteeredLM.ce_loss`). It is numerically identical to `llm(labels=...)` and keeps memory down with longer prompts; the first A30 attempt (1538910) ran out of memory without it.

- Run: `steering/sbatch_shots_array.sh` (long, A100; AttE-256, 1B, k=4, CE; tasks train/eval/new_concept). Output: `steering/outputs/shots5_atte256_k4_20261104`.
- With fusion: `sbatch --export=ALL,FUSION=--fusion steering/sbatch_shots_array.sh` (output `shots5_fusion_...`).
- Compare: injected vs 0.637 (5-shot word baseline, 1B) and 0.673 (5-shot relations + word), and the gap to shuffled/random.
- Fusion job 1538850 (`fusion_atte256_k4_20261104`, no shots): check `fused` vs `kge_only` vs `word_only` in metrics_soft_token.json. If fused is significantly better, rerun shots with FUSION=--fusion.
- Few-shot + fusion: job 1538921 (long, A100), output `shots5_fusion_atte256_k4_a100_20261104`. `OUT_DIR` overrides the output dir of `sbatch_shots_array.sh`.

### Fusion result (1538850, no shots)
- **Scores (emb_cos_gold):** fused 0.585, kge_only 0.550, word_only 0.498, shuffled/random 0.420, fused_wrong_kge 0.449. Conflict test (word A + KGE B): 0.71.
- **Fused vs its own inputs:** fused beats kge_only by +0.035 (p=1.5e-6) and word_only by +0.087 (p=2e-19), so the two inputs do combine.
- **Fused vs everything else:** fused is below the plain AttE projector (0.637, −0.052, p=7.5e-9) and the 5-shot baselines (0.640 / 0.675).
- **Training:** val CE 2.81 vs 2.62 for the plain projector, still falling at the last step (9117). The fusion transformer is undertrained at 3 epochs and lr 5e-4.
- **Next:** try more epochs; or initialise from the plain projector; or lower the modality dropout. The few-shot + fusion run (1538921) uses the same budget and will likely be limited the same way.
- The attention-fusion + shots run (1538921) was cancelled and replaced by **gated fusion** (`--fusion-type gated`, `GatedFusionProjector`):
  - **Formula:** soft_j = normalize(g_j·KGE_j + (1−g_j)·word_j)·norm.
  - **KGE path:** the plain soft head, initialised from a trained projector via `--init-projector`.
  - **Word path:** the mean of the word's LLM input embeddings, plus a d×d linear layer and a per-position offset, both starting at zero.
  - **Gate:** g = sigmoid(Linear([backbone(e); LN(word)])), one value per soft token, 0.5 at init. Dropping an input sets g to 0 or 1.
  - **Eval output:** eval prints the mean gate and writes `gates.csv`, the KGE weight per test concept.
- Gated runs (`steering/sbatch_gated_array.sh`, long, A100):
  - 1538923: no shots, init from `atte256_k4_20261104/ce`. Output `gated_atte256_k4_20261104`.
  - 1538924: 5 shots, init from `shots5_atte256_k4_20261104`, starts after 1538914_0. Output `gated_shots5_atte256_k4_20261104`.

## Results 2026-11-05: few-shot projector and gated fusion

| run (1B, AttE-256, k=4) | val CE | injected / fused | kge_only | word_only | shuffled | conflict |
|---|---|---|---|---|---|---|
| plain (atte256_k4_20261104/ce) | 2.622 | 0.637 | – | – | 0.420 | 0.78 |
| + 5 prompt shots (1538914) | 2.628 | 0.635 | – | – | 0.420 | 0.79 |
| attention fusion (1538850) | 2.808 | 0.585 | 0.550 | 0.498 | 0.420 | 0.71 |
| **gated fusion (1538923)** | **2.342** | **0.726** | 0.633 | 0.633 | 0.414 | 0.71 |
| **gated fusion + 5 shots (1538924)** | **2.328** | **0.726** | 0.628 | 0.634 | 0.414 | 0.67 |
| text: word, 5-shot / relations + word, 5-shot | – | 0.640 / 0.675 | | | | |

- **Prompt shots do not help the projector.** 0.635 vs 0.637 (p=0.97). CE training already teaches the soft tokens the gloss style, so the shots only matter for the text baselines.
- **Gated fusion is the first variant to break the ~0.64 ceiling.** fused beats:
  - plain: +0.089 (p=1e-12)
  - its own kge_only: +0.093
  - its own word_only: +0.093
  - the best text baseline, relations + word 5-shot: +0.052 (wins 68%, p=1e-7, with shots)

  KGE alone and word alone each reach 0.633, and together they reach 0.726, so the two inputs are complementary.
- **Gates (KGE weight per soft token):**
  - The gates specialise. Without shots: [0.99, 0.97, 0.14, 0.98]. With shots: [0.04, 0.98, 0.95, 0.98]. One soft token carries the word and three carry the KGE.
  - The per-concept mean gate barely varies (std 0.03–0.07). The model learned a fixed division of labour, not a per-concept arbitration.
- **Sense examples:**
  - jam (gold: crowd or pack to capacity): fused "overwhelm with a large number of people", text 5-shot "a sweet spread…".
  - urban: kge_only "having a high degree of complexity", fused "of or relating to or characteristic of cities".
  - dhu'l-hijja is still the wrong month ("first month").
- **New concepts (KGE only, depth ≤ 7), subtree hit for new_child / real_child / isa+part:**
  - plain: 0.36 / 0.40 / 0.54
  - shots5: 0.14 / 0.18 / 0.50
  - gated: 0.20 / 0.18 / 0.62
  - gated+shots5: 0.28 / 0.26 / 0.50

  Fine-tuning the KGE path inside the gated model costs some hierarchy readout for the plain child test. n=50, so the differences are noisy.

### Control probe on gated fusion (2026-11-05)
`python -m steering.experiments.control_probe --checkpoint <gated ckpt> ...` writes `control_probe.csv` next to the checkpoint. The word input is always A; the KGE input is concept B. Two dials:
- `kge_mix`: the KGE slides from e_A to e_B.
- `gate`: `gate_scale` 0 = word only, 1 = learned gates, 2 = KGE only.

Results on 8 hand-picked pairs, `gated_atte256_k4_20261104`:
- **With the learned gates the KGE wins in 8/8 pairs.** On average cos_b − cos_a = +0.25.
- **The switch is sharp.** It flips between mix 0.5 and 0.75, and between gate scale 0.5 and 1.0; there is no gradual blend.
- **Blends appear only near the flip:**
  - dog + car → "a car with a dog on the front"
  - bread + shoe → "a type of shoe that is made of bread"
  - animal + vehicle → "a vehicle designed for carrying animals"
- **Probe artefact:** `find_concept` takes the lowest concept id, so "doctor" = the children's game and "hammer" = the act of pounding.

### Blend probe (2026-11-05, job 1539055)
`steering/experiments/blend_probe.py` runs on the gated checkpoint and writes `blend_probe.csv` next to it.
- **Blend path.** The word stays A. The vector fades in with gate 0→1, slides e_A→e_B in steps of 0.1, then the word fades out with gate 1→2. Results:
  - There is still one switch, at t≈0.5–0.7. Near it the output walks through neighbouring concepts:
    - house→bird: performance → group of people → group of animals kept for food → domesticated bird → Galliformes
    - guitar→snake: passes through "a fruiting vine"
  - Hybrids appear near the switch:
    - piano→boat: "a boat propelled by a person sitting on a piano"
    - bread→shoe: "a type of shoe made of bread"
    - apple→computer: "a fruit that is a cross between a red apple and a green apple"
  - The midpoint (A+B)/2 stays on the side of the word.
- **Part refit.** Fit x to all of the concept's real triples + λ·(x has_part P), starting from e_concept, λ 0..8. The constraint is satisfied by λ=1: the part is ranked 1st among has_part tails while x is still nearest to the concept.
  - The definition is re-categorised to whatever typically has that part, not "X with P":
    - dog+wing → birds of prey
    - car+tail → "a mammal with a single pair of limbs"
    - house+fin → aquatic vertebrates
    - tree+keyboard → "a machine for printing"
  - With the word kept, real hybrids appear:
    - cat+engine → "a vehicle consisting of a cat or a cat-like animal"
    - horse+propeller → "a motor vehicle propelled by a horse"
    - fish+wheel → "a device… suspended in the water and used for catching fish"
  - The part word itself is named in ≤14% of outputs.
  - From λ≥2, x leaves the concept: median self rank 81 → 15k at λ=8.
  - The random pairs mostly drew adjectives (breakable, minor, equipped), so the noun filter needs fixing.

### Single-stage gated fusion with a word ramp (2026-11-05)
`--word-ramp START END`: the word path is off before START (as a fraction of the steps), so only the KGE path is trained. It fades in linearly until END, after which the gates are free. Implemented through `GatedFusionProjector.word_mix`, which sets gate_scale = 2 − word_mix. Checkpoints and early stopping only count once the ramp has ended.

- 1B test: job 1539075, `RAMP="0.2 0.6"`, no INIT. Output `gated_ramp_atte256_k4_20261105`. Compare with the two-stage gated run (0.726; new child subtree hit 0.20).
- The 8B two-stage job (1539072) was cancelled before it started. Launch 8B once the 1B ramp result is in.

### Hierarchy-aware interpolation (2026-11-05, jobs 1539099 plain / 1539100 gated)
`steering/experiments/path_probe.py` moves the KGE input from A to B by four routes, decoded from the embedding only, and writes `path_probe.csv` next to the checkpoint. Note: `hammer` resolves to the act sense ("blow").
- **Routes:**
  - straight
  - via_lca: A → lowest common ancestor → B
  - path: every node of the is-a path, up from A to the LCA and down to B. A shortest path that ignores direction zig-zags through multi-parent nodes, so it is not used.
  - triples: x refit to A's triples with weight (1−t) and B's with weight t, all steps batched
- **Results** (12 pairs, plain / gated):

| route | follows (output = path concept ±1 hop) | max jump in cos_b − cos_a |
|---|---|---|
| straight | 0.52 / 0.49 | 0.33 / 0.29 |
| via_lca | 0.73 / 0.66 | 0.21 / 0.22 |
| path | 0.89 / 0.81 | 0.17 / 0.19 |
| triples | 0.52 / 0.47 | 0.33 / 0.29 |

- **The path route is not good only by construction.** Edge midpoints follow the path as well as the nodes do (0.90 vs 0.86).
- **Path walks** go dog → "any mammal that gives birth to live young" → "any vertebrate having a backbone" → "a living organism" → "an object that is a whole" → "a container for carrying" → "a vehicle propelled by a motor" → car. Near the top of the hierarchy the definitions become generic.
- **The straight line skips the abstract top.** It crosses unrelated concrete regions: guitar → snake passes through "edible fruits of the genus Solanum"; dog → car passes through "a domesticated animal kept for its meat".
- **Triples ≈ straight**, because the fit stays near its straight-line start. It produces one blend at t=0.5: "a domesticated animal that is used for transportation or as a companion".
- **Hyperbolic geodesics:** kept for when we train on AttH/RefH.

### Ramp vs two-stage (2026-11-05)
- 3-epoch ramp `0.2 0.6` (1539075, `gated_ramp_atte256_k4_20261105`):
  - Scores: fused 0.714, kge_only 0.621, word_only 0.612, conflict 0.68, val CE 2.404, new child hit 0.14.
  - Against two-stage (0.726 / 0.633 / 0.633): fused −0.012 (p=0.22), kge_only −0.012 (p=0.06).
  - The per-concept gate spread is larger: std 0.135 vs 0.07.
  - Not equal compute: two-stage trains for 6 epochs in total.
- Equal-compute follow-ups, 6 epochs each, script `sbatch_gated_array.sh` with `EPOCHS=6`:
  - slow ramp `0.33 0.83`: job 1539121, `gated_ramp6ep_atte256_k4_20261105`
  - abrupt switch `0.5 0.55` (one-run version of two-stage): job 1539123, `gated_step6ep_atte256_k4_20261105`
  - long warmup + gradual `0.5 0.85`: `gated_warm6ep_atte256_k4_20261105`
- The 8B two-stage script `sbatch_gated8b_array.sh` is ready but not submitted.

## Original vs root-free graph (UKC_lex_noroot), gated fusion, 1B and 8B — 2026-11-05
- The schedule runs 1539121/23/25 were cancelled (user: "stop all").
- Root-free KGE: `data/KGEmodels/lexnoroot_r128/AttE/model.pt`. Dataset `UKC_lex_noroot`: 17 relations including lexical ones, no artificial roots, 107,973 entities, rank 128. Its link-prediction test MRR is 0.169; this is not comparable to the original graph's.
- Shared split: `--concept-filter <other entity_to_id>` keeps only the concepts present in both indexes. With the filter, both graphs have 107,814 concepts (train 95,093 / val 1,940 / test 10,781), so they get identical test concepts. The numbers are therefore not directly comparable to earlier runs, which used 110,253 concepts.
- Config (same for every run): gated, single run with no init. 6 epochs; embedding-only warmup for the first 50% of steps, then the word fades in until 85% (`--word-ramp 0.5 0.85`). No prompt shots.
- `sbatch_gated_array.sh` now takes `KGE`, `E2I`, `REL2ID`, `FILTER`, `LLM`, `BS` and `EVAL_EVERY`.
- Jobs (outputs in `steering/outputs/graphs/`):
  - 1539130: 1B root-free (`noroot_atte128_1b`)
  - 1539131: 1B original AttE-256 (`orig_atte256_1b`)
  - 1539132: 8B root-free (`noroot_atte128_8b`), afterok 1539130
  - 1539133: 8B original (`orig_atte256_8b`), afterok 1539131
- Confound: rank 128 (root-free) vs 256 (original).
### 1B results (1539130 root-free / 1539131 original); shared split, same 200 test concepts, Wilcoxon paired
| | root-free AttE-128 | original AttE-256 | diff, p |
|---|---|---|---|
| fused | 0.712 | 0.704 | +0.008, p=0.84 |
| kge_only | **0.694** | 0.631 | +0.063, p=5e-8 |
| word_only | 0.593 | 0.595 | ns |
| conflict (wrong word): gold cos / steer success | 0.699 / 0.92 | 0.631 / 0.78 | p=3e-10 |
| val CE | 2.504 | 2.519 | |
| mean KGE gate | 0.77 | 0.77 | |
| new child subtree hit (n=50) | 0.38 | 0.38 | |
- Text baselines on this split: relations + word 5-shot 0.676; word 5-shot 0.657.
- Root-free kge_only vs relations + word 5-shot: +0.019 (p=0.09). This is the first embedding-only model that matches the best text baseline. The original's kge_only is −0.044 (p=1e-4). Both fused models beat it: +0.036 (p=0.003) and +0.028 (p=0.017).
- Where the gain comes from — kge_only by part of speech (n: noun 138, adj 41, verb 24, adv 2):

  | | noun | adj | verb |
  |---|---|---|---|
  | root-free | 0.694 | 0.685 | 0.702 |
  | original | 0.676 | 0.469 | 0.655 |

  In the original graph, adjectives are hung only from an artificial root, so their embeddings collapse ("of or relating to ... a type of fungus"). The root-free graph's lexical relations (31, 35, 101, …) give them structure (vivace: "(of tempo) very fast"). Failure mode: antonyms (honest: "not honest").
- Single-run warmup vs two-stage: original fused 0.704 here vs 0.726 for two-stage on the old split (different split, so only indicative). New child 0.38 vs 0.20 for two-stage, so the warmup keeps the KGE path stronger.
### Per-POS eval, 1B (1539151 root-free / 1539152 original)
- Method: `--eval-per-pos 150` (150 test concepts each of noun/adj/verb/adv = 600, same for both) and 200 conflict pairs. Script: `steering/sbatch_pos_eval.sh`. Outputs: `<run>/pos_eval/`; table: `steering/outputs/graphs/pos_comparison_1b.csv`.
- POS codes in `data/sources/ukc/concept_pos.csv`: 1 noun, 2 adj, 3 verb, 4 adv (POS_ROOTS in data_build/graph_utils/normalize_triples.py).
- Fix: run_eval now creates output_dir before gates.csv is written.

Embedding only (kge_only), root-free vs original (paired):

| POS | root-free | original | p |
|---|---|---|---|
| noun | 0.688 | 0.696 | 0.26 |
| adj | 0.688 | 0.459 | <1e-20 |
| verb | 0.681 | 0.644 | 1e-4 |
| adv | 0.730 | 0.648 | <1e-10 |
| all | 0.697 | 0.612 | |

Fused (embedding + word):

| POS | root-free | original | p |
|---|---|---|---|
| noun | 0.706 | 0.715 | 0.63 |
| adj | 0.738 | 0.706 | 0.004 |
| verb | 0.710 | 0.692 | 0.06 |
| adv | 0.795 | 0.838 | 0.001 |
| all | 0.737 | 0.738 | |

Steer success under a conflicting word:

| POS | root-free | original |
|---|---|---|
| noun | 0.88 | 0.94 |
| adj | 0.87 | 0.23 |
| verb | 0.76 | 0.65 |
| adv | 0.88 | 0.35 |
| all | 0.85 | 0.59 |

Mean KGE gate:

| POS | root-free | original |
|---|---|---|
| noun | 0.81 | 0.86 |
| adj | 0.73 | 0.53 |
| verb | 0.76 | 0.76 |
| adv | 0.63 | 0.48 |

Best text baseline per POS:
- noun and verb: relations + word, 5-shot (0.709 / 0.591)
- adj and adv: word, 5-shot (0.679 / 0.692)

Relations in the prompt hurt adjectives and adverbs because they have few relations.

Root-free kge_only vs the best text baseline:

| POS | diff | p |
|---|---|---|
| noun | −0.021 | 0.07 |
| adj | +0.009 | 0.9 |
| verb | +0.090 | 3e-11 |
| adv | +0.039 | 8e-4 |

Original kge_only vs the best text baseline:

| POS | diff | p |
|---|---|---|
| noun | −0.013 | |
| adj | −0.220 | |
| verb | +0.053 | |
| adv | −0.044 | |

Reading:
- Nouns are equal on both graphs.
- On the original graph, adjectives and adverbs collapse ("in a manner that is unbecoming" for every adverb). Its gate learns to lean on the word for them (0.53 / 0.48), which is why its fused adverb score is higher.
- The root-free graph's lexical relations make the embedding carry adjectives, adverbs and verbs on its own.

### 8B results (1539132 root-free / 1539133 original; per-POS eval 1539160/1539161)
- Training: 2h15 each.
- Standard 200 concepts:
  - fused 0.714 vs 0.720 (p=0.26)
  - kge_only 0.704 vs 0.637 (p=2e-8)
  - word_only 0.587 vs 0.613
  - steer success 0.92 vs 0.76
  - gate 0.81 vs 0.69
  - val CE 2.03 vs 1.94
  - new child subtree hit 0.48 vs 0.44
  - text baselines: relations + word 5-shot 0.700, word 5-shot 0.690
- Per POS (150 per POS), with 1B → 8B for each graph:

  kge_only:

  | POS | root-free | original |
  |---|---|---|
  | noun | .688 → .697 | .696 → .709 |
  | adj | .688 → .694 | .459 → .465 |
  | verb | .681 → .683 | .644 → .634 |
  | adv | .730 → .752 | .648 → .596 |

  Conflict steer success:

  | POS | root-free | original |
  |---|---|---|
  | noun | .88 → .96 | .94 → .94 |
  | adj | .87 → .95 | .23 → .26 |
  | verb | .76 → .82 | .65 → .61 |
  | adv | .88 → .94 | .35 → .35 |
  | all | .85 → .92 | .59 → .59 |

  Gate:

  | POS | root-free | original |
  |---|---|---|
  | noun | .81 → .84 | .86 → .79 |
  | adj | .73 → .76 | .53 → .42 |
  | verb | .76 → .79 | .76 → .70 |
  | adv | .63 → .75 | .48 → .43 |

  Fused, all POS:

  | | 1B | 8B |
  |---|---|---|
  | root-free | .737 | .730 |
  | original | .738 | .745 |

  On the original graph, fused adverbs reach .851, coming from the word.
- 8B vs best text baseline per POS (adj/adv: word 5-shot .698/.745; noun/verb: relations + word 5-shot .715/.630):

  | POS | root-free kge_only | original kge_only |
  |---|---|---|
  | adj | −.004 (p=.8) | −.233 |
  | adv | +.007 (p=.5) | −.149 |
  | verb | +.053 (p=5e-5) | +.004 |

  Fused is +.03 to +.07 above the baseline on adj/adv/verb for both graphs.
- Reading: scaling to 8B makes the root-free model trust the graph more (gate and steer success both rise). The original model leans more on the word, especially for adjectives and adverbs. The LLM size doesn't fix the collapsed adjective/adverb embeddings; only the graph does. Combined table: `steering/outputs/graphs/pos_comparison.csv`.

### Two-parent new concept (2026-11-06, job 1539302, A30, ~3 min)
`steering/experiments/multiparent_probe.py`: fit x in the frozen root-free AttE with (A, has_hyponym, x) and (B, has_hyponym, x), decode with the final root-free 1B / 8B models (no word, word A, word B, both words). Controls: single-parent children, their midpoint, e_A, e_B. Output `multiparent_probe.csv` next to each checkpoint. 12 pairs.
- KGE: both constraints are satisfied (median rank of A and B as parent 1.5–2), but the fit equals the midpoint of the two single-parent children (same ranks, same generations). The nearest real entity is a child of one side (bread:shoe → challah, dog:car → hot rod, house:boat → gunboat).
- Decoding does not blend. Mean blend = min(cos_a, cos_b) is 0.49 for both 1B and 8B, the same as a single-parent child (0.49). The output picks one side (1B bread:shoe → "a bread roll with a hole in the center"; 8B → "a shoe made of leather…") or falls in an unrelated region (cake:hat → "a French sword…"/"chess pawns", apple:computer → "a portable cabin for a ship"/"a life raft").
- Close pairs give the shared category rather than a hybrid: knife:spoon → "a knife… used for eating", bird:fish (8B) → "a bird that lays eggs", chair:horse → "a horse with a saddle and bridle; a riding horse".
- Words do not create hybrids here either; they mostly pull to their own side.

### Few-shot final model (SHOTS=5, root-free, jobs 1539218 1B / 1539219 8B)
Outputs `graphs/noroot_atte128_{1b,8b}_shots5` (+ pos_eval, polysemy_eval). No gain:
- 200 standard: fused 1B 0.712→0.712, 8B 0.714→0.723 (p=0.17); kge_only unchanged (0.694→0.695, 0.704→0.704); conflict 92→96% (1B), 92→90% (8B).
- Per-POS (8B): fused helps adj +0.019 (p=0.02), adv +0.027 (p=1e-4), but pooled conflict success drops 0.92→0.85 (verbs 0.82→0.69). 1B pooled 0.85→0.86.
- New child subtree hit 1B 0.38→0.62, 8B 0.48→0.40 (n=50, noise).
- Polysemy right-sense with embedding only: 0.72→0.70 (1B), 0.71→0.70 (8B); ns. Plain prompt stays final.

### Polysemy eval, 8B (jobs 1539238 root-free / 1539239 original), 400 polysemous test concepts
- Right sense (chance 0.33) root-free / original: kge_only 0.71 / 0.71, fused 0.66 / 0.68, word_only 0.33 / 0.28, sense_swap 0.74 / 0.68 (p=0.03), sense_swap steer success 84% / 79%, conflict 89% / 70%.
- Text: word 0-shot 0.30, word 5-shot 0.34, relations+word 0-shot 0.50, relations+word 5-shot 0.59 (cos 0.682).
- kge_only vs relations+word 5-shot sense 0.71 vs 0.59 (p=5e-5); kge_only vs fused 0.71 vs 0.66 (p=0.02). kge_only cos root-free vs original 0.707 vs 0.656 (p=9e-10).
- By POS, kge_only vs relations+word 5-shot: noun 0.77/0.72, verb 0.65/0.40, adj 0.63/0.51.
- Report v10 has §8 Polysemous words (1B + 8B), §1 "Examples in the prompt", §10 two-parent probe.

## Linear projector (2026-11-09)
- `--projector-linear` (`LINEAR=1` in `sbatch_gated_array.sh`): the KGE path is one `Linear(in_dim, hidden)` followed by `soft_head`, with no LayerNorm and no GELU. Each soft token is therefore an affine map of e, followed by the fixed normalisation; the gate and the word path are unchanged. The flag is saved in the checkpoint as `projector_linear`.
- 1B root-free, same recipe as `noroot_atte128_1b` (6 epochs, ramp 0.5–0.85, shared split):
  - array 1539861, output `graphs/noroot_atte128_1b_linear`
  - polysemy eval 1539862
  - per-POS eval 1539863
- Results, linear vs MLP (`noroot_atte128_1b`), same concepts, paired tests:
  - Standard set:
    - fused 0.711 vs 0.712 (ns)
    - kge_only 0.680 vs 0.694 (p=0.03)
    - word_only 0.604 vs 0.593 (ns)
    - val CE 2.515 vs 2.504
    - mean KGE gate 0.82 vs 0.77
  - Conflict word success: 77% vs 92% (p=4e-4).
  - Per part of speech, conflict success, pooled: 0.69 vs 0.85 (p=3e-6).
    - adj 0.56 vs 0.87
    - verb 0.51 vs 0.76
    - adv 0.75 vs 0.88
    - noun 0.85 vs 0.88
    - fused noun and fused adj are −0.02 (p<0.01).
  - Polysemy:
    - kge_only right sense 0.68 vs 0.72 (p=0.08)
    - sense_swap right sense 0.68 vs 0.77 (p=4e-4)
    - sense_swap success 79% vs 86%
  - New child subtree hit: 0.34 vs 0.38 (noise).
  - Takeaway: a linear map carries almost all of the concept's identity, but the nonlinear MLP is what lets the embedding override a conflicting word. Keep the MLP for control. A linear M is still usable for post-hoc probes of relation operators.
- LayerNorm + linear (MLP without GELUs, `--projector-linear-norm`, `LINEAR_NORM=1`): array 1539966, polysemy 1539967, per-POS 1539968, output `graphs/noroot_atte128_1b_linnorm`.
- Linear without bias (soft = normalize(M e), `--projector-linear --projector-no-bias`, `LINEAR=1 NO_BIAS=1`): array 1539984, polysemy 1539985, per-POS 1539986, output `graphs/noroot_atte128_1b_linnobias`.
- MLP without bias (LayerNorm without β, GELU, bias-free Linears and soft_head; `--projector-no-bias`, `NO_BIAS=1`): array 1539993, polysemy 1539994, per-POS 1539995, output `graphs/noroot_atte128_1b_mlpnobias`.
- **Five-way projector ablation, 1B root-free, same recipe and test concepts** (`analyze_proj_variants.py` in the session scratchpad; * = paired p<0.05 vs MLP):

  | | MLP | linear | LN+linear | linear no-bias | MLP no-bias |
  |---|---|---|---|---|---|
  | fused / kge_only | 0.712 / 0.694 | 0.711 / 0.680* | 0.719 / 0.681 | 0.709 / 0.670* | 0.720 / 0.687 |
  | conflict success | 92% | 77%* | 72%* | 71%* | 92% |
  | per-POS conflict pooled (adj / verb) | 85% (87/76) | 69%* (56/51) | 67%* (56/59) | 67%* (62/47) | 87% (90/80) |
  | polysemy sense_swap success | 86% | 79%* | 76%* | 78%* | 86% |
  | val CE | 2.504 | 2.515 | 2.466 | 2.496 | 2.513 |

  - The GELU nonlinearity is what gives the embedding control over a conflicting word. Biases and input normalisation don't matter.
  - Definition quality is about the same for all five.
  - The earlier norm/bias explanation is ruled out: LN+linear and linear no-bias don't recover.
  - LN+linear has the lowest val CE but the worst control: it leans on the word (word_only 0.618). Val CE is not a proxy for control.

## Projector geometry (2026-11-12, job 1540902; `steering/experiments/projector_geometry.py`, outputs in `graphs/projector_geometry/`)
- Data: 3,258 held-out concepts (1,000 each of noun / adj / verb, 258 adv). X = KGE (128-d); Y = KGE-path soft tokens (4 × 2048, unit norm).

| | MLP | MLP no-bias | linear | LN+linear | linear no-bias |
|---|---|---|---|---|---|
| affine R² (held-out) / per-POS affine | 0.65 / 0.71 | 0.67 / 0.72 | 0.99 / 1.00 | 0.99 / 0.99 | 0.98 |
| rotation+uniform-scale R² | 0.56 | 0.58 | 0.91 | 0.80 | 0.85 |
| kNN@10 overlap / triplet flips | 0.48 / 26% | 0.48 / 26% | 0.68 / 16% | 0.61 / 19% | 0.54 / 25% |
| trustworthiness@10 | 0.985 | 0.986 | 0.998 | 0.995 | 0.990 |
| output effective dim (KGE input 99) | **321** | **314** | 81 | 59 | 77 |
| Jacobian cos to mean / eff. rank | 0.58 / 65 | 0.60 / 65 | 1.0 / 105 | 0.99 / 67 | 1.0 / – |
| silhouette POS / noun category (input 0.04 / 0.00) | 0.09 / 0.02 | 0.10 / 0.02 | 0.07 / 0.00 | 0.07 / 0.01 | 0.06 / −0.02 |
| cos(KGE token, word token) / max cos to vocab | 0.18 / 0.11 | 0.18 / 0.12 | 0.18 / 0.12 | 0.19 / 0.12 | 0.21 / 0.12 |

- **What separates the MLPs (control 92%) from every linear variant (71–77%):**
  - the outputs spread over about 4× more dimensions of the LLM space (effective dim ~320 vs ≤ 81; a linear map is capped at 128);
  - a local linear map that changes from concept to concept (Jacobian cos 0.58);
  - about 35% of the output variance is not affine;
  - parts of speech separate more clearly (PCA shows distinct verb / adjective+adverb / noun lobes).
- **What does not separate them:**
  - distance from the word's own token (0.18 for all five), or from the vocabulary;
  - local anisotropy (LN+linear also has Jacobian eff. rank ~67);
  - neighbour reshuffling alone (linear no-bias flips 25% of triplets, the same as the MLP).
- **How the MLP moves concepts:**
  - local reordering only: trustworthiness 0.985, so far-apart concepts never become neighbours (no tearing or folding);
  - it is not "one linear map per POS" (per-POS affine R² is only 0.71);
  - GELU on/off patterns differ on 47% of units between random concepts, so the map is piecewise linear on fine regions.
- Hypothesis (untested): control needs the soft tokens to use more than 128 directions of the LLM input space.
- Token fusion `token_last` (TokenFusionProjector, `FUSION_TYPE=token_last`; the prompt is exactly "Describe" + the word's tokens + ".", and only the word tokens are fused/gated): array 1541286, polysemy 1541287, per-POS 1541288, output `graphs/noroot_atte128_1b_toklast`.
- Token fusion `token_pos` (TokenFusionProjector, `FUSION_TYPE=token_pos`; the prompt is exactly "Describe" + the word's tokens + ".", and only the word tokens are fused/gated): array 1541289, polysemy 1541290, per-POS 1541291, output `graphs/noroot_atte128_1b_tokpos`.
- **Token fusion results (1B root-free, same split and test concepts; * = paired p<0.05 vs the 4-slot MLP):**

  | | MLP (4 slots) | token_last | token_pos |
  |---|---|---|---|
  | fused / kge_only / word_only | 0.712 / 0.694 / 0.593 | 0.716 / 0.691 / 0.534* | 0.695 / 0.688 / 0.535* |
  | conflict success (standard set) | 92% | 90% | 92% |
  | per-POS conflict pooled | 85% | 84% | **92%*** |
  | per-POS conflict, noun / adj / verb / adv | 88 / 87 / 76 / 88% | 92 / 74 / 78 / 86% | 95 / 95 / 82 / 94% |
  | conflict by tokens in the wrong word (1 / 2 / 3+) | 85 / 84 / 86% | 90 / 84 / 78% | 85 / 96 / 92% |
  | polysemy: kge_only right sense / sense_swap success | 72% / 86% | 71% / 83% | 69% / 83% |
  | mean gate / val CE | 0.77 / 2.504 | 0.98 / 2.524 | 0.83 / 2.642 |

  - token_pos vs token_last, per-POS conflict: 92% vs 84%, p=0.005.
  - word_only is now exactly the plain prompt "Describe <word>.", so the LLM answers in its own verbose style; that explains the lower cosine. It is a true text baseline.
  - token_last: the gate is ~1, so the last token is in practice replaced by the concept. Control drops as the word gets longer, because the earlier tokens stay raw.
  - token_pos: fusing every token in the value path gives the best control so far; multi-token words gain most.
- Token fusion `token_pos` + 5 prompt shots (`SHOTS=5`, same recipe): array 1541356, polysemy 1541357, per-POS 1541358, output `graphs/noroot_atte128_1b_tokpos_shots5`.
- Token fusion `token_last` + 5 prompt shots (`SHOTS=5`, same recipe): array 1541359, polysemy 1541360, per-POS 1541361, output `graphs/noroot_atte128_1b_toklast_shots5`.
- **Token fusion + 5 prompt shots, results** (shots on this split: type family, boot, tower mustard, lentinus, sackcloth and ashes; * = paired p<0.05 vs the 4-slot MLP without shots):

  | | MLP | MLP shots5 | tok last | tok last shots5 | tok pos | tok pos shots5 |
  |---|---|---|---|---|---|---|
  | fused / kge_only / word_only | .712/.694/.593 | .712/.695/.596 | .716/.691/.534* | .728*/.692/.660* | .695/.688/.535* | .705/.690/.660* |
  | conflict (standard) / per-POS pooled | 92/85% | 96/86% | 90/84% | 90/87% | 92/92%* | 87/89% |
  | per-POS conflict noun/adj/verb/adv | 88/87/76/88 | 97/85/86/75 | 92/74/78/86 | 97/85/78/84 | 95/95/82/94 | 97/90/71/94 |
  | polysemy kge_only sense / sense_swap | 72/86% | 70/87% | 71/83% | 70/84% | 69/83% | 69/83% |
  | gate / val CE / new-child hit | .77/2.504/.38 | .78/–/.62 | .98/2.524/.38 | .98/2.512/.44 | .83/2.642/.40 | .54/2.585/.36 |

  - Shots vs no shots (paired): fused tok last +0.012 (p=0.08), tok pos +0.010 (p=0.16); per-POS conflict tok last 84→87%, tok pos 92→89% (both p=0.29). No significant change.
  - word_only becomes the 5-shot word baseline (0.660 = lemma_only_fewshot). With shots, fused beats it: tok last +0.068 (p=7e-10, wins 70%), tok pos +0.046 (p=2e-4). relations+word 5-shot is 0.680.
  - tok pos with shots leans more on the word (gate 0.83→0.54) and loses verb control (82→71%).
- 8B token fusion `token_pos`, SHOTS=0 (same recipe as `noroot_atte128_8b`): array 1541445, polysemy 1541446, per-POS 1541447, output `graphs/noroot_atte128_8b_tokpos`.
- 8B token fusion `token_last`, SHOTS=0 (same recipe as `noroot_atte128_8b`): array 1541448, polysemy 1541449, per-POS 1541450, output `graphs/noroot_atte128_8b_toklast`.
- 8B token fusion `token_pos`, SHOTS=5 (same recipe as `noroot_atte128_8b`): array 1541451, polysemy 1541452, per-POS 1541453, output `graphs/noroot_atte128_8b_tokpos_shots5`.
- 8B token fusion `token_last`, SHOTS=5 (same recipe as `noroot_atte128_8b`): array 1541454, polysemy 1541455, per-POS 1541456, output `graphs/noroot_atte128_8b_toklast_shots5`.
- **8B token fusion results (2026-11-15; all runs full 6 epochs; * = paired p<0.05 vs the 4-slot 8B MLP `noroot_atte128_8b`):**

  | | MLP | MLP shots5 | tok last | tok last shots5 | tok pos | tok pos shots5 |
  |---|---|---|---|---|---|---|
  | fused / kge_only / word_only | .714/.704/.587 | .723/.704/.599 | .742*/.695/.564 | .743*/.697/.690* | .705/.697/.564 | .721/.695/.690* |
  | conflict (standard) / per-POS pooled | 92/92% | 90/85%* | 88/84%* | 82*/84%* | 70*/67%* | 82*/77%* |
  | per-POS conflict noun/adj/verb/adv | 95/95/82/94 | 97/85/69/86 | 94/85/78/76* | 92/87/73/80 | 77*/56*/65*/63* | 86/74*/73/71* |
  | polysemy kge_only sense / sense_swap | 71/84% | 70/84% | 70/84% | 69/82% | 71/75%* | 68/80% |
  | gate / val CE / new-child hit | .81/2.027/.48 | .79/–/.40 | .98/1.934/.38 | .97/1.899/.46 | .50/2.021/.30 | .51/1.975/.40 |

  - The 1B result does not transfer: on 8B token_pos has the worst control (67% vs 92%), with the gate at 0.50 (0.83 on 1B). The 4-slot MLP stays the best 8B model for control.
  - token_last gives the best 8B definitions (fused 0.742, +0.028, p<0.05) and the lowest val CE, but control is lower (84% vs 92%).
  - 8B text baselines on this set: word 5-shot 0.690, relations + word 5-shot 0.700.

## Steering on every converged rank-128 KGE (2026-11-15)
- `steering/sbatch_kge128_array.sh`, array 1541586 (edu-long, L40S, %1): final config (4-slot gated MLP, 6 epochs, ramp 0.5–0.85, no shots, 1B) on each of the 11 models in `kge_runs/pipelines/lexnoroot_full_r128` (order RotH RotE AttH AttE MurE RefH RefE ComplEx TransE CP RotatE). Each task: train, standard eval, polysemy eval, per-POS eval. Output `graphs/kge128_1b/<Model>`. No new-concept test (its scorer only covers AttE/AttH/RefE).
- **Results (array 1541586, all 11 completed; `graphs/kge128_1b/summary.csv`; script `scratchpad/analyze_kge128.py`; * = paired p<0.05 vs the old AttE run `noroot_atte128_1b`):**

  | KGE | MRR | fused | kge_only | conflict | per-POS conflict (n/adj/v/adv) | per-POS kge_only | poly sense | sense_swap | gate | val CE |
  |---|---|---|---|---|---|---|---|---|---|---|
  | old AttE (lexnoroot_r128) | – | .712 | .694 | 92% | 85% (88/87/76/88) | .697 | 72% | 86% | .77 | 2.504 |
  | RotH | .187 | .715 | .688 | 93% | 86% (91/87/78/88) | .699 | 68% | 84% | .80 | 2.508 |
  | RotE | .185 | .714 | .695 | 89% | 83% (94/77/76/80) | .699 | 68% | 88% | .86 | 2.526 |
  | AttH | .183 | .716 | .696 | 94% | 85% (89/82/82/86) | .694 | 69% | 87% | .80 | 2.487 |
  | AttE | .177 | .711 | .690 | 93% | 85% (89/87/78/84) | .696 | 69% | 88% | .84 | 2.529 |
  | MurE | .175 | .711 | .694 | 93% | 84% (95/79/73/84) | .702 | 69% | 86% | .79 | 2.508 |
  | RefH | .162 | .710 | .693 | 94% | 86% (86/85/80/94) | .696 | 68% | 84% | .79 | 2.504 |
  | RefE | .157 | .715 | .692 | 89% | 83% (89/85/71/84) | .688 | 69% | 84% | .85 | 2.526 |
  | ComplEx | .119 | .663* | .616* | 80%* | 65%* (74/54/61/67) | .622* | 57%* | 83% | .75 | 2.677 |
  | **TransE** | .101 | **.725*** | **.709** | 90% | **91%*** (94/87/84/96) | **.713*** | 67%* | 85% | .77 | 2.491 |
  | CP | .083 | .640* | .589* | 72%* | 60%* (62/49/59/65) | .596* | 55%* | 78%* | .80 | 2.746 |
  | RotatE | .077 | .660* | .596* | 65%* | 57%* (71/46/47/55) | .593* | 52%* | 80%* | .78 | 2.683 |

  - The seven distance-based models with MRR ≥ 0.157 are indistinguishable for steering (fused .710–.716, per-POS conflict 83–86%).
  - TransE (MRR 0.101) is the best for steering: fused +0.013, per-POS kge_only +0.016, per-POS conflict 91% vs 85% (all p<0.05); polysemy right sense is lower (67% vs 72%).
  - ComplEx, CP, RotatE (multiplicative / complex scoring) are clearly worse on everything.
  - Link-prediction MRR does not predict steering quality beyond separating those three (Spearman with per-POS conflict 0.48, n=11).
- **Geometry vs steering across the 11 KGEs** (`scratchpad/geom_vs_steer.py`, table `graphs/kge128_1b/geometry_vs_steering.csv`; Spearman, all 11 / the 8 good models only):
  - feature projection (held-out members on their category direction; TransE .935 … RotatE .674) vs per-POS conflict: 0.87 / 0.68; vs fused 0.78 / 0.48.
  - gloss-mapper hits@10 vs per-POS conflict 0.90 / 0.74; mapper cosine vs kge_only 0.85 / 0.62.
  - effective dimension vs kge_only −0.74 / −0.38 (TransE 30, good models 45–80, ComplEx/CP/RotatE 93–108); IS_A offset consistency 0.78 / 0.52 (TransE highest, 0.155).
  - MRR vs per-POS conflict 0.48 / −0.18: no signal within the good models.
  - Caveat: n=11 (8), one seed per model, and steering differences among the 8 are within noise except TransE.
- Steering on the RotE geometry-penalty runs (`geo_rote_r128`: RotE_all0.1, RotE_all1, RotE_orth1, RotE_proj1): array 1541724, same config, output `graphs/kge128_1b_geo/<run>`. Compare with `kge128_1b/RotE`.
- Also the lighter and negative-weight penalty runs (RotE_all0.01, all0.03, all-0.01, all-0.03, all-0.1, all-0.3): array 1541727, same output root.
- **Results, RotE geometry-penalty dose series (arrays 1541724 + 1541727; `graphs/kge128_1b_geo/summary.csv`; `scratchpad/analyze_geo.py`; * = paired p<0.05 vs plain RotE `kge128_1b/RotE`):**

  | run | MRR | featproj | map h@10 | fused | kge_only | conflict | per-POS kge_only | per-POS conflict | poly sense | sense_swap |
  |---|---|---|---|---|---|---|---|---|---|---|
  | all −0.3 | .038 | .644 | .013 | .682* | .584* | 56%* | .629* | 60%* | 58%* | 74%* |
  | all −0.1 | .056 | .603 | .016 | .672* | .591* | 66%* | .638* | 68%* | 60%* | 77%* |
  | all −0.03 | .090 | .585 | .022 | .680* | .630* | 70%* | .653* | 76%* | 60%* | 79%* |
  | all −0.01 | .125 | .591 | .033 | .699 | .665* | 85% | .678* | 80% | 61%* | 84% |
  | plain RotE | .185 | .879 | .059 | .714 | .695 | 89% | .699 | 83% | 68% | 88% |
  | all 0.01 | .172 | .941 | .077 | .712 | .692 | 94% | .703 | 85% | 70% | 87% |
  | all 0.03 | .164 | .948 | .074 | .713 | .696 | 93% | .705 | 83% | 70% | 86% |
  | all 0.1 | .152 | .950 | .068 | .705 | .687* | 92% | .701 | 87% | 72% | 85% |
  | all 1 | .096 | .949 | .037 | .705 | .682 | 87% | .673* | 79% | 69% | 84% |
  | orth 1 | .117 | .921 | .035 | .694* | .675* | 91% | .683* | 86% | 72% | 87% |
  | proj 1 | .123 | .954 | .054 | .719 | .698 | 91% | .683* | 84% | 70% | 87% |

  - Positive penalties raise featproj (.88→.94–.95) but do not significantly improve steering; small non-significant gains in control and polysemy at 0.01–0.1.
  - Negative penalties degrade steering monotonically, but MRR falls with them (confounded).
  - Matched-MRR pairs (good vs bad geometry): all 1 vs all −0.03 (MRR .096 / .090): per-POS kge_only .673 vs .653 (p=0.001), fused .705 vs .680 (p=0.01), poly sense 69% vs 60% (p=8e-4), per-POS conflict 79% vs 76% (ns). proj 1 vs all −0.01 (MRR .123 / .125): poly sense 70% vs 61% (p=3e-4), fused .719 vs .699 (p=0.055), per-POS conflict 84% vs 80% (p=0.11), per-POS kge_only .683 vs .678 (ns).
  - Reading: bad geometry hurts beyond what MRR explains, mainly sense selection and definitions; better-than-baseline geometry gives no measurable gain (RotE is already near the ceiling).
- **Plane fit z = a·featproj + b·MRR + c over the 21 KGE spaces (11 families + 10 RotE penalty runs; corr(featproj, MRR) = 0.64):**
  - per-POS control %: a=24.4 (p=0.13), b=118 (p=0.016), c=42.8; R² 0.59, leave-one-out R² 0.41; standardized 0.31 / 0.53. MRR alone R² 0.53.
  - kge_only definitions: a=0.136 (p=0.016), b=0.504 (p=0.003), c=0.485; R² 0.74, LOO 0.61; standardized 0.42 / 0.53.
  - polysemy right sense %: a=25.6 (p=0.005), b=44.8 (p=0.07), c=38.1; R² 0.67, LOO 0.55; standardized 0.56 / 0.34. featproj alone R² 0.60.
  - Largest residuals are always TransE (above the plane) and ComplEx / CP / RotatE (below): the plane misses the scoring-function effect. Interaction and saturating variants do not improve leave-one-out fit.

#### Plane fit without CP, ComplEx, RotatE (18 spaces; corr(geo, MRR) = 0.62)
| z | a (featproj) | b (MRR) | c | R² | adj | LOO R² | std geo / MRR | geo alone / MRR alone |
|---|---|---|---|---|---|---|---|---|
| per-POS control % | 25.6 (p=0.021) | 71.3 (p=0.030) | 50.2 | 0.68 | 0.64 | 0.41 | 0.48 / 0.44 | 0.56 / 0.55 |
| kge_only cosine | 0.150 (p=0.001) | 0.349 (p=0.006) | 0.500 | 0.82 | 0.80 | 0.66 | 0.57 / 0.44 | 0.70 / 0.63 |
| poly sense % | 26.5 (p<0.001) | 15.9 (p=0.105) | 42.5 | 0.91 | 0.90 | 0.87 | 0.84 / 0.17 | 0.89 / 0.48 |
- Left-out three all sit below this plane (control −14 to −18 pts, sense −9 to −11 pts): their deficit is not explained by their geometry + MRR.
- Largest in-fit residuals for control: TransE +9.7, RotE −0.3 −9.4.

### TransE and AttE geometry-penalty dose series (KGE `kge_runs/pipelines/geo_transe_atte_r128`, steering array 1541850, outputs `steering/outputs/graphs/kge128_1b_geo_ta/`)
Same 4-slot gated MLP config, 1B. * = p<0.05 vs the plain model of the same family. Per-family tables: `kge128_1b_geo_ta/summary_{TransE,AttE}.csv`; all 36 spaces: `kge128_1b_geo_ta/all_spaces.csv`. Script: scratchpad `analyze_geo_ta.py`.

| weight | TransE MRR / featproj | per-POS conflict | poly sense | AttE MRR / featproj | per-POS conflict | poly sense |
|---|---|---|---|---|---|---|
| −0.3 | .033 / .536 | 69%* | 59%* | .037 / .646 | 60%* | 58%* |
| −0.1 | .045 / .594 | 70%* | 57%* | (diverged, excluded) | | |
| −0.03 | .063 / .653 | 80%* | 59%* | .084 / .618 | 75%* | 63%* |
| −0.01 | .079 / .786 | 87% | 64% | .119 / .636 | 80% | 67% |
| plain | .101 / .935 | 91% | 67% | .177 / .899 | 85% | 69% |
| +0.01 | .096 / .954 | 88% | 67% | .162 / .925 | 89% | 69% |
| +0.03 | .095 / .956 | 89% | 68% | .153 / .939 | 83% | 70% |
| +0.1 | .088 / .953 | 84%* | 68% | .145 / .950 | 84% | 68% |
| +1 | .060 / .945 | 78%* | 65% | .094 / .948 | 77%* | 67% |
- Same pattern as RotE in both families: positive penalties lift featproj to ~0.95 with no steering gain (slight losses at +0.1/+1 as MRR drops); negative penalties hurt.
- AttE −0.1: projector training diverged (val CE 3.14 at step 1000 → 9.26 at step 2000, never recovered; gate 1.00, degenerate "to to to" output). KGE itself is normal (MRR 0.055, no NaN; context_vec norms up to 90). Excluded; rerun with another seed/lower LR if needed.

#### Plane fit over all 36 spaces (11 families + 10 RotE + 8 TransE + 7 AttE penalty runs); corr(geo, MRR) = 0.60
| z | a (featproj) | b (MRR) | R² | LOO | std geo / MRR | same, without CP/ComplEx/RotatE (33): R² / LOO |
|---|---|---|---|---|---|---|
| per-POS control % | 26.5 (p=0.011) | 75.0 (p=0.019) | 0.50 | 0.43 | 0.41 / 0.38 | 0.63 / 0.55 |
| kge_only cosine | 0.165 (p<0.001) | 0.340 (p=0.002) | 0.74 | 0.69 | 0.57 / 0.38 | 0.84 / 0.79 |
| poly sense % | 19.9 (p<0.001) | 42.0 (p=0.005) | 0.68 | 0.63 | 0.54 / 0.37 | 0.87 / 0.84 |
- With more points the geometry term is the larger standardized weight for all three measures. Largest misses still CP / RotatE / ComplEx (control −14 to −17), then TransE −0.01 (+11.5).

## RelGeoE (TuckER) trained on the full canonical graph — steering (2026-11-19)
KGE: data/KGEmodels/relgeo_canon_full_r128/RelGeoE_tucker (every edge seen, MRR 0.763 on seen edges, featproj 0.945).
Steering job 1542836 (same 4-slot gated config) -> outputs/graphs/kge128_1b_relgeo_full/RelGeoE_tucker. Gate 0.84.
fused 0.716, kge_only 0.700, POS-conflict control 90% (noun 97, verb 86, adj 87, adv 86), polysemy sense 67%.
Paired vs held-out plain models: control beats RotE 83% (p=0.007), not sig. vs RotH 86 / AttH 85 / AttE 85 / TransE 91; definitions and sense unchanged (all p>0.1).
Not on the plane: MRR is on seen edges. Fair baseline would be a plain model trained on the full graph (not run).

## RelGeoE with shell radius (relgeo_shell_*, --relgeo_hier_delta parent, affine rank 8) — steering (2026-11-21)
Jobs 1543130 (full graph, MRR 0.932 seen, featproj 0.926) and 1543131 (held-out, MRR 0.191, featproj 0.897); moved edu-long -> long while pending.
Outputs: outputs/graphs/kge128_1b_relgeo_shell_full/RelGeoE_shell, outputs/graphs/kge128_1b_relgeo_shell/RelGeoE_shell.
| | kge_only | fused | control | sense | gate |
| shell, held-out | 0.681 | 0.704 | 79% | 65% | 0.83 |
| shell, full | 0.694 | 0.707 | 91% | 65% | 0.86 |
| TuckER, full | 0.700 | 0.716 | 90% | 67% | 0.84 |
Held-out shell: control worse than RotH 86 (p=0.017), TransE 91 (p<0.001), TuckER-full (p<0.001); below the 36-space plane on all three (ctrl −7.8 pts, kge_only −0.021, sense −4.8; −1.0 to −1.5 residual SD) despite the best held-out MRR.
Full shell: control 91% = TuckER-full (p=0.83), beats RotE 83 (p=0.007), beats held-out shell (p<0.001). Per POS full 0.92/0.88/0.95/0.88 (n/v/a/r), held-out 0.82/0.76/0.79/0.78.
