"""Synthesize new concepts in AttH space from their UKC triples and inject them into the LLM.

A new entity x is placed by fitting its (tangent-space) AttH embedding to the triples it should satisfy,
with the trained KGE frozen: for every constraint (o, r, x) we minimise the squared hyperbolic distance
of both the triple and its reciprocal, d²(Q(e_o, r), x) + d²(Q(x, r⁻¹), e_o). With the single constraint
(P, has_hyponym, x) the optimum is the AttH query itself, i.e. "apply the has_hyponym transformation to P".

exp1 (new child):    x ⊂ P, for random parents P. Is the generated definition a kind of P?
exp2 (add part_of):  for held-out concepts c with a parent P and a whole W (W has_part c), fit x from
                     {P}, {W} and {P, W}. Does adding the part_of triple move the definition towards c?

Only nouns up to --max-depth is-a hops below `entity` are used (narrow concepts are hard for a 1B LM
whatever the injection), optionally further restricted to labels that are a single LLM token (--common-words).
Text baselines give the LLM the words instead of a vector, asking for a short dictionary definition:
  word_parent / word_child (exp1): the label of P / of a real child of P,
  text_new_child (exp1):           "a specific kind of {P}", the textual analogue of the fitted new child,
  word (exp2):                     the label of c itself (the oracle),
  text_isa+part (exp2):            "a kind of {P} that is part of a {W}".

--injection residual decodes every vector through the residual head (a steering vector added after layer L,
scaled by --alpha) instead of the soft tokens. It also adds raw_child (exp1) and raw_true (exp2): the cached
mean-diff steering vector of the real concept, read from its label and gloss, as a text-derived upper bound.

Generated definitions are scored by retrieving their nearest gloss among all UKC glosses
(Qwen3-Embedding-8B, cached by mapping/) and checking where that concept sits in the hierarchy.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from collections import defaultdict, deque
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from steering.config import SteeringConfig, project_root
from steering.data import load_concept_table, split_concepts
from steering.evaluate import generate
from steering.model.steered_lm import load_steered_lm

HYPONYM, HAS_PART = "20", "22"
NOUN_ROOT = "1"  # entity; verbs/adjectives/adverbs hang from flat artificial roots, so depth means nothing there
TEXT_PROMPT = "Give a one-sentence dictionary definition of {what}. Answer with the definition only."


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ukc_embedding/utils is a top-level "utils" package; load the two files directly to avoid name clashes
_hyp = _load_module("ukc_hyperbolic", project_root / "ukc_embedding/utils/hyperbolic.py")
_euc = _load_module("ukc_euclidean", project_root / "ukc_embedding/utils/euclidean.py")


class AttHScorer:
    """Frozen AttH model (float64) with queries for arbitrary head vectors."""

    def __init__(self, checkpoint: Path, relation_to_id: dict[str, int]) -> None:
        sd = torch.load(checkpoint, map_location="cpu")
        self.entity = sd["entity.weight"].double()
        self.rel = sd["rel.weight"].double()
        self.rel_diag = sd["rel_diag.weight"].double()
        self.context_vec = sd["context_vec.weight"].double() if "context_vec.weight" in sd else None
        self.c = sd["c"].double()
        self.bt = sd["bt.weight"].double().squeeze(-1)
        self.rank = self.entity.shape[1]
        self.n_rel = self.rel.shape[0] // 2  # second half are the reciprocal relations
        self.relation_to_id = relation_to_id
        self.gen = torch.Generator().manual_seed(0)

    def rid(self, relation: str, inverse: bool = False) -> int:
        return self.relation_to_id[relation] + (self.n_rel if inverse else 0)

    def query(self, head: torch.Tensor, rel: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Same as AttH.get_queries, for head tangent vectors (B, d) and a single relation id."""
        idx = torch.full((head.shape[0],), rel, dtype=torch.long)
        c = F.softplus(self.c[idx])
        rot_mat, ref_mat = torch.chunk(self.rel_diag[idx], 2, dim=1)
        rot_q = _euc.givens_rotations(rot_mat, head).view((-1, 1, self.rank))
        ref_q = _euc.givens_reflection(ref_mat, head).view((-1, 1, self.rank))
        cands = torch.cat([ref_q, rot_q], dim=1)
        context_vec = self.context_vec[idx].view((-1, 1, self.rank))
        att_weights = torch.softmax(torch.sum(context_vec * cands / np.sqrt(self.rank), dim=-1, keepdim=True), dim=1)
        lhs = _hyp.expmap0(torch.sum(att_weights * cands, dim=1), c)
        rel_t, _ = torch.chunk(self.rel[idx], 2, dim=1)
        return _hyp.project(_hyp.mobius_add(lhs, _hyp.expmap0(rel_t, c), c), c), c

    def sqdist(self, head: torch.Tensor, rel: int, tail: torch.Tensor) -> torch.Tensor:
        q, c = self.query(head, rel)
        return _hyp.hyp_distance_multi_c(q, tail, c).squeeze(-1) ** 2

    def tail_rank(self, head: torch.Tensor, rel: int, target_idx: int) -> int:
        """Rank (1 = best) of entity target_idx as tail of (head, rel, ?) among all entities, AttH scoring."""
        q, c = self.query(head, rel)
        scores = -_hyp.hyp_distance_multi_c(q, self.entity, c, eval_mode=True)[0] ** 2 + self.bt
        return int((scores > scores[target_idx]).sum()) + 1

    def nearest_rank(self, x: torch.Tensor, target_idx: int, relation: str = HYPONYM) -> int:
        """Rank of entity target_idx among all entities by hyperbolic distance to x (curvature of `relation`)."""
        c = F.softplus(self.c[[self.rid(relation)]])
        d = _hyp.hyp_distance_multi_c(_hyp.expmap0(x, c), self.entity, c, eval_mode=True)[0]
        return int((d < d[target_idx]).sum()) + 1

    def query_to_entity(self, head: torch.Tensor, rel: int) -> torch.Tensor:
        """The query of (head, rel, ?) written as an entity vector (tangent space at the origin)."""
        q, c = self.query(head, rel)
        return _hyp.logmap0(q, c).detach()

    def fit(self, constraints: list[tuple[str, int]], steps: int = 300, lr: float = 1e-2) -> torch.Tensor:
        """Tangent embedding of a new x satisfying (o, relation, x) for each (relation, o) in constraints."""
        rel0, o0 = constraints[0]
        x0 = self.query_to_entity(self.entity[o0 : o0 + 1], self.rid(rel0))
        # start slightly off the query: sqrt in hyp_distance_multi_c has an infinite gradient at distance 0
        x = (x0 + 1e-3 * x0.norm() * torch.randn(x0.shape, generator=self.gen, dtype=x0.dtype) / np.sqrt(self.rank)).requires_grad_(True)
        opt = torch.optim.Adam([x], lr=lr)
        best, best_x = float("inf"), x0
        for _ in range(steps):
            loss = 0.0
            for relation, o in constraints:
                e_o = self.entity[o : o + 1]
                loss = loss + self.sqdist(e_o, self.rid(relation), x).sum()
                loss = loss + self.sqdist(x, self.rid(relation, inverse=True), e_o).sum()
            if not torch.isfinite(loss):
                break
            if float(loss.detach()) < best:
                best, best_x = float(loss.detach()), x.detach().clone()
            opt.zero_grad()
            loss.backward()
            if not torch.isfinite(x.grad).all():
                break
            opt.step()
        return best_x[0]


class AttEScorer(AttHScorer):
    """Frozen AttE model (float64): the Euclidean counterpart of AttH, score -||Q(h, r) - t||² + b_t."""

    def __init__(self, checkpoint: Path, relation_to_id: dict[str, int]) -> None:
        sd = torch.load(checkpoint, map_location="cpu")
        self.entity = sd["entity.weight"].double()
        self.rel = sd["rel.weight"].double()
        self.ref = sd["ref.weight"].double() if "ref.weight" in sd else None
        self.rot = sd["rot.weight"].double() if "rot.weight" in sd else None
        self.context_vec = sd["context_vec.weight"].double() if "context_vec.weight" in sd else None
        self.rel_diag = sd["rel_diag.weight"].double() if "rel_diag.weight" in sd else None
        self.bt = sd["bt.weight"].double().squeeze(-1)
        self.rank = self.entity.shape[1]
        self.n_rel = self.rel.shape[0] // 2
        self.relation_to_id = relation_to_id
        self.gen = torch.Generator().manual_seed(0)

    def query(self, head: torch.Tensor, rel: int) -> tuple[torch.Tensor, None]:
        """Same as AttE.get_queries, for head vectors (B, d) and a single relation id."""
        idx = torch.full((head.shape[0],), rel, dtype=torch.long)
        ref_q = _euc.givens_reflection(self.ref[idx], head).view((-1, 1, self.rank))
        rot_q = _euc.givens_rotations(self.rot[idx], head).view((-1, 1, self.rank))
        cands = torch.cat([ref_q, rot_q], dim=1)
        context_vec = self.context_vec[idx].view((-1, 1, self.rank))
        att_weights = torch.softmax(torch.sum(context_vec * cands / np.sqrt(self.rank), dim=-1, keepdim=True), dim=1)
        return torch.sum(att_weights * cands, dim=1) + self.rel[idx], None

    def sqdist(self, head: torch.Tensor, rel: int, tail: torch.Tensor) -> torch.Tensor:
        q, _ = self.query(head, rel)
        return ((q - tail) ** 2).sum(-1)

    def tail_rank(self, head: torch.Tensor, rel: int, target_idx: int) -> int:
        q, _ = self.query(head, rel)
        scores = -((self.entity - q) ** 2).sum(-1) + self.bt
        return int((scores > scores[target_idx]).sum()) + 1

    def nearest_rank(self, x: torch.Tensor, target_idx: int, relation: str = HYPONYM) -> int:
        d = ((self.entity - x.view(1, -1)) ** 2).sum(-1)
        return int((d < d[target_idx]).sum()) + 1

    def query_to_entity(self, head: torch.Tensor, rel: int) -> torch.Tensor:
        return self.query(head, rel)[0].detach()


class RefHScorer(AttHScorer):
    """Frozen RefH: Givens reflection of the head, then hyperbolic translation (RefH.get_queries)."""

    def query(self, head: torch.Tensor, rel: int) -> tuple[torch.Tensor, torch.Tensor]:
        idx = torch.full((head.shape[0],), rel, dtype=torch.long)
        c = F.softplus(self.c[idx])
        lhs = _hyp.expmap0(_euc.givens_reflection(self.rel_diag[idx], head), c)
        rel_t, _ = torch.chunk(self.rel[idx], 2, dim=1)
        return _hyp.project(_hyp.mobius_add(lhs, _hyp.expmap0(rel_t, c), c), c), c


class RefEScorer(AttEScorer):
    """Frozen RefE: Givens reflection of the head plus a translation (RefE.get_queries)."""

    def query(self, head: torch.Tensor, rel: int) -> tuple[torch.Tensor, None]:
        idx = torch.full((head.shape[0],), rel, dtype=torch.long)
        return _euc.givens_reflection(self.rel_diag[idx], head) + self.rel[idx], None


def load_scorer(checkpoint: Path, relation_to_id: dict[str, int]) -> AttHScorer:
    """Pick the scorer from the checkpoint's parameters: curvatures -> hyperbolic, attention context -> Att*."""
    keys = torch.load(checkpoint, map_location="cpu").keys()
    if "c" in keys:
        return (AttHScorer if "context_vec.weight" in keys else RefHScorer)(checkpoint, relation_to_id)
    return (AttEScorer if "context_vec.weight" in keys else RefEScorer)(checkpoint, relation_to_id)


def load_hierarchy(relations_csv: Path) -> tuple[dict, dict, dict, nx.Graph]:
    rels = pd.read_csv(relations_csv, usecols=["relation_type", "src_con_id", "trg_con_id"]).astype(str)
    children, parents, wholes = defaultdict(list), defaultdict(list), defaultdict(list)
    graph = nx.Graph()
    for t, s, o in rels.itertuples(index=False):
        if t == HYPONYM:
            children[s].append(o)
            parents[o].append(s)
            graph.add_edge(s, o)
        elif t == HAS_PART:
            wholes[o].append(s)
    return children, parents, wholes, graph


def descendants(children: dict, root: str, limit: int = 10_000) -> set[str]:
    seen, todo = {root}, deque([root])
    while todo and len(seen) < limit:
        for ch in children.get(todo.popleft(), []):
            if ch not in seen:
                seen.add(ch)
                todo.append(ch)
    return seen


def noun_depths(children: dict, root: str = NOUN_ROOT) -> dict[str, int]:
    """Shortest is-a distance from the noun root."""
    depth, todo = {root: 0}, deque([root])
    while todo:
        x = todo.popleft()
        for ch in children.get(x, []):
            if ch not in depth:
                depth[ch] = depth[x] + 1
                todo.append(ch)
    return depth


@torch.no_grad()
def generate_text(model, prompts: list[str], batch_size: int, max_new_tokens: int) -> list[str]:
    """Greedy generation from plain user messages (no injection)."""
    tok = model.tokenizer
    tok.padding_side = "left"
    outputs = []
    for start in range(0, len(prompts), batch_size):
        texts = [
            tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True, tokenize=False)
            for q in prompts[start : start + batch_size]
        ]
        batch = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)
        outputs += model.generate(dict(batch), max_new_tokens=max_new_tokens)
    return outputs


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--checkpoint", type=Path, default=project_root / "steering/outputs/soft_token_atth_20261030/projector_soft_token.pt")
    p.add_argument("--kge-checkpoint", type=Path, default=project_root / "data/KGEmodels/legacy/RotE/model.pt")
    p.add_argument("--entity-to-id", type=Path, default=project_root / "data/KGEmodels/legacy/RotE/entity_to_id.pickle")
    p.add_argument("--relation-to-id", type=Path, default=project_root / "data/KGEmodels/legacy/RotE/relation_to_id.pickle")
    p.add_argument("--gloss-embeddings", type=Path, default=project_root / "data/map_emb/glosses/Qwen/Qwen3-Embedding-8B_norm.npz")
    p.add_argument("--encoder", default="Qwen/Qwen3-Embedding-8B")
    p.add_argument("--injection", choices=["soft_token", "residual"], default="soft_token")
    p.add_argument("--alpha", type=float, default=1.0, help="residual steering strength")
    p.add_argument("--targets-path", type=Path, default=None, help="cached steering targets for the raw_* conditions (residual only)")
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--fit-steps", type=int, default=300)
    p.add_argument("--max-subtree", type=int, default=1000, help="exp1 parents have 3..max_subtree descendants")
    p.add_argument("--max-depth", type=int, default=7, help="new child / target concept at most this many is-a hops below entity")
    p.add_argument("--min-parent-depth", type=int, default=3, help="skip near-root parents such as 'physical entity'")
    p.add_argument("--common-words", action="store_true", help="also require P (exp1) and c (exp2) labels to be one LLM token")
    p.add_argument("--output-dir", type=Path, default=project_root / "steering/outputs/new_concept_atth")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--concept-filter", type=Path, default=None, help="entity_to_id pickle; keep only concepts also in it (shared split)")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    cfg = SteeringConfig(
        concept_checkpoint=args.kge_checkpoint, entity_to_id=args.entity_to_id, checkpoint=args.checkpoint,
        injection=args.injection, device=args.device, random_seed=42, batch_size=32, concept_filter=args.concept_filter,
    )
    df, concept_emb = load_concept_table(cfg)
    test_ids = set(split_concepts(df, cfg)["test"]["concept_id"])
    by_id = df.set_index("concept_id")
    children, parents, wholes, graph = load_hierarchy(cfg.concept_relations_csv)
    kge = load_scorer(args.kge_checkpoint, pd.read_pickle(args.relation_to_id))
    model = load_steered_lm(cfg, concept_emb)
    depth = noun_depths(children)

    def common(cid: str) -> bool:
        if not args.common_words:
            return True
        label = by_id.loc[cid, "label"]
        return " " not in label and len(model.tokenizer(" " + label, add_special_tokens=False)["input_ids"]) == 1

    # sanity: the reimplemented AttH ranks real children of P well
    sample = [(pa, ch) for pa, chs in list(children.items())[:2000] for ch in chs[:1] if pa in by_id.index and ch in by_id.index][:200]
    ranks = [kge.tail_rank(kge.entity[[int(by_id.loc[pa, "emb_idx"])]], kge.rid(HYPONYM), int(by_id.loc[ch, "emb_idx"])) for pa, ch in sample]
    print(f"{type(kge).__name__} sanity on {len(ranks)} (P, has_hyponym, child) triples: MRR={np.mean(1 / np.array(ranks)):.3f} hits@10={np.mean(np.array(ranks) <= 10):.3f}")

    # ---- build all injected vectors -------------------------------------------------------------
    rows: list[dict] = []

    def emb_of(cid: str) -> torch.Tensor:
        return kge.entity[int(by_id.loc[cid, "emb_idx"])]

    def add_text(exp: str, condition: str, what: str, **info) -> None:
        rows.append({"exp": exp, "condition": condition, "vec": None, "prompt": TEXT_PROMPT.format(what=what), **info})

    raw_row: dict[str, int] = {}
    if args.injection == "residual" and args.targets_path is not None:
        targets = np.load(args.targets_path)
        raw_vectors = targets["vectors"]
        raw_row = {cid: i for i, cid in enumerate(targets["concept_ids"].astype(str))}
        print(f"Loaded {len(raw_row)} raw steering targets from {args.targets_path}")

    def add_raw(exp: str, condition: str, cid: str, **info) -> None:
        if cid in raw_row:
            rows.append({"exp": exp, "condition": condition, "vec": None, "prompt": None, "raw": raw_row[cid], **info})

    def add(exp: str, condition: str, vec: torch.Tensor, **info) -> None:
        x = vec.double()[None]
        rows.append({
            "exp": exp, "condition": condition, "vec": vec.float(), "prompt": None, "norm": float(vec.norm()),
            "kge_rank_parent": kge.tail_rank(x, kge.rid(HYPONYM, inverse=True), int(by_id.loc[info["parent"], "emb_idx"])) if info.get("parent") else np.nan,
            "kge_rank_whole": kge.tail_rank(x, kge.rid(HAS_PART, inverse=True), int(by_id.loc[info["whole"], "emb_idx"])) if info.get("whole") else np.nan,
            "kge_rank_target": kge.nearest_rank(x, int(by_id.loc[info["target"], "emb_idx"])) if info.get("target") else np.nan,
            **info,
        })

    # exp1: new child of a random parent
    candidates = [
        pa for pa, chs in sorted(children.items())
        if pa in by_id.index and args.min_parent_depth <= depth.get(pa, 99) <= args.max_depth - 1 and common(pa)
        and len([c for c in chs if c in by_id.index]) >= 1
        and 3 <= len(descendants(children, pa, args.max_subtree + 2)) - 1 <= args.max_subtree
    ]
    print(f"exp1: {len(candidates)} candidate parents (depth {args.min_parent_depth}..{args.max_depth - 1})")
    for pa in rng.choice(candidates, size=min(args.n, len(candidates)), replace=False):
        real_children = [c for c in children[pa] if c in by_id.index]
        child = str(rng.choice([c for c in real_children if common(c)] or real_children))
        info = {"parent": pa, "parent_label": by_id.loc[pa, "label"], "child": child, "child_label": by_id.loc[child, "label"]}
        add("new_child", "new_child", kge.fit([(HYPONYM, int(by_id.loc[pa, "emb_idx"]))], steps=args.fit_steps), **info)
        add("new_child", "parent", emb_of(pa), **info)
        add("new_child", "real_child", emb_of(child), **info)
        add("new_child", "random", emb_of(str(rng.choice(df["concept_id"].to_numpy()))), **info)
        add_raw("new_child", "raw_child", child, **info)
        add_text("new_child", "word_parent", f'"{info["parent_label"]}"', **info)
        add_text("new_child", "word_child", f'"{info["child_label"]}"', **info)
        add_text("new_child", "text_new_child", f'a specific kind of {info["parent_label"]} (name it first)', **info)

    # exp2: held-out concepts with both a parent and a whole
    pool = [
        c for c in test_ids
        if depth.get(c, 99) <= args.max_depth and common(c)
        and any(p_ in by_id.index for p_ in parents.get(c, [])) and any(w in by_id.index for w in wholes.get(c, []))
    ]
    print(f"exp2: {len(pool)} held-out concepts with a parent and a whole (depth <= {args.max_depth})")
    for c in rng.choice(sorted(pool), size=min(args.n, len(pool)), replace=False):
        pa = next(p_ for p_ in parents[c] if p_ in by_id.index)
        wh = next(w for w in wholes[c] if w in by_id.index)
        pi, wi = int(by_id.loc[pa, "emb_idx"]), int(by_id.loc[wh, "emb_idx"])
        info = {"target": c, "target_label": by_id.loc[c, "label"], "parent": pa, "parent_label": by_id.loc[pa, "label"],
                "whole": wh, "whole_label": by_id.loc[wh, "label"]}
        add("part_of", "isa", kge.fit([(HYPONYM, pi)], steps=args.fit_steps), **info)
        add("part_of", "part", kge.fit([(HAS_PART, wi)], steps=args.fit_steps), **info)
        add("part_of", "isa+part", kge.fit([(HYPONYM, pi), (HAS_PART, wi)], steps=args.fit_steps), **info)
        add("part_of", "true", emb_of(c), **info)
        add_raw("part_of", "raw_true", c, **info)
        add_text("part_of", "word", f'"{info["target_label"]}"', **info)
        add_text("part_of", "text_isa+part", f'a kind of {info["parent_label"]} that is part of a {info["whole_label"]} (name it first)', **info)

    # ---- inject and generate ---------------------------------------------------------------------
    res = pd.DataFrame(rows)
    if "raw" not in res:
        res["raw"] = np.nan
    injected = res["vec"].notna().to_numpy()
    raw = res["raw"].notna().to_numpy()
    text = ~injected & ~raw
    vecs = torch.stack(res.loc[injected, "vec"].tolist()).to(model.device)
    gens = np.empty(len(res), dtype=object)
    with torch.no_grad():
        if args.injection == "soft_token":
            gens[injected] = generate(model, cfg, "soft_token", [None] * int(injected.sum()), soft=model.projector.soft_tokens(vecs))
        else:
            steer = model.projector.residual(vecs)
            gens[injected] = generate(model, cfg, "residual", [None] * int(injected.sum()), residual=steer, alpha=args.alpha)
            res.loc[injected, "steer_norm"] = steer.float().norm(dim=-1).cpu().numpy()
    if raw.any():
        steer = torch.from_numpy(raw_vectors[res.loc[raw, "raw"].astype(int).to_numpy()].astype(np.float32)).to(model.device)
        gens[raw] = generate(model, cfg, "residual", [None] * int(raw.sum()), residual=steer, alpha=args.alpha)
        res.loc[raw, "steer_norm"] = steer.norm(dim=-1).cpu().numpy()
    gens[text] = generate_text(model, res.loc[text, "prompt"].tolist(), cfg.batch_size, cfg.max_new_tokens)
    res = res.drop(columns=["vec", "raw"])
    res["generation"] = gens
    del model
    torch.cuda.empty_cache()

    # ---- score: nearest UKC gloss of each generation ---------------------------------------------
    from mapping.model.gloss_encoder import encode_glosses

    bank = np.load(args.gloss_embeddings)
    bank_ids, bank_emb = bank["concept_ids"].astype(str), bank["embeddings"].astype(np.float32)
    bank_row = {cid: i for i, cid in enumerate(bank_ids)}
    g = encode_glosses(res["generation"].tolist(), args.encoder, batch_size=64, device=args.device)
    g = g / np.linalg.norm(g, axis=1, keepdims=True).clip(1e-8)
    sims = g @ bank_emb.T

    def cos_to(i: int, cid) -> float:
        return float(sims[i, bank_row[cid]]) if isinstance(cid, str) and cid in bank_row else np.nan

    def rank_of(i: int, cid) -> float:
        return float((sims[i] > sims[i, bank_row[cid]]).sum() + 1) if isinstance(cid, str) and cid in bank_row else np.nan

    top1 = bank_ids[sims.argmax(1)]
    res["nearest_concept"] = top1
    res["nearest_label"] = [by_id.loc[c, "label"] if c in by_id.index else "" for c in top1]
    subtree = {pa: descendants(children, pa) for pa in res["parent"].unique()}
    res["subtree_hit"] = [t in subtree[pa] for t, pa in zip(top1, res["parent"])]
    hops = []
    for t, pa in zip(top1, res["parent"]):
        try:
            hops.append(nx.shortest_path_length(graph, t, pa))
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            hops.append(np.nan)
    res["hops_to_parent"] = hops
    res["cos_parent"] = [cos_to(i, c) for i, c in enumerate(res["parent"])]
    if "target" in res:
        res["cos_target"] = [cos_to(i, c) for i, c in enumerate(res["target"])]
        res["rank_target"] = [rank_of(i, c) for i, c in enumerate(res["target"])]
        res["cos_whole"] = [cos_to(i, c) for i, c in enumerate(res["whole"])]
        res["mentions_whole"] = [isinstance(w, str) and w.lower() in gen.lower() for w, gen in zip(res["whole_label"], res["generation"])]

    res.to_csv(args.output_dir / "results.csv", index=False)
    summary = {}
    for exp, cols in (
        ("new_child", ["subtree_hit", "hops_to_parent", "cos_parent", "kge_rank_parent", "norm"]),
        ("part_of", ["kge_rank_target", "cos_target", "rank_target", "cos_whole", "mentions_whole", "subtree_hit", "cos_parent", "kge_rank_parent", "kge_rank_whole", "norm"]),
    ):
        part = res[res["exp"] == exp]
        if part.empty:
            continue
        median_cols = [c for c in cols if c.startswith(("rank", "kge_rank", "hops"))]
        agg = pd.concat([
            part[["condition"] + median_cols].groupby("condition").median(),
            part[["condition"] + [c for c in cols if c not in median_cols]].astype({c: float for c in cols if c not in median_cols}).groupby("condition").mean(),
        ], axis=1)[cols]
        print(f"\n== {exp} (n={part['parent'].nunique()} cases; ranks/hops are medians, rest means)\n{agg.round(3).to_string()}")
        summary[exp] = json.loads(agg.reset_index().to_json(orient="records"))
    for exp, key in (("new_child", "parent"), ("part_of", "target")):
        part = res[res["exp"] == exp]
        for case in part[key].unique()[:10]:
            g = part[part[key] == case]
            head = g.iloc[0]
            title = f"P={head['parent_label']}" + (f"  child={head['child_label']}" if exp == "new_child" else f"  c={head['target_label']}  W={head['whole_label']}")
            print(f"\n[{exp}] {title}")
            for _, r in g.iterrows():
                print(f"  {r['condition']:>14s} -> {r['nearest_label']:<22.22s} | {str(r['generation'])[:120]}")
    with open(args.output_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)
    print(f"\nSaved {args.output_dir / 'results.csv'}")


if __name__ == "__main__":
    main()
