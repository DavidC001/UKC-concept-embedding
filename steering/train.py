from __future__ import annotations

import json

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from steering.config import SteeringConfig, cfg_asdict
from steering.distill import load_responses
from steering.data import PROMPTS, Collator, GlossDataset, build_neighbourhoods, encode_example, load_concept_table, pad_batch, pick_shots, split_concepts
from steering.model.steered_lm import SteeredLM, build_steered_lm, resolve_layer, save_projector
from steering.model.projector import TokenFusionProjector
from steering.targets import load_targets

try:
    import wandb

    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False


def step_losses(model: SteeredLM, batch: dict, cfg: SteeringConfig, targets: torch.Tensor | None) -> dict[str, torch.Tensor]:
    """CE per active mode, the auxiliary cosine loss on the residual head and the representation-matching loss."""
    emb = model.embed(batch["emb_idx"])
    losses: dict[str, torch.Tensor] = {}
    soft = None
    if model.fusion and "soft_token" in cfg.modes:
        kge_keep = word_keep = None
        if model.projector.training:  # modality dropout, exclusive: never both inputs dropped
            r = torch.rand(len(emb))
            kge_keep = r >= cfg.drop_kge_prob
            word_keep = (r < cfg.drop_kge_prob) | (r >= cfg.drop_kge_prob + cfg.drop_word_prob)
        token_fusion = isinstance(model.projector, TokenFusionProjector)
        if token_fusion and model.projector.training and model.projector.word_mix < 1:
            # the word's tokens are the slots, so a word that is present is visible whatever the gate: during the
            # ramp the word is present for a word_mix fraction of the examples (none during the KGE-only warmup)
            word_keep = word_keep & (torch.rand(len(emb)) < model.projector.word_mix)
        soft = model.soft(emb, batch["words"], kge_keep, word_keep)
        if token_fusion:  # one prompt slot per (fused) word token, or a single slot without the word
            n_soft = (soft.detach().abs().sum(-1) > 0).sum(1).tolist()
            encoded = [encode_example(model.tokenizer, "soft_token", None, g, n, cfg.max_gloss_tokens, cfg.prompt_style, cfg.shot_examples, word_slot=True)
                       for g, n in zip(batch["glosses"], n_soft)]
            batch = {**batch, "soft_token": pad_batch(encoded, model.tokenizer.pad_token_id, side="right")}
    use_rep = "teacher" in batch and "soft_token" in cfg.modes and cfg.rep_weight > 0
    for mode in cfg.modes:
        rep_layers = cfg.rep_layers if use_rep and mode == "soft_token" else None
        losses[f"ce_{mode}"], extra = model.ce_loss(batch[mode], mode, emb, rep_layers, cfg.rep_pool, soft=soft if mode == "soft_token" else None)
        if rep_layers is not None:
            losses.update(rep_losses(extra, model.teacher_states(batch["teacher"], rep_layers, cfg.rep_pool)))

    if "kd_student" in batch and cfg.kd_weight > 0:
        losses["kd"], losses["kd_top1"] = model.kd_loss(batch["kd_student"], batch["kd_teacher"], emb, soft)

    if targets is not None and "residual" in cfg.modes and cfg.aux_weight > 0:
        rows = batch["target_row"].to(model.device)
        has_target = rows >= 0
        if has_target.any():
            direction = model.projector.residual_direction(emb[has_target])
            target = targets[rows[has_target]].float()
            losses["aux_cos"] = (1 - F.cosine_similarity(direction, target, dim=-1)).mean()

    total = cfg.ce_weight * sum(v for k, v in losses.items() if k.startswith("ce_"))
    if "aux_cos" in losses:
        total = total + cfg.aux_weight * losses["aux_cos"]
    if "rep_mse" in losses:
        total = total + cfg.rep_weight * losses["rep_mse"]
    if "kd" in losses:
        total = total + cfg.kd_weight * losses["kd"]
    losses["total"] = total
    return losses


def word_mix_at(cfg: SteeringConfig, step: int, total_steps: int) -> float:
    """Weight of the word path in the gated fusion during training (1 = learned gates), from cfg.word_ramp."""
    if not cfg.word_ramp:
        return 1.0
    start, end = cfg.word_ramp
    frac = step / max(total_steps, 1)
    return float(min(max((frac - start) / max(end - start, 1e-9), 0.0), 1.0))


def rep_losses(student: torch.Tensor, teacher: torch.Tensor) -> dict[str, torch.Tensor]:
    """student/teacher: (B, L, d). rep_mse is the loss (squared error relative to the teacher norm, mean over layers);
    rep_cos and rep_acc (in-batch retrieval of the right teacher at the deepest matched layer) are diagnostics."""
    rel = ((student - teacher) ** 2).sum(-1) / (teacher**2).sum(-1).clamp(min=1e-6)
    out = {"rep_mse": rel.mean()}
    with torch.no_grad():
        out["rep_cos"] = F.cosine_similarity(student, teacher, dim=-1).mean()
        s, t = student[:, -1], teacher[:, -1]
        s, t = s - t.mean(0), t - t.mean(0)  # centre on the batch so the shared direction does not dominate
        sims = F.normalize(s, dim=-1) @ F.normalize(t, dim=-1).T
        out["rep_acc"] = (sims.argmax(1) == torch.arange(len(s), device=s.device)).float().mean()
    return out


@torch.no_grad()
def validate(model: SteeredLM, loader: DataLoader, cfg: SteeringConfig, targets: torch.Tensor | None) -> dict[str, float]:
    model.projector.eval()
    sums: dict[str, float] = {}
    n = 0
    for batch in loader:
        for k, v in step_losses(model, batch, cfg, targets).items():
            sums[k] = sums.get(k, 0.0) + float(v)
        n += 1
    model.projector.train()
    if n == 0:  # tiny --limit runs can leave the validation split empty: always keep the latest projector
        return {"val_total": float("-inf")}
    return {f"val_{k}": v / n for k, v in sums.items()}


def run_train(cfg: SteeringConfig) -> None:
    torch.manual_seed(cfg.random_seed)
    np.random.seed(cfg.random_seed)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    df, concept_emb = load_concept_table(cfg)
    splits = split_concepts(df, cfg)
    if cfg.prompt_shots > 0:  # same shots as the few-shot text baselines (evaluate.text_baselines), removed from training
        shots = pick_shots(splits["train"], build_neighbourhoods(cfg, set(splits["train"]["concept_id"])), cfg.prompt_shots, cfg.random_seed)
        question = PROMPTS[(cfg.prompt_style, "residual", True)]
        cfg.shot_examples = [[question.replace("{label}", l), g] for l, g in zip(shots["label"], shots["gloss"])]
        splits["train"] = splits["train"][~splits["train"]["concept_id"].isin(shots["concept_id"])].reset_index(drop=True)
        print(f"Prompt shots: {shots['label'].tolist()}")
    print({k: len(v) for k, v in splits.items()})

    # targets are needed to size the residual norm, so they are loaded before the model
    targets_np, target_rows = None, {}
    if "residual" in cfg.modes and cfg.aux_weight > 0:
        layer = resolve_layer(cfg)
        path = cfg.resolved_targets(layer)
        if not path.exists():
            raise FileNotFoundError(f"Missing targets {path}. Run --mode targets first, or pass --aux-weight 0.")
        data = load_targets(path)
        if int(data["layer"]) != layer:
            raise ValueError(f"Targets were computed at layer {int(data['layer'])}, injecting at {layer}")
        targets_np = data["vectors"]
        target_rows = {cid: i for i, cid in enumerate(data["concept_ids"].tolist())}
        print(f"Loaded {len(target_rows)} target vectors from {path}")

    residual_init_norm = float(np.median(np.linalg.norm(targets_np.astype(np.float32), axis=1))) if targets_np is not None else None
    model = build_steered_lm(cfg, concept_emb, residual_init_norm=residual_init_norm)
    if cfg.init_projector is not None:
        init = torch.load(cfg.init_projector, map_location="cpu")
        own = model.projector.state_dict()
        loaded = {k: v for k, v in init["projector"].items() if k in own and own[k].shape == v.shape}
        model.projector.load_state_dict(loaded, strict=False)
        print(f"Initialised {len(loaded)}/{len(own)} projector tensors from {cfg.init_projector}: {sorted(loaded)}")
    targets = torch.from_numpy(targets_np).to(cfg.device) if targets_np is not None else None
    print(f"Injecting at layer {model.layer}, modes={cfg.modes}, concept dim={concept_emb.shape[1]}, d_model={model.projector.d_model}")

    relations, responses = None, None
    if cfg.kd_weight > 0:
        if "soft_token" not in cfg.modes:
            raise ValueError("--kd-weight needs the soft-token head")
        responses = load_responses(cfg)
        print(f"Loaded {len(responses)} teacher answers from {cfg.resolved_kd_responses()}")
    if cfg.rep_weight > 0 or cfg.kd_weight > 0:
        relations = build_neighbourhoods(cfg, set(df["concept_id"]))
        example = splits["train"].iloc[0]
        print(f"Neighbourhoods for {len(relations)} concepts, e.g. {example['label']}: {relations.get(example['concept_id'], '')!r}")

    train_loader = DataLoader(
        GlossDataset(splits["train"], target_rows, relations, responses), batch_size=cfg.batch_size, shuffle=True,
        collate_fn=Collator(model.tokenizer, cfg, train=True), num_workers=2,
    )
    val_loader = DataLoader(
        GlossDataset(splits["val"], target_rows, relations, responses), batch_size=cfg.batch_size, shuffle=False,
        collate_fn=Collator(model.tokenizer, cfg, train=False),
    )

    optimizer = torch.optim.AdamW(model.projector.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    total_steps = cfg.epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=cfg.lr, total_steps=total_steps, pct_start=0.05)

    wandb_run = None
    if cfg.use_wandb:
        if not HAS_WANDB:
            print("Warning: use_wandb=True but wandb is not installed. Install with: pip install wandb")
        else:
            wandb_run = wandb.init(project=cfg.wandb_project, config=cfg_asdict(cfg))

    ckpt_path = cfg.resolved_checkpoint()
    with open(cfg.output_dir / f"config_{cfg.injection}.json", "w", encoding="utf-8") as f:
        json.dump(cfg_asdict(cfg), f, indent=4)

    best, bad_evals, step, history = float("inf"), 0, 0, []
    model.projector.train()
    for epoch in range(cfg.epochs):
        pbar = tqdm(train_loader, desc=f"epoch {epoch}")
        for batch in pbar:
            if hasattr(model.projector, "word_mix"):
                model.projector.word_mix = word_mix_at(cfg, step, total_steps)
            losses = step_losses(model, batch, cfg, targets)
            optimizer.zero_grad(set_to_none=True)
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.projector.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            step += 1

            if step % cfg.log_every == 0:
                logs = {k: float(v) for k, v in losses.items()}
                logs["residual_norm"] = float(model.projector.residual_log_norm.exp())
                logs["soft_norm"] = float(model.projector.soft_log_norm.exp())
                pbar.set_postfix({k: f"{v:.3f}" for k, v in logs.items()})
                if wandb_run is not None:
                    wandb_run.log(logs, step=step)

            if step % cfg.eval_every == 0 or step == total_steps:
                val = validate(model, val_loader, cfg, targets)
                val["step"] = step
                val["word_mix"] = word_mix_at(cfg, step, total_steps)
                history.append(val)
                print(f"\n[step {step}] " + " ".join(f"{k}={v:.4f}" for k, v in val.items()))
                if wandb_run is not None:
                    wandb_run.log(val, step=step)
                if val["word_mix"] < 1:  # still ramping the word in: losses are not comparable, keep training
                    continue
                if val["val_total"] < best:
                    best, bad_evals = val["val_total"], 0
                    save_projector(ckpt_path, model, cfg, extra={"step": step, "val": val})
                else:
                    bad_evals += 1
                    if bad_evals >= cfg.patience:
                        print(f"Early stopping at step {step}")
                        break
        else:
            continue
        break

    with open(cfg.output_dir / f"history_{cfg.injection}.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=4)
    if wandb_run is not None:
        wandb_run.finish()
    print(f"Best val_total={best:.4f}. Projector saved to {ckpt_path}")
