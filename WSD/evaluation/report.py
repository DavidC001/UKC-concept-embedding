"""Score tables (stdout), evaluation report files, metrics_summary.json and wandb dicts of a run."""

import json
import os
import statistics

from WSD.config import PipelineConfig
from WSD.evaluation.scorer import SUBSETS


def write_report_header(report_file: str, run_name: str, cfg: PipelineConfig, extra: dict) -> None:
    """Start an evaluation report with the run's settings, followed by the `extra` entries."""
    entries = {
        "Run": run_name,
        "Encoder": cfg.encoder.mode,
        "Concept table": cfg.concepts.table_source,
        "Structured logits": list(cfg.structured_logits.relations) if cfg.structured_logits.enabled else "off",
        "Stage 2 epochs": cfg.stage2.epochs,
        **extra,
    }
    with open(report_file, "w", encoding="utf-8") as f:
        f.writelines(f"{key}: {value}\n" for key, value in entries.items())
        f.write("\n")


_METRICS = ("effective_size", "coverage_gold_pct", "precision", "recall", "f1")


def scores_table_lines(title, scores):
    """Per-subset table of one run's scores; a subset the scorer skipped shows as "-"."""
    lines = [
        title,
        f"{'Subset':35} {'Gold':>8} {'Evaluated':>10} {'Coverage%':>10} {'P':>8} {'R':>8} {'F1':>8}",
        "-" * 95,
    ]
    for subset in SUBSETS:
        m = scores.get(subset)
        if not m:
            lines.append(f"{subset:35} {'-':>8}")
            continue
        lines.append(
            f"{subset:35} "
            f"{int(m.get('gold_total', 0)):>8} "
            f"{int(m.get('effective_size', 0)):>10} "
            f"{float(m.get('coverage_gold_pct', 0.0)):>10.1f} "
            f"{float(m.get('precision', 0.0)):>8.1f} "
            f"{float(m.get('recall', 0.0)):>8.1f} "
            f"{float(m.get('f1', 0.0)):>8.1f}"
        )
    return lines


def print_scores_table(title, scores):
    print("\n" + "\n".join(scores_table_lines(title, scores)))


def _mean_std(values):
    if not values:
        return 0.0, 0.0
    mean = statistics.mean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return mean, std


def aggregate_scores(scores_list):
    """Mean and std over the runs, per subset, of the runs that have the subset (n_runs of them): a subset the
    scorer failed on in one run is not averaged in as 0."""
    aggregated = {}
    for subset in SUBSETS:
        present = [scores[subset] for scores in scores_list if scores.get(subset)]
        if not present:
            continue
        entry = {"gold_total": int(present[0].get("gold_total", 0)), "n_runs": len(present)}
        for metric in _METRICS:
            entry[f"{metric}_mean"], entry[f"{metric}_std"] = _mean_std([float(m.get(metric, 0.0)) for m in present])
        aggregated[subset] = entry
    return aggregated


# the scored splits of a run record: the best model on eval and test, and on test with only one part of the head
SPLIT_KEYS = ("eval", "test", "test_kge_only", "test_extras_only")


def write_metrics_summary(output_dir: str, runs: list) -> str:
    """Write <output_dir>/metrics_summary.json, the file other scripts read a run's scores from: `runs` (one
    record per seed: seed, best_epoch and the per-subset scores of every SPLIT_KEYS entry it has) and, per split,
    their mean and std over the seeds."""
    summary = {key: aggregate_scores([r[key] for r in runs if r.get(key)]) for key in SPLIT_KEYS}
    summary = {key: value for key, value in summary.items() if value}
    path = os.path.join(output_dir, "metrics_summary.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({**summary, "runs": runs}, f, indent=2)
    return path


def _format_mean_std(mean, std, decimals=1):
    return f"{mean:.{decimals}f} +/- {std:.{decimals}f}"


def _aggregate_scores_table_lines(title, scores_list):
    aggregated = aggregate_scores(scores_list)
    lines = [title]
    if not aggregated:
        lines.append("No scores available.")
        return lines

    lines.append(
        f"{'Subset':35} {'Gold':>8} {'Evaluated':>18} {'Coverage%':>18} "
        f"{'P':>18} {'R':>18} {'F1':>18}"
    )
    lines.append("-" * 135)

    for subset in SUBSETS:
        m = aggregated.get(subset)
        if m is None:
            lines.append(f"{subset:35} {'-':>8}")
            continue
        cells = "".join(f" {_format_mean_std(m[f'{k}_mean'], m[f'{k}_std']):>18}" for k in _METRICS)
        runs = f"  (n={m['n_runs']})" if m["n_runs"] < len(scores_list) else ""
        lines.append(f"{subset:35} {m['gold_total']:>8}{cells}{runs}")

    return lines


def print_aggregate_scores_table(title, scores_list):
    print("\n" + "\n".join(_aggregate_scores_table_lines(title, scores_list)))


def append_aggregate_report(report_file, title, scores_list):
    with open(report_file, "a", encoding="utf-8") as f:
        f.write("\n".join(_aggregate_scores_table_lines(title, scores_list)) + "\n\n\n")


def append_evaluation_report(report_file, epoch, eval_scores, test_scores):
    with open(report_file, "a", encoding="utf-8") as f:
        f.write(f"Epoch {epoch}\n")
        f.write("=" * 95 + "\n")

        if eval_scores:
            for line in scores_table_lines("Eval Set Coverage & Scores", eval_scores):
                f.write(line + "\n")
        else:
            f.write("Eval Set Coverage & Scores\n")
            f.write("No eval scores available.\n")

        f.write("\n")

        if test_scores:
            for line in scores_table_lines("Test Set Coverage & Scores", test_scores):
                f.write(line + "\n")
        else:
            f.write("Test Set Coverage & Scores\n")
            f.write("No test scores available.\n")

        f.write("\n\n")


def scores_to_wandb_dict(prefix, scores):
    """Flatten per-subset scores into {prefix/metric/subset: value}, for ONE wandb.log call."""
    out = {}
    for category, metrics in (scores or {}).items():
        if not metrics:
            continue
        out[f"{prefix}/precision/{category}"] = float(metrics.get("precision", 0.0))
        out[f"{prefix}/recall/{category}"] = float(metrics.get("recall", 0.0))
        out[f"{prefix}/f1/{category}"] = float(metrics.get("f1", 0.0))
        out[f"{prefix}/coverage_gold_pct/{category}"] = float(metrics.get("coverage_gold_pct", 0.0))
    return out


def aggregate_scores_to_wandb_dict(prefix, scores_list):
    """Mean and std over seeds: {prefix/mean/metric/subset, prefix/std/metric/subset}."""
    out = {}
    for category, metrics in aggregate_scores(scores_list).items():
        for m in ("precision", "recall", "f1", "coverage_gold_pct"):
            out[f"{prefix}/mean/{m}/{category}"] = float(metrics.get(f"{m}_mean", 0.0))
            out[f"{prefix}/std/{m}/{category}"] = float(metrics.get(f"{m}_std", 0.0))
    return out
