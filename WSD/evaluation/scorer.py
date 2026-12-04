"""Scores a predictions file against a gold standard with the official Java scorer, per subset (POS, seen/unseen, ...)."""

import os
import re
import subprocess

ALL_GOLD = "UKC.gold.key.txt"

# (subset, gold file in the gold dir, id prefixes it keeps, POS tags it keeps); None keeps everything
GOLD_SUBSETS = [
    ("ALL", ALL_GOLD, None, None),
    ("S2", ALL_GOLD, {"senseval2"}, None),
    ("S3", ALL_GOLD, {"senseval3"}, None),
    ("S13", ALL_GOLD, {"semeval2013"}, None),
    ("S15", ALL_GOLD, {"semeval2015"}, None),
    ("NOUN", ALL_GOLD, None, {"NOUN"}),
    ("VERB", ALL_GOLD, None, {"VERB"}),
    ("ADJ", ALL_GOLD, None, {"ADJ"}),
    ("ADV", ALL_GOLD, None, {"ADV"}),
    ("Seen Only", "UKC.in.test.gold.key.txt", None, None),
    ("Unseen Only", "UKC.out.test.gold.key.txt", None, None),
    ("Single Candidate Only", "UKC.single.test.gold.key.txt", None, None),
    ("Multiple Candidates Only", "UKC.multi.test.gold.key.txt", None, None),
    ("Multiple Candidates Seen Only", "UKC.multi.in.test.gold.key.txt", None, None),
    ("Multiple Candidates Unseen Only", "UKC.multi.out.test.gold.key.txt", None, None),
]

SUBSETS = [title for title, *_ in GOLD_SUBSETS]


def load_id_to_pos(tsv_file):
    """ID -> POS from a split TSV (id in column 0, pos in column 2, one header line); {} if the file is missing."""
    id_to_pos = {}
    if not os.path.exists(tsv_file):
        return id_to_pos
    with open(tsv_file, "r", encoding="utf-8", errors="ignore") as f:
        next(f, None)
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) > 2 and parts[2]:
                id_to_pos[parts[0]] = parts[2].upper()
    return id_to_pos


def compile_scorer_if_needed(scorer_java_path):
    """Directory of the compiled Scorer.class (compiled when missing or older than Scorer.java), or None."""
    scorer_java_path = os.path.abspath(scorer_java_path)
    if not os.path.exists(scorer_java_path):
        print(f"Warning: Scorer.java not found at {scorer_java_path}; skipping gold-standard report")
        return None

    scorer_dir = os.path.dirname(scorer_java_path)
    scorer_class = os.path.join(scorer_dir, "Scorer.class")
    # 1 s of slack: a checkout or copy writes both files at about the same time
    if os.path.exists(scorer_class) and os.path.getmtime(scorer_class) + 1 >= os.path.getmtime(scorer_java_path):
        return scorer_dir

    try:
        result = subprocess.run(["javac", scorer_java_path], capture_output=True, text=True, timeout=120)
    except (FileNotFoundError, subprocess.TimeoutExpired) as e:
        print(f"WARNING: cannot compile Scorer.java ({e!r}); no gold-standard scores in this run")
        return None
    if result.returncode != 0:
        print(f"Warning: Failed to compile Scorer.java: {result.stderr.strip()}")
        return None
    return scorer_dir


def _run_scorer(scorer_dir, gold_path, predictions_file, title):
    """(precision, recall, f1) from Scorer.java, or None with a warning: a failed subset is left out of the
    results, never reported as 0."""
    try:
        result = subprocess.run(
            ["java", "-cp", scorer_dir, "Scorer", gold_path, predictions_file],
            capture_output=True,
            text=True,
            timeout=120,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired) as e:
        print(f"WARNING: scorer failed on subset {title!r} ({e!r}); subset left out")
        return None
    p_match = re.search(r"P=\s*([\d.]+)%", result.stdout)
    r_match = re.search(r"R=\s*([\d.]+)%", result.stdout)
    f1_match = re.search(r"F1=\s*([\d.]+)%", result.stdout)
    if result.returncode != 0 or not (p_match and r_match and f1_match):
        print(f"WARNING: scorer produced no metrics on subset {title!r} (returncode {result.returncode}); subset left out\n"
              f"  stdout: {result.stdout.strip()[-500:]}\n  stderr: {result.stderr.strip()[-500:]}")
        return None
    return float(p_match.group(1)), float(r_match.group(1)), float(f1_match.group(1))


def _read_predicted_ids(predictions_file):
    with open(predictions_file, "r", encoding="utf-8") as f:
        return {parts[0] for parts in (line.split() for line in f) if parts}


def _filter_gold_lines(gold_path, id_prefixes, pos_tags, id_to_pos, predicted_ids, uk_id_to_concept_id,
                       concept_id_to_index):
    """(gold lines of the subset with UKC ids as concept ids, number of lines of the gold file). A line is kept
    when it is in the subset, was predicted, and has at least one gold concept in the table (the others could
    never be predicted). Gold concepts outside the table stay on the line: the scorer counts a prediction right
    when it is any of the line's senses, so they cannot lower the scores."""
    lines, total = [], 0
    with open(gold_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.split()
            if not parts:
                continue
            total += 1
            gid = parts[0]
            if id_prefixes is not None and gid.split(".", 1)[0] not in id_prefixes:
                continue
            if pos_tags is not None and id_to_pos.get(gid) not in pos_tags:
                continue
            if gid not in predicted_ids:
                continue
            gold_concepts = []
            for tok in parts[1:]:
                try:
                    concept_id = uk_id_to_concept_id.get(int(tok))
                except ValueError:
                    continue
                if concept_id is not None:
                    gold_concepts.append(int(concept_id))
            if any(gc in concept_id_to_index for gc in gold_concepts):
                lines.append(" ".join([gid] + [str(gc) for gc in gold_concepts]))
    return lines, total


def evaluate_with_gold_standard(
    predictions_file,
    gold_dir,
    scorer_dir,
    concept_id_to_index,
    uk_id_to_concept_id,
    tsv_file=None,
    split="split",
):
    """Evaluate predictions against SemEval gold subsets using Scorer.java. The filtered gold files go to
    <predictions dir>/filtered_gold/<split>/. Subsets the scorer fails on are missing from the result."""
    if scorer_dir is None or not os.path.isdir(gold_dir) or not os.path.exists(predictions_file):
        return {}

    id_to_pos = load_id_to_pos(tsv_file) if tsv_file else {}
    if not id_to_pos:
        # without the POS map a POS subset would be the whole gold, reported under a POS label
        print(f"WARNING: no POS map from {tsv_file}; POS subsets skipped")
    predicted_ids = _read_predicted_ids(predictions_file)
    filtered_dir = os.path.join(os.path.dirname(predictions_file), "filtered_gold", split)
    os.makedirs(filtered_dir, exist_ok=True)

    results = {}
    for title, gold_file, id_prefixes, pos_tags in GOLD_SUBSETS:
        gold_path = os.path.join(gold_dir, gold_file)
        if not os.path.exists(gold_path) or (pos_tags is not None and not id_to_pos):
            continue

        lines, total = _filter_gold_lines(gold_path, id_prefixes, pos_tags, id_to_pos, predicted_ids,
                                          uk_id_to_concept_id, concept_id_to_index)
        filtered_path = os.path.join(filtered_dir, gold_file)
        with open(filtered_path, "w", encoding="utf-8") as f:
            f.writelines(line + "\n" for line in lines)
        if not lines:
            # an empty subset of this split (e.g. S2 or ADJ on the SemEval-2007 eval split): nothing to score
            continue

        scored = _run_scorer(scorer_dir, filtered_path, predictions_file, title)
        if scored is None:
            continue
        precision, recall, f1 = scored
        results[title] = {
            "effective_size": len(lines),
            "coverage_gold_pct": len(lines) / total * 100.0 if total else 0.0,
            "coverage_predicted_pct": len(lines) / len(predicted_ids) * 100.0 if predicted_ids else 0.0,
            "gold_total": total,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
    return results
