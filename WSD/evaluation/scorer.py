"""Scores a predictions file against a gold standard with the official Java scorer, per subset (POS, seen/unseen, ...)."""

import os
import re
import subprocess

SUBSETS = [
    "ALL",
    "S2",
    "S3",
    "S13",
    "S15",
    "NOUN",
    "VERB",
    "ADJ",
    "ADV",
    "Seen Only",
    "Unseen Only",
    "Single Candidate Only",
    "Multiple Candidates Only",
    "Multiple Candidates Seen Only",
    "Multiple Candidates Unseen Only",
]


def load_id_to_pos(tsv_file):
    """Load ID -> POS mapping from a TSV file (id in column 0, pos in column 2)."""
    id_to_pos = {}
    if not os.path.exists(tsv_file):
        return id_to_pos
    
    try:
        with open(tsv_file, "r", encoding="utf-8", errors="ignore") as f:
            header = f.readline().strip()  # skip header
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) > 2:
                    sample_id = parts[0]
                    pos = parts[2]
                    if pos:
                        id_to_pos[sample_id] = pos.upper()
    except Exception as e:
        print(f"Warning: Failed to load POS mapping from {tsv_file}: {e}")
    
    return id_to_pos


def compile_scorer_if_needed(scorer_java_path):
    scorer_java_path = os.path.abspath(scorer_java_path)
    if not os.path.exists(scorer_java_path):
        print(f"Warning: Scorer.java not found at {scorer_java_path}; skipping gold-standard report")
        return None

    scorer_dir = os.path.dirname(scorer_java_path)
    scorer_class = os.path.join(scorer_dir, "Scorer.class")
    if os.path.exists(scorer_class):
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
    id_to_pos = load_id_to_pos(tsv_file) if tsv_file else {}
    warned_pos = False
    
    gold_standards = [
        {"title": "ALL", "gold_file": "UKC.gold.key.txt", "id_prefixes": None, "pos_tags": None},
        {"title": "S2", "gold_file": "UKC.gold.key.txt", "id_prefixes": {"senseval2"}, "pos_tags": None},
        {"title": "S3", "gold_file": "UKC.gold.key.txt", "id_prefixes": {"senseval3"}, "pos_tags": None},
        {"title": "S13", "gold_file": "UKC.gold.key.txt", "id_prefixes": {"semeval2013"}, "pos_tags": None},
        {"title": "S15", "gold_file": "UKC.gold.key.txt", "id_prefixes": {"semeval2015"}, "pos_tags": None},
        {"title": "NOUN", "gold_file": "UKC.gold.key.txt", "id_prefixes": None, "pos_tags": {"NOUN"}},
        {"title": "VERB", "gold_file": "UKC.gold.key.txt", "id_prefixes": None, "pos_tags": {"VERB"}},
        {"title": "ADJ", "gold_file": "UKC.gold.key.txt", "id_prefixes": None, "pos_tags": {"ADJ"}},
        {"title": "ADV", "gold_file": "UKC.gold.key.txt", "id_prefixes": None, "pos_tags": {"ADV"}},
        {"title": "Seen Only", "gold_file": "UKC.in.test.gold.key.txt", "id_prefixes": None, "pos_tags": None},
        {"title": "Unseen Only", "gold_file": "UKC.out.test.gold.key.txt", "id_prefixes": None, "pos_tags": None},
        {"title": "Single Candidate Only", "gold_file": "UKC.single.test.gold.key.txt", "id_prefixes": None, "pos_tags": None},
        {"title": "Multiple Candidates Only", "gold_file": "UKC.multi.test.gold.key.txt", "id_prefixes": None, "pos_tags": None},
        {"title": "Multiple Candidates Seen Only", "gold_file": "UKC.multi.in.test.gold.key.txt", "id_prefixes": None, "pos_tags": None},
        {"title": "Multiple Candidates Unseen Only", "gold_file": "UKC.multi.out.test.gold.key.txt", "id_prefixes": None, "pos_tags": None},
    ]

    if scorer_dir is None or not os.path.isdir(gold_dir) or not os.path.exists(predictions_file):
        return {}

    predicted_ids = set()
    with open(predictions_file, "r", encoding="utf-8") as pf:
        for line in pf:
            parts = line.strip().replace("\r", "").split()
            if parts:
                predicted_ids.add(parts[0])

    filtered_dir = os.path.join(os.path.dirname(predictions_file), "filtered_gold", split)
    os.makedirs(filtered_dir, exist_ok=True)

    results = {}
    for spec in gold_standards:
        title = spec["title"]
        gold_file = spec["gold_file"]
        id_prefixes = spec["id_prefixes"]
        pos_tags = spec["pos_tags"]

        gold_path = os.path.join(gold_dir, gold_file)
        if not os.path.exists(gold_path):
            continue
        if pos_tags is not None and not id_to_pos:
            # without the POS map the subset would be the whole gold, reported under a POS label
            if not warned_pos:
                print(f"WARNING: no POS map from {tsv_file}; POS subsets skipped")
                warned_pos = True
            continue

        filtered_lines = []
        total_gold_lines = 0

        with open(gold_path, "r", encoding="utf-8", errors="ignore") as gf:
            for line in gf:
                line = line.strip().replace("\r", "")
                if not line:
                    continue
                total_gold_lines += 1
                parts = line.split()
                gid = parts[0]

                if id_prefixes is not None:
                    gid_prefix = gid.split(".", 1)[0]
                    if gid_prefix not in id_prefixes:
                        continue

                if pos_tags is not None:
                    gid_pos = id_to_pos.get(gid)
                    if gid_pos not in pos_tags:
                        continue

                gold_concepts = []
                for tok in parts[1:]:
                    try:
                        uk_id = int(tok)
                        concept_id = uk_id_to_concept_id.get(uk_id)
                        if concept_id is not None:
                            gold_concepts.append(int(concept_id))
                    except Exception:
                        pass

                if gid not in predicted_ids:
                    continue
                if not any(gc in concept_id_to_index for gc in gold_concepts):
                    continue

                converted_line = " ".join([gid] + [str(gc) for gc in gold_concepts])
                filtered_lines.append(converted_line)

        filtered_path = os.path.join(filtered_dir, gold_file)
        with open(filtered_path, "w", encoding="utf-8") as outf:
            for row in filtered_lines:
                outf.write(row + "\n")

        effective_size = len(filtered_lines)
        coverage_gold = (effective_size / total_gold_lines * 100.0) if total_gold_lines > 0 else 0.0
        coverage_pred = (effective_size / len(predicted_ids) * 100.0) if len(predicted_ids) > 0 else 0.0

        metrics = {
            "effective_size": effective_size,
            "coverage_gold_pct": coverage_gold,
            "coverage_predicted_pct": coverage_pred,
            "gold_total": total_gold_lines,
        }
        if not filtered_lines:
            # an empty subset of this split (e.g. S2 or ADJ on the SemEval-2007 eval split): nothing to score
            continue
        scored = _run_scorer(scorer_dir, filtered_path, predictions_file, title)
        if scored is None:
            continue
        metrics["precision"], metrics["recall"], metrics["f1"] = scored
        results[title] = metrics

    return results
