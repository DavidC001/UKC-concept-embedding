"""Candidate senses for the training split, whose TSV lists only the gold sense.

lemma + pos -> WordNet 3.0 synsets (nltk) -> UKC uk_id (data/sources/wn_map) -> concept id. The gold concept
is always included. Needs nltk's WordNet 3.0 corpus.
"""
import ast
import csv
from pathlib import Path

from . import wn_map

POS = {"NOUN": "n", "VERB": "v", "ADJ": "a", "ADV": "r"}
csv.field_size_limit(10 ** 9)


def _rows(split: Path):
    with open(split, newline="") as f:
        yield from csv.DictReader(f, delimiter="\t")


class CandidateLookup:
    def __init__(self, concepts_csv: Path):
        from nltk.corpus import wordnet as wn
        self.wn = wn
        self.wn30_to_uk, _ = wn_map.load()
        self.uk_to_cid = {}
        with open(concepts_csv, newline="") as f:
            for row in csv.DictReader(f):
                if row["uk_id"]:
                    self.uk_to_cid[row["uk_id"]] = int(row["id"])
        self.cache = {}

    def __call__(self, lemma: str, pos: str) -> set:
        key = (lemma, pos)
        if key not in self.cache:
            out = set()
            for s in self.wn.synsets(lemma.replace(" ", "_"), pos=POS[pos]):
                p = "a" if s.pos() == "s" else s.pos()
                uk = self.wn30_to_uk.get(f"wn:{s.offset():08d}{p}")
                if uk in self.uk_to_cid:
                    out.add(self.uk_to_cid[uk])
            self.cache[key] = out
        return self.cache[key]


def check_against(lookup: CandidateLookup, split: Path) -> str:
    """Agreement with a split that ships real candidate lists (eval/test)."""
    same = sup = n = 0
    for r in _rows(split):
        ref = set(ast.literal_eval(r["candidates_id"]))
        got = lookup(r["lemma"], r["pos"])
        n += 1
        same += ref == got
        sup += ref <= got
    return f"check on {split}: identical {same}/{n}, reference contained {sup}/{n}"


def train_candidates(lookup: CandidateLookup, split: Path) -> list:
    """One sorted list of concept ids per row of the split, in row order."""
    out, sizes, gold_missing = [], 0, 0
    for r in _rows(split):
        c = set(lookup(r["lemma"], r["pos"]))
        gold = int(r["answer_id"])
        gold_missing += gold not in c
        c.add(gold)
        out.append(sorted(c))
        sizes += len(c)
    print(f"{len(out)} instances, mean candidates {sizes / len(out):.2f}, gold not in WordNet list {gold_missing}")
    return out
