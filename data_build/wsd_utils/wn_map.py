"""WordNet 3.0 offset <-> UKC uk_id, through data/sources/wn_map (WN3.0 -> WN2.1 -> UKC).

EWISER offsets look like 'wn:00001740n' (pos in n, v, a, r; satellites are written as 'a').
"""
import csv
from collections import defaultdict

from .paths import WN_MAP as MAP

POS_FILES = {"n": "noun", "v": "verb", "a": "adj", "r": "adv"}


def load():
    """Returns (wn30 -> uk_id of the highest-weight mapped target, uk_id -> set of wn30 offsets)."""
    wn21_to_uk = {}
    with open(MAP / "ukc10-wn21" / "sweb_conid_wn_synid_mapping.csv", newline="") as f:
        r = csv.reader(f)
        next(r)
        for row in r:
            if len(row) >= 3 and row[0] and row[1]:
                wn21_to_uk[(row[2].strip(), row[1].strip().zfill(8))] = row[0].strip()
    wn30_to_uk, uk_to_wn30 = {}, defaultdict(set)
    for p, name in POS_FILES.items():
        with open(MAP / "wn30-21" / f"wn30-21.{name}") as f:
            next(f)
            for line in f:
                t = line.split()
                if len(t) < 3:
                    continue
                targets = sorted(((float(t[i + 1]), t[i]) for i in range(1, len(t) - 1, 2)), reverse=True)
                hits = [wn21_to_uk[(p, o)] for _, o in targets if (p, o) in wn21_to_uk]
                key = f"wn:{t[0]}{p}"
                if hits:
                    wn30_to_uk[key] = hits[0]
                for uk in hits:
                    uk_to_wn30[uk].add(key)
    return wn30_to_uk, uk_to_wn30
