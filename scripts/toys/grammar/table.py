"""Toy T-D: the NOTES/ABLATIONS table of list ranks, rendered from `rank.py`'s ranks.json files only.

    python table.py LISTS_DIR [LISTS_DIR ...]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

COLS = (("oracle_mrr", "oracle MRR"), ("oracle_top1", "top1"), ("oracle_at25", "@25"),
        ("oracle_median_rank", "median rank"), ("pipeline_mrr", "pipeline MRR"), ("all_targets_mrr", "all-targets MRR"))

if __name__ == "__main__":
    for lists in map(Path, sys.argv[1:]):
        r = json.loads((lists / "ranks.json").read_text())
        for name, c in r["cells"].items():
            print(f"\n{lists.name} / {name}: n {c['n']} of {c['n_targets']} (every score covers the truth), "
                  f"in_list {c['in_list']:.3f}, list median {c['list_median']:.0f}; covered {c['covered']}\n")
            print("| score | " + " | ".join(h for _, h in COLS) + " |")
            print("|---" * (len(COLS) + 1) + "|")
            for sc, label in r["labels"].items():
                if sc in c:
                    v = c[sc]
                    print(f"| {label} | " + " | ".join(f"{v[k]:.1f}" if k == "oracle_median_rank" else f"{v[k]:.3f}"
                                                        for k, _ in COLS) + " |")
