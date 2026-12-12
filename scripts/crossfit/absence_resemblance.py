from __future__ import annotations

import json

import numpy as np
import polars as pl

from casmi.pipeline.crossfit import OUT, folds, lists, roster

SAMPLE = 1500
MAX_BAGS, MAX_ROWS = 128, 300_000


def strata(table: pl.DataFrame, rng: np.random.Generator) -> dict[str, tuple[np.ndarray, str]]:
    t = roster.judged(table).with_columns(roster.cell(roster.judged(table)))

    def pick(cells: list[str]) -> np.ndarray:
        bags = t.filter(pl.col("cell").is_in(cells))["bag"].to_numpy()
        return np.sort(rng.choice(bags, min(SAMPLE, len(bags)), replace=False))

    absent_np = pick(["absent|np|orbitrap", "absent|np|qtof"])
    present_np = pick(["present|np|orbitrap", "present|np|qtof"])
    return {
        "genuine|other|timstof": (pick(["absent|other|timstof"]), "genuine"),
        "genuine|np|orbitrap+qtof": (absent_np, "genuine"),
        "genuine|synth|orbitrap+qtof": (pick(["absent|synth|orbitrap", "absent|synth|qtof"]), "genuine"),
        "withheld|other|timstof": (pick(["present|other|timstof"]), "withheld"),
        "withheld|np|timstof": (pick(["present|np|timstof"]), "withheld"),
        "withheld|np|orbitrap+qtof": (present_np, "withheld"),
        "deleted|other|timstof": (pick(["present|other|timstof"]), "deleted"),
        "deleted|np|timstof": (pick(["present|np|timstof"]), "deleted"),
        "deleted|np|orbitrap+qtof": (present_np, "deleted"),
    }


def measure(source: lists.Lists, bags: np.ndarray, mode: str, skeleton: np.ndarray) -> dict:
    scans, mass = source.view(bags, None)
    n = source.cat.n
    size, nearest, mate = [], [], []
    for part in source.plan(bags, mass, MAX_BAGS, MAX_ROWS):
        b = source.batch(bags[part], scans[part], mass[part], np.full(len(part), mode == "withheld"))
        seen = b.seen()
        store = b.rows < n
        row_skel = np.zeros(len(b.rows), np.uint64)
        row_skel[store] = source.store_skel[b.rows[store]]
        ext = (b.rows >= n) & (b.rows < n + source.cat.x)
        row_skel[ext] = source.ext_skel[b.rows[ext] - n]
        truth = source.truth_row[b.bag]
        for i in range(len(b.bag)):
            at = np.flatnonzero(seen[i] & (b.rows != truth[i]))
            size.append(len(at))
            if not len(at):
                nearest.append(0.0)
                mate.append(False)
                continue
            both = np.bitwise_count(b.fp[at] & b.truth_fp[i]).sum(axis=1)
            either = np.bitwise_count(b.fp[at] | b.truth_fp[i]).sum(axis=1)
            nearest.append(float((both / np.maximum(either, 1)).max()))
            mate.append(bool((row_skel[at] == skeleton[source.mol_id[b.bag[i]]]).any()))
    nearest = np.array(nearest)
    return {"bags": len(bags), "rows_median": float(np.median(size)), "empty": int((np.array(size) == 0).sum()),
            "nearest_q25": float(np.quantile(nearest, .25)), "nearest_median": float(np.median(nearest)),
            "nearest_q75": float(np.quantile(nearest, .75)), "nearest_ge_085": float((nearest >= .85).mean()),
            "same_skeleton": float(np.mean(mate))}


if __name__ == "__main__":
    table = roster.load()
    source = lists.Lists(lists.instrument_ppm(table, np.arange(table.height)), table)
    skeleton = folds.relations()["skeleton"]
    out = {name: measure(source, bags, mode, skeleton) for name, (bags, mode) in strata(source.table, np.random.default_rng(0)).items()}
    (OUT / "absence_resemblance.json").write_text(json.dumps(out, indent=2) + "\n")
    for name, row in out.items():
        print(name, json.dumps(row))
