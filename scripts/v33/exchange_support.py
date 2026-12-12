"""Training-only coverage of the paired objective, with exact drawing controls."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from casmi.usage import Scope, process
from casmi.v33.exchange import ExchangePool
from scripts.v33.train_joint_v33 import load_joint_bags
from scripts.v33.verify_blind_split import ARM_A_SHA256, SPECTRA, TRAIN, _check_hash, _check_shards


class Support(ExchangePool):
    """Keep only the drawing information needed to audit the matched roster."""

    def __init__(self, spectra):
        super().__init__(spectra)
        self.slates = {}
        self.sources = 0

    def add(self, bag, meta):
        super().add(bag, meta)
        t = bag.target
        if t < 0:
            return
        if bag.owner_id in self.slates:
            raise ValueError("Duplicate training owner")
        self.sources += int(meta.get("scan_libraries") is not None)
        keys = tuple(meta["metric_keys"])
        formulas = meta["formulas"]
        if len(keys) != len(set(keys)):
            raise ValueError("Ambiguous metric key")
        self.slates[bag.owner_id] = (keys, formulas, bag.cand_mc_rows, t)

    def support(self, x, y):
        """Whether x's answer survives in y's actual original training list."""
        keys, formulas, rows, t = self.slates[x]
        other, other_formulas, other_rows, _ = self.slates[y]
        if keys[t] not in other:
            return False, False
        j = other.index(keys[t])
        return True, bool(other_formulas[j] == formulas[t] and other_rows[j] == rows[t])

    def report(self):
        epochs = []
        distinct = Counter()
        seen = set()
        matched_owners = set()
        for epoch in range(1, 6):
            tally = Counter()
            for pair in self.roster(2026 + epoch * 65537):
                x, y = pair.x.owner, pair.y.owner
                a, ga = self.support(x, y)
                b, gb = self.support(y, x)
                matched_owners.update((x, y))
                key = tuple(sorted((x, y)))
                for counts in [tally, distinct] if key not in seen else [tally]:
                    counts["pairs"] += 1
                    counts["mutual_key"] += int(a and b)
                    counts["mutual_drawing"] += int(ga and gb)
                    counts["one_drawing"] += int(ga != gb)
                seen.add(key)
            epochs.append(tally)
        return {
            "train_bags": self.n_bags,
            "positives": self.n_positives,
            "with_source_metadata": self.sources,
            "eligible_scans": self.n_known_ce,
            "eligible_owners": len({m.owner for cell in self.cells.values() for m in cell}),
            "matched_owners": len(matched_owners),
            "source_levels": len({k[1] for k in self.cells}),
            "epochs": epochs,
            "distinct": distinct,
        }


def measure():
    path = Path("data/tmp/v33_blind_20261211/manifest.json")
    _check_hash(path, ARM_A_SHA256)
    inputs = json.loads(path.read_bytes())["inputs_sha256"]
    files = sorted(TRAIN.glob("*.pt"))
    _check_shards(
        files, {Path(p).name: sha for p, sha in inputs.items() if Path(p).parent == TRAIN}, "training"
    )
    columns = {}
    for col in ("adduct_id", "ce", "charge", "domain_id", "kept", "lib_id"):
        path = SPECTRA / f"{col}.npy"
        _check_hash(path, inputs[str(path)])
        columns[col] = np.load(path, mmap_mode="r")
    pool = Support(SimpleNamespace(**columns))
    for p in files:
        load_joint_bags(p, exchange_pool=pool, audit_training_input=True)
    return pool.report()


if __name__ == "__main__":
    with Scope() as scope:
        report = measure()
    print(json.dumps(dict(report, usage=process(), scope=scope.report()), indent=2))
