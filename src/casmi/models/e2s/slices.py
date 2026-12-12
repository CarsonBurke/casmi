from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from casmi.models.e2s.isomers import COCONUT, LOTUS, ROOT, STORE, IsomerStore, _save_array

DECOYS, DECOY_PPM = 4, 10.0
NP_ROWS = 64
INDEX = ROOT / "data/tmp/e2s_20261109/slices"


def prefix(store: IsomerStore, groups: np.ndarray, cap: int) -> tuple[np.ndarray, np.ndarray]:
    groups = np.asarray(groups, np.int64)
    start, reps = store.group_off[groups], store.group_rep[groups].astype(np.int64)
    runs = []
    for s, r in zip(start.tolist(), reps.tolist(), strict=True):
        rows = np.arange(s, s + r)
        if store.blocked.size:
            taken, step = [], max(2 * cap, 64)
            for lo in range(0, r, step):
                part = rows[lo:lo + step]
                taken.append(part[~store.blocked[part]])
                if sum(map(len, taken)) >= cap:
                    break
            rows = np.concatenate(taken) if taken else rows[:0]
        runs.append(rows[:cap])
    return (np.concatenate(runs) if runs else np.zeros(0, np.int64),
            np.concatenate([[0], np.cumsum([len(r) for r in runs])]).astype(np.int64))


def decoy_groups(store: IsomerStore, groups: np.ndarray, n: int = DECOYS, ppm: float = DECOY_PPM) -> np.ndarray:
    groups = np.asarray(groups, np.int64)
    mass = store.group_mass[groups]
    lo = np.searchsorted(store.group_mass, mass * (1 - ppm * 1e-6), side="left")
    hi = np.searchsorted(store.group_mass, mass * (1 + ppm * 1e-6), side="left")
    out = np.full((len(groups), n), -1, np.int64)
    for i, (g, a, b) in enumerate(zip(groups.tolist(), lo.tolist(), hi.tolist(), strict=True)):
        others = np.arange(a, b)
        others = others[others != g]
        best = others[np.argsort(-store.group_rep[others].astype(np.int64), kind="stable")[:n]]
        out[i, :len(best)] = best
    return out


def np_members(store: IsomerStore, groups: np.ndarray, cap: int = NP_ROWS) -> tuple[np.ndarray, np.ndarray]:
    rows = np.flatnonzero(np.asarray(store.flags) & (COCONUT | LOTUS))
    if store.blocked.size:
        rows = rows[~store.blocked[rows]]
    of = store.group_of(rows)
    at = np.minimum(np.searchsorted(groups, of), len(groups) - 1)
    held = (groups[at] == of) & (rows < store.group_off[of] + store.group_rep[of])
    rows, at = rows[held], at[held]
    start = np.searchsorted(at, np.arange(len(groups) + 1))
    keep = np.arange(len(rows)) - start[at] < cap
    rows, at = rows[keep], at[keep]
    return rows, np.searchsorted(at, np.arange(len(groups) + 1)).astype(np.int64)


def anchor_groups(store: IsomerStore) -> np.ndarray:
    a = store.anchors
    return np.unique(a.group[a.group >= 0])


class SliceIndex:
    def __init__(self, path: Path = INDEX):
        self.manifest = json.loads((path / "index.json").read_text())
        self.groups = np.load(path / "groups.npy")
        self.np_off = np.load(path / "np_off.npy")
        self.np_rows = np.load(path / "np_rows.npy", mmap_mode="r")

    def check(self, store: IsomerStore) -> None:
        blocked = json.loads(store.exclusions.read_text())["blocked"]
        if self.manifest.get("blocked") != blocked:
            raise ValueError("the slice index was built under other masks than the store's; rebuild the index")

    def members(self, group: int) -> np.ndarray:
        i = int(np.searchsorted(self.groups, group))
        if i == len(self.groups) or self.groups[i] != group:
            return np.zeros(0, np.int64)
        return np.asarray(self.np_rows[self.np_off[i]:self.np_off[i + 1]])


def build_index(out: Path, splits: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    store = IsomerStore.open(STORE, splits)
    groups = anchor_groups(store)
    np_rows, np_off = np_members(store, groups)
    for name, a in {"groups": groups, "np_off": np_off, "np_rows": np_rows}.items():
        _save_array(out / f"{name}.npy", a)
    manifest = {"np_rows": NP_ROWS, "splits": str(splits), "blocked": json.loads(store.exclusions.read_text())["blocked"],
                "groups": len(groups), "np_members": len(np_rows)}
    (out / "index.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest), flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", type=Path, default=ROOT / "data/splits")
    parser.add_argument("--out", type=Path, default=INDEX)
    args = parser.parse_args(argv)
    build_index(args.out, args.splits)


if __name__ == "__main__":
    main()
