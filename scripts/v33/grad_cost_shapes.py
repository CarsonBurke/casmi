"""Estimate avoidable rematerialization on fold-1 training shapes, without prediction."""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from casmi.e2s.kpack import first_unique  # noqa: E402
from casmi.v33.grad_budget import GradBudget  # noqa: E402
from casmi.v33.instance_packing import plan_ragged_host_layout  # noqa: E402
from scripts.v33 import profile_live as p  # noqa: E402


def sizes(store, rows, ns, counts):
    mols, im = first_unique(np.repeat(rows, ns))
    na, nb, nu, nf = store.lookup(mols)
    layout = plan_ragged_host_layout(
        mols,
        im,
        np.arange(ns),
        np.tile(np.arange(ns), len(rows)),
        na,
        nb,
        nu,
        nf,
        counts,
        n_inst=len(im),
        edge_mult=24,
    )[0]
    return layout.chunks * layout.chunk_len, layout.pairs, layout.item_rows, int(nf.sum())


def coverage(shapes, widths, mib):
    """Cost saved in counts and rows on the registered foldA/s1 BF16 configuration."""
    retained = np.zeros(4, dtype=np.int64)
    total = np.zeros_like(retained)
    skipped = 0
    for (slots, pairs, _, _), k in zip(shapes, widths, strict=True):
        budget = GradBudget(mib << 20)
        c = budget.cascade(3, slots=slots, width=256, heads=8, ffn_mult=4, mixed=True, flex=True)
        e = budget.energies(k, pairs=pairs, width=256, items=64, mixed=True)
        retained += (c, e, c * slots, e * pairs)
        total += (3, k, 3 * slots, k * pairs)
        skipped += int(c == 0 and e == 0)
    return dict(
        mib=mib,
        heavy_unchanged=skipped,
        retained=retained.tolist(),
        total=total.tolist(),
        retained_fraction=(retained / total).tolist(),
    )


def main():
    path = p._shard(True)
    if p._sha256(path) != "2fd4528a5e63691895f5f9a9a0f03da2942d3059ed5187892a24f68ab734d02d":
        raise ValueError("unexpected training input")
    bags = p.load_joint_bags(path)
    spec = p.load_packed_spectra(p.DATA / "pretrain_25k/spectra")
    cache = p.live.get_mol_group_size_cache(
        p.Heavy3CutMolStore(p.mol_cache(p.SHARED / "data/cache"), persistent=True)
    )
    rng = np.random.default_rng(33)
    all_rows = [np.asarray(b.cand_mc_rows)[:128] for b in bags]
    rows_sha = hashlib.sha256(np.concatenate(all_rows).tobytes()).hexdigest()
    unique = cache.prewarm(np.concatenate(all_rows))
    widths, scans, candidates = [], [], []
    logs = {"full": [], "sample": [], "stress": []}
    for b, rows in zip(bags, all_rows, strict=True):
        ids = np.asarray(b.scan_ids)[:4]
        ns = len(ids)
        counts = spec.off[ids + 1] - spec.off[ids]
        ce = spec.ce[ids]
        n = (np.isfinite(ce) & (ce > 0)).sum(1)
        widths.append(int(np.where(n == 0, 4, np.minimum(n, 4)).max()))
        scans.append(ns)
        candidates.append(len(rows))
        _, _, _, nf = cache.lookup(rows)
        selections = dict(
            full=rows,
            sample=rows[np.sort(rng.permutation(len(rows))[:32])],
            stress=rows[np.sort(np.argsort(-nf, kind="stable")[:32])],
        )
        for mode, chosen in selections.items():
            logs[mode].append(sizes(cache, chosen, ns, counts))
    print(
        json.dumps(
            {
                "rows_sha256": rows_sha,
                "n": len(bags),
                "unique": unique,
                "candidate_counts": Counter(candidates),
                "scan_counts": Counter(scans),
                "energies": Counter(widths),
            }
        )
    )
    quantiles = [0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1]
    for mode, values in logs.items():
        npv = np.asarray(values)
        slots, pairs, _, nf = npv.T
        print(
            json.dumps(
                {
                    "mode": mode,
                    "axes": ["slots", "pairs", "formula_rows", "fragments"],
                    "quantiles": quantiles,
                    "counts": np.quantile(npv, quantiles, axis=0).tolist(),
                    "totals": npv.sum(0).tolist(),
                    "active_pair_energies": int((pairs * np.asarray(widths)).sum()),
                    "padded_slot_ratio": slots.sum() / nf.sum(),
                    "padded_pair_ratio": pairs.sum() / (nf * np.asarray(scans)).sum(),
                    "retention_axes": ["cascade_calls", "energy_calls", "cascade_slots", "energy_pairs"],
                    "policies": [coverage(values, widths, mib) for mib in (512, 1024, 2048)],
                }
            )
        )


if __name__ == "__main__":
    main()
