"""How much the drawn tautomer matters to the fragment model, for `docs/history/fragment-kinetics-trainer-2026-11-12.md`
(tautomer decision): is reading every row as drawn (no per-row canonicalisation) safe?

    python scripts/e2s/tautomer_check.py --out data/tmp/e2s_20261109/tautomer

Samples E3's training truths (database structures with spectra) and E3's pool rows by source (nearest database,
one-edit generated, NP, uniform) plus reach v4 rows (`parts_wcl/sealed/rows.parquet`).
  M1 (CPU)  per source: the share whose drawn, stereo-free SMILES differs from its canonical tautomer
            (`casmi.chem._TAUTOMER`, the metric's), and the cost of canonicalising, ms per row. A source that is
            drawn non-canonically much more often than the truths are carries a drawing cue.
  M2 (GPU)  for truths whose drawn form is not canonical: fwd-v2's per-spectrum log-likelihood of the drawn
            and of the canonical form against the truth's own spectra (|delta|), next to the truth's margin
            over its best of 12 nearest database rivals (as drawn), and how often swapping the truth's form
            changes whether it beats that rival.
Writes `tautomer.json`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from rdkit import Chem, RDLogger

from casmi.chem import _TAUTOMER
from casmi.forward.score import load_model, score_items
from casmi.molstore import MolStore, build_store
from casmi.spectra import SpectrumStore

RDLogger.DisableLog("rdApp.*")
E3 = Path("data/tmp/e2s_20261109/e3")
REACH = Path("data/decoys/reach/splits/parts_wcl/sealed/rows.parquet")
KIND = {1: "nearest", 2: "generated_e3", 3: "np", 4: "uniform"}


def forms(smiles: str) -> tuple[str | None, str | None, float]:
    """(drawn, canonical, ms) stereo-free SMILES; None where RDKit cannot."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, None, 0.0
    Chem.RemoveStereochemistry(mol)
    drawn = Chem.MolToSmiles(mol)
    t = time.perf_counter()
    try:
        can = Chem.MolToSmiles(_TAUTOMER.Canonicalize(mol))
    except (ValueError, RuntimeError):
        can = None
    return drawn, can, 1e3 * (time.perf_counter() - t)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--rivals", type=int, default=12)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    truths = pl.read_parquet(E3 / "truths.parquet", columns=["mol_id", "smiles", "spectra"])
    truths = truths[np.sort(rng.choice(truths.height, args.n, replace=False))]
    pool = pl.read_parquet(E3 / "pool.parquet", columns=["mol_id", "kind", "smiles"])
    reach = pl.scan_parquet(REACH).filter(~pl.col("deleted")).select("smiles", (pl.col("db_row") >= 0).alias("db")).collect()
    samples = {"truth": truths["smiles"].to_list()}
    for k, name in KIND.items():
        part = pool.filter(pl.col("kind") == k)["smiles"]
        samples[name] = part.gather(rng.choice(len(part), args.n, replace=False)).to_list()
    for db, name in ((False, "reach_v4_generated"), (True, "reach_v4_db_reached")):
        part = reach.filter(pl.col("db") == db)["smiles"]
        samples[name] = part.gather(rng.choice(len(part), min(args.n, len(part)), replace=False)).to_list()

    m1, truth_forms = {}, None
    for name, smi in samples.items():
        res = [forms(s) for s in smi]
        ok = [(d, c) for d, c, _ in res if d is not None and c is not None]
        ms = np.array([t for _, c, t in res if c is not None])
        m1[name] = {"n": len(smi), "canonicalised": len(ok), "drawn_not_canonical": float(np.mean([d != c for d, c in ok])),
                    "canon_ms_mean": float(ms.mean()), "canon_ms_p50": float(np.median(ms)), "canon_ms_p99": float(np.quantile(ms, .99))}
        if name == "truth":
            truth_forms = res
        print(json.dumps({name: m1[name]}), flush=True)

    # M2: the truths drawn non-canonically, both forms, plus their 12 nearest database rivals as drawn.
    changed = [i for i, (d, c, _) in enumerate(truth_forms) if d is not None and c is not None and d != c]
    sub = truths[changed]
    rivals = (pool.filter((pl.col("kind") == 1) & pl.col("mol_id").is_in(sub["mol_id"].implode()))
              .group_by("mol_id", maintain_order=True).head(args.rivals))
    smiles = list(dict.fromkeys([truth_forms[i][0] for i in changed] + [truth_forms[i][1] for i in changed]
                                + rivals["smiles"].to_list()))
    row = {s: i for i, s in enumerate(smiles)}
    store_dir = args.out / "store"
    if not (store_dir / "status.npy").exists():
        build_store(smiles, store_dir, workers=args.workers)
    store = MolStore(store_dir)
    spectra = SpectrumStore()
    items, owner = [], []
    riv_of = {m: part["smiles"].to_list() for (m,), part in rivals.group_by("mol_id")}
    for i, mid, specs in zip(changed, sub["mol_id"].to_list(), sub["spectra"].to_list(), strict=True):
        d, c, _ = truth_forms[i]
        for s in specs:
            for tag, smi in [("drawn", d), ("canonical", c)] + [("rival", r) for r in riv_of.get(mid, [])]:
                if store.status[row[smi]] != 2:
                    items.append((row[smi], [int(s)]))
                    owner.append((mid, int(s), tag))
    model, cfg = load_model(Path("runs/forward/v2/best.pt"), torch.device("cuda"))
    ll, _ = score_items(model, store, spectra, items, cfg, workers=args.workers)
    t = pl.DataFrame({"mol_id": [o[0] for o in owner], "spectrum": [o[1] for o in owner],
                      "tag": [o[2] for o in owner], "ll": ll})
    per = t.group_by("mol_id", "spectrum").agg(
        drawn=pl.col("ll").filter(pl.col("tag") == "drawn").first(),
        canonical=pl.col("ll").filter(pl.col("tag") == "canonical").first(),
        rival=pl.col("ll").filter(pl.col("tag") == "rival").max()).drop_nulls()
    q = per.group_by("mol_id").agg(pl.col("drawn", "canonical", "rival").sum())  # summed over the truth's spectra
    delta = (q["drawn"] - q["canonical"]).abs().to_numpy()
    margin = (q["drawn"] - q["rival"]).to_numpy()
    flip = ((q["drawn"] > q["rival"]) != (q["canonical"] > q["rival"])).to_numpy()
    sd = (per["drawn"] - per["canonical"]).abs().to_numpy()
    result = {"m1": m1, "m2": {
        "truths_changed": len(changed), "queries_scored": q.height, "spectra_scored": per.height,
        "per_spectrum_abs_delta": {"p50": float(np.median(sd)), "p90": float(np.quantile(sd, .9)), "max": float(sd.max())},
        "per_query_abs_delta": {"p50": float(np.median(delta)), "p90": float(np.quantile(delta, .9))},
        "per_query_abs_margin_to_best_rival": {"p50": float(np.median(np.abs(margin))), "p10": float(np.quantile(np.abs(margin), .1))},
        "delta_over_abs_margin_p50": float(np.median(delta / np.maximum(np.abs(margin), 1e-9))),
        "win_flips": float(flip.mean()), "drawn_wins": float((margin > 0).mean()),
        "canonical_wins": float((q["canonical"] > q["rival"]).mean())}}
    (args.out / "tautomer.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result["m2"], indent=1))


if __name__ == "__main__":
    main()
