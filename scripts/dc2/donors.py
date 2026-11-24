"""Donor-bank estimate of c2's structure offset b(G), for serving q as two terms (PMI_hat, b_hat).

    PYTHONPATH=src python scripts/dc2/donors.py bank OUT                    # CPU: the donor bank
    PYTHONPATH=src python scripts/dc2/donors.py read CHECKPOINT OUT          # GPU (mlq): candidates x donor bags
    PYTHONPATH=src python scripts/dc2/donors.py derive ARM_READ OUT DERIVED  # CPU: b_hat into a read directory

For each formula F of the evaluation side (`data/aligned/c2tables/v1/eval`, W1's and the truth's formula of every
query) the bank holds K = 4 donors: training molecules of the writer pack whose spectra are not the query's, read as a
c2 query bag. Same-formula molecules first (deterministic order: sha256 of the key); where F has fewer than K, the
remaining slots take molecules of the nearest formulas, same element set and closest monoisotopic mass (the stratum is
recorded per formula, `same`). Donor structures and scans obey the held-panel guard (`casmi.aligned.dc2.held_rows`,
series-guard v2), so the same bank serves the held panels. A donor bag holds k of the molecule's training spectra, k
drawn from the evaluation queries' bag-size distribution (seeded by the key), at most what the molecule has.

Every (F, candidate) pair is read against each of F's donor bags, conditioned on F (the served read: canonical
spelling, 118-peak quota). For an evaluation row of candidate j:
    b_hat(j)   = pool over F's donors d whose structure is not j of s(d, j)  (--pool mean | lme, see POOL)
    PMI_hat(j) = s(query, j) - b_hat(j)
`derive` re-applies the guard as it stands, dropping any bag it has come to hold since the bank was cut. It writes an
arm's read with q_prior := b_hat (q_cond unchanged), so `scripts/dc2/twoterm.py` serves the two terms with cross-fitted
weights, and `same` per formula to `DERIVED/strata.parquet`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from read import EVAL, SIDE, read_side  # noqa: E402

K = 4
SEED = 0
# How F's donor scores of a candidate pool into b_hat: "mean" of the log scores estimates E_s log q(G | s); "lme"
# (log-mean-exp) estimates log E_s q(G | s) = log p(G | F), the marginal that PMI subtracts. By Jensen the mean sits
# below it, pulled down by any donor whose spectrum disfavours the candidate.
POOL = {"mean": lambda s: s.mean(), "lme": lambda s: (s - s.max()).exp().mean().log() + s.max()}


def _h(key: str) -> int:
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")


def bank(out: Path) -> dict:
    from casmi.aligned.dc2 import held_rows
    from casmi.aligned.pack import FormulaIndex, WriterPack
    from casmi.chem import ELEMENT_MASSES
    from casmi.inverse.annotate import formula_counts

    pack = WriterPack()
    index = FormulaIndex(pack.path)
    guard = held_rows(pack, np.asarray(index.m_key))
    spec_id = pl.read_parquet(pack.path / "spectra.parquet", columns=["spec_id"])["spec_id"].to_numpy()
    mols, off = pack.train_spectra()
    rows = pack.train_rows
    mol = pack.molecules.select("key", "formula")
    held_keys = set(guard.keys.to_list())
    donors = []  # (mol, key, formula, store rows of its free training spectra)
    for i, m in enumerate(mols):
        r = rows[off[i]:off[i + 1]]
        r = r[~guard.rows[r]]
        key, formula = mol.row(int(m))
        if len(r) and key not in held_keys and formula:
            donors.append((int(m), key, formula, spec_id[r]))
    d = pl.DataFrame({"mol": [x[0] for x in donors], "key": [x[1] for x in donors], "formula": [x[2] for x in donors],
                      "n": [len(x[3]) for x in donors]}).with_row_index("donor")
    d = d.with_columns(h=pl.col("key").map_elements(_h, return_dtype=pl.UInt64)).sort("formula", "h")
    d = d.unique("key", keep="first", maintain_order=True)  # one donor per structure
    by_formula = {f: g for f, g in d.group_by("formula", maintain_order=True)}
    by_formula = {k[0] if isinstance(k, tuple) else k: g for k, g in by_formula.items()}
    masses = np.asarray(ELEMENT_MASSES)
    d_formulas = list(by_formula)
    d_counts = formula_counts(d_formulas)
    d_mass = d_counts.astype(np.float64) @ masses
    d_elems = (d_counts > 0)
    sizes = pl.read_parquet(EVAL / "queries.parquet", columns=["q_spectra"])["q_spectra"].list.len().to_numpy()
    sizes = sizes[sizes > 0]
    formulas = sorted(pl.read_parquet(SIDE / "pairs.parquet", columns=["formula"])["formula"].unique().to_list())
    f_counts = formula_counts(formulas)
    slots = []
    for f, counts in zip(formulas, f_counts, strict=True):
        chosen = []
        if f in by_formula:
            chosen = [(r, True) for r in by_formula[f].head(K).iter_rows(named=True)]
        if len(chosen) < K:
            same_set = np.flatnonzero((d_elems == (counts > 0)).all(1))
            same_set = same_set[np.array([d_formulas[j] != f for j in same_set], bool)] if len(same_set) else same_set
            order = same_set[np.argsort(np.abs(d_mass[same_set] - counts.astype(np.float64) @ masses), kind="stable")]
            for j in order:
                for r in by_formula[d_formulas[j]].iter_rows(named=True):
                    chosen.append((r, False))
                    if len(chosen) == K:
                        break
                if len(chosen) == K:
                    break
        same = sum(s for _, s in chosen)
        for slot, (r, s) in enumerate(chosen):
            rng = np.random.default_rng([SEED, r["h"] % 2**63])
            k = min(int(rng.choice(sizes)), r["n"])
            stores = next(x[3] for x in [donors[r["donor"]]])
            pick = np.sort(rng.choice(stores, k, replace=False))
            slots.append({"formula": f, "slot": slot, "same_formula": s, "same": same, "donor_key": r["key"],
                          "donor_formula": r["formula"], "spectra": pick.tolist()})
    t = pl.DataFrame(slots).with_row_index("bag")
    out.mkdir(parents=True, exist_ok=True)
    t.write_parquet(out / "bank.parquet")
    per_f = t.group_by("formula").agg(pl.col("same").first(), slots=pl.len())
    report = {"formulas": len(formulas), "bags": len(t), "K": K,
              "formulas_by_same_donors": per_f.group_by("same").len().sort("same").rows(),
              "formulas_short": int((per_f["slots"] < K).sum()),
              "guard_held_keys": guard.keys.len(), "donor_molecules": len(d)}
    (out / "bank.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report), flush=True)
    return report


def read(checkpoint: Path, out: Path) -> None:
    import torch

    from casmi import usage
    from casmi.aligned.writer import Writer, config_of
    from casmi.cuda_graph import use_expandable_segments
    from casmi.denovo.tokens import Vocab
    from casmi.receipt import file_digest

    use_expandable_segments()
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    model = Writer(config_of(state["config"]), Vocab(tuple(state["vocab"]))).to(device).eval()
    model.load_state_dict(state["model"])
    b = pl.read_parquet(out.parent / "bank" / "bank.parquet") if (out.parent / "bank").exists() else None
    if b is None:
        raise FileNotFoundError("run `donors.py bank` into OUT/../bank first")
    cands = pl.read_parquet(SIDE / "pairs.parquet", columns=["formula", "drawing_id"]).unique(["formula", "drawing_id"])
    pairs = (b.select("bag", "formula").join(cands, on="formula").sort("bag", "drawing_id")
             .rename({"bag": "qid"}))
    spectra = dict(b.select("bag", "spectra").iter_rows())
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    with usage.Scope() as scope:
        sums, gpu_s = read_side(model, state, device, pairs, spectra)
    pairs.rename({"qid": "bag"}).with_columns(s=pl.Series(-sums[:, 0])).write_parquet(out / "donors.parquet")
    report = {"checkpoint": file_digest(checkpoint), "pairs": len(pairs), "gpu_s": gpu_s,
              "unread": int(np.isnan(sums[:, 0]).sum()), "seconds": time.monotonic() - start,
              "scope": scope.report(), "main": usage.process()}
    (out / "donors.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report), flush=True)


def derive(arm_read: Path, donor_read: Path, derived: Path, pool: str = "mean") -> dict:
    from casmi.data.held_panels import SERIES, exclusion

    ex = exclusion((SERIES,))  # the guard as it stands now, which may have grown since the bank was cut
    b = pl.read_parquet(donor_read.parent / "bank" / "bank.parquet")
    held = (b["donor_key"].is_in(ex.keys.implode())
            | pl.Series([bool(ex.spectra[np.asarray(x)].any()) for x in b["spectra"]])).alias("held")
    b = b.filter(~held).select("bag", "formula", "donor_key", "same")
    s = pl.read_parquet(donor_read / "donors.parquet").join(b, on=["bag", "formula"])
    pairs = pl.read_parquet(SIDE / "pairs.parquet", columns=["qid", "drawing_id", "formula", "metric_key"])
    j = (pairs.join(s, on=["formula", "drawing_id"], how="left")
         .filter(pl.col("donor_key") != pl.col("metric_key"))  # structure != j
         .filter(pl.col("s").is_finite())
         .group_by("qid", "drawing_id").agg(b_hat=POOL[pool](pl.col("s")), donors=pl.len()))
    own = pl.read_parquet(arm_read / "eval.parquet")
    t = own.join(j.with_columns(pl.col("qid").cast(own["qid"].dtype), pl.col("drawing_id").cast(own["drawing_id"].dtype)),
                 on=["qid", "drawing_id"], how="left", maintain_order="left")
    derived.mkdir(parents=True, exist_ok=True)
    t.select("qid", "drawing_id", "q_cond", q_prior="b_hat").write_parquet(derived / "eval.parquet")
    strata = b.group_by("formula").agg(pl.col("same").first())
    strata.write_parquet(derived / "strata.parquet")
    report = {"pool": pool, "guard_dropped_bags": int(held.sum()), "rows": len(t), "b_hat_missing": int(t["b_hat"].null_count()),
              "donors_per_row": t["donors"].fill_null(0).value_counts().sort("donors").rows()}
    (derived / "derive.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report), flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("bank").add_argument("out", type=Path)
    r = sub.add_parser("read")
    r.add_argument("checkpoint", type=Path)
    r.add_argument("out", type=Path)
    d = sub.add_parser("derive")
    d.add_argument("arm_read", type=Path)
    d.add_argument("donor_read", type=Path)
    d.add_argument("derived", type=Path)
    d.add_argument("--pool", choices=tuple(POOL), default="mean")
    args = ap.parse_args()
    if args.cmd == "bank":
        bank(args.out)
    elif args.cmd == "read":
        read(args.checkpoint, args.out)
    else:
        derive(args.arm_read, args.donor_read, args.derived, args.pool)


if __name__ == "__main__":
    main()
