"""Piece selection, step 1: how many vocabulary pieces share each true side's formula (`structure.pieces.formula_scan`).

The attachment test (`studies.assembly_attach`) handed the two true pieces over. An assembler must choose them: the
depth-1 ions at the cut fix the two sides' formulas, and every vocabulary piece of a side's formula explains them
alike, so the pieces sharing a true side's formula are its competitors before any deeper evidence. This counts them
under the held rule of the ceiling (`studies.assembly_ceiling.held_pairs`): a piece counts for side s when some
vocabulary row holds it outside s's owner's series (Morgan Tanimoto below tau to the owner, and another skeleton),
with vocabulary pieces of up to two cuts (the whole, its one-cut sides and two-cut middles; `k2`).

Per true side of every canonical cut (clean z: the 688 queries, tau .6, vocabulary database plus A's training
molecules; M4: the 2,984 world truths, no tau, vocabulary the 2017 world) M_s is the number of distinct digests
counted. A cut's pair count is M_A x M_B: a lower bound on the choices the spectrum must resolve given the correct
formula split, since the count ignores other splits and isobaric formulas. 1 / (M_A x M_B) is the uniform selection
probability.

    python -m casmi.studies.assembly_select scan --panel m4 --part world
    python -m casmi.studies.assembly_select scan --panel z --part db --lo 0 --hi 30000000   # slices of the database
    python -m casmi.studies.assembly_select scan --panel z --part train
    python -m casmi.studies.assembly_select summary --panel z

Outputs in `assembly_ceiling.OUT`/select/: `sides.parquet` (the targets), `found_<part>[_lo_hi].parquet` (side,
digest, vocabulary kind, lowest bin), `summary.json`.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import polars as pl

from casmi.studies import assembly_ceiling as ac

TAU_BIN = {"z": 2, "m4": 6}  # the held rule's highest bin: tau .6 (bins 0..2, Tanimoto < .6); no tau (0..6)
TAU = {"z": "k2_t0.6", "m4": "k2_tnone"}


def _out():
    o = ac.OUT / "select"
    o.mkdir(parents=True, exist_ok=True)
    return o


def sides() -> pl.DataFrame:
    """Both sides of every canonical cut of the panel's truths: (s, t, b1, which, dig, heavy, fh), s in fh order."""
    from casmi.structure.digests import ATOMIC_NUMBER
    from casmi.structure.pieces import graph_of, piece_formula

    t = pl.read_parquet(ac.OUT / "truths.parquet", columns=["t", "sid"])
    if ac.PANEL == "z":  # the attachment test's clean queries
        q = pl.read_parquet(ac.ROOT / "data/tmp/assembly_20261119/attach/truths.parquet").filter(pl.col("panel") == "z")
        t = t.filter(pl.col("t").is_in(q["t"].implode()))
    cuts = pl.read_parquet(ac.OUT / "cuts.parquet").filter("canonical").join(t, on="t")
    # a cut's sides are its truth's pieces ia, ib (pa, pb index the scan's pair table)
    pieces = pl.read_parquet(ac.OUT / "truth_pieces.parquet", columns=["t", "piece", "kind", "b1", "mask0", "mask1",
                                                                       "dig", "heavy"])
    s = pl.concat([cuts.select("t", "b1", "sid", piece=pl.col(c).cast(pl.UInt32), which=pl.lit(i, pl.Int8))
                   for i, c in enumerate(("ia", "ib"))]).join(pieces, on=["t", "piece"], suffix="_piece")
    assert s.height == 2 * cuts.height and (s["b1"] == s["b1_piece"]).all() and (s["kind"] == 1).all()
    s = s.drop("b1_piece", "kind")
    cols = ac._columns()
    fh = np.empty(s.height, np.uint64)
    for i, (sid, m0, m1) in enumerate(s.select("sid", "mask0", "mask1").iter_rows()):
        g = graph_of(cols, sid)
        fh[i] = piece_formula(g[0], g[1], np.uint64(m0), np.uint64(m1), 1, ATOMIC_NUMBER)
    s = s.with_columns(fh=pl.Series(fh)).sort("fh", "t", "which").with_row_index("s")
    s = s.with_columns(d=(pl.col("fh") != pl.col("fh").shift(1)).fill_null(True).cum_sum().cast(pl.UInt32) - 1)
    s.write_parquet(_out() / "sides.parquet")
    return s


def _rows(part: str, lo: int, hi: int, sample: int = 0):
    """(graph store columns, rows, fps, skels) of a vocabulary part, as `assembly_ceiling.run_scan` reads it; for the
    database, rows lo:hi or a fixed random sample of `sample` of them (every count over a sample is a lower bound)."""
    if part == "db":
        fp, skel, n = ac._db_arrays()
        hi = min(hi, n)
        rows = (lo + np.sort(np.random.default_rng(0).choice(hi - lo, sample, replace=False)) if sample else
                np.arange(lo, hi)).astype(np.int64)
        return ac._columns(), rows, fp, skel
    if part == "world":
        w = ac._world()
        sid, skels = ac.graph_rows(w["canonical"])
        return ac._columns(), sid.astype(np.int64), ac._morgan(w["canonical"]), skels.astype(np.uint64)
    tr = ac.training_rows()
    fps = np.ascontiguousarray(np.load(ac.ANCHOR_FP, mmap_mode="r")[tr["mol_id"].to_numpy()], np.uint64)
    return ac._columns(), tr["sid"].to_numpy().astype(np.int64), fps, tr["skel"].to_numpy().astype(np.uint64)


def targets(s: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`formula_scan`'s target tables from `sides()`: sorted formula hashes, their side ranges, the sides' owners."""
    fh = s["fh"].to_numpy()
    tgt_fh, first = np.unique(fh, return_index=True)
    assert np.array_equal(s["d"].to_numpy(), np.searchsorted(tgt_fh, fh))
    return tgt_fh, np.append(first, len(fh)).astype(np.int64), s["t"].to_numpy().astype(np.int64)


def reduce(out: tuple[np.ndarray, ...], tau_bin: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    """`formula_scan` records as two sets: (d, dig, v) held for every side of formula d, and (s, dig, v) held for side
    s alone (a row in another side's series, outside s's). Refused certificates (digest 0) are dropped."""
    x = pl.DataFrame({"s": out[0], "dig": out[1], "v": out[2], "b": out[3]}).filter(pl.col("dig") != 0)
    every = x.filter(pl.col("s") < 0).select(d=(-1 - pl.col("s")).cast(pl.UInt32), dig="dig", v="v").unique()
    one = x.filter((pl.col("s") >= 0) & (pl.col("b") <= tau_bin)).select(pl.col("s").cast(pl.UInt32), "dig",
                                                                         "v").unique()
    return every, one


def held(every: pl.DataFrame, one: pl.DataFrame, s: pl.DataFrame) -> pl.DataFrame:
    """(s, dig, v): every piece held for each side, the formula-wide set expanded to the formula's sides."""
    wide = s.select("s", "d").join(every, on="d").drop("d")
    return pl.concat([wide, one]).unique()


def scan(part: str, lo: int = 0, hi: int = 1 << 62, sample: int = 0, chunk: int = 1 << 20, limit: int = 1 << 24) -> dict:
    """The same-formula pieces of a vocabulary part's rows for every side, reduced to the held sets (`reduce`).
    Rows go through in chunks, shuffled within a chunk (a fixed permutation) so the static split of `prange` mixes
    large and small molecules on every thread; each chunk's records are counted first (no certificates) and
    filled in batches of at most `limit` records, so memory is bounded by the batch, not the data."""
    from casmi import usage
    from casmi.structure.digests import ATOMIC_NUMBER
    from casmi.structure.pieces import bits_of, formula_scan

    s = pl.read_parquet(_out() / "sides.parquet") if (_out() / "sides.parquet").exists() else sides()
    tg = np.load(ac.OUT / "targets.npz")
    tgt_fh, fh_off, side_owner = targets(s)
    owner_fp = np.ascontiguousarray(tg["owner_fp"])
    owner_bits, owner_skel = bits_of(owner_fp), np.ascontiguousarray(tg["owner_skel"]).astype(np.uint64)
    tau = TAU_BIN[ac.PANEL]
    rng = np.random.default_rng(0)
    start, every, one, records, refused, batches = time.time(), [], [], 0, 0, 0
    with usage.Scope() as scope:
        cols, rows, fps, skels = _rows(part, lo, hi, sample)
        fixed = (cols["atom"], cols["atom_off"], cols["bond"], cols["bond_feat"], cols["bond_off"])
        empty = np.zeros(0, np.int64)
        for c0 in range(0, len(rows), chunk):
            perm = rng.permutation(min(chunk, len(rows) - c0))
            r = rows[c0:c0 + chunk][perm]
            pos = r if part == "db" else c0 + perm  # fingerprints and skeletons: by row id (db), else by position
            f, k = np.ascontiguousarray(fps[pos], np.uint64), np.ascontiguousarray(skels[pos], np.uint64)
            tail = (tgt_fh, fh_off, side_owner, owner_fp, owner_bits, owner_skel, tau, ATOMIC_NUMBER)
            counts = formula_scan(*fixed, r, f, k, *tail, np.zeros(len(r), np.int64), empty, empty.astype(np.uint64),
                                  empty.astype(np.int8), empty.astype(np.int8), False)
            cum = np.cumsum(counts)
            cuts = np.unique(np.concatenate([[0], np.searchsorted(cum, np.arange(limit, cum[-1] if len(cum) else 0,
                                                                                limit), "right"), [len(r)]]))
            for b0, b1 in zip(cuts[:-1], cuts[1:], strict=True):
                n = int(counts[b0:b1].sum())
                off = np.concatenate([[0], np.cumsum(counts[b0:b1])[:-1]]).astype(np.int64)
                out = (np.empty(n, np.int64), np.empty(n, np.uint64), np.empty(n, np.int8), np.empty(n, np.int8))
                formula_scan(*fixed, r[b0:b1], f[b0:b1], k[b0:b1], *tail, off, *out, True)
                records, refused, batches = records + n, refused + int((out[1] == 0).sum()), batches + 1
                e, o = reduce(out, tau)
                every.append(e)
                one.append(o)
                del out
            every, one = [pl.concat(every).unique()], [pl.concat(one).unique()]
            ac.log(f"{part} rows {c0 + len(r):,}/{len(rows):,}  {time.time() - start:.0f} s  records {records:,}  "
                   f"formula-wide {every[0].height:,}  one-side {one[0].height:,}")
    name = f"found_{part}" + ((f"_sample{sample}" if sample else f"_{lo}_{hi}") if part == "db" else "")
    every[0].sort("d", "dig", "v").write_parquet(_out() / f"{name}_every.parquet")
    one[0].sort("s", "dig", "v").write_parquet(_out() / f"{name}_one.parquet")
    report = {"panel": ac.PANEL, "part": part, "lo": lo, "hi": hi, "sample": sample, "rows": int(len(rows)), "sides": s.height,
              "formulas": len(tgt_fh), "records": records, "batches": batches, "refused": refused,
              "formula_wide": every[0].height, "one_side": one[0].height, "wall_s": time.time() - start,
              "scope": scope.report(), "main": usage.process()}
    (_out() / f"{name}.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


def _sets_m4() -> tuple[pl.DataFrame, dict[str, pl.Expr]]:
    from casmi.studies.assembly_attach import H1_ROUTES

    m = pl.read_parquet(ac.OUT / "truths.parquet", columns=["t", "mol_id"])
    flags = pl.read_parquet(ac.MMP / "sample.parquet").filter(pl.col("group") == "target").select(
        pl.col("id").cast(pl.Int64).alias("mol_id"), h1=pl.any_horizontal(H1_ROUTES), grammar="grammar",
        literal="exchanged")
    return m.join(flags, on="mol_id", how="left"), {
        "all": pl.lit(True), "residual": ~pl.col("h1") & ~pl.col("grammar"), "beyond_union": ~pl.col("h1"),
        "beyond_literal": ~pl.col("literal")}


def summary() -> dict:
    """Per held canonical cut M_A <= M_B (the rarer side first) and M_A x M_B; their distribution per set; the check that a held cut's true
    sides are among their own counts and an unheld cut lacks one."""
    o = _out()
    s = pl.read_parquet(o / "sides.parquet")
    every = pl.concat([pl.read_parquet(p) for p in sorted(o.glob("found_*_every.parquet"))]).unique()
    one = pl.concat([pl.read_parquet(p) for p in sorted(o.glob("found_*_one.parquet"))]).unique()
    h = held(every, one, s)  # held outside the owner's series, any vocabulary kind
    m = h.group_by("s").agg(M=pl.col("dig").n_unique(), M_k1=pl.col("dig").filter(pl.col("v") == 0).n_unique())
    own = h.join(s.select("s", "dig"), on=["s", "dig"]).select("s").unique().with_columns(own=pl.lit(True))
    x = s.join(m, on="s", how="left").join(own, on="s", how="left").with_columns(
        pl.col("M", "M_k1").fill_null(0), pl.col("own").fill_null(False))
    cuts = pl.read_parquet(ac.OUT / "cuts.parquet").filter("canonical").select("t", "b1", held=TAU[ac.PANEL])
    per = (x.group_by("t", "b1").agg(MA=pl.col("M").min(), MB=pl.col("M").max(), own=pl.col("own").all(),  # A the rarer
                                     heavy_min=pl.col("heavy").min(), heavy_max=pl.col("heavy").max())
           .join(cuts, on=["t", "b1"]).with_columns(pair=pl.col("MA").cast(pl.Float64) * pl.col("MB")))
    check = {"held_cuts": int(per["held"].sum()), "held_with_both_true_sides": int((per["held"] & per["own"]).sum()),
             "unheld_with_both_true_sides": int((~per["held"] & per["own"]).sum())}
    if ac.PANEL == "z":
        q = pl.read_parquet(ac.ROOT / "data/tmp/assembly_20261119/attach/truths.parquet").filter(
            pl.col("panel") == "z").select("t", "pool", "reach_at25")
        per = per.join(q, on="t")
        sets = {"all": pl.lit(True), "a_misses": ~pl.col("reach_at25"), "z_np": pl.col("pool") == "z_np",
                "z_np_misses": (pl.col("pool") == "z_np") & ~pl.col("reach_at25")}
    else:
        flags, sets = _sets_m4()
        per = per.join(flags, on="t")
    out = {"panel": ac.PANEL, "check": check, "sets": {}}
    for name, f in sets.items():
        y = per.filter(f)
        h = y.filter("held")
        p = h["pair"].to_numpy()
        rec = {"truths": y.height, "held_canonical": h.height}
        if h.height:
            rec |= {"MA_median": float(np.median(h["MA"])), "MB_median": float(np.median(h["MB"])),
                    "pair_quantiles": {q: float(np.quantile(p, q)) for q in (.1, .25, .5, .75, .9)},
                    "pair_le": {k: float((p <= k).mean()) for k in (1, 3, 10, 25, 100, 1000)},
                    "uniform_S": float((1 / np.maximum(p, 1)).mean()),
                    "heavy_min_median": float(np.median(h["heavy_min"]))}
        out["sets"][name] = rec
    per.write_parquet(o / "per_cut.parquet")
    (o / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=["sides", "scan", "summary"])
    ap.add_argument("--panel", choices=["z", "m4"], required=True)
    ap.add_argument("--part", choices=["db", "train", "world"])
    ap.add_argument("--lo", type=int, default=0)
    ap.add_argument("--hi", type=int, default=1 << 62)
    ap.add_argument("--sample", type=int, default=0, help="database rows drawn at random (counts: lower bounds)")
    a = ap.parse_args()
    ac.use_panel(a.panel)
    if a.stage == "sides":
        r = sides().height
    elif a.stage == "scan":
        r = scan(a.part, a.lo, a.hi, a.sample)
    else:
        r = summary()
    print(json.dumps(r, indent=1, default=str), flush=True)


if __name__ == "__main__":
    main()
