"""Same-formula losses of the production ranking: representation limit or intensity limit of the forward model?

For a query the ranking (W1) loses to a rival R of the truth's formula, every query peak is classified by
which candidate's forward-model items reach it (`casmi.forward.data`: the molecule's bond-cut fragment
formulas, H shifts -3..+3, up to two water losses, (de)protonation or the adduct's carrier, matched within
max(30 ppm, 3 mDa); the precursor bounds the item m/z): T only, R only, both, neither. Peaks both reach
are split by whether the two candidates reach them with the same set of ion formulas. The forward
model's per-peak densities (`--peaks`, `casmi.forward.score.write_peaks`) say how the model weighs each
class. A control set of queries won against a same-formula runner-up gives the contrast.

Stage `pairs` (the ranked bag, read in query chunks: seconds, ~2 GB) writes the (query, truth, rival) pairs; stage `analyse` the per
peak table and the per pair summary, `report` the per pair statistics and the tables.

    python -m casmi.studies.isomer_peaks pairs --out data/tmp/v12/isomer/pairs.parquet
    python -m casmi.studies.isomer_peaks analyse --pairs data/tmp/v12/isomer/pairs.parquet \\
        --n-lost 100000 --n-won 100000 --out data/tmp/v12/isomer
    python -m casmi.studies.isomer_peaks report --dir data/tmp/v12/isomer
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi.chem import ELEMENT_INDEX, ELEMENTS, adduct_carrier
from casmi.forward.data import (
    H_SHIFTS,
    ITEMS,
    MATCH_ABS,
    MATCH_PPM,
    N_CARRIER,
    N_LOSS,
    item_table,
    match_peaks,
)
from casmi.molstore import process_smiles
from casmi.queries import read_queries
from casmi.spectra import SpectrumStore

ROOT = Path(__file__).resolve().parents[3]
KEYS = ["qid", "ik14"]
CATS = ("T", "R", "both_same", "both_diff", "neither")
# Item subsets, by (H shift, water losses): the model's (all), and narrower ones, to see what makes two
# isomers' supports alike.
VARIANTS = {"": lambda h, loss: True, "_h1": lambda h, loss: abs(h) <= 1, "_h0": lambda h, loss: h == 0 and loss == 0}


# --------------------------------------------------------------------------- pairs


def pairs(bag: Path, pool: Path, queries: Path, pools: list[str], chunk: int = 100) -> pl.DataFrame:
    """Per query of `pools`: the truth T (best scored true row), the rival R (best scored other row), their
    scores and formulas, with `kind` = lost (R above T, same formula), won (T above R, same formula) or
    null (truth missing, a tie, or R of another formula)."""
    q = (read_queries(queries).filter(pl.col("pool").is_in(pools))
         .select(pl.col("qid").cast(pl.UInt32), "pool", "cls"))
    s, t = pl.col("rank_score"), pl.col("is_true")
    # Several rows can be true: the metric matches tautomer-canonical keys. The truth T is the best scored
    # true row, the rival R the best scored other row (ties by ik14).
    # (Rows arrive sorted by score, then ik14; a group keeps its rows' order.)
    best = lambda m: pl.col("ik14").filter(m).first()  # noqa: E731
    aggs = dict(
        n=pl.len(),
        n_true=t.sum(),
        n_nan=s.is_nan().sum() + s.is_null().sum(),
        true_ik=best(t),
        true_score=s.filter(t).max(),
        r_ik=best(~t),
        r_score=s.filter(~t).max(),
        true_rank=(s.filter(~t) > s.filter(t).max()).sum() + 1,
    )
    # The bag is sorted by qid: chunks of queries read only their row groups, so memory stays small.
    qids = q["qid"].sort().to_numpy()
    parts = []
    for a in range(0, len(qids), chunk):
        lo, hi = int(qids[a]), int(qids[min(a + chunk, len(qids)) - 1])
        lf = (pl.scan_parquet(bag).filter(pl.col("qid").is_between(lo, hi)).select("qid", "ik14", "is_true", "rank_score")
              .join(q.lazy().select("qid"), on="qid", how="semi"))
        lf = lf.sort(["qid", "rank_score", "ik14"], descending=[False, True, False])
        parts.append(lf.group_by("qid").agg(**aggs).collect())
    stats = pl.concat(parts)
    stats = stats.join(q, on="qid")
    keys = pl.concat([stats.select("qid", pl.col(c).alias("ik14")) for c in ("true_ik", "r_ik")]).drop_nulls().unique()
    meta = pl.concat([
        pl.scan_parquet(pool).filter(pl.col("qid").is_between(int(qids[a]), int(qids[min(a + chunk, len(qids)) - 1])))
        .select("qid", "ik14", "smiles", "formula").join(keys.lazy(), on=KEYS, how="semi").collect()
        for a in range(0, len(qids), chunk)]).unique(KEYS)
    for c, p in (("true_ik", "t"), ("r_ik", "r")):
        stats = stats.join(meta.rename({"ik14": c, "smiles": f"{p}_smiles", "formula": f"{p}_formula"}),
                           on=["qid", c], how="left")
    same = (pl.col("n_true") > 0) & (pl.col("r_formula") == pl.col("t_formula"))
    kind = (pl.when(same & (pl.col("r_score") > pl.col("true_score"))).then(pl.lit("lost"))
            .when(same & (pl.col("r_score") < pl.col("true_score"))).then(pl.lit("won")))
    return stats.with_columns(kind=kind).sort("qid")

# --------------------------------------------------------------------------- peaks


def ion_compositions(formulas: np.ndarray, charge: int, carrier: dict[str, int] | None) -> np.ndarray:
    """(U, ITEMS, n_elements) int: each item's ion composition, in `item_table`'s item order
    (j = (h * N_LOSS + loss) * N_CARRIER + carrier)."""
    U = len(formulas)
    out = np.zeros((U, ITEMS, len(ELEMENTS)), np.int64)
    base = formulas.astype(np.int64)
    proton = np.zeros(len(ELEMENTS), np.int64)
    proton[ELEMENT_INDEX["H"]] = 1 if charge > 0 else -1
    carr = np.zeros(len(ELEMENTS), np.int64)
    for e, c in (carrier or {}).items():
        carr[ELEMENT_INDEX[e]] = c
    h2o = np.zeros(len(ELEMENTS), np.int64)
    h2o[ELEMENT_INDEX["H"]], h2o[ELEMENT_INDEX["O"]] = 2, 1
    hvec = np.zeros(len(ELEMENTS), np.int64)
    hvec[ELEMENT_INDEX["H"]] = 1
    for hi, h in enumerate(H_SHIFTS):
        for loss in range(N_LOSS):
            for k in range(N_CARRIER):
                j = (hi * N_LOSS + loss) * N_CARRIER + k
                out[:, j] = base + h * hvec - loss * h2o + (proton if k == 0 else carr)
    return out


class Candidate:
    """A molecule's forward-model items for one spectrum's adduct, as `casmi.forward.data.Collator` builds
    them (`process_smiles` is the shared store's record function)."""

    def __init__(self, smiles: str):
        rec = process_smiles(smiles)
        self.status = rec.status
        self.formulas, self.mass = rec.formulas, rec.formula_mass
        self.order = np.argsort(self.mass, kind="stable")
        mol = Chem.MolFromSmiles(smiles)
        self.formula = CalcMolFormula(mol) if mol is not None else None

    def match(self, mz: np.ndarray, precursor: float, charge: int, carrier_mass: float, carrier: dict | None):
        """Per peak, the set of (ion composition as bytes, H shift, water losses) of the items that reach it."""
        carrier_h = carrier.get("H", 0) if carrier else 0
        h = self.formulas[:, ELEMENT_INDEX["H"]].astype(np.int64)
        o = self.formulas[:, ELEMENT_INDEX["O"]].astype(np.int64)
        imz, ivalid = item_table(self.mass, h, o, charge, carrier_mass, carrier_h, N_LOSS - 1)
        ivalid &= imz <= precursor + max(MATCH_PPM * 1e-6 * precursor, MATCH_ABS)
        pk, item, _ = match_peaks(imz, ivalid, self.mass, self.order, mz, MATCH_PPM, MATCH_ABS)
        comp = ion_compositions(self.formulas, charge, carrier)
        sets = [set() for _ in range(len(mz))]
        for p, it in zip(pk, item, strict=True):
            j = it % ITEMS
            sets[p].add((comp[it // ITEMS, j].tobytes(), int(H_SHIFTS[j // (N_LOSS * N_CARRIER)]),
                         j // N_CARRIER % N_LOSS))
        return sets


def kept_peaks(spectra: SpectrumStore, s: int, max_peaks: int) -> tuple[np.ndarray, np.ndarray]:
    """`casmi.forward.data.Collator.peaks`: the `max_peaks` most intense, in m/z order."""
    mz, it = spectra.peaks(s)
    if len(mz) > max_peaks:
        keep = np.sort(np.argpartition(-it, max_peaks)[:max_peaks])
        mz, it = mz[keep], it[keep]
    return np.asarray(mz, np.float64), np.asarray(it, np.float32)


def analyse(pr: pl.DataFrame, peaks: Path, queries: Path, ll: Path, readout: Path, n_lost: int, n_won: int,
            seed: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    """The per peak table and per pair summary of a stratified sample of the lost and won pairs."""
    rng = np.random.default_rng(seed)
    pick = []
    for kind, n in (("lost", n_lost), ("won", n_won)):
        sub = pr.filter(pl.col("kind") == kind)
        # Stratified by pool x class, proportional to the stratum size, at least all of a stratum below its share.
        strata = sub.group_by("pool", "cls").len().sort("pool", "cls")
        frac = min(1.0, n / max(sub.height, 1))
        for pool, cls, size in strata.iter_rows():
            g = sub.filter((pl.col("pool") == pool) & (pl.col("cls") == cls))
            take = min(size, max(1, round(size * frac)))
            pick.append(g[np.sort(rng.choice(size, take, replace=False))])
    sample = pl.concat(pick)

    q = read_queries(queries).select(pl.col("qid").cast(pl.UInt32), "spectra")
    spectra = SpectrumStore()
    max_peaks = int((peaks / "max_peaks.txt").read_text())
    layout = pl.read_parquet(peaks / "cands.parquet")
    q_layout = (pl.read_parquet(peaks / "queries.parquet")
                .select(pl.col("qid").cast(pl.UInt32), pl.col("peak_off").alias("q_off"), pl.col("n_peaks").alias("q_n")))
    scores = pl.read_parquet(ll).join(pl.read_parquet(readout).select(*KEYS, "fwd_readout"), on=KEYS, how="left")
    side = lambda p, ik: layout.join(scores, on=KEYS, how="left").rename(  # noqa: E731
        {"ik14": ik, "peak_off": f"{p}_off", "n_peaks": f"{p}_n", "fwd_ll": f"ll_{p}", "fwd_explained": f"expl_{p}",
         "fwd_readout": f"ro_{p}"})
    sample = (sample.join(q, on="qid").join(q_layout, on="qid", how="left")
              .join(side("t", "true_ik"), on=["qid", "true_ik"], how="left")
              .join(side("r", "r_ik"), on=["qid", "r_ik"], how="left"))
    dens = np.load(peaks / "dens.npy", mmap_mode="r")
    w_all = np.load(peaks / "w.npy", mmap_mode="r")
    desc_all = np.load(peaks / "desc.npy", mmap_mode="r")
    carriers = [adduct_carrier(n)[1] if n else None for n in spectra.adducts.names]

    rows, summ = [], []
    for r in sample.iter_rows(named=True):
        qid = r["qid"]
        base = {"qid": qid, "kind": r["kind"], "pool": r["pool"], "cls": r["cls"], "true_ik": r["true_ik"], "r_ik": r["r_ik"]}
        if r["q_off"] is None or r["t_off"] is None or r["r_off"] is None:
            summ.append(base | {"status": "unscored"})
            continue
        assert r["t_n"] == r["r_n"] == r["q_n"]
        T, R = Candidate(r["t_smiles"]), Candidate(r["r_smiles"])
        if T.status == 2 or R.status == 2:
            summ.append(base | {"status": "unusable"})
            continue
        q_off, n_peaks = r["q_off"], r["q_n"]
        sets_t, sets_r, spec_idx, w_check, log_range = [], [], [], [], []
        for si, s in enumerate(r["spectra"]):
            mz, it = kept_peaks(spectra, s, max_peaks)
            a = int(spectra.adduct_id[s])
            charge, cmass = int(spectra.adducts.charge[a]), float(spectra.adducts.carrier_mass[a])
            p_mz = float(spectra.precursor_mz[s])
            sets_t += T.match(mz, p_mz, charge, cmass, carriers[a])
            sets_r += R.match(mz, p_mz, charge, cmass, carriers[a])
            spec_idx += [si] * len(mz)
            log_range += [np.log(p_mz + 2.0)] * len(mz)
            w_check.append(np.c_[mz, it])
        assert len(sets_t) == n_peaks, f"query {qid}: {len(sets_t)} peaks, the dump has {n_peaks}"
        w = np.asarray(w_all[q_off : q_off + n_peaks], np.float64) / len(r["spectra"])  # each spectrum weighs 1/n
        desc = np.asarray(desc_all[q_off : q_off + n_peaks])
        d_t = np.asarray(dens[r["t_off"] : r["t_off"] + n_peaks], np.float64)
        d_r = np.asarray(dens[r["r_off"] : r["r_off"] + n_peaks], np.float64)
        mzs = np.concatenate([x[:, 0] for x in w_check])
        # The dump's peaks are these: its descriptor 0 is m/z over the precursor's.
        assert np.allclose(desc[:, 0], mzs / (np.exp(log_range) - 2.0), rtol=1e-5), f"query {qid}: peaks misaligned"
        for i in range(n_peaks):
            cats = {}
            for v, keep in VARIANTS.items():
                a = {c for c, h, loss in sets_t[i] if keep(h, loss)}
                b = {c for c, h, loss in sets_r[i] if keep(h, loss)}
                cats["cat" + v] = ("both_same" if a == b else "both_diff") if a and b else "T" if a else "R" if b else "neither"
            a, b = ({c for c, _, _ in x[i]} for x in (sets_t, sets_r))
            rows.append({"qid": qid, "kind": r["kind"], "peak": i, "spec": spec_idx[i], "mz": mzs[i], "w": w[i],
                         "iso": bool(desc[i, 3]), "log_range": log_range[i], "rel_int": float(desc[i, 2]), **cats,
                         "n_t": len(a), "n_r": len(b), "n_common": len(a & b),
                         "dens_t": d_t[i], "dens_r": d_r[i], "reach_t": bool(a), "reach_r": bool(b),
                         "h0_t": any(h == 0 for _, h, _ in sets_t[i]), "h0_r": any(h == 0 for _, h, _ in sets_r[i])})
        summ.append(base | {"status": "ok", "n_spectra": len(r["spectra"]), "n_peaks": n_peaks,
                            "t_status": T.status, "r_status": R.status, "n_formulas_t": len(T.formulas),
                            "n_formulas_r": len(R.formulas), "formula_ok": T.formula == R.formula,
                            "true_score": r["true_score"], "r_score": r["r_score"], "true_rank": r["true_rank"]}
                    | {k: r[k] for k in ("ll_t", "ll_r", "expl_t", "expl_r", "ro_t", "ro_r")})
    return pl.DataFrame(rows), pl.DataFrame(summ, infer_schema_length=None)


def pair_stats(pk: pl.DataFrame, summ: pl.DataFrame, t0: float) -> pl.DataFrame:
    """Per pair: the weighted peak mass in each class (`s_<class><variant>`, each query's weights summing to
    one) and the forward evidence for T over R by class, `e_<class>` = sum of w * (c_T - c_R), with
    c(d) = log(sigmoid(-t0) e^d + sigmoid(t0)) the peak's likelihood (less log range) under one noise gate t0
    for both: the densities' preference with the structure-dependent gate taken out. `dll`: the actual
    difference in log-likelihood (per spectrum), `gate`: its part the densities at t0 do not account for."""
    ls = lambda x: -np.logaddexp(0.0, -x)  # noqa: E731
    c = lambda d: np.logaddexp(d + ls(-t0), ls(t0))  # noqa: E731  (d = -inf: the gate's floor)
    pk = pk.with_columns(dc=pl.Series(c(pk["dens_t"].to_numpy()) - c(pk["dens_r"].to_numpy())) * pl.col("w"))
    w = pl.col("w")
    shared = pl.col("cat").is_in(["both_same", "both_diff"])
    aggs = {f"s_{k}{v}": (w * (pl.col("cat" + v) == k)).sum() for v in VARIANTS for k in CATS}
    aggs |= {f"e_{k}": (pl.col("dc") * (pl.col("cat") == k)).sum() for k in CATS}
    aggs |= dict(
        s_iso=(w * pl.col("iso")).sum(),
        s_neither_iso=(w * ((pl.col("cat") == "neither") & pl.col("iso"))).sum(),
        shared_t=(w * shared * (pl.col("dens_t") > pl.col("dens_r"))).sum(),
        shared_r=(w * shared * (pl.col("dens_t") < pl.col("dens_r"))).sum(),
        ddens_shared=(w * shared * (pl.col("dens_t") - pl.col("dens_r"))).sum(),
    )
    per = pk.group_by("qid", "kind").agg(**aggs)
    per = per.join(summ.filter(pl.col("status") == "ok").select(
        "qid", "kind", "pool", "cls", "n_spectra", "ll_t", "ll_r", "ro_t", "ro_r", "true_score", "r_score"), on=["qid", "kind"])
    return per.with_columns(
        disc=pl.col("s_T") + pl.col("s_R"),
        nonident=pl.col("s_T") + pl.col("s_R") + pl.col("s_both_diff"),
        e_shared=pl.col("e_both_same") + pl.col("e_both_diff"),
        e_dens=pl.sum_horizontal(*(pl.col(f"e_{k}") for k in CATS)),
        dll=(pl.col("ll_t") - pl.col("ll_r")) / pl.col("n_spectra"),
    ).with_columns(gate=pl.col("dll") - pl.col("e_dens"))


def tables(per: pl.DataFrame, by: list[str]) -> pl.DataFrame:
    """Per group: mean mass shares, the shares of pairs by discriminating mass, and the forward preferences."""
    m = lambda e: e.mean()  # noqa: E731
    return per.group_by(by).agg(
        n=pl.len(),
        T=m(pl.col("s_T")), R=m(pl.col("s_R")), same=m(pl.col("s_both_same")), diff=m(pl.col("s_both_diff")),
        neither=m(pl.col("s_neither")), nei_iso=m(pl.col("s_neither_iso")),
        ident5=m(pl.col("nonident") < 0.05), disc5=m(pl.col("disc") < 0.05),
        T5=m(pl.col("s_T") >= 0.05), T10=m(pl.col("s_T") >= 0.10), T20=m(pl.col("s_T") >= 0.20),
        T_gt_R=m(pl.col("s_T") > pl.col("s_R") + 0.01), R_gt_T=m(pl.col("s_R") > pl.col("s_T") + 0.01),
        disc_h1=m(pl.col("s_T_h1") + pl.col("s_R_h1")), disc_h0=m(pl.col("s_T_h0") + pl.col("s_R_h0")),
        ident5_h0=m(pl.col("s_T_h0") + pl.col("s_R_h0") + pl.col("s_both_diff_h0") < 0.05),
        ll_T=m(pl.col("dll") > 0), dens_T=m(pl.col("e_dens") > 0), ro_T=m(pl.col("ro_t") > pl.col("ro_r")),
        shared_T=pl.col("shared_t").sum() / (pl.col("shared_t") + pl.col("shared_r")).sum(),
        e_T=m(pl.col("e_T")), e_R=m(pl.col("e_R")), e_shared=m(pl.col("e_shared")), gate=m(pl.col("gate")),
        dll=m(pl.col("dll")),
    ).sort(by)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("pairs")
    a.add_argument("--bag", type=Path, default=ROOT / "data/eval_v2g/ranked_v3_frag_s2_readout_bag8.parquet")
    a.add_argument("--pool", type=Path, default=ROOT / "data/eval_v2g/pool.parquet")
    a.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    a.add_argument("--pools", nargs="+", default=["np", "pub"])
    a.add_argument("--out", type=Path, required=True)
    b = sub.add_parser("analyse")
    b.add_argument("--pairs", type=Path, required=True)
    b.add_argument("--peaks", type=Path, default=ROOT / "data/eval_v2g/peaks/fwd_v2")
    b.add_argument("--ll", type=Path, default=ROOT / "data/eval_v2g/scores/fwd_v2_pk.parquet")
    b.add_argument("--readout", type=Path, default=ROOT / "data/eval_v2g/scores/fwd_v2_readout.parquet")
    b.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    b.add_argument("--n-lost", type=int, default=400)
    b.add_argument("--n-won", type=int, default=400)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("report")
    c.add_argument("--dir", type=Path, required=True, help="the analyse stage's --out")
    c.add_argument("--t0", type=float, default=-1.25, help="the common noise gate logit (median fitted: about -1.25)")
    args = ap.parse_args()
    if args.cmd == "pairs":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        out = pairs(args.bag, args.pool, args.queries, args.pools)
        out.write_parquet(args.out)
        print(out.group_by("pool", "cls", "kind").len().sort("pool", "cls", "kind"))
        print(out["n_true"].value_counts().sort("n_true"))
        print("nan scores:", out["n_nan"].sum())
    elif args.cmd == "analyse":
        args.out.mkdir(parents=True, exist_ok=True)
        pk, summ = analyse(pl.read_parquet(args.pairs), args.peaks, args.queries, args.ll, args.readout, args.n_lost,
                           args.n_won, args.seed)
        pk.write_parquet(args.out / "peaks.parquet")
        summ.write_parquet(args.out / "summary.parquet")
        print(summ.group_by("kind", "status").len())
    elif args.cmd == "report":
        per = pair_stats(pl.read_parquet(args.dir / "peaks.parquet"), pl.read_parquet(args.dir / "summary.parquet"), args.t0)
        per.write_parquet(args.dir / "pair_stats.parquet")
        with pl.Config(tbl_rows=60, tbl_cols=40, tbl_width_chars=400, float_precision=3):
            for by in (["kind"], ["kind", "pool", "cls"]):
                t = tables(per, by)
                t.write_csv(args.dir / f"table_{'_'.join(by)}.csv")
                print(t)


if __name__ == "__main__":
    main()
