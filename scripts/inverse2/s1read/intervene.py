"""S1's counterfactual interventions (the red-team's revised checks, s1-architecture-pair record): the same query
spectra with their acquisition cues changed and the chemistry held, scored by S1-A and S1-P, read as the
within-query z-shift of rival classes (as item 1's rival-membership test: z(intervened) - z(original), rivals only).
- ce30: every query spectrum's CE set replaced by a single 30 eV (np113 and e517 are Enveda acquisitions, CE sets
  {20}, {40}, {60}, {20,40,60}); the reverse arm on public QTOF spectra is not in these scopes.
- top30: peaks cut to the 30 most intense, after dropping those under 1% of the base peak (Enveda spectra fill the
  128-peak cap; typical QTOF spectra do not).
Classes (by ik14): NP-member (COCONUT or LOTUS), e180-train (an Enveda-180 training structure), the rest (bulk).
Registered: |NP-member rival shift| under both, S1-A .05-.15, S1-P .10-.25; S1-P is the simpler model to prefer if
it is under .10 under both.
The intervened spectra live in a compact store of only the scopes' query spectra (ids remapped), so the corpus
store is not copied. The original scores are run.py's (OUT/{s1-a,s1-p}.parquet), which must exist.
Output: OUT/{arm}@{intervention}.parquet (+ .json), OUT/intervene.json.
usage: intervene.py OUT"""
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
import run  # noqa: E402
from run import arm_read  # noqa: E402

D = Path("/home/marvin/Documents/repositories/casmi/data")
ARMS = ("s1-a", "s1-p")
INTERVENTIONS = ("ce30", "top30")


class Compact:
    """The store attributes the scorer reads, for the given spectra only, in that order, with an intervention."""

    def __init__(self, store, ids: np.ndarray, kind: str):
        mz, inten, off, ce = [], [], [0], []
        for i in ids:
            m, x = store.peaks(int(i))
            m, x = np.asarray(m), np.asarray(x)
            if kind == "top30" and len(x):
                keep = np.flatnonzero(x >= .01 * x.max())
                keep = keep[np.argsort(-x[keep], kind="stable")[:30]]
                keep.sort()  # the store's peak order (m/z) kept
                m, x = m[keep], x[keep]
            mz.append(m)
            inten.append(x)
            off.append(off[-1] + len(m))
            c = store.ce[i].copy()
            if kind == "ce30":
                c[:] = np.nan
                c[0] = 30.0
            ce.append(c)
        self.mz, self.intensity = np.concatenate(mz).astype(store.mz.dtype), np.concatenate(inten).astype(store.intensity.dtype)
        self.peak_off = np.asarray(off, dtype=store.peak_off.dtype)
        self.ce = np.stack(ce).astype(store.ce.dtype)
        self.meta = store.meta[ids]
        self.adducts = store.adducts
        for a in ("mol_id", "precursor_mz", "adduct_id", "lib_id", "domain_id", "high_res"):
            setattr(self, a, getattr(store, a)[ids])
        self.path = store.path

    def __len__(self) -> int:
        return len(self.mol_id)

    def peaks(self, i: int):
        s = slice(self.peak_off[i], self.peak_off[i + 1])
        return self.mz[s], self.intensity[s]


def classes(lab: pl.DataFrame) -> pl.DataFrame:
    """Per scope row: NP-member and e180-train flags by ik14 (item 1's definitions)."""
    keys = lab["ik14"].unique().implode()
    db = (pl.scan_parquet(D / "db/structures.parquet").filter(pl.col("ik14").is_in(keys))
          .select("ik14", np_db=pl.col("in_coconut") | pl.col("in_lotus")).unique("ik14").collect())
    held = np.load(D / "tmp/bench_20261120/refit/whole-source-v2/inverse-prepared/splits/train_excluded_mols.npy")
    e180 = (pl.scan_parquet(D / "corpus/structures.parquet").filter(~pl.col("mol_id").is_in(held))
            .filter(pl.col("libs").list.contains("enveda-180")).select(ik14=pl.col("key").str.slice(0, 14)).unique()
            .collect())
    return (lab.select("ik14").join(db, on="ik14", how="left", maintain_order="left")
            .with_columns(pl.col("np_db").fill_null(False), e180_train=pl.col("ik14").is_in(e180["ik14"].implode())))


def shifts(lab: pl.DataFrame, cls: pl.DataFrame, orig: pl.DataFrame, alt: pl.DataFrame, rng) -> dict:
    """Mean within-query z(alt) - z(orig) of joint_mean_own, rivals only, per class and scope, with a 90% interval
    over queries; and the truths' shift."""
    f = lab.select("scope", "qid", "is_true").hstack(cls.select("np_db", "e180_train")).with_columns(
        o=orig["joint_mean_own"], a=alt["joint_mean_own"])
    z = lambda c: (pl.col(c) - pl.col(c).mean().over("scope", "qid")) / pl.col(c).std().over("scope", "qid")  # noqa: E731
    f = f.with_columns(shift=z("a") - z("o")).with_columns(
        cls=pl.when("is_true").then(pl.lit("truth")).when("np_db").then(pl.lit("np_member"))
        .when("e180_train").then(pl.lit("e180_train")).otherwise(pl.lit("bulk")))
    out = {}
    for (scope, c), g in f.group_by("scope", "cls", maintain_order=True):
        q = g.group_by("qid").agg(s=pl.col("shift").sum(), n=pl.len())
        s, n = q["s"].to_numpy(), q["n"].to_numpy()
        pick = rng.integers(len(q), size=(arm_read.BOOT, len(q)))
        ci = np.quantile(s[pick].sum(1) / n[pick].sum(1), [.05, .95])
        out[f"{scope}:{c}"] = {"rows": int(n.sum()), "queries": len(q), "shift": round(float(s.sum() / n.sum()), 3),
                               "ci90": [round(float(v), 3) for v in ci]}
    # what decides a shortcut: a class's shift relative to its own query's truth (an intervention that removes real
    # information moves the truths too). Per query, class mean shift minus truth shift, over queries with both
    for (scope,), g in f.group_by("scope", maintain_order=True):
        per = g.group_by("qid", "cls").agg(s=pl.col("shift").mean()).pivot("cls", index="qid", values="s")
        for c in ("np_member", "e180_train", "bulk"):
            if c not in per.columns:
                continue
            d = per.filter(pl.col(c).is_not_null() & pl.col("truth").is_not_null()).select(pl.col(c) - pl.col("truth"))
            d = d.to_series().to_numpy()
            if not len(d):
                continue
            ci = np.quantile(d[rng.integers(len(d), size=(arm_read.BOOT, len(d)))].mean(1), [.05, .95])
            out[f"{scope}:{c}_minus_truth"] = {"queries": len(d), "shift": round(float(d.mean()), 3),
                                               "ci90": [round(float(v), 3) for v in ci]}
    return out


def read(out: Path) -> dict:
    lab = arm_read.labels(run.SCOPES)
    cls = classes(lab)
    rng = np.random.default_rng(0)
    report = {}
    for arm in ARMS:
        orig = pl.read_parquet(out / f"{arm}.parquet")
        rr0 = arm_read.per_query(lab, orig)
        for kind in INTERVENTIONS:
            alt = pl.read_parquet(out / f"{arm}@{kind}.parquet")
            assert (alt["qid"] == orig["qid"]).all() and (alt["ik14"] == orig["ik14"]).all()
            rr1 = arm_read.per_query(lab, alt)
            report[f"{arm}@{kind}"] = {
                "shift": shifts(lab, cls, orig, alt, rng),
                "rr_delta": {s: arm_read.delta(rr1.filter(pl.col("scope") == s), rr0.filter(pl.col("scope") == s),
                                               "joint_mean_own", rng) for s in ("np113", "e517")}}
    return report


if __name__ == "__main__":
    out = Path(sys.argv[1])
    for arm in ARMS:
        assert (out / f"{arm}.parquet").exists(), f"run.py's {arm} scores first"
    scorer = arm_read.Scorer(scopes=run.SCOPES)
    store, queries = scorer.store, scorer.queries
    ids = np.unique(np.concatenate(queries["spectra"].to_list()))
    remap = {int(s): k for k, s in enumerate(ids)}
    compact_queries = queries.with_columns(pl.col("spectra").map_elements(
        lambda xs: [remap[int(x)] for x in xs], return_dtype=queries.schema["spectra"]))
    for kind in INTERVENTIONS:
        scorer.store, scorer.queries = Compact(store, ids, kind), compact_queries
        for arm in ARMS:
            info = scorer.score(Path(run.CHECKPOINTS[arm]), False, out / f"{arm}@{kind}.parquet")
            print(json.dumps({"scored": f"{arm}@{kind}", **info}), flush=True)
    report = read(out)
    (out / "intervene.tmp").write_text(json.dumps(report, indent=1))
    (out / "intervene.tmp").replace(out / "intervene.json")
    print(json.dumps(report), flush=True)
