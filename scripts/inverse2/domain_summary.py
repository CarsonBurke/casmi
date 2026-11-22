"""Read f844f216 under forced domain tokens against its own conditioning, on bench's matched scopes.

Scopes (all strict HELD_EXCLUDE, f844f216, joint_mean primary; xe_mean and inv_mean beside it):
- np113: the 113 matched bench v3 np C2 bags (enveda-np-examples timsTOF spectra), catalogued keys and all keys.
- np76: bench's within-truth swap bags (data/tmp/np_gap_20261121), on its catalogue roster: a 2 x 2 of spectra
  (timsTOF np-examples / public QTOF of the same truth) x token, plus placebo (untrained "unknown") and orbitrap.
- e180: the 517 matched e180 C2 bags, catalogued keys.
Strata: all, heavy-atom bands of the truth, and (np scopes) truth NP-database membership.
Reads per query: as issued (best of spellings, metric-correct), canonical drawing (one truth spelling, the most
popular), and one representative per IsomerStore identity (bench's one-representative bound). Paired bootstrap
intervals resample scaffold clusters (np) or queries (e180).

usage: domain_summary.py DATA OUT_JSON
"""

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.e2s.isomers import IsomerStore
from casmi.eval.candidates import metric_keys
from casmi.metric import grouped_rr

DATA, OUT = map(Path, sys.argv[1:3])
MATCH = DATA / "tmp/bench_20261120/refit/whole-source-v2/matched-inverse"
GAP = DATA / "tmp/np_gap_20261121"
MINE = DATA / "tmp/inverse2_20261121/domain"
CHECKPOINT = "f844f2160d36e4cc173657d0b91c8ef2cb0b9ab5ea1396aa8b62d5d6a545ce2d"
CHANNELS = ("joint_mean", "xe_mean", "inv_mean")
BANDS = ((0, 15, "<16"), (16, 25, "16-25"), (26, 999, ">25"))
DRAWS = 10_000
inputs = {}


def scores(parts: list[Path], domain: str | None) -> pl.DataFrame | None:
    """Concatenated inverse.parquet of signed f844f216 parts (None if any part is missing)."""
    frames = []
    for root in parts:
        manifest = root / "manifest.json"
        if not manifest.is_file():
            return None
        spec = json.loads(manifest.read_text())
        assert spec["checkpoint"]["sha256"] == CHECKPOINT, root
        assert spec.get("domain") == domain, (root, spec.get("domain"), domain)
        path = root / "inverse.parquet"
        assert spec["outputs"][path.name] == receipt.file_digest(path), path
        inputs[str(manifest.relative_to(DATA))] = receipt.file_digest(manifest)
        frames.append(pl.read_parquet(path, columns=["qid", "ik14", "smiles", *CHANNELS]))
    return pl.concat(frames)


def keyed(roster: pl.DataFrame) -> pl.DataFrame:
    """Roster with metric keys (projection misses keyed from the shared key store; rows RDKit cannot key stay
    null and take one slot each, as in bench's reads)."""
    miss = roster.filter(~pl.col("projection_hit"))["smiles"].unique().to_list()
    keys = metric_keys(miss, 2)
    out = (roster.join(keys, on="smiles", how="left", maintain_order="left", validate="m:1")
           .with_columns(pl.coalesce(pl.col("mkey").replace("", None), "key").alias("mkey")).drop("key"))
    inputs.setdefault("unkeyed_rows", {})[str(len(inputs.get("unkeyed_rows", {})))] = out["mkey"].null_count()
    return out


def with_flags(roster: pl.DataFrame) -> pl.DataFrame:
    flags = (pl.scan_parquet(DATA / "eval_v2g/pool.parquet", row_index_name="ordinal")
             .filter(pl.col("qid").is_in(roster["qid"].unique().implode()))
             .select(pl.col("ordinal").cast(pl.UInt32), "in_pubchem", "pc_n_cids")
             .join(roster.select("ordinal").lazy(), on="ordinal", how="semi").collect(engine="streaming"))
    return roster.join(flags, on="ordinal", how="left", maintain_order="left", validate="1:1")


def views(frame: pl.DataFrame, store: IsomerStore) -> dict[str, pl.DataFrame]:
    """Row subsets of one scope: issued (all rows), canonical (one truth spelling), reps (one row per identity)."""
    canon = (frame.filter("is_true").sort(["qid", "in_pubchem", "pc_n_cids", "ordinal"],
                                          descending=[False, True, True, False], nulls_last=True)
             .group_by("qid", maintain_order=True).first().select("ordinal"))
    canonical = frame.filter(~pl.col("is_true") | pl.col("ordinal").is_in(canon["ordinal"].implode()))
    reps = []
    for (qid, formula), f in frame.group_by("qid", "formula", maintain_order=True):
        g = store.group(formula)
        rows = np.arange(g.start, g.start + g.reps)
        r = pl.DataFrame({"ik14": store.ik14[rows].astype("U14"), "smiles": store.smiles(rows)})
        reps.append(f.join(r, on=["ik14", "smiles"], how="semi", maintain_order="left").select("ordinal"))
    rep = frame.filter(pl.col("ordinal").is_in(pl.concat(reps)["ordinal"].implode()))
    has_truth = rep.group_by("qid").agg(pl.col("is_true").any()).filter("is_true")["qid"]
    return {"issued": frame, "canonical": canonical, "reps": rep.filter(pl.col("qid").is_in(has_truth.implode()))}


def per_query(frame: pl.DataFrame, column: str) -> pl.DataFrame:
    q = frame["qid"].to_numpy()
    starts = np.r_[0, 1 + np.flatnonzero(q[1:] != q[:-1])]
    rr = grouped_rr(starts, frame["is_true"].to_numpy(), frame[column].to_numpy(), frame["mkey"].to_numpy())
    assert np.isfinite(rr).all()
    return pl.DataFrame({"qid": q[starts], "rr": rr})


def boot(values: np.ndarray, clusters: np.ndarray, rng) -> list[float]:
    labels, inverse = np.unique(clusters, return_inverse=True)
    sums = np.bincount(inverse, weights=values, minlength=len(labels))
    counts = np.bincount(inverse, minlength=len(labels))
    pick = rng.integers(len(labels), size=(DRAWS, len(labels)))
    return np.quantile(sums[pick].sum(1) / counts[pick].sum(1), [.025, .975]).tolist()


def compare(frame: pl.DataFrame, arms: dict[str, str], base: str, meta: pl.DataFrame, store, rng) -> dict:
    """Per view, channel and arm: mean RR and paired delta against `base`, overall and by heavy-atom band."""
    out = {}
    for view, rows in views(frame, store).items():
        out[view] = {}
        for channel in CHANNELS:
            table = None
            for arm, prefix in arms.items():
                rr = per_query(rows, f"{prefix}{channel}").rename({"rr": arm})
                table = rr if table is None else table.join(rr, on="qid", validate="1:1")
            table = table.join(meta, on="qid", validate="1:1")
            cell = {}
            strata = [("all", table), *((name, table.filter(pl.col("n_heavy").is_between(lo, hi)))
                                        for lo, hi, name in BANDS)]
            if "np_db" in table.columns:
                strata += [("np_db", table.filter("np_db")), ("not_np_db", table.filter(~pl.col("np_db")))]
            for label, sub in strata:
                if sub.is_empty():
                    continue
                entry = {"n": len(sub), **{arm: float(sub[arm].mean()) for arm in arms}}
                for arm in arms:
                    if arm != base:
                        d = (sub[arm] - sub[base]).to_numpy()
                        entry[f"{arm}-{base}"] = {"mean": float(d.mean()),
                                                  "ci95": boot(d, sub["cluster"].to_numpy(), rng)}
                cell[label] = entry
            out[view][channel] = cell
    return out


def heavy_atoms(smiles: list[str]) -> list[int]:
    from rdkit import Chem

    return [Chem.MolFromSmiles(s).GetNumHeavyAtoms() for s in smiles]


def main() -> dict:
    rng = np.random.default_rng(20261121)
    store = IsomerStore.open(DATA / "e2s/isomers", unmasked=True)
    cohort = pl.read_parquet(GAP / "bench.parquet", columns=["qid", "n_heavy", "scaffold", "np_db"])
    meta_np = cohort.select("qid", "n_heavy", "np_db", pl.col("scaffold").alias("cluster"))
    report = {"checkpoint": CHECKPOINT}

    # np113: rows aligned to np-roster (one packed part).
    roster = with_flags(keyed(pl.read_parquet(MATCH / "np-roster.parquet")))
    np_arms = {"timstof": scores([MATCH / "np/score-0000"], None)}
    for d in ("qtof", "unknown", "orbitrap"):
        np_arms[d] = scores([MINE / f"np-{d}/score-0000"], d)
    np_arms = {k: v for k, v in np_arms.items() if v is not None}
    table = roster
    for arm, s in np_arms.items():
        assert s.select("qid", "ik14", "smiles").equals(roster.select("qid", "ik14", "smiles"))
        table = table.hstack(s.select(pl.col(CHANNELS).name.prefix(f"{arm}:")))
    prefixes = {arm: f"{arm}:" for arm in np_arms}
    catalogue = table.filter(pl.col("cat") | pl.col("is_true"))
    report["np113"] = {"np_db_share": float(cohort["np_db"].mean()),
                       "catalogue": compare(catalogue, prefixes, "timstof", meta_np, store, rng),
                       "all": {k: v for k, v in compare(table, prefixes, "timstof", meta_np, store, rng).items()
                               if k != "reps"}}

    # np76: the 2 x 2 on bench's swap roster (its catalogue rows), joined to the np113 scores by ordinal.
    swap = with_flags(keyed(pl.read_parquet(GAP / "qtof-roster.parquet")))
    q_arms = {"qtofspec:qtof": scores([GAP / "qtof-scores"], None),
              "qtofspec:timstof": scores([MINE / "qtofspec-timstof/score-0000"], "timstof"),
              "qtofspec:unknown": scores([MINE / "qtofspec-unknown/score-0000"], "unknown")}
    t76 = swap
    for arm, s in q_arms.items():
        if s is None:
            continue
        assert s.select("qid", "ik14", "smiles").equals(swap.select("qid", "ik14", "smiles"))
        t76 = t76.hstack(s.select(pl.col(CHANNELS).name.prefix(f"{arm}:")))
    tims_cols = [c for c in table.columns if c.split(":")[0] in np_arms and ":" in c]
    t76 = t76.join(table.select("ordinal", *(pl.col(c).alias(f"timsspec:{c}") for c in tims_cols)),
                   on="ordinal", how="left", validate="1:1", maintain_order="left")
    assert t76.select(pl.col("^timsspec:.*$").null_count()).sum_horizontal().item() == 0
    arms76 = {f"timsspec:{a}": f"timsspec:{a}:" for a in np_arms}
    arms76 |= {a: f"{a}:" for a, s in q_arms.items() if s is not None}
    report["np76"] = compare(t76, arms76, "timsspec:timstof", meta_np, store, rng)
    # The 2 x 2's other margin: on QTOF spectra, every token against the qtof token they were scored with.
    report["np76_vs_qtofspec"] = compare(t76, {a: p for a, p in arms76.items() if a.startswith("qtofspec:")},
                                         "qtofspec:qtof", meta_np, store, rng)

    # e180: catalogue roster, three packed parts.
    eroster = with_flags(keyed(pl.read_parquet(MATCH / "e180-catalogue-roster.parquet")))
    e_arms = {"timstof": scores([MATCH / f"e180/score-{i:04d}" for i in range(3)], None)}
    for d in ("qtof", "unknown"):
        e_arms[d] = scores([MINE / f"e180-{d}/score-{i:04d}" for i in range(3)], d)
    e_arms = {k: v for k, v in e_arms.items() if v is not None}
    et = eroster
    for arm, s in e_arms.items():
        assert s.select("qid", "ik14", "smiles").equals(eroster.select("qid", "ik14", "smiles"))
        et = et.hstack(s.select(pl.col(CHANNELS).name.prefix(f"{arm}:")))
    truths = et.filter("is_true").group_by("qid", maintain_order=True).first().select("qid", "smiles")
    meta_e = truths.with_columns(n_heavy=pl.Series(heavy_atoms(truths["smiles"].to_list())),
                                 cluster=pl.col("qid")).drop("smiles")
    report["e180"] = compare(et.filter(pl.col("cat") | pl.col("is_true")), {a: f"{a}:" for a in e_arms},
                             "timstof", meta_e, store, rng)
    report["inputs"] = inputs
    return report


if __name__ == "__main__":
    with usage.Scope(whole=True) as meter:
        result = main()
    result["scope"] = meter.report()
    receipt.write(OUT, result)
    print(json.dumps(result, indent=1)[:20000])
