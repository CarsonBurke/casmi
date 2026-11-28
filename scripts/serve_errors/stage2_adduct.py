"""v7-fix Stage 2 (e-m1 at the 300-round release rung on the release `mk` matrices) refit with and without the
query-level adduct mix (`casmi.chem.adduct_mix`), read out of fold by family on W1.

    python scripts/serve_errors/stage2_adduct.py extra      # W1 rows' adduct-mix columns
    python scripts/serve_errors/stage2_adduct.py fit        # control (e-m1-r300) and treatment (e-m1-r300:adduct)
    python scripts/serve_errors/stage2_adduct.py read       # paired per-query RR@25, family bootstrap, strata

The lab tree is a reflink clone of `data/tmp/ranker_20261121/release/mk` (`python -m casmi.disk clone`), the release
fit's own rows (every W1 row trains, out of fold by family). The control must reproduce the stored release OOF.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts/ranker"))
import lab  # noqa: E402

from casmi.chem import ADDUCT_MIX, adduct_mix  # noqa: E402

DATA = lab.DATA
OUT = DATA / "tmp/serve_errors_20261128"
TREE = OUT / "lab"
RELEASE = DATA / "tmp/ranker_20261121/release/mk"
EXTRA = OUT / "w1_adduct_mix.parquet"
CONTROL, TREAT = "e-m1-r300", "e-m1-r300:adduct"
RUNG = 300
WEIGHTS = DATA / "tmp/kaggle_v8_20261128/board_query_weights.parquet"

lab.LAB = TREE
lab.VARIANTS = TREE / "variants"
lab.ARMS[CONTROL] = replace(lab.ARMS["e-m1"], rounds=RUNG)


def w1_scans() -> pl.DataFrame:
    """(qid, adduct) for every W1 query scan: `q_spectra` are row positions in the corpus spectra table."""
    spectra = pl.read_parquet(DATA / "corpus/spectra.parquet", columns=["mol_id", "adduct"])
    q = pl.read_parquet(DATA / "eval_lists/v1/queries.parquet", columns=["qid", "mol_id", "q_spectra"])
    q = q.explode("q_spectra", empty_as_null=False)
    at = spectra[q["q_spectra"].to_numpy()]
    if not (at["mol_id"] == q["mol_id"]).all():
        raise ValueError("query scans are not the corpus rows their positions name")
    return q.select("qid").with_columns(at["adduct"])


def extra() -> None:
    mix = adduct_mix(w1_scans())
    rows = pl.read_parquet(TREE / "rows_full.parquet", columns=["qid", "ik14"])
    out = rows.join(mix.with_columns(pl.col("qid").cast(rows.schema["qid"])), on="qid", how="left",
                    maintain_order="left").unique(["qid", "ik14"], maintain_order=True)
    if out.select(ADDUCT_MIX).null_count().sum_horizontal().item():
        raise ValueError("a W1 shortlist query has no scans")
    out.write_parquet(EXTRA)
    print(mix.select(ADDUCT_MIX).mean(), flush=True)


def fit() -> None:
    if not (lab.VARIANTS / "adduct" / "prep.json").exists():
        lab.prep_columns("adduct", EXTRA, parent="", raw=True)
    for arm in (CONTROL, TREAT):
        lab.fit(arm)
    stored = np.load(RELEASE / "arms/e-m1-r300:mk/oof.npy", mmap_mode="r")
    ours = np.load(TREE / "arms" / CONTROL / "oof.npy", mmap_mode="r")
    ladder = json.loads((TREE / "arms" / CONTROL / "fit.json").read_text())["ladder"]
    stored_ladder = json.loads((RELEASE / "arms/e-m1-r300:mk/fit.json").read_text())["ladder"]
    gap = float(np.abs(ours[ladder.index(RUNG)] - stored[stored_ladder.index(RUNG)]).max())
    print(json.dumps({"control_vs_release_oof_max_abs": gap}), flush=True)


def query_rr(score: np.ndarray, rows: pl.DataFrame) -> pl.DataFrame:
    """Per query, expected RR@25 over tie orders of metric keys at their best drawing."""
    k = rows.with_columns(s=pl.Series(score)).group_by("qid", "mkey").agg(pl.col("s").max(), pl.col("is_true").any())
    t = k.filter("is_true").select("qid", ts="s")
    g = k.join(t, on="qid").group_by("qid").agg(above=(pl.col("s") > pl.col("ts")).sum(),
                                               ties=((pl.col("s") == pl.col("ts")) & ~pl.col("is_true")).sum())
    above, ties = g["above"].to_numpy(), g["ties"].to_numpy()
    rr = np.array([np.mean([1 / (a + 1 + j) if a + 1 + j <= 25 else 0.0 for j in range(t + 1)])
                   for a, t in zip(above, ties, strict=True)])
    return pl.DataFrame({"qid": g["qid"], "rr": rr})


def read(draws: int = 2000) -> dict:
    rows = pl.read_parquet(TREE / "rows_full.parquet", columns=["qid", "is_true", "mkey"])
    arms = {}
    for arm in (CONTROL, TREAT):
        ladder = json.loads((TREE / "arms" / arm / "fit.json").read_text())["ladder"]
        arms[arm] = np.asarray(np.load(TREE / "arms" / arm / "oof.npy", mmap_mode="r")[ladder.index(RUNG)])
    q = pl.read_parquet(TREE / "queries.parquet", columns=["qid", "pool", "cls", "family"])
    q = q.join(pl.read_parquet(WEIGHTS, columns=["qid", "weight"]), on="qid", how="left")
    mix = pl.read_parquet(EXTRA).unique("qid").select("qid", *ADDUCT_MIX)
    mass = pl.read_parquet(DATA / "tmp/kaggle_v8_20261128/protocol_panel/w1_protocol_cells.parquet",
                           columns=["qid", "heavy"])
    for name, score in arms.items():
        q = q.join(query_rr(score, rows).rename({"rr": name}), on="qid", how="left")
    q = q.join(mix, on="qid", how="left").join(mass, on="qid", how="left").with_columns(
        pl.col(CONTROL, TREAT).fill_null(0.0), pl.col("weight").fill_null(0.0))
    fam = q["family"].to_numpy()
    uniq, inv = np.unique(fam, return_inverse=True)
    rng = np.random.default_rng(0)
    counts = rng.multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)), size=draws)  # family resamples
    strata = {
        "all": pl.col("qid").is_not_null(), "protonated_only": pl.col("ad_protonated") == 1, "no_protonated": pl.col("ad_protonated") == 0,
        "pure_sodium": pl.col("ad_sodium") == 1, "any_sodium": pl.col("ad_sodium") > 0, "heavy": pl.col("heavy"),
    }
    out = {"arms": [CONTROL, TREAT], "rung": RUNG, "draws": draws}
    for label, expr in strata.items():
        m = q.select(expr.fill_null(False).alias("m"))["m"].to_numpy()
        a, b, w = q[CONTROL].to_numpy(), q[TREAT].to_numpy(), q["weight"].to_numpy()
        res = {"n": int(m.sum())}
        for kind, wt in (("plain", np.ones(len(q))), ("chemistry", w)):
            wm = wt * m
            fw = np.bincount(inv, wm, len(uniq))
            fa, fb = np.bincount(inv, wm * a, len(uniq)), np.bincount(inv, wm * b, len(uniq))
            boot = (counts @ (fb - fa)) / np.maximum(counts @ fw, 1e-12)
            res[kind] = {"control": float(fa.sum() / fw.sum()), "treatment": float(fb.sum() / fw.sum()),
                         "delta": float((fb - fa).sum() / fw.sum()),
                         "ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]}
        out[label] = res
    (OUT / "stage2_adduct_read.json").write_text(json.dumps(out, indent=1) + "\n")
    q.select("qid", "pool", "cls", "family", "weight", CONTROL, TREAT).write_parquet(OUT / "stage2_adduct_w1_rr.parquet")
    print(json.dumps(out, indent=1), flush=True)
    return out


H1_RUN = DATA / "tmp/lead/h1e2e/run"
H1_SHELF = DATA / "tmp/ranker_union_20261128/incumbent-plus/h1-shelf/queries.parquet"


def ensemble(arm_dir: Path, frame: pl.DataFrame) -> np.ndarray:
    """The served read: mean of the five fold boosters, each fed its own feature order."""
    import lightgbm as lgb

    boosters = [lgb.Booster(model_file=str(arm_dir / f"fold{f}.txt")) for f in range(lab.FOLDS)]
    out = np.zeros(frame.height)
    for b in boosters:
        out += b.predict(frame.select(b.feature_name()).cast(pl.Float32).to_numpy(), num_threads=lab.THREADS)
    return out / len(boosters)


def paired(a: np.ndarray, b: np.ndarray, fam: np.ndarray, mask: np.ndarray, draws: int = 5000) -> dict:
    uniq, inv = np.unique(fam[mask], return_inverse=True)
    d = np.bincount(inv, (b - a)[mask], len(uniq))
    n = np.bincount(inv, minlength=len(uniq)).astype(float)
    counts = np.random.default_rng(0).multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)), size=draws)
    boot = (counts @ d) / (counts @ n)
    return {"n": int(mask.sum()), "control": float(a[mask].mean()), "treatment": float(b[mask].mean()),
            "delta": float(d.sum() / n.sum()), "ci95": [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))]}


def h1() -> dict:
    """H1 K128 v7-fix shortlist (the archived Stage-2 dump), re-featurised by the frozen v7-fix rank.py, scored by the
    control and treatment ensembles; the served booster's score is reproduced first."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("v7fix_rank", H1_RUN / "tree/src/casmi/rank.py")
    rank = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rank)
    base = pl.read_parquet(H1_RUN / "stage2/3308800-0.parquet").drop("pc_sids", "is_true")
    frame, _ = rank.features(base)
    served = ensemble(H1_RUN / "tree/data/models/ranker_s2", frame)
    parity = float(np.abs(served - base["stage2_score"].to_numpy()).max())
    scans = pl.read_parquet(H1_RUN / "tree/data/test/spectra.parquet", columns=["mol_id", "adduct"])
    mix = adduct_mix(scans.rename({"mol_id": "qid"}))
    frame = frame.join(mix.rename({c: f"adduct.{c}" for c in ADDUCT_MIX}).with_columns(
        pl.col("qid").cast(frame.schema["qid"])), on="qid", how="left", maintain_order="left")
    shelf = pl.read_parquet(H1_SHELF, columns=["qid", "truth_key", "family", "has_na", "physical_neutral_mass"])
    rows = base.select("qid", "ik14").join(shelf.select("qid", "truth_key").with_columns(
        pl.col("qid").cast(base.schema["qid"])), on="qid", how="left", maintain_order="left").select(
        "qid", mkey="ik14", is_true=pl.col("ik14") == pl.col("truth_key"))
    scores = {"served": served, CONTROL: ensemble(TREE / "arms" / CONTROL, frame),
              TREAT: ensemble(TREE / "arms" / TREAT, frame)}
    q = shelf.with_columns(pl.col("qid").cast(base.schema["qid"]))
    for name, s in scores.items():
        q = q.join(query_rr(s, rows).rename({"rr": name}), on="qid", how="left")
    q = q.join(mix.with_columns(pl.col("qid").cast(q.schema["qid"])), on="qid", how="left").with_columns(
        pl.col("served", CONTROL, TREAT).fill_null(0.0))
    fam = q["family"].to_numpy()
    a, b = q[CONTROL].to_numpy(), q[TREAT].to_numpy()
    strata = {"all": np.ones(q.height, bool), "pure_sodium": (q["ad_sodium"] == 1).to_numpy(),
              "no_protonated": (q["ad_protonated"] == 0).to_numpy(), "protonated_only": (q["ad_protonated"] == 1).to_numpy(),
              "heavy": (q["physical_neutral_mass"] >= 550).to_numpy()}
    out = {"served_parity_max_abs": parity, "served_mrr": float(q["served"].mean()),
           "vs_served": paired(q["served"].to_numpy(), b, fam, strata["all"]),
           **{k: paired(a, b, fam, m) for k, m in strata.items() if m.any()}}
    (OUT / "stage2_adduct_h1.json").write_text(json.dumps(out, indent=1) + "\n")
    q.write_parquet(OUT / "stage2_adduct_h1_rr.parquet")
    print(json.dumps(out, indent=1), flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=("extra", "fit", "read", "h1"))
    stage = ap.parse_args().stage
    {"extra": extra, "fit": fit, "read": read, "h1": h1}[stage]()


if __name__ == "__main__":
    main()
