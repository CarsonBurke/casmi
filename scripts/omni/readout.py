from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from zlib import crc32

os.environ.setdefault("POLARS_MAX_THREADS", "6")

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

M = Path(__file__).resolve().parents[2]

from casmi import usage  # noqa: E402
from casmi import rank  # noqa: E402
from casmi.bench import Bench  # noqa: E402
from casmi.bench.__main__ import paired_intervals, query_rr  # noqa: E402
from casmi.data.splits import CLASS_MIX  # noqa: E402
from casmi.fusion import fused  # noqa: E402
from casmi.queries import read_queries  # noqa: E402

DATA = M / "data"
S2 = DATA / "tmp/anatomy_20261120/s2"
OMNI_TABLES = (DATA / "e2s/omni/w1", DATA / "e2s/omni/w1-rest", DATA / "e2s/omni/w1-fix")
REREAD = DATA / "tmp/dc2_20261120/read/served_reread/eval.parquet"
CONFIRMATION = DATA / "splits/panel_enveda_ext_frozen.parquet"
NEIGHBOUR_ANALOGS = DATA / "tmp/omnifull_20261120/anb.parquet"
NEIGHBOUR_ANALOGS_MK = DATA / "tmp/omnifull_20261120/anb_mk.parquet"
LIB_LR = DATA / "tmp/librival_20261121/continuous/evidence"
LIBMATCH_CALIB = DATA / "libmatch/calib/v1"
OUT = DATA / "tmp/omnifull_20261120/readout"
FOLDS = 5
STAGE2_POOLS = {"np": 1.0, "pub": 1.0}
OMNI_CHANNELS = {"score": "omni_total", "ll": "omni_ll", "r_cell": "omni_r_cell", "r_list": "omni_r_list",
                 "prior": "omni_prior", "spec_max": "omni_spec_max", "spec_mean": "omni_spec_mean",
                 "spec_min": "omni_spec_min", "n_spec": "spec_n"}
FORM = {"ppm", "abs_ppm", "query_mass", "n_cands", "n_formulas", "formula_isomers", "formula_share"}


def bench() -> Bench:
    return Bench(DATA / "bench/v3/dev", DATA)


def shortlist_index(b: Bench) -> tuple[np.ndarray, np.ndarray]:
    rows = np.load(S2 / "pool_row.npy")
    pr = b.rows["pool_row"]
    listed = np.flatnonzero(pr >= 0)
    idx = np.searchsorted(rows, pr[listed])
    assert (rows[idx] == pr[listed]).all()
    return listed, idx


def c2_columns(b: Bench, n: int) -> pl.DataFrame:
    listed, idx = shortlist_index(b)
    qi = np.repeat(np.arange(b.queries.height), np.diff(b.query_off))
    qid = b.queries["qid"].to_numpy()[qi].astype(np.uint32)
    reread = pl.read_parquet(REREAD).with_columns(pl.col("drawing_id").cast(pl.UInt32))
    per_key = (pl.DataFrame({"qid": qid, "drawing_id": b.rows["drawing_id"].astype(np.uint32), "key": b.rows["key"]})
               .join(reread, on=["qid", "drawing_id"], how="inner", validate="m:1")
               .group_by("qid", "key").agg(pmi=(pl.col("q_cond") - pl.col("q_prior")).mean(),
                                           prior=pl.col("q_prior").mean()))
    t = pl.DataFrame({"i": idx, "qid": qid[listed], "key": b.rows["key"][listed], "q": b.rows["q"][listed],
                      "predicted": b.rows["predicted_formula"][listed]})
    t = t.join(per_key, on=["qid", "key"], how="left", validate="m:1").sort("i")
    assert t["i"].to_list() == list(range(n)), "a shortlist row without its bench row"
    blind = pl.col("predicted")
    return t.select(c2_q=pl.col("q").fill_nan(None), c2_pmi=pl.when(blind).then("pmi"),
                    c2_prior=pl.when(blind).then("prior"))


def lm_columns(lists: str, list_qid: pl.DataFrame, fit_on: tuple[str, ...]) -> pl.DataFrame:
    from casmi.libmatch import calib
    from casmi.libmatch.lists import OUT as LISTS, Lists, structures

    cache = OUT / "libmatch"
    cache.mkdir(parents=True, exist_ok=True)
    for name in (*fit_on, lists):
        if not (cache / f"{name}_cond.parquet").exists() and (LIBMATCH_CALIB / f"{name}_cond.parquet").exists():
            (cache / f"{name}_cond.parquet").symlink_to(LIBMATCH_CALIB / f"{name}_cond.parquet")
    model = calib.LLR("reader").fit(pl.concat([calib.cells(calib.evidence(n, cache)) for n in fit_on]))
    target = calib.cells(calib.evidence(lists, cache))
    lst = Lists.load(LISTS / lists)
    n = np.diff(lst.c_off)
    keys = structures().select("key", "key_id").unique("key_id")
    cand = (pl.DataFrame({"li": np.repeat(np.arange(len(lst)), n).astype(np.int64),
                          "ci": (np.arange(n.sum()) - np.repeat(lst.c_off[:-1], n)).astype(np.int64),
                          "key_id": lst.c_key.astype(np.int32)})
            .join(keys, on="key_id", how="left", validate="m:1"))
    assert cand["key"].null_count() == 0
    return (target.select("li", "ci").with_columns(lm_llr=pl.Series(model(target)))
            .join(cand, on=["li", "ci"], how="inner", validate="1:1")
            .join(list_qid, on="li", how="inner", validate="m:1")
            .group_by("qid", ik14="key").agg(pl.col("lm_llr").max()))


def bench_lm(b: Bench, fit_on: tuple[str, ...] | None = None) -> pl.DataFrame:
    from casmi.libmatch import calib

    meta = pl.read_parquet(DATA / "libmatch/lists/bench_rivals_v2/meta.parquet")
    assert (meta["query_id"] == b.queries["query_id"]).all()
    return lm_columns("bench_rivals_v2", meta.select(li="list_id", qid=pl.col("qid").cast(pl.UInt32)),
                      fit_on or calib.SERIES)


def panel_lm(answers: pl.DataFrame, fit_on: tuple[str, ...] | None = None) -> pl.DataFrame:
    from casmi.libmatch import calib

    name = "enveda-series_rivals_served_v2"
    meta = pl.read_parquet(DATA / f"libmatch/lists/{name}/meta.parquet")
    placed = meta.join(answers.select("qid", "key", panel_formula="formula"), on="key", how="inner",
                       validate="1:1", suffix="_panel")
    assert (placed["formula"] == placed["panel_formula"]).all() and placed.height == meta.height
    return lm_columns(name, placed.select(li="list_id", qid="qid_panel"), fit_on or calib.SERIES)


def assemble(omni: str | None) -> Path:
    out = OUT / f"cands_{omni or 'base'}.parquet"
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    if omni is None:
        cands = pl.read_parquet(S2 / "cands.parquet")
        assert cands["qid"].is_sorted()
        cands = pl.concat([cands, c2_columns(bench(), cands.height)], how="horizontal")
        cands = cands.join(bench_lm(bench()), on=rank.KEYS, how="left", validate="1:1", maintain_order="left")
    else:
        cands = pl.read_parquet(assemble(None))
        ch = (pl.concat([pl.read_parquet(t / "scores" / f"{omni}_channels.parquet") for t in OMNI_TABLES])
              .filter(pl.col("score").is_not_null()).unique(rank.KEYS, keep="last", maintain_order=True)
              .select("qid", "ik14", *[pl.col(k).cast(pl.Float64).alias(v) for k, v in OMNI_CHANNELS.items()]))
        cands = cands.join(ch, on=rank.KEYS, how="left", validate="1:1", maintain_order="left")
        missing = cands["omni_total"].is_null().mean()
        assert missing < 0.01, f"omni {omni} leaves {missing:.1%} of the shortlist unscored"
    cands.write_parquet(out)
    return out


def candidates(net: str | None, columns: list[str] | None = None, neighbour: Path = NEIGHBOUR_ANALOGS) -> pl.DataFrame:
    anb_cols = pl.read_parquet_schema(neighbour).keys() - {"qid", "ik14"}
    own = None if columns is None else list(dict.fromkeys(["qid", "ik14", *(c for c in columns if c not in anb_cols)]))
    cands = pl.read_parquet(assemble(net), columns=own)
    anb = pl.read_parquet(neighbour, columns=None if columns is None else
                          ["qid", "ik14", *(c for c in columns if c in anb_cols)])
    assert anb.height == cands.height and (anb["qid"] == cands["qid"]).all() and (anb["ik14"] == cands["ik14"]).all()
    return pl.concat([cands, anb.drop("qid", "ik14")], how="horizontal")


def shortlist_keys(b: Bench, cands: pl.DataFrame) -> pl.Series:
    listed, idx = shortlist_index(b)
    assert len(idx) == cands.height and np.array_equal(np.sort(idx), np.arange(cands.height))
    rows = np.empty(cands.height, np.int64)
    rows[idx] = listed
    owner = np.searchsorted(b.query_off[1:], rows, side="right")
    assert np.array_equal(cands["qid"].to_numpy(), b.queries["qid"].to_numpy()[owner])
    return pl.Series("key", np.asarray(b.rows["key"])[rows].astype(str))


def with_ref_lr(cands: pl.DataFrame, keys: pl.Series, table: Path) -> pl.DataFrame:
    lr = pl.read_parquet(table)
    assert lr.schema == pl.Schema({"qid": pl.UInt32, "key": pl.String, "lib_lr": pl.Float32}), lr.schema
    assert lr["lib_lr"].is_finite().all() and not (lr["key"] == "").any()
    ref = (cands.select("qid").with_columns(keys)
           .join(lr, on=["qid", "key"], how="left", validate="m:1", maintain_order="left")["lib_lr"])
    return cands.with_columns(ref_lr=ref)


def network_of(arm: "Arm", omni: str) -> str | None:
    return omni if {"OMNI", "OMNIP"} & set(arm.keep) else None


def fold_map(b: Bench) -> pl.DataFrame:
    f = b.queries.select("qid", "truth_formula")
    return f.select(pl.col("qid"), fold=pl.Series([
        (crc32(t.encode()) if t else int(q)) % FOLDS for q, t in f.iter_rows()], dtype=pl.Int64))


def trainable(b: Bench) -> np.ndarray:
    from casmi.data.held_panels import exclusion

    held = exclusion(corpus=DATA / "corpus")
    q = b.queries
    spectrum_row = b.scan_meta["spectrum_row"].to_numpy()
    scan_query = np.repeat(np.arange(q.height), np.diff(b.scan_off))
    held_scan = np.bincount(scan_query[held.spectra[spectrum_row]], minlength=q.height) > 0
    conf = pl.read_parquet(CONFIRMATION, columns=["key", "formula"])
    keys = pl.concat([held.keys, conf["key"]]).unique()
    out = ~(q["truth_key"].is_in(keys.implode()).fill_null(False).to_numpy()
            | np.isin(q["mol_id"].to_numpy(), held.mols) | held_scan
            | q["truth_formula"].is_in(conf["formula"].unique().implode()).fill_null(False).to_numpy())
    return out


def held_rows(b: Bench, cands: pl.DataFrame) -> np.ndarray:
    from casmi.data.held_panels import exclusion

    keys = np.asarray(pl.concat([exclusion(corpus=DATA / "corpus").keys,
                                 pl.read_parquet(CONFIRMATION, columns=["key"])["key"]]).unique().to_numpy(), "S14")
    listed, idx = shortlist_index(b)
    assert len(idx) == cands.height and np.array_equal(np.sort(idx), np.arange(cands.height))
    by_key = np.zeros(cands.height, bool)
    by_key[idx] = np.isin(np.asarray(b.rows["key"])[listed], keys)
    return by_key | np.isin(cands["ik14"].to_numpy().astype("S14"), keys)


def families(names: list[str]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {k: [] for k in
                                 ("INV", "GUID", "FWD", "FWDR", "OMNI", "OMNIP", "PMI", "C2P", "C2Q", "LIB", "ANA", "ANB", "ANS", "LR", "LM",
                                  "FORM", "PRIOR")}
    for n in names:
        fam = ("INV" if n.startswith(("inv_", "xe_", "joint_")) else
               "GUID" if n.startswith(("guided", "log_guided")) else
               "FWDR" if n.startswith("fwd_readout") else
               "FWD" if n.startswith("fwd_") else
               "OMNIP" if n.startswith("omni_prior") else
               "OMNI" if n.startswith("omni_") or n == "spec_n" else
               "PMI" if n.startswith("c2_pmi") else
               "C2P" if n.startswith("c2_prior") else
               "C2Q" if n.startswith("c2_q") else
               "LIB" if n.startswith("lib_") else
               "ANS" if n.startswith("ana_self") else
               "ANB" if n.startswith("anb_") else
               "ANA" if n.startswith("ana_") else
               "LR" if n.startswith("ref_lr") else
               "LM" if n.startswith("lm_") else
               "FORM" if n in FORM else "PRIOR")
        out[fam].append(n)
    return out


LIBRARY = ("LIB", "ANA")
STAGE2 = ("INV", "GUID", "FWD", "FWDR", "PRIOR", *LIBRARY, "FORM")
EVIDENCE = ("OMNI", "PMI", "FORM")
OMNI_CORE = ("OMNI", "OMNIP", "PMI", "C2P", "C2Q", "PRIOR", *LIBRARY, "FORM")
SPECTRAL_FAMILIES = ("OMNI", "PMI", *LIBRARY, "ANB", "ANS", "LR", "LM", "FORM", "INV", "GUID", "FWD", "FWDR")


@dataclass(frozen=True)
class Arm:
    keep: tuple[str, ...]
    constraints: str | tuple[str | tuple[str, ...], str | tuple[str, ...]] | None = None
    objective: str = "lambdarank"
    pools: dict = field(default_factory=lambda: dict(STAGE2_POOLS))
    balance: bool = False
    class_mix: dict = field(default_factory=lambda: dict(CLASS_MIX))
    neighbour: Path = NEIGHBOUR_ANALOGS


E180 = {"np": 1.0, "pub": 1.0, "e180": 1.0}
HIDDEN_MIX = {c: v / 0.96 for c, v in {"C1": 0.22, "C2": 0.55, "C3": 0.19}.items()}
S2O_LM = tuple(f for f in STAGE2 if f != "LIB") + ("LM", "OMNI")
ARMS = {
    "S2": Arm(STAGE2),
    "A1": Arm(OMNI_CORE),
    "A2": Arm(("OMNI", "OMNIP", "PRIOR", *LIBRARY, "FORM")),
    "A3": Arm(OMNI_CORE + ("INV", "GUID")),
    "A4": Arm(STAGE2 + ("OMNI", "OMNIP", "PMI", "C2P", "C2Q")),
    "A5": Arm(("OMNI", "OMNIP", "PMI", "C2P", "C2Q", "FORM")),
    "A6": Arm(OMNI_CORE, "additive"),
    "A1x": Arm(OMNI_CORE, objective="rank_xendcg"),
    "S2e": Arm(STAGE2, pools=E180),
    "A1e": Arm(OMNI_CORE, pools=E180),
    "A2e": Arm(("OMNI", "OMNIP", "PRIOR", *LIBRARY, "FORM"), pools=E180),
    "E": Arm(("OMNI", "PMI", "FORM")),
    "E+P": Arm(OMNI_CORE, "evidence|prior"),
    "A1-c2p": Arm(("OMNI", "OMNIP", "PMI", "C2Q", "PRIOR", *LIBRARY, "FORM")),
    "O": Arm(("OMNI", "FORM")),
    "Oe": Arm(("OMNI", "FORM"), pools=E180),
    "P": Arm(("PRIOR", *LIBRARY, "FORM")),
    "Es": Arm(("OMNI", "PMI", *LIBRARY, "FORM")),
    "Ps": Arm(("PRIOR",)),
    "Psc": Arm(("PRIOR", "C2P")),
    "Es+Ps": Arm(("OMNI", "PMI", *LIBRARY, "FORM", "PRIOR", "C2P"), "split"),
    "Es*Ps": Arm(("OMNI", "PMI", *LIBRARY, "FORM", "PRIOR", "C2P")),
    "Os+Ps": Arm(("OMNI", *LIBRARY, "FORM", "PRIOR"), "split"),
    "Os": Arm(("OMNI", *LIBRARY, "FORM")),
    "Ose": Arm(("OMNI", *LIBRARY, "FORM"), pools=E180),
    "Os+Pse": Arm(("OMNI", *LIBRARY, "FORM", "PRIOR"), "split", pools=E180),
    "S2b": Arm(STAGE2, balance=True),
    "Eb": Arm(("OMNI", "PMI", "FORM"), balance=True),
    "A2b": Arm(("OMNI", "OMNIP", "PRIOR", *LIBRARY, "FORM"), balance=True),
    "F": Arm(("FWD", "FORM")),
    "Fr": Arm(("FWD", "FWDR", "FORM")),
    "Pe": Arm(("PRIOR", *LIBRARY, "FORM"), pools=E180),
    "S2o": Arm(STAGE2 + ("OMNI",)),
    "S2o-lm": Arm(S2O_LM),
    "S2-lm": Arm(tuple(f for f in STAGE2 if f != "LIB") + ("LM",)),
    "A2-lm": Arm(("OMNI", "PRIOR", "ANA", "LM", "FORM")),
    "N1": Arm(("INV", "GUID", "FORM")),
    "N2": Arm(("INV", "GUID", "FWD", "FWDR", "OMNI", "FORM")),
    "N3": Arm(("INV", "GUID", "FWD", "FWDR", "OMNI", "ANA", "LM", "FORM")),
    "N1-g": Arm(("INV", "FORM")),
    "N2-g": Arm(("INV", "FWD", "FWDR", "OMNI", "FORM")),
    "N1-gp": Arm(("INV", "PRIOR", "FORM")),
    "N1-p": Arm(("INV", "GUID", "PRIOR", "FORM")),
    "S2o-nb": Arm(tuple("ANB" if f == "ANA" else f for f in S2O_LM)),
    "S2o-nbs": Arm(tuple("ANB" if f == "ANA" else f for f in S2O_LM) + ("ANS",)),
    "S2o-nbL": Arm(tuple("ANB" if f == "ANA" else f for f in STAGE2 + ("OMNI",))),
    "S2o-nbL-mk": Arm(tuple("ANB" if f == "ANA" else f for f in STAGE2 + ("OMNI",)), neighbour=NEIGHBOUR_ANALOGS_MK),
    "S2o-nbL-mk-lr": Arm(tuple("ANB" if f == "ANA" else f for f in STAGE2 + ("OMNI", "LR")),
                         neighbour=NEIGHBOUR_ANALOGS_MK),
    "S2o-nbLq": Arm(tuple("ANB" if f == "ANA" else f for f in STAGE2 + ("OMNI", "C2Q"))),
    "S2o-nbLh": Arm(tuple("ANB" if f == "ANA" else f for f in STAGE2 + ("OMNI",)), class_mix=HIDDEN_MIX),
    "S2o-nbLqh": Arm(tuple("ANB" if f == "ANA" else f for f in STAGE2 + ("OMNI", "C2Q")), class_mix=HIDDEN_MIX),
    "A4h": Arm(STAGE2 + ("OMNI", "OMNIP", "PMI", "C2P", "C2Q"), class_mix=HIDDEN_MIX),
    "S2oh": Arm(STAGE2 + ("OMNI",), class_mix=HIDDEN_MIX),
    "A1h": Arm(OMNI_CORE, class_mix=HIDDEN_MIX),
    "S2h": Arm(STAGE2, class_mix=HIDDEN_MIX),
    "A1-omni*prior": Arm(OMNI_CORE, ("OMNI", "PRIOR")),
    "A1-pmi*prior": Arm(OMNI_CORE, ("PMI", "PRIOR")),
    "A1-omni*pmi": Arm(OMNI_CORE, ("OMNI", "PMI")),
    "A1-omni*form": Arm(OMNI_CORE, ("OMNI", "FORM")),
    "A1-omni*lib": Arm(OMNI_CORE, ("OMNI", LIBRARY)),
    "A1-pmi*c2p": Arm(OMNI_CORE, ("PMI", "C2P")),
}


def arm_features(arm: Arm, names: list[str]) -> tuple[list[str], dict]:
    fam = families(names)
    kept = [n for n in names if any(n in fam[f] for f in arm.keep)]
    drop = [n for n in names if n not in kept]
    params: dict = {"objective": arm.objective}
    if arm.objective != "lambdarank":
        params |= {"metric": "ndcg"}
    if arm.constraints == "evidence|prior":
        ev = {n for f in EVIDENCE for n in fam[f]}
        params["interaction_constraints"] = [[i for i, n in enumerate(kept) if n in ev],
                                             [i for i, n in enumerate(kept) if n not in ev]]
    elif arm.constraints == "split":
        ev = {n for f in arm.keep if f in SPECTRAL_FAMILIES for n in fam[f]}
        params["interaction_constraints"] = [[i for i, n in enumerate(kept) if n in ev],
                                             [i for i, n in enumerate(kept) if n not in ev]]
    elif arm.constraints == "additive":
        params["interaction_constraints"] = [[kept.index(n) for n in fam[f]] for f in arm.keep if fam[f]]
    elif arm.constraints is not None:
        a, c = ({n for f in ((g,) if isinstance(g, str) else g) for n in fam[f]} for g in arm.constraints)
        params["interaction_constraints"] = [[i for i, n in enumerate(kept) if n not in a],
                                             [i for i, n in enumerate(kept) if n not in c]]
    return drop, params


def membership_cell(cands: pl.DataFrame) -> pl.Expr:
    from casmi.eval.report import POPULARITY_EDGES, popularity_bin, prior_score

    member = (pl.col("in_coconut") | pl.col("in_lotus")).fill_null(False).cast(pl.Int32)
    return member * len(POPULARITY_EDGES) + popularity_bin(prior_score())


def membership_scale(cands: pl.DataFrame, queries: pl.DataFrame, pools: dict) -> pl.DataFrame:
    from casmi.eval.report import POPULARITY_EDGES, query_weights

    cells = 2 * len(POPULARITY_EDGES)
    t = (cands.select("qid", "formula", "is_true", cell=membership_cell(cands))
         .filter(pl.col("qid").is_in(queries["qid"].implode())))
    truth = t.filter("is_true").group_by("qid").agg(pl.col("cell").max(), pl.col("formula").first())
    rivals = (t.filter(~pl.col("is_true")).join(truth.select("qid", "formula"), on=["qid", "formula"])
              .group_by("qid", "cell").len().with_columns(share=pl.col("len") / pl.col("len").sum().over("qid")))
    p_truth = np.bincount(truth["cell"].to_numpy(), minlength=cells) + 1.0
    p_rival = np.bincount(rivals["cell"].to_numpy(), rivals["share"].to_numpy(), minlength=cells) + 1.0
    ratio = (p_rival / p_rival.sum()) / (p_truth / p_truth.sum())
    base = query_weights(queries, pl.read_parquet(S2 / "popularity.parquet"), pools=pools, class_mix=CLASS_MIX)
    q = (truth.select("qid", scale=pl.col("cell").map_elements(lambda c: float(ratio[c]), return_dtype=pl.Float64))
         .join(base, on="qid").join(queries.select("qid", "cls"), on="qid"))
    q = q.with_columns(scale=pl.col("scale") * pl.col("w").sum().over("cls") / (pl.col("w") * pl.col("scale")).sum().over("cls"))
    print("membership cells (member x popularity): p_truth", np.round(p_truth / p_truth.sum(), 3).tolist(),
          "p_rival", np.round(p_rival / p_rival.sum(), 3).tolist(), flush=True)
    return q.select("qid", "scale")


def arm_candidates(arm: Arm, net: str | None, b: Bench, release: bool = False) -> tuple[pl.DataFrame, pl.DataFrame]:
    cands = candidates(net, neighbour=arm.neighbour)
    if "LR" not in arm.keep:
        return cands, cands
    keys = shortlist_keys(b, cands)
    scored = with_ref_lr(cands, keys, LIB_LR / "bench_lr.parquet")
    return scored, scored if release else with_ref_lr(cands, keys, LIB_LR / "bench_lr_fit.parquet")


def fit_dir(arm: Arm, omni: str, release: bool = False) -> Path:
    out = OUT / (network_of(arm, omni) or "base")
    return out / "release" if release else out


def fit(omni: str, name: str, release: bool = False) -> None:
    arm = ARMS[name]
    net = network_of(arm, omni)
    out = fit_dir(arm, omni, release)
    out.mkdir(parents=True, exist_ok=True)
    if (out / f"{name}.npy").exists():
        return
    t0 = time.time()
    with usage.Scope(whole=True) as scope:
        b = bench()
        cands, train = arm_candidates(arm, net, b, release)
        folds = fold_map(b)
        ok = b.queries["qid"] if release else b.queries["qid"].filter(pl.Series(trainable(b)))
        queries = read_queries(DATA / "splits/queries.parquet")
        drop, params = arm_features(arm, rank.features(cands.head(0))[1])
        train_q = queries.filter(pl.col("qid").is_in(ok.implode()))
        scale = membership_scale(cands, train_q, arm.pools) if arm.balance else None
        held = np.zeros(cands.height, bool) if release else held_rows(b, cands)
        boosters = rank.fit_boosters(
            train.filter(~pl.Series(held)), train_q, FOLDS, 600, params=params, max_neg=2000,
            drop=tuple(drop), pools=arm.pools, non_np_share=0.22, hard_neg=500, hard_by="joint_mean",
            popularity=pl.read_parquet(S2 / "popularity.parquet"), class_mix=arm.class_mix, fold_map=folds,
            query_scale=scale)
        del train
        oof, _ = rank.score_oof(cands, boosters, fold_map=folds)
    np.save(out / f"{name}.npy", oof)
    for f, booster in enumerate(boosters):
        booster.save_model(str(out / f"{name}_fold{f}.txt"))
    rec = {"arm": name, "spec": {"keep": arm.keep, "constraints": arm.constraints, "objective": arm.objective,
                                 "pools": arm.pools, "balance": arm.balance, "class_mix": arm.class_mix,
                                 "neighbour": str(arm.neighbour), "release": release},
           "features": boosters[0].feature_name(), "trained_queries": int(ok.len()),
           "held_rows_dropped": int(held.sum()), "wall_s": time.time() - t0,
           "usage": scope.report()}
    (out / f"{name}.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")
    print(json.dumps({k: v for k, v in rec.items() if k != "features"}, default=str), flush=True)


def oof_scores(name: str, omni: str) -> np.ndarray:
    if name in ARMS:
        return np.load(OUT / (network_of(ARMS[name], omni) or "base") / f"{name}.npy")
    arm = name.split("[")[0].split("~")[0]
    return np.load(OUT / (network_of(ARMS[arm], omni) or "base") / "fused" / f"{name}.npy")


def tree_sides(booster, evidence: set[str]) -> tuple[np.ndarray, np.ndarray]:
    trees = booster.dump_model()["tree_info"]
    names = booster.feature_name()
    side = np.zeros(len(trees), bool)
    values = np.full((len(trees), max(t["num_leaves"] for t in trees)), np.nan)
    for t, tree in enumerate(trees):
        used, stack = set(), [tree["tree_structure"]]
        while stack:
            node = stack.pop()
            if "leaf_value" in node:
                values[t, node.get("leaf_index", 0)] = node["leaf_value"]
            else:
                used.add(names[node["split_feature"]])
                stack += [node["left_child"], node["right_child"]]
        if used & evidence and used - evidence:
            raise ValueError(f"tree {t} reads both sides: {sorted(used)}")
        side[t] = not used - evidence
    return side, values


def terms(omni: str, name: str) -> None:
    import lightgbm as lgb

    arm = ARMS[name]
    if arm.constraints not in ("split", "evidence|prior"):
        raise ValueError(f"arm {name} is not a two-term arm")
    net = network_of(arm, omni)
    out = OUT / (net or "base")
    boosters = [lgb.Booster(model_file=str(out / f"{name}_fold{f}.txt")) for f in range(FOLDS)]
    names = boosters[0].feature_name()
    fam = families(names)
    ev_fams = SPECTRAL_FAMILIES if arm.constraints == "split" else EVIDENCE
    evidence = {n for f in ev_fams for n in fam[f]}
    sides = [tree_sides(b, evidence) for b in boosters]
    cands = arm_candidates(arm, net, bench())[0]
    fold = rank.folds_of(cands["qid"].to_numpy(), fold_map(bench()), FOLDS)
    e, p = np.full(len(cands), np.nan), np.full(len(cands), np.nan)
    threads = int(os.environ["POLARS_MAX_THREADS"])
    for rows, _, m in rank.feature_blocks(cands, names):
        for f in range(FOLDS):
            sel = fold[rows] == f
            if sel.any():
                side, values = sides[f]
                leaf = boosters[f].predict(m[sel], pred_leaf=True, num_threads=threads).astype(np.intp)
                v = values[np.arange(len(side)), leaf]
                e[rows[sel]] = v[:, side].sum(1)
                p[rows[sel]] = v[:, ~side].sum(1)
    total = np.load(out / f"{name}.npy")
    gap = float(np.nanmax(np.abs(e + p - total)))
    assert gap < 1e-4, f"terms of {name} miss its score by {gap}"
    (out / "fused").mkdir(exist_ok=True)
    np.save(out / "fused" / f"{name}[ev].npy", e)
    np.save(out / "fused" / f"{name}[pr].npy", p)
    print(f"{name}: terms sum to the score within {gap:.1e}; sd evidence {np.std(e):.3f}, prior {np.std(p):.3f}; "
          f"evidence trees per fold {[int(s.sum()) for s, _ in sides]} of {len(sides[0][0])}", flush=True)


def prior_fusion(omni: str, evidence: str, prior: str, pools: tuple[str, ...] = ("np", "pub")) -> Path:
    from scipy.optimize import minimize

    net = network_of(ARMS[evidence.split("[")[0]], omni)
    se = oof_scores(evidence, omni)
    kind, _, col = prior.rpartition(":")
    cands = candidates(net, ["qid", "is_true", *([col] if kind else [])])
    if kind:
        v = pl.col(col).cast(pl.Float64).fill_nan(None)
        v = v.log1p() if kind == "log1p" else v
        p = cands.select(v.fill_null(v.min().over("qid")).fill_null(0.0).alias("p"))["p"].to_numpy()
    else:
        p = oof_scores(prior, omni)
    b = bench()
    qid = cands["qid"].to_numpy()
    truth = cands["is_true"].to_numpy()
    fold = rank.folds_of(qid, fold_map(b), FOLDS)
    meta = b.queries.select("qid", "pool").with_columns(ok=pl.Series(trainable(b)))
    ok_q = meta.filter(pl.col("ok") & pl.col("pool").is_in(list(pools)))["qid"].to_numpy()
    starts = np.flatnonzero(np.r_[True, qid[1:] != qid[:-1]])
    seg = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(qid)]))
    has_truth = np.bincount(seg, truth, len(starts)) > 0
    x = np.stack([se, p], 1)
    x = (x - x.mean(0)) / x.std(0)

    def ce(w: np.ndarray, m: np.ndarray) -> tuple[float, np.ndarray]:
        z = x @ w
        zmax = np.maximum.reduceat(z, starts)[seg]
        e = np.exp(z - zmax)
        den = np.bincount(seg, e, len(starts))
        num = np.bincount(seg, e * truth, len(starts))
        loss = np.log(den[m]) - np.log(num[m])
        pa, pt = e / den[seg], np.where(truth, e / np.maximum(num[seg], 1e-300), 0.0)
        g = np.stack([np.bincount(seg, (pa - pt) * x[:, j], len(starts)) for j in range(2)], 1)
        return float(loss.mean()), g[m].mean(0)

    out = np.full(len(qid), np.nan)
    weights = []
    seg_fold = fold[starts]
    seg_ok = np.isin(qid[starts], ok_q) & has_truth
    for f in range(FOLDS):
        r = minimize(ce, np.array([1.0, 0.0]), args=(seg_ok & (seg_fold != f),), jac=True, method="L-BFGS-B")
        weights.append(r.x.tolist())
        rows = fold == f
        out[rows] = x[rows] @ r.x
    dest = OUT / (net or "base") / "fused"
    dest.mkdir(parents=True, exist_ok=True)
    name = f"{evidence}~{col if kind else prior}" + ("" if pools == ("np", "pub") else "@" + "-".join(pools))
    np.save(dest / f"{name}.npy", out)
    (dest / f"{name}.json").write_text(json.dumps({"evidence": evidence, "prior": prior, "pools": pools,
                                                   "weights (a, lam) per fold, standardised": weights}) + "\n")
    print(name, np.round(weights, 3).tolist(), flush=True)
    return dest / f"{name}.npy"


def to_bench(b: Bench, s: np.ndarray, listed: np.ndarray, idx: np.ndarray) -> np.ndarray:
    out = np.full(len(b.rows["key"]), np.nan)
    out[listed] = s[idx]
    return out


def fuse_q(b: Bench, s: np.ndarray, weight: float = 2.0) -> np.ndarray:
    qi = np.repeat(np.arange(len(b.queries)), np.diff(b.query_off))
    on = np.isfinite(s)
    t = pl.DataFrame({"qid": qi[on], "formula": b.rows["formula_code"][on], "s": s[on],
                      "q": b.rows["q"][on]}).with_columns(pl.col("q").fill_nan(None))
    out = np.full(len(s), np.nan)
    out[on] = fused(t, "q", weight, ["s"])["s"].to_numpy()
    return out


def read(omni: str, draws: int = 2000) -> dict:
    b = bench()
    listed, idx = shortlist_index(b)
    on = np.zeros(len(b.rows["key"]), bool)
    on[listed] = True
    cands = pl.read_parquet(assemble(omni), columns=["omni_total"])
    scores = {k: np.where(on, b.rows[k], np.nan) for k in ("stage1", "stage2", "stage2_q")}
    scores["omni"] = to_bench(b, cands["omni_total"].to_numpy(), listed, idx)
    scores["omni+2q"] = fuse_q(b, scores["omni"])
    for p in [*sorted((OUT / "base").glob("*.npy")), *sorted((OUT / omni).glob("*.npy"))]:
        s = to_bench(b, np.load(p), listed, idx)
        scores[p.stem] = s
        if not {"PMI", "C2P", "C2Q"} & set(ARMS[p.stem].keep):
            scores[f"{p.stem}+2q"] = fuse_q(b, s)
    for p in [*sorted((OUT / "base" / "fused").glob("*.npy")), *sorted((OUT / omni / "fused").glob("*.npy"))]:
        scores[p.stem] = to_bench(b, np.load(p), listed, idx)
    refs = [r for r in ("stage2_q", "S2+2q") if r in scores]
    result: dict = {"omni": omni, "rosters": {}}
    for roster in ("all", "predicted"):
        per = query_rr(b, scores, roster).with_columns(cell=pl.col("panel") + "/" + pl.col("stratum"))
        per.write_parquet(OUT / omni / f"per_query_{roster}.parquet")
        cells: dict = {}
        for cell, block in [("all", per), *sorted(per.group_by("cell"), key=lambda kv: kv[0][0])]:
            cell = cell if isinstance(cell, str) else cell[0]
            strata = block["cell"].to_numpy()
            row = {"n": block.height, "rr": {k: float(block[k].mean()) for k in scores}}
            for ref in refs:
                names = [k for k in scores if k != ref]
                delta = block.select(names).to_numpy() - block[ref].to_numpy()[:, None]
                ci = paired_intervals(delta, strata, draws)
                row[f"vs {ref}"] = {k: [float(delta[:, j].mean()), *map(float, ci[j])] for j, k in enumerate(names)}
            cells[cell] = row
        result["rosters"][roster] = cells
    (OUT / omni / "read.json").write_text(json.dumps(result, indent=1) + "\n")
    return result


def panel(omni: str, arms: list[str], table: Path, work: Path, answers: Path) -> None:
    from casmi.omni.evaluate import panel_answers

    import lightgbm as lgb

    clean = {"OMNI", "OMNIP", "PRIOR", *LIBRARY, "LM", "FORM"}
    cands = pl.read_parquet(work / "shortlist/shortlist.parquet").drop("score")
    ch = (pl.read_parquet(table / "scores" / f"{omni}_channels.parquet")
          .select("qid", "ik14", *[pl.col(k).cast(pl.Float64).alias(v) for k, v in OMNI_CHANNELS.items()]))
    cands = (cands.join(ch, on=rank.KEYS, how="left", validate="1:1", maintain_order="left")
             .join(panel_lm(panel_answers(answers)), on=rank.KEYS, how="left", validate="1:1", maintain_order="left")
             .sort("qid", maintain_order=True))
    feats = rank.features(cands)[0]
    for name in arms:
        if not set(ARMS[name].keep) <= clean:
            raise ValueError(f"arm {name} reads {sorted(set(ARMS[name].keep) - clean)}, not guard-clean on a panel")
        net = network_of(ARMS[name], omni)
        boosters = [lgb.Booster(model_file=str(OUT / (net or "base") / f"{name}_fold{f}.txt")) for f in range(FOLDS)]
        x = feats.select(boosters[0].feature_name()).to_numpy()
        s = np.mean([b.predict(x, num_threads=6) for b in boosters], axis=0)
        cands.select(rank.KEYS).with_columns(score=s).write_parquet(table / "scores" / f"readout-{name}-{omni}.parquet")
        print(f"{name}: {len(s)} rows scored", flush=True)


def ship(omni: str, name: str, model_dir: Path, release: bool = False) -> None:
    import lightgbm as lgb

    from casmi.analogs import FEATURES as ANALOG_FEATURES
    from casmi.receipt import receipt

    arm = ARMS[name]
    if "LR" in arm.keep:
        raise NotImplementedError(f"{name} reads ref_lr, which no serve-time path computes yet")
    net = network_of(arm, omni)
    out = fit_dir(arm, omni, release)
    boosters = [lgb.Booster(model_file=str(out / f"{name}_fold{f}.txt")) for f in range(FOLDS)]
    b = bench()
    folds = fold_map(b)
    tables = [t / "scores" / f"{omni}_channels.parquet" for t in OMNI_TABLES] if net else []
    ckpts = sorted({json.loads((t / "scores" / f"{omni}.json").read_text())["network"]["ckpt"] for t in OMNI_TABLES}) if net else []
    assert len(ckpts) <= 1, f"omni {omni} was scored by several checkpoints: {ckpts}"
    record = json.loads((out / f"{name}.json").read_text())
    made = receipt({"cands": assemble(net), "neighbour_analogs": arm.neighbour, "popularity": S2 / "popularity.parquet",
                    "queries": DATA / "splits/queries.parquet", "omni": tables},
                   {"arm": name, "spec": record["spec"], "omni_checkpoint": ckpts, "rounds": 600, "max_neg": 2000,
                    "non_np_share": 0.22, "hard_neg": 500, "hard_by": "joint_mean", "class_mix": arm.class_mix},
                   {"fold_map": folds})
    rank.save_boosters(boosters, model_dir, made)
    cands = candidates(net, neighbour=arm.neighbour)
    held = rank.folds_of(cands["qid"].to_numpy(), folds, FOLDS)
    gap = float(np.nanmax(np.abs(rank.predict(model_dir, cands, held, num_threads=int(os.environ.get("POLARS_MAX_THREADS", 4)))
                                 - np.load(out / f"{name}.npy"))))
    assert gap < 1e-9, f"the exported ranker misses {name}'s OOF scores by {gap}"
    features = boosters[0].feature_name()
    omni_columns = {k: v for k, v in OMNI_CHANNELS.items() if any(f == v or f.startswith(v + "_") for f in features)}
    spec = {
        "arm": name, "families": [f for f in arm.keep], "features": features,
        "score": "mean of the fold boosters' raw scores over casmi.rank.features(candidates) (casmi.rank.predict)",
        "rows": "W1's stage-2 shortlist: the top 500 of stage 1 per query, all formulas; every row scored",
        "inputs": {
            "stage2": "stage 2's own candidate columns, unchanged (inverse, forward, readout, prior, library, formula)",
            "omni": {"checkpoint": ckpts[0] if ckpts else None,
                     "columns": {f"{omni}_channels.parquet:{k}": v for k, v in omni_columns.items()},
                     "note": "out of sample for every training query (series-guard dev model); serve the same checkpoint"},
        },
        "late_fusion": {"with": "c2's native q", "how": "casmi.fusion.fused within (query, formula), z(score) + 2 z(q) "
                        "(readout.fuse_q, the release's +2q)"},
        "oof_parity_max_abs": gap, "trained_queries": record["trained_queries"], "pools": record["spec"]["pools"],
        "training_data": ("release fit (common.md 6c77cb7): every bench v3 dev query of the pools and every shortlist row, "
                          "the held panels' and confirmation panel's queries and keys included; its OOF is no dev read"
                          if record["spec"].get("release") else
                          "dev fit: queries and rows the held panels' guard or the Enveda confirmation panel hold excluded"),
    }
    if "ANB" in arm.keep:
        anb = [f for f in features if f.startswith("anb_")]
        spec["inputs"]["neighbour_analogs"] = {
            "columns": [f.replace("ana_", "anb_") for f in ANALOG_FEATURES],
            "features": anb,
            "how": ("casmi.analogs.analog_features(cands, analogs, mol_smiles, withhold_own=True) on the stage-2 rows "
                    "(qid, ik14, smiles, sorted by qid), with mol_smiles = casmi.data.library.reference_structures("
                    "['mol_id', 'smiles', 'key']) and the query's analog search unchanged (analogs: qid, mol_id, sim); "
                    "its ana_* columns renamed anb_* (ana_s1 -> anb_s1). A row is scored against its query's analogs "
                    "whose key (the corpus metric key) differs from the row's own metric key (casmi.eval.candidates."
                    "metric_keys of its smiles), so a reference spelt as another tautomer is withheld too, as in "
                    "training; ana_s1 stays the query's best analog similarity"),
            "rank.py": "casmi.rank knows the anb_* names: SCORES gains anb_max/anb_wmean/anb_t1/anb_tmax5, anb_s1 is "
                       "read raw, and SPECTRAL gains the anb_ prefix",
            "training table": str(arm.neighbour),
        }
    (model_dir / "serve.json").write_text(json.dumps(spec, indent=1) + "\n")
    print(f"{name}: {len(features)} features, OOF parity {gap:.1e}; omni columns {omni_columns}; -> {model_dir}", flush=True)


def show(result: dict, names: list[str] | None = None) -> None:
    for roster, cells in result["rosters"].items():
        print(f"\n== roster {roster}: RR (and minus stage2_q)")
        keys = names or list(next(iter(cells.values()))["rr"])
        print("cell".ljust(10) + "n".rjust(6) + "".join(k[:12].rjust(13) for k in keys))
        for cell, row in cells.items():
            print(cell.ljust(10) + str(row["n"]).rjust(6) + "".join(f"{row['rr'][k]:.3f}".rjust(13) for k in keys))
            d = row.get("vs stage2_q", {})
            print(" " * 16 + "".join((f"{d[k][0]:+.3f}" if k in d else "").rjust(13) for k in keys))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("assemble", "fit", "terms", "fuse", "read", "panel", "ship"))
    ap.add_argument("arms", nargs="*")
    ap.add_argument("--omni", required=True, help="the omni network's score name in OMNI_TABLES' scores")
    ap.add_argument("--table", type=Path, help="panel: omni's panel table (data/e2s/omni/enveda-s1)")
    ap.add_argument("--work", type=Path, help="panel: bench's incumbent work directory for the panel block")
    ap.add_argument("--panel", type=Path, help="panel: the panel's input directory (data/bench/enveda-series/input-v1)")
    ap.add_argument("--release", action="store_true", help="fit, ship: the release fit on all allowed data (6c77cb7)")
    ap.add_argument("--pools", default="np,pub", help="fuse: the pools whose queries fit the prior's weight")
    args = ap.parse_args()
    if args.stage == "ship":
        ship(args.omni, args.arms[0], Path(args.arms[1]), args.release)
    elif args.stage == "panel":
        panel(args.omni, args.arms, args.table, args.work, args.panel)
    elif args.stage == "assemble":
        print(assemble(args.omni))
    elif args.stage == "terms":
        for name in args.arms:
            terms(args.omni, name)
    elif args.stage == "fuse":
        for prior in args.arms[1:]:
            prior_fusion(args.omni, args.arms[0], prior, tuple(args.pools.split(",")))
    elif args.stage == "fit":
        unknown = set(args.arms) - set(ARMS)
        if unknown:
            ap.error(f"unknown arms {sorted(unknown)}")
        for name in args.arms or list(ARMS):
            fit(args.omni, name, args.release)
    else:
        show(read(args.omni))


if __name__ == "__main__":
    main()
