from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import polars as pl

from casmi.models.e2s.isomers import STORE, IsomerStore
from casmi.models.e2s.kgroups import FWD_V2, records
from casmi.core.holdout import STRUCTURES
from casmi.core.molstore import MolStore, mol_cache
from casmi.core.receipt import file_digest
from casmi.core.spectra import SpectrumStore

ROOT = Path(__file__).resolve().parents[4]
GAP = ROOT / "data/tmp/e2s_20261109/s0/gap"
GROUPS = ROOT / "data/e2s/kgroups"
OUT = ROOT / "data/e2s/ksel"


@dataclass
class SelConfig:
    top: int = 64
    generated: int = 32
    window: int = 64
    ppm: float = 10.0
    donors: int = 6
    own_spectra: int = 4
    heldout: int = 1000
    memo: int = 1000
    spectra_per_mol: int = 4
    seed: int = 0
    workers: int = 8


def draw_held(rng: np.random.Generator, list_groups: np.ndarray, n: int) -> np.ndarray:
    return np.sort(rng.choice(list_groups, n, replace=False))


def choose(rng: np.random.Generator, ids: list[int], k: int) -> list[int]:
    if len(ids) <= k:
        return list(ids)
    return [ids[i] for i in np.sort(rng.choice(len(ids), k, replace=False))]


def nearest_ce(adduct: np.ndarray, ce: np.ndarray, x: int, specs: np.ndarray) -> int:
    same = specs[adduct[specs] == adduct[x]]
    if not len(same):
        return -1
    cx, cs = ce[x, 0], ce[same, 0]
    d = np.where(np.isnan(cx) | np.isnan(cs), 0.0, np.abs(cs - cx))
    return int(same[np.lexsort((same, d))[0]])


def donors_of(own: list[int], pool: list[tuple[int, str, np.ndarray]], adduct: np.ndarray, ce: np.ndarray, k: int,
              truth: str) -> list[dict]:
    matched = []
    for n, (m, ik, specs) in enumerate(pool):
        if ik == truth:
            continue
        per = [nearest_ce(adduct, ce, x, specs) for x in own]
        hits = sum(s >= 0 for s in per)
        if hits:
            matched.append((-hits, n, {"mol_id": int(m), "ik14": ik, "spectra": per}))
    return [d for _, _, d in sorted(matched, key=lambda t: t[:2])[:k]]


def selection_rows(cfg: SelConfig) -> pl.DataFrame:
    table = pl.read_parquet(GAP / "val_table.parquet", columns=["qid", "ik14", "smiles", "kind", "is_true"])
    scores = pl.read_parquet(GAP / "val/scores.parquet", columns=["qid", "ik14", "score"])
    t = table.join(scores, on=["qid", "ik14"], how="left")
    assert t.filter(~pl.col("is_true"))["score"].null_count() == 0, "a rival without an s0 score"
    gen = pl.col("kind") == "generated"
    rank = pl.col("score").rank("ordinal", descending=True).over("qid", "is_true", gen)
    t = t.filter(pl.col("is_true") | (~gen & (rank <= cfg.top)) | (gen & (rank <= cfg.generated)))
    return t.with_columns(kind=pl.when("is_true").then(pl.lit("truth")).otherwise("kind")).select("qid", "ik14", "smiles", "kind", "is_true")


def window_rows(store: IsomerStore, queries: pl.DataFrame, cfg: SelConfig, rng: np.random.Generator) -> tuple[pl.DataFrame, list[int]]:
    out, sizes = [], []
    for qid, mass, formula in queries.select("qid", "mass", "formula").iter_rows():
        lo, hi = store.window(mass, cfg.ppm)
        try:
            own = store.group(formula).index
        except KeyError:
            own = -1
        groups = np.array([g for g in range(lo, hi) if g != own], np.int64)
        first = store.group_off[groups].astype(np.int64)
        lens = store.group_off[groups + 1].astype(np.int64) - first
        n = int(lens.sum())
        sizes.append(n)
        if not n:
            continue
        pick = np.sort(rng.choice(n, min(cfg.window, n), replace=False))
        starts = np.cumsum(lens) - lens
        j = np.searchsorted(starts, pick, side="right") - 1
        rows = first[j] + pick - starts[j]
        out.append(pl.DataFrame({"qid": [qid] * len(rows), "ik14": store.ik14[rows].astype("U14").tolist(),
                                 "smiles": store.smiles(np.asarray(rows)), "kind": ["window"] * len(rows),
                                 "is_true": [False] * len(rows)}, schema_overrides={"qid": pl.UInt32}))
    return pl.concat(out), sizes


def build(out: Path, cfg: SelConfig) -> None:
    import torch

    from casmi.models.e2s.kpack import PackedSpectra, pack_store
    from casmi.models.forward.score import load_model

    t0 = time.monotonic()
    log = lambda m: print(f"[{time.monotonic() - t0:7.0f}s] {m}", flush=True)  # noqa: E731
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.seed)
    spectra = SpectrumStore()
    _, fwd_cfg = load_model(FWD_V2, torch.device("cpu"))
    store = IsomerStore.open(STORE, unmasked=True)

    members = pl.read_parquet(GROUPS / "members.parquet")
    cands = pl.read_parquet(GROUPS / "cands.parquet", columns=["group"])
    list_groups = np.unique(cands["group"].to_numpy())
    held = draw_held(rng, list_groups, cfg.heldout)
    is_held = pl.col("group").is_in(pl.Series(held).implode())
    pick = lambda df: df.with_columns(spectra=pl.Series([choose(rng, s, cfg.spectra_per_mol) for s in df["spectra"].to_list()],  # noqa: E731
                                                         dtype=pl.List(pl.Int64)))
    s2 = pick(members.filter(is_held).select("mol_id", "group", "spectra"))
    r_train = members.filter(~is_held & (pl.col("split") == "R") & pl.col("group").is_in(pl.Series(list_groups).implode()))
    memo = pick(r_train.sample(cfg.memo, seed=cfg.seed).sort("mol_id").select("mol_id", "group", "spectra"))
    log(f"S2: {held.size} held-out lists, {s2.height} members; memorisation sample {memo.height} R members")

    queries = pl.read_parquet(GAP / "val_queries.parquet").sort("qid")
    rows = selection_rows(cfg)
    queries = queries.filter(pl.col("qid").is_in(rows.filter("is_true")["qid"].implode()))
    win, window_n = window_rows(store, queries, cfg, rng)
    rows = pl.concat([rows, win]).unique(["qid", "ik14"], keep="first", maintain_order=True).sort("qid", maintain_order=True)
    own = [choose(rng, [int(s) for s in sp], cfg.own_spectra) for sp in queries["spectra"].to_list()]
    adduct, ce = np.asarray(spectra.adduct_id), np.asarray(spectra.ce)
    keys = pl.read_parquet(STRUCTURES, columns=["mol_id", "key"]).select(pl.col("mol_id").cast(pl.Int64), ik14="key")
    pool = members.filter(~is_held).join(keys, on="mol_id", how="left").select("mol_id", "ik14", "formula", "spectra")
    assert pool["ik14"].null_count() == 0, "a member without a structure key"
    truth_ik = dict(rows.filter("is_true").select("qid", "ik14").iter_rows())
    by_formula: dict[str, list[tuple[int, str, np.ndarray]]] = {}
    for m, ik, f, sp in pool.iter_rows():
        by_formula.setdefault(f, []).append((m, ik, np.asarray(sp, np.int64)))
    donors = []
    for qid, f, o in zip(queries["qid"].to_list(), queries["formula"].to_list(), own, strict=True):
        cand = by_formula.get(f, [])
        order = rng.permutation(len(cand))
        donors.append(donors_of(o, [cand[i] for i in order], adduct, ce, cfg.donors, truth_ik[qid]))
    queries = queries.select("qid", "mol_id", "e180", "formula").with_columns(
        own=pl.Series(own, dtype=pl.List(pl.Int64)),
        donors=pl.Series(donors, dtype=pl.List(pl.Struct({"mol_id": pl.Int64, "ik14": pl.String, "spectra": pl.List(pl.Int64)}))),
        window_n=pl.Series(window_n, dtype=pl.Int64))
    log(f"S1: {queries.height} queries, {rows.height} rows ({dict(rows.group_by('kind').len().iter_rows())}); "
        f"donors per query {np.bincount([len(d) for d in donors]).tolist()}")

    smiles = pl.Series(list(dict.fromkeys(rows["smiles"].to_list())), dtype=pl.String)
    located = smiles.to_frame("smiles").join(records(smiles, cfg.workers, log), on="smiles", how="left", maintain_order="left")
    mols = MolStore(mol_cache())
    pack_store([(mols, int(i)) for i in located["idx"].to_list()], out / "packed")
    ok = np.load(out / "packed/status.npy") != 2
    row_of = {s: n for n, s in enumerate(smiles.to_list())}
    rows = rows.with_columns(row=pl.Series([row_of[s] for s in rows["smiles"].to_list()], dtype=pl.Int64))
    bad_truth = rows.filter(pl.col("is_true") & ~pl.Series(ok[rows["row"].to_numpy()]))["qid"]
    rows = rows.filter(pl.Series(ok[rows["row"].to_numpy()]) & ~pl.col("qid").is_in(bad_truth.implode()))
    queries = queries.filter(~pl.col("qid").is_in(bad_truth.implode()))
    rows.select("qid", "row", "kind", "is_true", "ik14").write_parquet(out / "lists.parquet")
    queries.write_parquet(out / "queries.parquet")
    s2.write_parquet(out / "s2.parquet")
    memo.write_parquet(out / "memo.parquet")
    ids = np.unique(np.r_[np.concatenate([np.asarray(o, np.int64) for o in queries["own"].to_list()]),
                          np.asarray([s for ds in queries["donors"].to_list() for d in ds for s in d["spectra"] if s >= 0], np.int64)])
    PackedSpectra.build(spectra, ids, max_peaks=fwd_cfg.max_peaks, power=fwd_cfg.intensity_power).save(out / "spectra")
    summary = {"config": asdict(cfg), "queries": queries.height, "e180": int(queries["e180"].sum()),
               "rows": rows.height, "by_kind": dict(rows.group_by("kind").len().sort("kind").iter_rows()),
               "records": len(smiles), "unfeaturisable_rows": int((~ok).sum()), "dropped_queries": len(bad_truth),
               "donors_per_query": np.bincount([len(d) for d in queries["donors"].to_list()]).tolist(),
               "window_n": {"p50": float(np.median(window_n)), "mean": float(np.mean(window_n))},
               "s2": {"lists": int(held.size), "members": s2.height}, "memo": memo.height,
               "inputs": {"val_table": file_digest(GAP / "val_table.parquet"), "s0_scores": file_digest(GAP / "val/scores.parquet"),
                          "kgroups": file_digest(GROUPS / "build.json"), "store": store.meta["build"]},
               "seconds": time.monotonic() - t0}
    (out / "build.json").write_text(json.dumps(summary, indent=1) + "\n")
    log(json.dumps(summary))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    for f, v in asdict(SelConfig()).items():
        ap.add_argument(f"--{f.replace('_', '-')}", type=type(v), default=v)
    args = ap.parse_args()
    build(args.out, SelConfig(**{f: getattr(args, f) for f in asdict(SelConfig())}))


if __name__ == "__main__":
    main()
