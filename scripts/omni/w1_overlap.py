"""Do the W1 evaluation reads (`casmi.omni.evaluate`) score molecules and spectra the networks trained on? The 2,215
scored evaluation queries (truth-present formula groups) against what omni-full2, kin and fwd-v2 saw, CPU only.

    PYTHONPATH=src python scripts/omni/w1_overlap.py [--out data/tmp/omni_w1_check/overlap]

Sources, as the runs read them (omni-full2 and kin: the same kgroups and ksel files, both built before kin trained):
  fwd-v2    `casmi.forward.train.main`'s training mask (eligible spectra less `train_excluded_mols`,
            `train_excluded_spectra`): fwd-v2's own training set; every network here starts from fwd-v2's weights
            (ktrain loads them into `net.f`; omni-full2 starts from kin), and `fwd_readout` reads fwd-v2's scores.
  kgroups   the likelihood and list training of kin and omni-full2: members and list rows of every group outside
            S2's (`ktrain.held_groups`).
  S2        S2's groups (held from training, read for selection).
  S1        ksel's queries, their donors and list rows, and the memo set (read for selection, not trained on).
Each source's truths are its molecules read with their spectra (fwd-v2's and kgroups' members, S1's queries and
donors, S2's and the memo's members); its rivals are its list rows that are not a truth.

Identity, conservatively (any form matching counts): an evaluation truth is its corpus mol id, its W1 `ik14`, its
query's key, its structure's key and `train_ik14s`, and both `casmi.chem.metric_key` and the plain InChIKey prefix of
its SMILES; a corpus molecule is its mol id, key and `train_ik14s`; a list row its key. kgroups' drawn rows carry no
key: those in an evaluation truth's formula (a row is an isomer of its group's formula, so no other can match) are
identified through the shared molecule cache their packed records were copied from (`record_hash`: the packed
store keeps each record's bytes), then by both InChIKey forms of the cache row's SMILES.

Writes per_query.parquet (qid, pool, cls and per source: truth, rival, spectra seen, what matched), overlap.json
(per cell shares; the identity checks) and the clean subsets untrained.parquet (no training source holds the truth)
and unseen.parquet (no source at all), as `casmi.omni.evaluate report --queries` reads them."""

from __future__ import annotations

import argparse
import contextlib
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.e2s import evaluate as e2s_eval
from casmi.e2s.kpack import PackedStore
from casmi.e2s.ktrain import held_groups
from casmi.forward.score import load_model
from casmi.molstore import MolStore, mol_cache
from casmi.queries import read_queries
from casmi.spectra import SpectrumStore
from casmi.training import eligible_spectra

ROOT = Path(__file__).resolve().parents[2]
W1 = ROOT / "data/e2s/omni/w1"
GROUPS, SEL = ROOT / "data/e2s/kgroups", ROOT / "data/e2s/ksel"
SPLITS, STRUCTURES = ROOT / "data/splits", ROOT / "data/corpus/structures.parquet"
FWD_V2 = ROOT / "runs/forward/v2/best.pt"
SOURCES = ("fwd-v2", "kgroups", "S2", "S1")
TRAINED = ("fwd-v2", "kgroups")  # what kin's and omni-full2's weights were fitted on (fwd-v2 through their init)
COLUMNS = (("atom_feat", "atom_off"), ("bonds", "bond_off"), ("bond_feat", "bond_off"))
CHUNK = 200_000


def ranges(starts: np.ndarray, lens: np.ndarray) -> np.ndarray:
    return np.repeat(starts - np.cumsum(np.r_[0, lens[:-1]]), lens) + np.arange(int(lens.sum()))


def record_hash(store: MolStore, mols: np.ndarray, tables: list[np.ndarray]) -> np.ndarray:
    """A 64-bit hash of each molecule's graph record (atom features, bonds, bond features: byte for byte, in their
    stored order), the same for a cache record and its packed copy."""
    mols = np.asarray(mols, np.int64)
    h = np.zeros(len(mols), np.uint64)
    for k, (name, off_name) in enumerate(COLUMNS):
        arr, off = getattr(store, name), getattr(store, off_name)
        a = off[mols].astype(np.int64)
        n = off[mols + 1].astype(np.int64) - a
        idx = ranges(a, n)
        x = np.asarray(arr[idx]).reshape(len(idx), -1).astype(np.int64)
        pos = (idx - np.repeat(a, n))[:, None] * x.shape[1] + np.arange(x.shape[1])
        v = ((x + 1000).astype(np.uint64) * tables[k][pos]).sum(axis=1, dtype=np.uint64)
        seg = np.zeros(len(mols), np.uint64)
        nz = n > 0
        if nz.any():
            seg[nz] = np.add.reduceat(v, np.cumsum(np.r_[0, n[:-1]])[nz])
        h = h * np.uint64(0x9E3779B97F4A7C15) + seg + n.astype(np.uint64) * np.uint64(2 * k + 1)
    return h


def hash_tables(*parts: tuple[MolStore, np.ndarray]) -> list[np.ndarray]:
    """`record_hash`'s per-position multipliers (fixed seed), long enough for every molecule of `parts`."""
    longest = [max(int(max(np.diff(getattr(st, off))[m].max(initial=0), 1)) * int(np.prod(getattr(st, name).shape[1:]))
                   for st, m in parts) for name, off in COLUMNS]
    rng = np.random.default_rng(0)
    return [rng.integers(1, 2**63, n, dtype=np.uint64) | np.uint64(1) for n in longest]


def sizes(store: MolStore, mols: np.ndarray | None = None) -> np.ndarray:
    """(atoms, bonds) of each molecule as one int64, a cheap filter before hashing."""
    a, b = np.diff(store.atom_off), np.diff(store.bond_off)
    s = a.astype(np.int64) << 20 | b.astype(np.int64)
    return s if mols is None else s[mols]


def forms(smiles: str) -> list[str]:
    """Both InChIKey prefixes of a SMILES: the metric's (stereo-free, tautomer-canonical) and the plain one."""
    from rdkit import Chem

    from casmi.chem import metric_key

    out = [metric_key(smiles)]
    mol = Chem.MolFromSmiles(smiles)
    if mol is not None:
        with contextlib.suppress(ValueError, RuntimeError):
            out.append(Chem.MolToInchiKey(mol)[:14])
    return [f for f in out if f]


def all_forms(smiles: list[str]) -> list[list[str]]:
    with Pool(8) as p:
        return p.map(forms, smiles, chunksize=256)


def recover_drawn(rows: np.ndarray, log) -> tuple[dict[int, list[str]], dict]:
    """kgroups packed rows (keyless drawn rows) -> their InChIKey forms, through the shared cache's records."""
    packed = PackedStore(GROUPS / "packed")
    cache_store = MolStore(mol_cache())
    want = sizes(packed, rows)
    keep = np.flatnonzero(np.isin(sizes(cache_store), np.unique(want)))
    tables = hash_tables((packed, rows))  # the cache records hashed are of the same sizes
    target = record_hash(packed, rows, tables)
    log(f"{len(rows)} drawn rows; {len(keep)} cache records of their sizes to hash")
    found: dict[int, list[int]] = {}
    wanted = set(target.tolist())
    for c0 in range(0, len(keep), CHUNK):
        part = keep[c0 : c0 + CHUNK]
        h = record_hash(cache_store, part, tables)
        hit = np.flatnonzero(np.isin(h, target))
        for i in hit:
            found.setdefault(int(h[i]), []).append(int(part[i]))
    log(f"hashed the cache: {sum(t in found for t in wanted)} of {len(wanted)} distinct records found")
    idx = sorted({i for v in found.values() for i in v})
    smiles = (mol_cache().index().select("smiles", idx=pl.col("row").cast(pl.Int64))
              .filter(pl.col("idx").is_in(pl.Series(idx, dtype=pl.Int64).implode())).collect())
    by_idx = dict(zip(smiles["idx"].to_list(), all_forms(smiles["smiles"].to_list()), strict=True))
    out = {int(r): sorted({f for i in found.get(int(h), []) for f in by_idx.get(i, [])})
           for r, h in zip(rows.tolist(), target.tolist(), strict=True)}
    checks = {"drawn_rows": len(rows), "distinct_records": len(wanted),
              "records_found": sum(t in found for t in wanted),
              "rows_without_forms": sum(not v for v in out.values()),
              "records_with_several_cache_rows": sum(len(v) > 1 for v in found.values())}
    return out, checks


def validate_hash(log) -> dict:
    """The hash on the W1 store's truths against their cache records (found by SMILES): every one equal, or the
    packed copies are not the records' bytes and the recovery would miss."""
    t = pl.read_parquet(W1 / "table.parquet").filter("is_true")
    smiles = pl.read_parquet(e2s_eval.W1_SHORT, columns=["qid", "ik14", "smiles"])
    t = t.join(smiles, on=["qid", "ik14"], how="left")
    idx = mol_cache().index().join(t.select("smiles").unique().lazy(), on="smiles", how="semi").collect()
    t = t.join(idx.select("smiles", idx=pl.col("row").cast(pl.Int64)), on="smiles", how="inner")
    packed, cache_store = PackedStore(W1 / "packed"), MolStore(mol_cache())
    rows, cidx = t["row"].to_numpy(), t["idx"].to_numpy()
    tables = hash_tables((packed, rows), (cache_store, cidx))
    same = record_hash(packed, rows, tables) == record_hash(cache_store, cidx, tables)
    log(f"hash check: {int(same.sum())} of {len(same)} W1 truths' packed records equal their cache records")
    return {"truths": len(same), "equal": int(same.sum())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=ROOT / "data/tmp/omni_w1_check/overlap")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    log = lambda m: print(f"[{time.monotonic() - t0:6.0f}s] {m}", flush=True)  # noqa: E731
    checks = {"hash": validate_hash(log)}

    # Evaluation truths and spectra.
    queries = read_queries(e2s_eval.SPLIT_QUERIES).with_columns(pl.col("qid").cast(pl.UInt32))
    table = pl.read_parquet(W1 / "table.parquet")
    scored = table["qid"].unique()
    q = queries.filter(pl.col("qid").is_in(scored.implode()))
    structures = pl.read_parquet(STRUCTURES, columns=["mol_id", "key", "train_ik14s"])
    skey = structures["key"].to_numpy()
    sik = structures["train_ik14s"].to_list()

    def mol_forms(m: int) -> set[str]:
        return {skey[m], *(sik[m] or [])} - {None, ""}

    truths = table.filter("is_true").join(pl.read_parquet(e2s_eval.W1_SHORT, columns=["qid", "ik14", "smiles"]),
                                          on=["qid", "ik14"], how="left")
    distinct = truths["smiles"].drop_nulls().unique(maintain_order=True).to_list()  # one order for both sides
    smiles_forms = dict(zip(distinct, all_forms(distinct), strict=True))
    own = [ik in smiles_forms.get(smi, ()) for ik, smi in truths.select("ik14", "smiles").iter_rows()]
    checks["truth_forms"] = {"truths": len(own), "w1_ik14_among_own_smiles_forms": int(sum(own))}
    eval_forms: dict[int, set[str]] = {int(x): set() for x in q["qid"].to_list()}
    for qid, ik14, smi in truths.select("qid", "ik14", "smiles").iter_rows():
        eval_forms[int(qid)] |= {ik14, *smiles_forms.get(smi, [])}
    for qid, mol, key in q.select("qid", "mol_id", "key").iter_rows():
        eval_forms[int(qid)] |= {key, *mol_forms(int(mol))} - {None, ""}
    eval_mol = dict(zip(q["qid"].to_list(), q["mol_id"].to_list(), strict=True))
    eval_spec = dict(zip(q["qid"].to_list(), q["spectra"].to_list(), strict=True))
    log(f"{q.height} scored evaluation queries, {truths.height} truths, "
        f"{sum(len(v) for v in eval_spec.values())} spectra")

    # Sources: truth mol ids and forms, rival forms, spectra.
    src = {s: {"mols": set(), "forms": set(), "rivals": set(), "spectra": set()} for s in SOURCES}

    spectra = SpectrumStore()
    _, fwd_cfg = load_model(FWD_V2, torch.device("cpu"))
    train = eligible_spectra(spectra, MolStore(ROOT / fwd_cfg.molstore), fwd_cfg)
    train[np.isin(spectra.mol_id, np.load(SPLITS / "train_excluded_mols.npy"))] = False
    train[np.load(SPLITS / "train_excluded_spectra.npy")] = False
    ids = np.flatnonzero(train)
    src["fwd-v2"]["spectra"] = set(ids.tolist())
    src["fwd-v2"]["mols"] = set(np.unique(spectra.mol_id[ids]).tolist())
    log(f"fwd-v2: {len(ids)} training spectra of {len(src['fwd-v2']['mols'])} molecules")

    held = set(held_groups(SEL, GROUPS).tolist())
    members = pl.read_parquet(GROUPS / "members.parquet", columns=["mol_id", "group", "formula", "spectra"])
    cands = pl.read_parquet(GROUPS / "cands.parquet").join(members.select("group", "formula").unique("group"),
                                                           on="group", how="left")
    for name, part in (("kgroups", members.filter(~pl.col("group").is_in(list(held)))),
                       ("S2", members.filter(pl.col("group").is_in(list(held))))):
        src[name]["mols"] |= set(part["mol_id"].to_list())
        src[name]["spectra"] |= {s for sp in part["spectra"].to_list() for s in sp}
    eval_formulas = set(truths["formula"].to_list())
    drawn = cands.filter((pl.col("key") == "") & pl.col("formula").is_in(list(eval_formulas)))
    recovered, checks["drawn"] = recover_drawn(np.unique(drawn["row"].to_numpy()), log)
    checks["formulas"] = {"eval": len(eval_formulas),
                          "in_kgroups": len(eval_formulas & set(members["formula"].unique().to_list()))}
    for name, in_held in (("kgroups", False), ("S2", True)):
        part = cands.filter(pl.col("group").is_in(list(held)) == in_held)
        rivals = part.filter(pl.col("kind") != 0)
        src[name]["rivals"] |= set(rivals.filter(pl.col("key") != "")["key"].to_list())
        src[name]["rivals"] |= {f for r in rivals.filter((pl.col("key") == "") & pl.col("formula").is_in(
            list(eval_formulas)))["row"].to_list() for f in recovered[int(r)]}
        truth_rows = part.filter(pl.col("kind") == 0)  # members' list forms (drawn ones keyed)
        src[name]["forms"] |= set(truth_rows.filter(pl.col("key") != "")["key"].to_list())

    sq = pl.read_parquet(SEL / "queries.parquet")
    src["S1"]["mols"] |= set(sq["mol_id"].to_list())
    src["S1"]["spectra"] |= {s for sp in sq["own"].to_list() for s in sp}
    donors = sq.select("donors").explode("donors", empty_as_null=False).drop_nulls().unnest("donors")
    src["S1"]["mols"] |= set(donors["mol_id"].to_list())
    src["S1"]["forms"] |= set(donors["ik14"].drop_nulls().to_list())
    src["S1"]["spectra"] |= {s for sp in donors["spectra"].to_list() for s in sp}
    for f in ("s2.parquet", "memo.parquet"):
        part = pl.read_parquet(SEL / f)
        name = "S2" if f == "s2.parquet" else "S1"
        src[name]["mols"] |= set(part["mol_id"].to_list())
        src[name]["spectra"] |= {s for sp in part["spectra"].to_list() for s in sp}
    lists = pl.read_parquet(SEL / "lists.parquet")
    src["S1"]["forms"] |= set(lists.filter("is_true")["ik14"].to_list())
    src["S1"]["rivals"] |= set(lists.filter(~pl.col("is_true"))["ik14"].to_list())
    for s in SOURCES:
        src[s]["forms"] |= {f for m in src[s]["mols"] for f in mol_forms(int(m))}
        log(f"{s}: {len(src[s]['mols'])} truth molecules, {len(src[s]['forms'])} truth keys, "
            f"{len(src[s]['rivals'])} rival keys, {len(src[s]['spectra'])} spectra")

    rows = []
    for qid in sorted(eval_forms):
        f, m, sp = eval_forms[qid], eval_mol[qid], set(eval_spec[qid])
        r = {"qid": qid}
        for s in SOURCES:
            r[f"{s}_truth"] = m in src[s]["mols"] or bool(f & src[s]["forms"])
            r[f"{s}_rival"] = bool(f & src[s]["rivals"])
            # What matched: "mol" (the truth's own corpus molecule), else the shared keys.
            r[f"{s}_match"] = ["mol"] * (m in src[s]["mols"]) + sorted(f & (src[s]["forms"] | src[s]["rivals"]))
            r[f"{s}_spectra"] = len(sp & src[s]["spectra"])
        rows.append(r)
    per = q.select("qid", "pool", "cls").join(pl.DataFrame(rows, schema_overrides={"qid": pl.UInt32, **{f"{s}_match": pl.List(pl.String) for s in SOURCES}}), on="qid")
    for name, srcs in (("trained", TRAINED), ("fwd", ("fwd-v2",)), ("any", SOURCES)):
        truth = pl.any_horizontal(f"{s}_truth" for s in srcs)
        rival = pl.any_horizontal(f"{s}_rival" for s in srcs)
        per = per.with_columns(pl.when(truth).then(pl.lit("truth")).when(rival).then(pl.lit("rival"))
                               .otherwise(pl.lit("never")).alias(name),
                               pl.sum_horizontal(f"{s}_spectra" for s in srcs).alias(f"{name}_spectra"))
    per.write_parquet(args.out / "per_query.parquet")
    # The clean subsets (`casmi.omni.evaluate report --queries`): no network trained on the query's truth, as a truth
    # or a rival; and, stricter, none of the sources holds it, the selection reads included.
    per.filter(pl.col("trained") == "never").select("qid").write_parquet(args.out / "untrained.parquet")
    per.filter(pl.col("any") == "never").select("qid").write_parquet(args.out / "unseen.parquet")

    def shares(by: list[str]) -> list[dict]:
        aggs = [pl.len().alias("n")]
        for name in ("trained", "fwd", "any"):
            aggs += [(pl.col(name) == v).mean().alias(f"{name}_{v}") for v in ("truth", "rival", "never")]
            aggs.append((pl.col(f"{name}_spectra") > 0).mean().alias(f"{name}_spectra_seen"))
        aggs += [pl.col(f"{s}_{k}").mean().alias(f"{s}_{k}") for s in SOURCES for k in ("truth", "rival")]
        aggs += [(pl.col(f"{s}_spectra") > 0).mean().alias(f"{s}_spectra") for s in SOURCES]
        g = per.group_by(by).agg(aggs).sort(by) if by else per.select(aggs)
        return g.to_dicts()

    out = {"cells": shares(["pool", "cls"]), "all": shares([])[0], "checks": checks,
           "seconds": time.monotonic() - t0}
    (args.out / "overlap.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    with pl.Config(tbl_rows=20, tbl_cols=30, tbl_width_chars=250):
        print(per.group_by("pool", "cls").agg(
            pl.len().alias("n"), *[(pl.col(n) == v).sum().alias(f"{n[:5]}_{v[:5]}") for n in ("trained", "fwd", "any")
                                   for v in ("truth", "rival", "never")],
            *[(pl.col(f"{n}_spectra") > 0).sum().alias(f"{n[:5]}_spec") for n in ("trained", "fwd", "any")]).sort(
            "pool", "cls"))
    print(json.dumps(checks))


if __name__ == "__main__":
    main()
