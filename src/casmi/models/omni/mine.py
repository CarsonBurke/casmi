from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import shutil
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import polars as pl

from casmi import disk
from casmi.e2s.kgroups import REACH_GEN, member
from casmi.e2s.ktrain import GROUPS, ROOT, SEL
from casmi.omni.data import MINED, NEAREST, TRUTH

READ_PANELS = tuple(ROOT / "data/e2s/omni" / name / "table.parquet"
                    for name in ("w1", "w1-rest", "w1-fix", "enveda-s1", "np-roster", "enveda-roster"))
FRESH = (ROOT / "data/bench/fresh/v1/fresh-enveda.parquet",)
H1 = ROOT / "data/splits/panel_policy_fresh.parquet"
ROSTERS = (ROOT / "data/roster/v1", ROOT / "data/roster/v2")
EXTERNAL = ROOT / "data/splits/panel_enveda_ext_frozen.parquet"
NEAR, UNIFORM_ROWS, EDIT_ROWS, MEMBERS, SPECTRA, HARD_SHARE = 32, 64, 64, 3, 2, 0.5
CATALOGUE_SAMPLES = ("uniform", "slice")
SLICE_ROWS = 512
STRATA = {"certain": ("list", "near"), "catalogue": CATALOGUE_SAMPLES, "generated": ("edit",)}


class ServedPool:
    def __init__(self, exclude: int | None = None, roster: Path | None = None):
        from casmi.e2s.isomers import STORE, IsomerStore
        from casmi.e2s.kgroups import SPLITS
        from casmi.roster import ROSTER, Roster

        self.store = IsomerStore.open(STORE, SPLITS)
        self.roster = Roster.open(ROSTER if roster is None else roster, store=self.store)
        self.exclude = inspect.signature(Roster.sampler).parameters["exclude"].default if exclude is None else exclude
        self.anchors = self.store.anchors
        self.skels = self.store.blocked_skeletons()

    def regime(self) -> dict:
        return {"roster": str(Path(self.roster.path).resolve()), "exclude": self.exclude,
                "exclude_roles": exclude_roles(self.exclude)}

    def allowed(self, rows: np.ndarray) -> np.ndarray:
        ok = ((np.asarray(self.roster.roles[rows]) & self.exclude) == 0) & ~self.store.blocked[rows]
        ok[ok] = ~member(self.skels, self.store.skel[rows[ok]])
        return ok

    def rows(self, formula: str) -> np.ndarray:
        try:
            G = self.store.group(formula)
        except KeyError:
            return np.zeros(0, np.int64)
        r = np.arange(G.start, G.start + G.reps, dtype=np.int64)
        return r[self.allowed(r)]

    def nearest(self, mols: np.ndarray, k: int) -> np.ndarray:
        knn, sim = self.anchors.knn[mols].ravel(), self.anchors.sim[mols].ravel()
        ok = knn >= 0
        ok[ok] = self.allowed(knn[ok].astype(np.int64))
        return (pl.DataFrame({"row": knn[ok].astype(np.int64), "sim": sim[ok]}).group_by("row").agg(pl.col("sim").max())
                .sort(["sim", "row"], descending=[True, False]).head(k)["row"].to_numpy())

    def keys(self, rows: np.ndarray, workers: int) -> np.ndarray:
        return self.store.metric_keys(rows, workers).astype(str)

    def smiles(self, rows: np.ndarray) -> list[str]:
        return self.store.smiles(rows)

    def similarity(self, rows: np.ndarray, mols: np.ndarray) -> np.ndarray:
        out = np.full(len(rows), np.nan)
        have = rows >= 0
        out[have] = tanimoto_max(np.asarray(self.store.fp[rows[have]]), np.asarray(self.anchors.fp[mols]))
        return out


def exclude_roles(mask: int) -> list[str]:
    from casmi.roster import ROLE_NAMES

    return sorted(name for name, bit in ROLE_NAMES.items() if mask & bit)


def tanimoto_max(fp: np.ndarray, of: np.ndarray) -> np.ndarray:
    bits = np.bitwise_count(fp).sum(1, dtype=np.int64)
    best = np.zeros(len(fp))
    for x in of:
        inter = np.bitwise_count(fp & x).sum(1, dtype=np.int64)
        best = np.maximum(best, inter / np.maximum(bits + int(np.bitwise_count(x).sum()) - inter, 1))
    return best


def banned_keys(groups: Path, held: np.ndarray, exclude, store=None, workers: int = 4, opened=()
                ) -> tuple[np.ndarray, set[str]]:
    from casmi.data.held_panels import CLEAN_SERIES
    from casmi.data.held_panels import exclusion as held_exclusion
    from casmi.e2s import evaluate as e2s_eval
    from casmi.e2s.isomers import STORE, IsomerStore, metric_keys_of
    from casmi.e2s.kgroups import A3_SHORT, SPLITS
    from casmi.roster import C3_ABSENT, GUARD, LEGACY, PANEL_TRUTH, Roster

    store = store or IsomerStore.open(STORE, SPLITS)
    c = pl.read_parquet(groups / "cands.parquet", columns=["group", "kind", "key", "row"])
    s2 = c.filter(pl.col("group").is_in(pl.Series(held).implode()) & (pl.col("kind") == TRUTH))
    keys = [s2["key"], s2.select("row").join(structure_keys(groups), on="row")["key"], exclude.keys]
    stored = [pl.read_parquet(SEL / "lists.parquet", columns=["ik14"])["ik14"],
              pl.read_parquet(A3_SHORT, columns=["ik14"])["ik14"]]
    smiles = []
    for path in (e2s_eval.W1_SHORT, *READ_PANELS):
        t = pl.read_parquet(path, columns=[c for c in ("ik14", "key", "smiles") if c in pl.read_parquet_schema(path)])
        stored.append(t["ik14"])
        keys += [t["key"]] if "key" in t.columns else []
        smiles += [t["smiles"]] if "smiles" in t.columns else []
    for path in FRESH:
        t = pl.read_parquet(path, columns=["key", "inchikey14", "catalogue_ik14", "smiles"])
        keys.append(t["key"])
        stored += [t["inchikey14"], t["catalogue_ik14"]]
        smiles.append(t["smiles"])
    h1 = pl.read_parquet(H1, columns=["key", "drawing"])
    keys.append(h1["key"])
    smiles.append(h1["drawing"])
    held_rows = []
    have = {Path(r.path).resolve(): r for r in opened}
    for path in ROSTERS:
        roster = have.get(path.resolve()) or Roster.open(path, store=store)
        keys.append(roster.table.filter(pl.col("pop") != "train")["key"])
        held_rows.append(np.flatnonzero(np.asarray(roster.roles) & (GUARD | LEGACY | C3_ABSENT | PANEL_TRUTH)))
    keys.append(held_exclusion(CLEAN_SERIES).keys)
    keys.append(pl.Series(store.metric_keys(np.unique(np.concatenate(held_rows)), workers).astype(str)))
    ext = pl.read_parquet(EXTERNAL, columns=["key", "formula"])
    keys.append(ext["key"])
    clean = lambda parts: pl.concat([x.cast(pl.String) for x in parts]).drop_nulls().unique()  # noqa: E731
    stored, smiles = clean(stored), clean(smiles)
    keys.append(stored)
    keys.append(pl.Series(store.metric_keys(store.idents_by_key(stored.to_numpy()), workers).astype(str)))
    keys.append(pl.Series(metric_keys_of(smiles.to_list(), workers).astype(str)))
    keys = clean(keys)
    return np.sort(keys.filter(keys != "").to_numpy().astype(str)), set(ext["formula"])


def structure_keys(groups: Path) -> pl.DataFrame:
    from casmi.e2s.ktrain import list_keys

    return list_keys(groups)


def unbanned(cands: pl.DataFrame, banned: np.ndarray, structure: pl.DataFrame) -> pl.DataFrame:
    ban = pl.Series(banned, dtype=pl.String)
    ban = ban.filter(ban != "").implode()
    s = structure.select(krow=pl.col("row").cast(pl.Int64), skey=pl.col("key").cast(pl.String))
    hit = lambda c: pl.col(c).is_in(ban).fill_null(False)  # noqa: E731
    return cands.join(s, on="krow", how="left", maintain_order="left").filter(~hit("key") & ~hit("skey")).drop("skey")


def own_keys(groups: Path) -> pl.DataFrame:
    c = pl.read_parquet(groups / "cands.parquet", columns=["group", "row", "key"])
    structure = c.select("group", "row").join(structure_keys(groups), on="row", how="left").select("group", "key")
    return (pl.concat([c.select("group", "key"), structure]).with_columns(pl.col("group").cast(pl.Int64))
            .filter(pl.col("key").is_not_null() & (pl.col("key") != "")).unique())


def widen(out: Path, dest: Path, chosen: np.ndarray, groups: Path = GROUPS, wide: int = SLICE_ROWS, seed: int = 0,
          workers: int = 4, pool: ServedPool | None = None, log=print) -> dict:
    t0 = time.monotonic()
    log_t = lambda msg: log(f"[{time.monotonic() - t0:6.0f}s] {msg}")  # noqa: E731
    rng = np.random.default_rng((seed, 0x77696465))
    cands = pl.read_parquet(dest / "pool.parquet")
    assert not (cands["src"] == "slice").any(), "the store is widened already"
    gt = pl.read_parquet(dest / "groups.parquet").filter(pl.col("group").is_in(pl.Series(chosen, dtype=pl.Int64).implode()))
    assert gt.height == len(np.unique(chosen)), "a chosen group is not in the store"
    regime = draw_regime(dest)
    pool = pool or ServedPool(regime["exclude"], Path(regime["roster"]))
    same_regime(pool, regime)
    g, held, exclude = load_groups(groups)
    banned, embargoed = banned_keys(groups, held, exclude, pool.store, workers=workers, opened=(pool.roster,))
    assert not set(gt["formula"]) & embargoed, "an embargoed formula among the chosen groups"
    log_t(f"loaded; {len(banned)} banned keys; {gt.height} groups")
    taken = cands.filter(pl.col("prow") >= 0).group_by("group").agg("prow")
    taken = dict(zip(taken["group"].to_list(), [np.asarray(x, np.int64) for x in taken["prow"].to_list()], strict=True))
    prop, sizes = [], []
    for grp, f in gt.select("group", "formula").iter_rows():
        rows = pool.rows(f)
        rows = rows[~np.isin(rows, taken.get(grp, np.zeros(0, np.int64)))]
        pick = rng.choice(rows, min(len(rows), wide + wide // 4), replace=False)
        prop.append(pl.DataFrame({"group": grp, "prow": pick.astype(np.int64), "order": np.arange(len(pick))},
                                 schema_overrides={"group": pl.Int64}))
        sizes.append(len(rows))
    p = pl.concat(prop)
    log_t(f"{p.height} proposals; keying them")
    p = p.with_columns(key=pl.Series(pool.keys(p["prow"].to_numpy(), workers)))
    held_keys = pl.concat([own_keys(groups), cands.select("group", "key")]).unique()
    n_prop = p.height
    p = (p.filter((pl.col("key") != "") & ~pl.col("key").is_in(pl.Series(banned).implode()))
         .join(held_keys, on=["group", "key"], how="anti")
         .sort("group", "order").unique(["group", "key"], keep="first", maintain_order=True)
         .filter(pl.int_range(pl.len()).over("group") < wide).drop("order"))
    p = p.with_columns(smiles=pl.Series(pool.smiles(p["prow"].to_numpy()), dtype=pl.String))
    mem = {grp: g.mol_id[np.flatnonzero((g.group == grp) & g.trains)] for grp in gt["group"].to_list()}
    p = p.with_columns(tanimoto=pl.Series(np.concatenate(
        [pool.similarity(part["prow"].to_numpy(), mem[int(part["group"][0])])
         for part in p.partition_by("group", maintain_order=True)])))
    log_t(f"{p.height} sampled; appending their records")
    rows = append(dest, p["prow"].to_numpy(), pool.smiles, workers, log)
    p = p.join(rows.select("prow", "row", "featurised"), on="prow", how="left", maintain_order="left")
    new = p.select("group", src=pl.lit("slice"), kind=pl.lit(MINED, pl.Int64), owner=pl.lit(-1, pl.Int64),
                   krow=pl.lit(-1, pl.Int64), prow="prow", key="key", smiles="smiles", tanimoto="tanimoto",
                   drawn=pl.lit(False), row="row", featurised="featurised")
    new = new.with_columns(cand=pl.int_range(pl.len(), dtype=pl.Int64) + int(cands["cand"].max()) + 1)
    cands = pl.concat([cands, new.select(cands.columns)])
    write_parquet(cands, dest / "pool.parquet")
    write_parquet(universe_table(cands), dest / "universe.parquet")
    info = {"groups": gt.height, "wide": wide, "proposals": n_prop, "sampled": new.height,
            "unfeaturised": int((~new["featurised"]).sum()), "appended_records": int(rows["appended"].sum()),
            "slice_left_median": float(np.median(sizes)), "per_group_median": float(new.group_by("group").len()["len"].median()),
            "tanimoto_median": new["tanimoto"].median(), "banned_keys": len(banned), "seed": seed,
            "regime": pool.regime(), "draw": regime["draw"], "seconds": time.monotonic() - t0}
    (out / "widen.json").write_text(json.dumps(info, indent=1) + "\n")
    log(json.dumps(info))
    return info


def draw_regime(dest: Path) -> dict:
    d = Path(json.loads((dest / "store.json").read_text())["draw"])
    d = d if d.is_absolute() else ROOT / d
    cfg = json.loads((d / "draw.json").read_text())["config"]
    if "exclude" not in cfg:
        raise ValueError(f"{d}/draw.json records no regime (a draw before regimes were recorded)")
    return {"roster": cfg["roster"], "exclude": int(cfg["exclude"]), "draw": str(d)}


def same_regime(pool: ServedPool, regime: dict) -> None:
    if pool.exclude != regime["exclude"] or Path(pool.roster.path).resolve() != Path(regime["roster"]).resolve():
        raise ValueError(f"the pool's regime ({pool.roster.path}, exclude {pool.exclude}) is not its draw's "
                         f"({regime['roster']}, exclude {regime['exclude']})")


def load_groups(groups: Path):
    from casmi.data.held_panels import exclusion
    from casmi.e2s.ktrain import Groups, held_groups

    exclude = exclusion()
    held = held_groups(SEL, groups)
    return Groups.load(held, groups, exclude), held, exclude


def draw(out: Path, groups: Path = GROUPS, near: int = NEAR, uniform: int = UNIFORM_ROWS, edits: int = EDIT_ROWS,
         members: int = MEMBERS, spectra: int = SPECTRA, seed: int = 0, workers: int = 4, pool: ServedPool | None = None,
         log=print) -> dict:
    from casmi.omni.data import list_keys as entry_keys

    t0 = time.monotonic()
    log_t = lambda msg: log(f"[{time.monotonic() - t0:6.0f}s] {msg}")  # noqa: E731
    rng = np.random.default_rng((seed, 0x6D696E65))
    g, held, exclude = load_groups(groups)
    pool = pool or ServedPool()
    if not (Path(pool.roster.path) / "edits").is_dir():
        raise FileNotFoundError(f"{pool.roster.path}: no edits/ (serving's one-edit generation): the generated "
                                "stratum needs a roster built with them (v2)")
    formula = pl.read_parquet(groups / "members.parquet", columns=["mol_id", "formula"]).sort("mol_id")
    assert (formula["mol_id"].to_numpy() == g.mol_id).all()
    formula = formula["formula"].to_numpy()
    smiles = pl.read_parquet(groups / "smiles.parquet")
    assert (smiles["row"].to_numpy() == np.arange(smiles.height)).all(), "smiles.parquet is not in record order"
    smiles = smiles["smiles"].to_numpy()
    structure = structure_keys(groups)
    structure_key = pl.DataFrame({"row": np.arange(len(smiles))}).join(
        structure, on="row", how="left", maintain_order="left")["key"].fill_null("").to_numpy()
    eid, vocab = entry_keys(groups, g)
    entry_key = np.where(eid >= 0, vocab[np.maximum(eid, 0)], structure_key[g.l_row])
    banned, embargoed = banned_keys(groups, held, exclude, pool.store, workers=workers, opened=(pool.roster,))
    own = own_keys(groups)
    log_t(f"loaded; {len(banned)} banned keys, {len(embargoed)} embargoed formulas")

    trains = g.trains
    counts = {"list_groups": int((np.diff(g.g_off) > 0).sum()), "few_members": 0, "embargoed": 0, "no_pool": 0}
    lists, prop, info = [], [], []
    for grp in np.flatnonzero(np.diff(g.g_off) > 0).tolist():
        mem = np.flatnonzero((g.group == grp) & trains)
        if len(mem) < 2:
            counts["few_members"] += 1
            continue
        f = str(formula[mem[0]])
        assert (formula[mem] == f).all(), "a list group of two formulas"
        if f in embargoed:
            counts["embargoed"] += 1
            continue
        rows = pool.rows(f)
        if not len(rows):
            counts["no_pool"] += 1
            continue
        a, e = int(g.g_off[grp]), int(g.g_off[grp + 1])
        neg = np.flatnonzero(g.l_kind[a:e] != TRUTH) + a
        lists.append(pl.DataFrame({"group": grp, "krow": g.l_row[neg].astype(np.int64),
                                   "kind": g.l_kind[neg].astype(np.int64), "owner": g.l_owner[neg].astype(np.int64),
                                   "key": entry_key[neg].astype(str), "drawn": g.l_drawn[neg].astype(bool)},
                                  schema_overrides={"group": pl.Int64}))
        nb = pool.nearest(g.mol_id[mem], 2 * near)
        uni = rng.choice(rows, min(len(rows), uniform + uniform // 4), replace=False)
        uni = uni[~np.isin(uni, nb)]
        prop.append(pl.DataFrame({"group": grp, "prow": np.r_[nb, uni].astype(np.int64),
                                  "src": ["near"] * len(nb) + ["uniform"] * len(uni),
                                  "order": np.arange(len(nb) + len(uni))}, schema_overrides={"group": pl.Int64}))
        info.append((grp, f, len(rows), mem))
    p = pl.concat(prop)
    log_t(f"{len(info)} groups, {p.height} proposals; keying them")
    p = p.with_columns(key=pl.Series(pool.keys(p["prow"].to_numpy(), workers)))
    counts["proposals"] = p.height
    p = (p.filter((pl.col("key") != "") & ~pl.col("key").is_in(pl.Series(banned).implode()))
         .join(own, on=["group", "key"], how="anti", maintain_order="left")
         .sort("group", "order").unique(["group", "key"], keep="first", maintain_order=True))
    p = (p.filter(pl.int_range(pl.len()).over("group", "src")
                  < pl.when(pl.col("src") == "near").then(near).otherwise(uniform))
         .drop("order"))
    p = p.with_columns(smiles=pl.Series(pool.smiles(p["prow"].to_numpy()), dtype=pl.String))
    gen, gen_pool, gen_counts = edit_sample(g, info, pool, banned, own, p.select("group", "key"), edits, rng, workers,
                                            log_t)
    counts |= gen_counts
    p = (pl.concat([p, gen.select("group", prow=pl.lit(-1, pl.Int64), src=pl.lit("edit"), key="key", smiles="smiles",
                                  owner="owner")], how="diagonal")
         .sort("group", maintain_order=True))
    lt = pl.concat(lists)
    n_list = lt.height
    lt = unbanned(lt, banned, structure)
    counts["banned_list_rows"] = n_list - lt.height
    n_list = lt.height
    lt = lt.filter(~pl.col("drawn"))
    counts["generated_list_rows"] = n_list - lt.height
    lt = lt.with_columns(smiles=pl.Series(smiles[lt["krow"].to_numpy()].tolist(), dtype=pl.String))
    log_t(f"{p.height} sampled; similarities and queries")

    mem_of = {grp: mem for grp, _, _, mem in info}
    sims = [pool.similarity(part["prow"].to_numpy(), g.mol_id[mem_of[int(part["group"][0])]])
            for part in p.partition_by("group", maintain_order=True)]
    p = p.with_columns(tanimoto=pl.Series(np.concatenate(sims)))
    cands = pl.concat([
        lt.select("group", src=pl.lit("list"), kind="kind", owner="owner", krow="krow", prow=pl.lit(-1, pl.Int64),
                  key="key", smiles="smiles", tanimoto=pl.lit(None, pl.Float64), drawn="drawn"),
        p.select("group", "src", kind=pl.when(pl.col("src") == "edit").then(REACH_GEN).otherwise(MINED).cast(pl.Int64),
                 owner=pl.col("owner").fill_null(-1), krow=pl.lit(-1, pl.Int64), prow="prow", key="key",
                 smiles="smiles", tanimoto="tanimoto", drawn=pl.col("src") == "edit"),
    ]).with_row_index("i").sort("group", "i").drop("i").with_row_index("cand").with_columns(pl.col("cand").cast(pl.Int64))
    queries = []
    for grp, _, _, mem in info:
        for i in rng.permutation(mem)[:members].tolist():
            sp = g.spec[g.spec_off[i]:g.spec_off[i + 1]]
            queries.append({"qid": len(queries), "mol_id": int(g.mol_id[i]), "group": grp,
                            "spectra": np.sort(rng.choice(sp, min(spectra, len(sp)), replace=False)).tolist(),
                            "truth_row": int(g.list_row[i])})
    out.mkdir(parents=True, exist_ok=True)
    q = pl.DataFrame(queries, schema={"qid": pl.UInt32, "mol_id": pl.Int64, "group": pl.Int64,
                                      "spectra": pl.List(pl.Int64), "truth_row": pl.Int64})
    gt = pl.DataFrame({"group": [i[0] for i in info], "formula": [i[1] for i in info],
                       "pool": [i[2] for i in info], "gen_pool": [gen_pool.get(i[0], 0) for i in info]})
    cands.write_parquet(out / "cands.parquet")
    gt.write_parquet(out / "groups.parquet")
    q.write_parquet(out / "queries.parquet")
    per_q = q.select("group", n=pl.col("spectra").list.len()).join(cands.group_by("group").len(), on="group")
    counts |= {"groups": gt.height, "candidates": cands.height,
               "by_src": dict(cands.group_by("src").len().iter_rows()), "queries": q.height,
               "cells": int((per_q["len"] + 1).sum()), "instances": int(((per_q["len"] + 1) * per_q["n"]).sum()),
               "new_smiles": p["smiles"].n_unique(), "pool_median": float(gt["pool"].median()),
               "tanimoto_median": {s: p.filter(pl.col("src") == s)["tanimoto"].median() for s in ("near", "uniform")},
               "gen_pool_median": float(gt["gen_pool"].median()),
               "generated_mass_share": float(gt["gen_pool"].sum() / (gt["gen_pool"].sum() + gt["pool"].sum())),
               "seconds": time.monotonic() - t0,
               "config": {"near": near, "uniform": uniform, "edits": edits, "members": members, "spectra": spectra,
                          "seed": seed, "groups": str(groups), "pool": type(pool).__name__, **pool.regime()}}
    (out / "draw.json").write_text(json.dumps(counts, indent=1) + "\n")
    log(json.dumps(counts))
    return counts


def edit_sample(g, info: list, pool: ServedPool, banned: np.ndarray, own: pl.DataFrame, taken: pl.DataFrame, k: int,
                rng: np.random.Generator, workers: int, log=print, chunk: int = 4096
                ) -> tuple[pl.DataFrame, dict[int, int], dict]:
    from casmi.e2s.isomers import metric_keys_of
    from casmi.structure.digests import skeletons

    r = pool.roster
    owners = pl.DataFrame({"mol_id": np.concatenate([g.mol_id[m] for *_, m in info]).astype(np.int64),
                           "group": np.concatenate([np.full(len(m), gr, np.int64) for gr, _, _, m in info])})
    formula = pl.DataFrame({"group": [gr for gr, *_ in info], "gformula": [f for _, f, *_ in info]})
    bags = (r.table.with_row_index("row").filter(pl.col("pop") == "train")
            .select("row", "qid", "formula", "w_start", "w_stop", mol_id=pl.col("mol_id").cast(pl.Int64),
                    kgroup=pl.col("kgroup").cast(pl.Int64), tgroup=pl.col("tgroup").cast(pl.Int64))
            .join(owners, on="mol_id").unique("mol_id", keep="first", maintain_order=True)
            .join(formula, on="group", how="left", maintain_order="left"))
    assert (bags["row"] == bags["qid"]).all(), "a roster whose qid is not its row"
    if ((bags["kgroup"] != bags["group"]) | (bags["formula"] != bags["gformula"]) | (bags["tgroup"] < 0)).any():
        raise ValueError(f"{r.path}: a member's training bag is of another kgroups group or formula")
    counts = {"edit_owners": owners.height, "edit_bags": bags.height}
    bags = (bags.sort("group", "qid").with_row_index("part")
            .with_columns((pl.col("part") // chunk).first().over("group")))
    raws, parts, done = [], [], 0
    for (_,), b in bags.partition_by("part", as_dict=True, maintain_order=True).items():
        rt = r.edit_routes_many(b["qid"].to_numpy(), exclude=pool.exclude, smiles=False, group=b["tgroup"].to_numpy())
        listed = pl.col("cat_row").is_between(pl.col("w_start"), pl.col("w_stop"), closed="left")
        t = (rt.lazy().select("qid", "product", "ik14", pgroup=pl.col("group").cast(pl.Int64), cat_row="cat_row",
                              is_truth="is_truth")
             .join(b.lazy().select(pl.col("qid").cast(pl.UInt32), "group", "tgroup", "w_start", "w_stop",
                                   owner="mol_id"), on="qid")
             .filter((pl.col("pgroup") == pl.col("tgroup")) & ~listed & ~pl.col("is_truth"))
             .select("group", "ik14", op=pl.col("owner").cast(pl.Int64) * 2**32 + pl.col("product").cast(pl.Int64))
             .group_by("group", "ik14").agg(pl.col("op").min())
             .select("group", owner=pl.col("op") // 2**32, product=(pl.col("op") % 2**32).cast(pl.UInt32))
             .sort("group", "product").collect())
        del rt
        raws.append(t.group_by("group").len())
        parts.append(t.with_columns(rk=pl.Series(rng.random(t.height))).sort("group", "rk")
                     .filter(pl.int_range(pl.len()).over("group") < k + k // 4).drop("rk"))
        done += b.height
        log(f"generated stratum: {done}/{bags.height} bags routed")
    if not parts:
        raise ValueError(f"{r.path}: no member of the groups has a training bag")
    raw, t = pl.concat(raws), pl.concat(parts)
    counts["edit_products"] = int(raw["len"].sum())
    sampled = t.group_by("group").len().rename({"len": "sampled"})
    t = t.join(r.product_smiles(np.unique(t["product"].to_numpy())), on="product", maintain_order="left")
    sm = t["smiles"].to_list()
    t = t.with_columns(key=pl.Series(metric_keys_of(sm, workers).astype(str)),
                       skel=pl.Series(skeletons(sm, workers, extend=False), dtype=pl.UInt64))
    blocked = member(pool.skels, t["skel"].to_numpy())
    t = t.filter(pl.Series(~blocked))
    counts["edit_blocked"] = int(blocked.sum())
    n = t.height
    t = (t.filter((pl.col("key") != "") & ~pl.col("key").is_in(pl.Series(banned).implode()))
         .join(own, on=["group", "key"], how="anti", maintain_order="left")
         .join(taken, on=["group", "key"], how="anti", maintain_order="left")
         .unique(["group", "key"], keep="first", maintain_order=True))
    kept = t.group_by("group").len().rename({"len": "kept"})
    est = (raw.join(sampled, on="group").join(kept, on="group", how="left")
           .select("group", n=(pl.col("len") * pl.col("kept").fill_null(0) / pl.col("sampled")).round().cast(pl.Int64)))
    sizes = {grp: n for grp, n in est.iter_rows() if n > 0}
    t = t.filter(pl.int_range(pl.len()).over("group") < k)
    counts |= {"edit_keyed_out": n - int(kept["kept"].sum()), "edit_sampled": t.height,
               "edit_survival": float(kept["kept"].sum() / sampled["sampled"].sum()), "edit_groups": len(sizes)}
    return t.select("group", "owner", "key", "smiles"), sizes, counts


def universe_table(pool: pl.DataFrame) -> pl.DataFrame:
    first = (pl.col("kind") == NEAREST) & (pl.int_range(pl.len()).over("group", "owner", "kind") == 0)
    return pool.filter("featurised").select("group", "row", "kind", "key",
                                            near=pl.when(first).then(pl.col("owner")).otherwise(-1),
                                            logw=pl.lit(0.0, pl.Float32))


def _packed(dest: Path, records: int) -> bool:
    try:
        meta = json.loads((dest / "packed/packed.json").read_text())
        status = np.load(dest / "packed/status.npy", mmap_mode="r")
    except (FileNotFoundError, ValueError):
        return False
    return meta["molecules"] == len(status) == records


def group_order(pool: pl.DataFrame, n_base: int, n: int) -> np.ndarray:
    r = pool.sort("group", "cand")["row"].to_numpy()
    r = r[r >= n_base]
    _, first = np.unique(r, return_index=True)
    listed = r[np.sort(first)]
    return np.r_[np.arange(n_base), listed, np.setdiff1d(np.arange(n_base, n), listed)]


def _inverse(order: np.ndarray) -> np.ndarray:
    inv = np.empty(len(order), np.int64)
    inv[order] = np.arange(len(order))
    return inv


def _swap_back(dest: Path) -> None:
    packed, staged = dest / "packed", dest / "packed.grouped"
    if not packed.exists() and staged.exists() and (dest / "packed.ungrouped").exists():
        staged.rename(packed)


def regroup(dest: Path, pool: pl.DataFrame, n_base: int, log=print) -> tuple[pl.DataFrame, dict]:
    from casmi.e2s.kpack import permute_store, rows_id

    _swap_back(dest)
    packed, staged, old = dest / "packed", dest / "packed.grouped", dest / "packed.ungrouped"
    n = len(np.load(packed / "status.npy", mmap_mode="r"))
    order = group_order(pool, n_base, n)
    tally = {}
    if rows_id(packed) is None:
        shutil.rmtree(staged, ignore_errors=True)
        permute_store(packed, staged, order, first=n_base, log=tally.update)
        packed.rename(old)
        staged.rename(packed)
        log(f"regrouped {tally['rows']} rows: {tally['swept_bytes'] / 2**30:.1f} GiB swept, "
            f"{tally['written_bytes'] / 2**30:.1f} GiB placed in {tally['seconds']:.0f} s")
    shutil.rmtree(old, ignore_errors=True)
    np.save(dest / "order.npy", order)
    inv = _inverse(order)
    return pool.with_columns(row=pl.Series(inv[pool["row"].to_numpy()])), tally | {"rows_id": rows_id(packed)}


def _rekey(path: Path, inv: np.ndarray, out) -> None:
    from casmi.e2s.ktrain import keys_of

    with np.load(path) as z:
        e = dict(z)
    keys = keys_of(inv[e["keys"] >> 32], e["keys"] & 0xFFFFFFFF)
    by = np.argsort(keys)
    np.savez(out, **e | {"keys": keys[by], "edges": e["edges"][by]})


def _durable(*paths: Path) -> None:
    for p in paths:
        fd = os.open(p, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _row_keyed(d: Path) -> list[tuple[Path, np.ndarray]]:
    out = []
    for f in sorted(d.iterdir()):
        if f.is_symlink() or not f.is_file():
            continue
        if f.suffix == ".parquet" and "row" in pl.read_parquet_schema(f):
            out.append((f, pl.read_parquet(f, columns=["row"])["row"].fill_null(-1).to_numpy()))
        elif f.suffix == ".npz":
            with np.load(f) as z:
                if "keys" in z.files:
                    out.append((f, z["keys"] >> 32))
    return out


def _rerow_store_files(part: Path, inv: np.ndarray, to: str, packed: Path) -> list[str]:
    done = []
    for f, _ in _row_keyed(part):
        if f.suffix == ".parquet":
            t = pl.read_parquet(f)
            t.with_columns(row=pl.Series(inv[t["row"].to_numpy()], dtype=t.schema["row"])).write_parquet(f)
            _durable(f)
        else:
            tmp = f.with_name(f".{f.name}.tmp")
            with open(tmp, "wb") as h:
                _rekey(f, inv, h)
                h.flush()
                os.fsync(h.fileno())
            tmp.replace(f)
            record = f.with_suffix(".json")
            if record.exists() and not record.is_symlink():
                record.write_text(json.dumps(json.loads(record.read_text()) | {"store": str(packed), "rows_id": to},
                                             indent=1) + "\n")
                _durable(record)
        done.append(f.name)
    return done


def reorder(dest: Path, tables: list[Path] = (), log=print) -> dict:
    from casmi.cache import locked
    from casmi.e2s.kpack import rows_id

    t0 = time.monotonic()
    dest = dest.resolve()
    part, old = dest.with_name(dest.name + ".grouped.partial"), dest.with_name(dest.name + ".ungrouped")
    if not dest.exists() and part.exists() and old.exists():
        part.rename(dest)
    tables = list(dict.fromkeys(Path(d).resolve() for d in tables))
    for d in tables:
        if (d / "packed").resolve() != dest / "packed":
            raise ValueError(f"{d}: not a table over {dest}")
    tally = {}
    with locked(dest / "append.lock"):
        if rows_id(dest / "packed") is None:
            for d in tables:
                _retable_from(d, None)
            n = len(np.load(dest / "packed/status.npy", mmap_mode="r"))
            for f, rows in _row_keyed(dest):
                if len(rows) and (rows.min() < 0 or rows.max() >= n):
                    raise ValueError(f"{f}: rows outside the store's {n}: finish its append (rerun it), then reorder")
            shutil.rmtree(part, ignore_errors=True)
            disk.clone(dest, part, fallback=True)
            info = json.loads((part / "store.json").read_text())
            _, tally = regroup(part, pl.read_parquet(part / "pool.parquet"), info["base_records"], log)
            tally["rerowed"] = _rerow_store_files(part, _inverse(np.load(part / "order.npy")), tally["rows_id"],
                                                  dest / "packed")
            (part / "store.json").write_text(json.dumps(info | {"rows_from": None, "rows_id": tally["rows_id"]},
                                                        indent=1) + "\n")
            _durable(part / "store.json", part / "order.npy", part)
            dest.rename(old)
            part.rename(dest)
            _durable(dest.parent)
    shutil.rmtree(old, ignore_errors=True)
    info = json.loads((dest / "store.json").read_text())
    if info.get("rows_id") != rows_id(dest / "packed"):
        raise ValueError(f"{dest}/store.json names rows id {info.get('rows_id')}, its store another")
    if tables and "rows_from" not in info:
        raise ValueError(f"{dest}: permuted when it was built (`store`), not by reorder: its tables need no re-rowing")
    order = np.load(dest / "order.npy")
    for d in tables:
        retable(d, order, info["rows_from"], info["rows_id"])
    out = tally | {"rows_id": info["rows_id"], "tables": [str(d) for d in tables], "seconds": time.monotonic() - t0}
    log(json.dumps(out))
    return out


RETABLE_STAGED = ("table.parquet", "edges.npz", "build.json")


def _retable_from(d: Path, frm: str | None) -> None:
    for name in RETABLE_STAGED[:2]:
        if (d / name).is_symlink():
            raise ValueError(f"{d}/{name} is a link: re-row the table it links to and rebuild this one")
    if (built := json.loads((d / "build.json").read_text()).get("rows_id")) != frm:
        raise ValueError(f"{d} was built over rows id {built}, not {frm}: rebuild it")


def retable(d: Path, order: np.ndarray, frm: str | None, to: str) -> None:
    journal = d / ".retable.json"
    if not journal.exists():
        if json.loads((d / "build.json").read_text()).get("rows_id") == to:
            return
        _retable_from(d, frm)
        inv = _inverse(order)
        t = pl.read_parquet(d / "table.parquet")
        t.with_columns(row=pl.Series(inv[t["row"].to_numpy()])).write_parquet(d / ".table.parquet.tmp")
        if (d / "edges.npz").exists():
            with open(d / ".edges.npz.tmp", "wb") as f:
                _rekey(d / "edges.npz", inv, f)
        build = json.loads((d / "build.json").read_text())
        (d / ".build.json.tmp").write_text(json.dumps(build | {"rows_id": to}, indent=1) + "\n")
        (d / ".retable.json.tmp").write_text(json.dumps({"from": frm, "to": to}) + "\n")
        (d / ".retable.json.tmp").replace(journal)
    for name in RETABLE_STAGED:
        if (d / f".{name}.tmp").exists():
            (d / f".{name}.tmp").replace(d / name)
    journal.unlink()


def store(out: Path, dest: Path, groups: Path = GROUPS, spectra512: Path = ROOT / "data/e2s/kgroups512",
          workers: int = 4, log=print) -> dict:
    from casmi.e2s.kgroups import records
    from casmi.e2s.kpack import append_store
    from casmi.molstore import MolStore, mol_cache
    from casmi.omni.evaluate import UNSCORED

    t0 = time.monotonic()
    log_t = lambda msg: log(f"[{time.monotonic() - t0:6.0f}s] {msg}")  # noqa: E731
    cands = pl.read_parquet(out / "cands.parquet")
    new = cands.filter(pl.col("src") != "list")["smiles"].unique(maintain_order=True)
    found = records(new, workers, log_t).sort("idx", maintain_order=True)
    n_base = len(np.load(groups / "packed/status.npy"))
    at = found.with_row_index("i").select("smiles", row=pl.col("i").cast(pl.Int64) + n_base, idx="idx")
    assert not dest.exists(), dest
    final, d512 = dest, dest.with_name(dest.name + "512")
    dest, d512_part = dest.with_name(dest.name + ".partial"), d512.with_name(d512.name + ".partial")
    for d in (d512, d512_part):
        shutil.rmtree(d, ignore_errors=True)
    if dest.exists():
        _swap_back(dest)
    if _packed(dest, n_base + at.height):
        log_t(f"{dest}: packing committed, resuming at the pool")
    else:
        shutil.rmtree(dest, ignore_errors=True)
        dest.mkdir(parents=True)
        for f in ("members.parquet", "cands.parquet", "build.json"):
            (dest / f).write_bytes((groups / f).read_bytes())
        for f in ("spectra", "smiles.parquet", "smiles.json"):
            (dest / f).symlink_to((groups / f).resolve())
        disk.clone(groups / "packed", dest / "packed", fallback=True)
        tally = []
        rows = append_store(dest / "packed", MolStore(mol_cache()), at["idx"].to_numpy(), log=tally.append)
        assert (rows == at["row"].to_numpy()).all()
        t = tally[0]
        log_t(f"packed: {t['records']} records, {t['bytes'] / 2**30:.1f} GiB written in {t['seconds']:.0f} s "
              f"({t['bytes'] / 2**30 / max(t['seconds'], 1e-9):.2f} GiB/s)")
    cands = (cands.join(at.select("smiles", srow="row"), on="smiles", how="left", maintain_order="left")
             .with_columns(row=pl.when(pl.col("src") == "list").then(pl.col("krow")).otherwise(pl.col("srow")))
             .drop("srow"))
    assert cands["row"].null_count() == 0
    cands, regrouped = regroup(dest, cands, n_base, log_t)
    status = np.load(dest / "packed/status.npy")
    cands = cands.with_columns(featurised=pl.Series(status[cands["row"].to_numpy()] != UNSCORED))
    cands.write_parquet(dest / "pool.parquet")
    (dest / "groups.parquet").write_bytes((out / "groups.parquet").read_bytes())
    universe = universe_table(cands)
    universe.write_parquet(dest / "universe.parquet")
    summary = {"base_records": n_base, "records": len(status), "added": at.height,
               "unfeaturised": int((~cands["featurised"]).sum()), "universe_rows": universe.height,
               "rows_id": regrouped["rows_id"], "seconds": time.monotonic() - t0, "draw": str(out)}
    (dest / "store.json").write_text(json.dumps(summary, indent=1) + "\n")
    d512_part.mkdir()
    for f in dest.iterdir():
        if f.name != "spectra":
            (d512_part / f.name).symlink_to(final.resolve() / f.name)
    (d512_part / "spectra").symlink_to((spectra512 / "spectra").resolve(), target_is_directory=True)
    d512_part.rename(d512)
    dest.rename(final)
    log(json.dumps(summary))
    return summary


def table(out: Path, dest: Path, spectra: Path, name: str, members: int = MEMBERS, per_query: int = SPECTRA,
          edges_base: Path | None = None, src: str | None = None) -> Path:
    from casmi.e2s.kpack import rows_id
    from casmi.spectra import SpectrumStore

    d = out / name
    d.mkdir()
    pool = pl.read_parquet(dest / "pool.parquet").filter("featurised")
    if src is not None:
        pool = pool.filter(pl.col("src") == src)
    q = (pl.read_parquet(out / "queries.parquet").filter(pl.int_range(pl.len()).over("group") < members)
         .with_columns(pl.col("spectra").list.head(per_query)))
    if src is not None:
        q = q.filter(pl.col("group").is_in(pool["group"].unique().implode()))
    truth = q.select("qid", "group", cand=pl.lit(-1, pl.Int64), row="truth_row", ik14=pl.lit(""),
                     is_true=pl.lit(True))
    rest = q.select("qid", "group").join(pool.select("group", "cand", "row", ik14="key"), on="group").with_columns(
        is_true=pl.lit(False))
    t = (pl.concat([truth, rest], how="vertical_relaxed").sort("qid", "cand").with_columns(ok=pl.lit(True)))
    t.write_parquet(d / "table.parquet")
    q.select("qid", "spectra").write_parquet(d / "queries.parquet")
    (d / "packed").symlink_to((dest / "packed").resolve(), target_is_directory=True)
    (d / "spectra").symlink_to((spectra / "spectra").resolve(), target_is_directory=True)
    build = {"store": str(SpectrumStore().path), "rows": t.height, "queries": q.height, "spectra": str(spectra),
             "instances": int(t.group_by("qid").len().join(q.select("qid", s=pl.col("spectra").list.len()), on="qid")
                              .select(pl.col("len") * pl.col("s")).sum().item()),
             "members": members, "per_query": per_query, "rows_id": rows_id(dest / "packed"), "src": src} | ({"edges_base": str(edges_base)} if edges_base else {})
    (d / "build.json").write_text(json.dumps(build, indent=1) + "\n")
    return d


ROW_MAP = pl.Schema({"prow": pl.Int64, "row": pl.Int64, "smiles": pl.String})


def row_map(dest: Path) -> pl.DataFrame:
    path = dest / "rows.parquet"
    if path.exists():
        return pl.read_parquet(path)
    return (pl.read_parquet(dest / "pool.parquet", columns=["prow", "row", "smiles"]).filter(pl.col("prow") >= 0)
            .unique("prow", keep="first", maintain_order=True).cast(dict(ROW_MAP)))


def append(dest: Path, prows: np.ndarray, smiles_of: Callable[[np.ndarray], list[str]] | None = None,
           workers: int = 4, log=print) -> pl.DataFrame:
    from casmi.cache import locked
    from casmi.e2s.kpack import append_records, roll_back
    from casmi.omni.evaluate import UNSCORED
    from casmi.structure.featurise import records

    want = pl.Series("prow", np.asarray(prows, np.int64)).unique(maintain_order=True)
    with locked(dest / "append.lock"):
        n = roll_back(dest / "packed")
        journal = dest / "appended.parquet"
        done = (pl.read_parquet(journal) if journal.exists() else pl.DataFrame(schema={"smiles": pl.String, "row": pl.Int64}))
        done = done.filter(pl.col("row") < n)
        have = row_map(dest)
        todo = want.filter(~want.is_in(have["prow"].implode()))
        if smiles_of is None and len(todo):
            from casmi.e2s.isomers import STORE, IsomerStore
            from casmi.e2s.kgroups import SPLITS

            smiles_of = IsomerStore.open(STORE, SPLITS).smiles
        new = pl.DataFrame({"prow": todo, "smiles": smiles_of(todo.to_numpy()) if len(todo) else []},
                           schema={"prow": pl.Int64, "smiles": pl.String})
        held = pl.concat([
            pl.read_parquet(dest / "smiles.parquet").select(pl.col("smiles"), pl.col("row").cast(pl.Int64)),
            pl.read_parquet(dest / "pool.parquet", columns=["smiles", "row"]),
            have.select("smiles", "row"),
            done,
        ]).unique("smiles", keep="first")
        new = new.join(held, on="smiles", how="left", maintain_order="left")
        lacking = new.filter(pl.col("row").is_null())["smiles"].unique(maintain_order=True)
        tally = {}
        if len(lacking):
            got = pl.DataFrame({"smiles": lacking, "new_row": np.arange(n, n + len(lacking), dtype=np.int64)})
            write_parquet(pl.concat([done, got.rename({"new_row": "row"})]), journal)
            rows = append_records(dest / "packed", records(lacking.to_list(), workers=workers), log=tally.update)
            assert (rows == got["new_row"].to_numpy()).all()
            new = (new.join(got, on="smiles", how="left", maintain_order="left")
                   .with_columns(pl.coalesce("row", "new_row").alias("row")).drop("new_row"))
        assert new["row"].null_count() == 0
        out = pl.concat([have, new.select(ROW_MAP.names()).cast(dict(ROW_MAP))])
        write_parquet(out, dest / "rows.parquet")
        for f in ("rows.parquet", "appended.parquet"):
            twin = dest.with_name(dest.name + "512") / f
            if twin.parent.exists() and not twin.is_symlink() and (dest / f).exists():
                twin.symlink_to((dest / f).resolve())
        status = np.load(dest / "packed/status.npy", mmap_mode="r")
        res = want.to_frame().join(out, on="prow", how="left", maintain_order="left")
        res = res.with_columns(appended=pl.col("row") >= n,
                               featurised=pl.Series(np.asarray(status)[res["row"].to_numpy()] != UNSCORED))
    log(json.dumps({"prows": len(want), "mapped_before": len(want) - len(todo), "appended_records": len(lacking),
                    "unfeaturised": int((~res["featurised"]).sum()), "append": tally}))
    return res


def write_parquet(df: pl.DataFrame, path: Path) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    df.write_parquet(tmp)
    tmp.replace(path)


def margins(t: pl.DataFrame, score: pl.Series) -> pl.DataFrame:
    t = t.with_columns(score=score)
    truth = t.filter("is_true").select("qid", truth="score").drop_nulls()
    r = (t.filter(~pl.col("is_true")).join(truth, on="qid").drop_nulls("score")
         .with_columns(margin=pl.col("score") - pl.col("truth")))
    return r.group_by("group", "cand").agg(margin=pl.col("margin").max(), beats=(pl.col("margin") > 0).sum(),
                                            queries=pl.len())


def round_lists(budget: np.ndarray, pool: pl.DataFrame, groups_t: pl.DataFrame, mg: pl.DataFrame,
                truths: pl.DataFrame, hard_share: float = HARD_SHARE, seed: int = 0) -> tuple[pl.DataFrame, dict]:
    if pool["src"].is_in(["reach"]).any():
        raise ValueError("a reach-era store (round 1's draw): its generated stratum is not serving's; draw anew")
    rng = np.random.default_rng((seed, 0x6C697374))
    size = {grp: (n, n_gen) for grp, n, n_gen in groups_t.select("group", "pool", "gen_pool").iter_rows()}
    stratum = pl.col("src").replace_strict({s: k for k, srcs in STRATA.items() for s in srcs}, return_dtype=pl.String)
    certain = dict(pool.filter(stratum == "certain").group_by("group").len().iter_rows())
    pool = pool.filter("featurised").join(mg, on=["group", "cand"], how="left").with_columns(stratum=stratum)
    out, stats = [], {"hard": 0, "uniform": dict.fromkeys(STRATA, 0), "groups_short_uniform": 0, "hard_beaters": 0,
                      "generated_mass": []}
    for part in pool.partition_by("group", maintain_order=True):
        grp = int(part["group"][0])
        b = int(budget[grp])
        n_cat, n_gen = size[grp]
        by = {k: part.filter(pl.col("stratum") == k) for k in STRATA}
        n = {"certain": by["certain"].height, "catalogue": max(n_cat - certain.get(grp, 0), by["catalogue"].height),
             "generated": max(n_gen, by["generated"].height)}
        unit = {k: n[k] / by[k].height if by[k].height else 0.0 for k in STRATA}
        hard = (part.filter(pl.col("margin").is_not_null()).sort(["margin", "cand"], descending=[True, False])
                .head(round(hard_share * b)))
        rest = {k: x.filter(~pl.col("cand").is_in(hard["cand"].implode())) for k, x in by.items()}
        mass = {k: unit[k] * rest[k].height for k in STRATA}
        m = min(b - hard.height, sum(x.height for x in rest.values()))
        take = allocate(m, mass, {k: x.height for k, x in rest.items()})
        stats["groups_short_uniform"] += int(sum(take.values()) < b - hard.height)
        stats["generated_mass"].append(n["generated"] / (n["generated"] + n["catalogue"] + n["certain"]))
        first = (pl.col("kind") == NEAREST) & (pl.int_range(pl.len()).over("owner", "kind") == 0)
        parts = [hard.select("group", "row", "kind", "key", near=pl.when(first).then(pl.col("owner")).otherwise(-1),
                             logw=pl.col("stratum").replace_strict({k: math.log(u) if u else 0.0 for k, u in unit.items()},
                                                                   return_dtype=pl.Float32),
                             src="src", margin="margin", drawn="drawn", hard=pl.lit(True))]
        for k, x in rest.items():
            if take[k]:
                parts.append(x[np.sort(rng.choice(x.height, take[k], replace=False))].select(
                    "group", "row", "kind", "key", near=pl.lit(-1, pl.Int64),
                    logw=pl.lit(math.log(mass[k] / take[k]), pl.Float32), src="src", margin="margin", drawn="drawn",
                    hard=pl.lit(False)))
                stats["uniform"][k] += take[k]
        out.append(pl.concat(parts))
        stats["hard"] += hard.height
        stats["hard_beaters"] += int((hard["margin"] > 0).sum())
    t = pl.concat(out)
    gm = np.array(stats.pop("generated_mass"))
    w = t["logw"].cast(pl.Float64).exp()
    stats |= {"groups": len(out), "rows": t.height,
              "generated_mass": {"group_median": float(np.median(gm)) if len(gm) else None,
                                 "listed": float((w * t["drawn"]).sum() / w.sum())},
              "logw": {h: {str(x): t.filter(pl.col("hard") == (h == "hard"))["logw"].quantile(x) for x in (0.1, 0.5, 0.9)}
                       for h in ("hard", "uniform")},
              "hard_by_src": dict(t.filter("hard").group_by("src").len().iter_rows()),
              "origin": origin_probe(truths.join(groups_t.select("group"), on="group"), t)}
    return t.drop("src", "margin", "drawn", "hard"), stats


def allocate(m: int, mass: dict[str, float], avail: dict[str, int]) -> dict[str, int]:
    take = dict.fromkeys(mass, 0)
    live = [k for k in mass if mass[k] > 0 and avail[k] > 0]
    for k in sorted(live, key=lambda k: -mass[k])[:m]:
        take[k] = 1
    live = [k for k in live if take[k] < avail[k]]
    while live and sum(take.values()) < m:
        k = min(live, key=lambda k: (take[k] + 1) / mass[k])
        take[k] += 1
        if take[k] == avail[k]:
            live.remove(k)
    return take


def origin_probe(truths: pl.DataFrame, t: pl.DataFrame) -> dict:
    tp = float(truths["drawn"].mean())
    w = np.exp(t["logw"].to_numpy().astype(np.float64))
    d = t["drawn"].to_numpy()
    neg = {"unweighted": float(d.mean()), "weighted": float((w * d).sum() / w.sum())}
    return {"truths": truths.height, "truths_drawn": tp, "negatives_drawn": neg,
            "auc": {k: 0.5 * (1 + tp - v) for k, v in neg.items()}}


def lists(out: Path, dest: Path, table_name: str, name: str, groups: Path = GROUPS, hard_share: float = HARD_SHARE,
          also: list[tuple[str, str]] = (), out_name: str | None = None, log=print) -> dict:
    g, held, exclude = load_groups(groups)
    pool = pl.read_parquet(dest / "pool.parquet")
    banned, _ = banned_keys(groups, held, exclude)
    n_pool = pool.height
    pool = unbanned(pool, banned, structure_keys(groups))
    grp = np.repeat(np.arange(len(g.g_off) - 1), np.diff(g.g_off))
    budget = np.bincount(grp[g.l_kind != TRUTH], minlength=len(g.g_off) - 1)
    is_truth = g.l_kind == TRUTH
    truths = pl.DataFrame({"group": grp[is_truth].astype(np.int64), "drawn": g.l_drawn[is_truth].astype(bool)})
    mg, used = [], []
    for tn, sn in [(table_name, name), *also]:
        d = out / tn
        t = pl.read_parquet(d / "table.parquet")
        s = pl.read_parquet(d / "scores" / f"{sn}.parquet")
        assert s.height == t.height and (s["qid"] == t["qid"]).all()
        mg.append(margins(t, s["score"]))
        used.append(str(d / "scores" / f"{sn}.parquet"))
    mg = pl.concat(mg)
    assert mg.select(pl.struct("group", "cand").is_unique().all()).item(), "a candidate scored in two tables"
    lt, stats = round_lists(budget, pool, pl.read_parquet(dest / "groups.parquet"), mg, truths, hard_share)
    out_name = out_name or name
    lt.write_parquet(dest / f"lists_{out_name}.parquet")
    stats |= {"scores": used, "hard_share": hard_share, "banned_candidates": n_pool - pool.height}
    (dest / f"lists_{out_name}.json").write_text(json.dumps(stats, indent=1) + "\n")
    log(json.dumps(stats))
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("draw", "store", "reorder", "widen", "table", "lists"))
    ap.add_argument("--out", type=Path, required=True, help="the working directory (draw's output, the tables)")
    ap.add_argument("--groups", type=Path, default=GROUPS)
    ap.add_argument("--store", type=Path, help="store/table/lists: the store directory")
    ap.add_argument("--spectra", type=Path, help="table: the groups directory whose spectra pack is read")
    ap.add_argument("--table", help="lists: the scoring table's name")
    ap.add_argument("--tables", type=Path, nargs="*", default=[], help="reorder: scoring directories to re-row")
    ap.add_argument("--name", help="table: its name; lists: the scores' name")
    ap.add_argument("--near", type=int, default=NEAR)
    ap.add_argument("--uniform", type=int, default=UNIFORM_ROWS)
    ap.add_argument("--edits", type=int, default=EDIT_ROWS, help="draw: generated rows sampled per group")
    ap.add_argument("--members", type=int, default=MEMBERS)
    ap.add_argument("--spectra-per-query", type=int, default=SPECTRA)
    ap.add_argument("--hard-share", type=float, default=HARD_SHARE)
    ap.add_argument("--edges-base", type=Path, help="table: a kinetics count over kgroups' rows on --spectra's pack")
    ap.add_argument("--chosen", type=Path, help="widen: a parquet whose group column is the groups to widen")
    ap.add_argument("--wide", type=int, default=SLICE_ROWS, help="widen: catalogue rows per chosen group")
    ap.add_argument("--src", help="table: only this source's candidates (and their groups' queries)")
    ap.add_argument("--also", nargs="*", default=[], help="lists: TABLE:SCORES pairs whose margins are merged in")
    ap.add_argument("--out-name", help="lists: the lists' name (default the scores')")
    ap.add_argument("--roster", type=Path, help="draw: the roster directory (default casmi.roster.ROSTER)")
    ap.add_argument("--exclude", type=int, help="draw: the roster roles a negative may not hold (default the "
                    "roster sampler's; round 1's strict regime is casmi.roster.HELD_EXCLUDE, 51)")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.stage != "draw" and (a.roster or a.exclude is not None):
        ap.error("--roster and --exclude are draw's: a later stage runs under its draw's regime")
    if a.stage == "draw":
        draw(a.out, a.groups, near=a.near, uniform=a.uniform, edits=a.edits, members=a.members,
             spectra=a.spectra_per_query, workers=a.workers, pool=ServedPool(a.exclude, a.roster))
    elif a.stage == "store":
        store(a.out, a.store, a.groups, workers=a.workers)
    elif a.stage == "reorder":
        reorder(a.store, a.tables)
    elif a.stage == "widen":
        widen(a.out, a.store, pl.read_parquet(a.chosen, columns=["group"])["group"].to_numpy(), a.groups, a.wide,
              workers=a.workers)
    elif a.stage == "table":
        print(table(a.out, a.store, a.spectra, a.name, a.members, a.spectra_per_query, a.edges_base, a.src))
    else:
        lists(a.out, a.store, a.table, a.name, a.groups, a.hard_share,
              [tuple(x.split(":", 1)) for x in a.also], a.out_name)


if __name__ == "__main__":
    main()
