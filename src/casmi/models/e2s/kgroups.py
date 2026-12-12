from __future__ import annotations

import argparse
import json
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import polars as pl

from casmi.core.cache import CSRCache
from casmi.core.data.splits import CLASS_MIX
from casmi.models.e2s.isomers import STORE, IsomerStore, split_identity
from casmi.models.e2s.kdraw import drawings, scaffold_split
from casmi.models.e2s.slices import INDEX, SliceIndex, prefix
from casmi.models.generate.reach import ROWS, VERSION
from casmi.core.holdout import STRUCTURES, held_out_keys
from casmi.core.molstore import GROUPS, MolStore, _record_columns, mol_cache
from casmi.core.receipt import file_digest
from casmi.core.spectra import SpectrumStore
from casmi.core.structure.digests import skeletons

ROOT = Path(__file__).resolve().parents[4]
SPLITS = ROOT / "data/splits"
FWD_V2 = ROOT / "runs/forward/v2/best.pt"
A3_SHORT = ROOT / "data/tmp/repair_top_20261025/gate/a3_short.parquet"
REACH = ROOT / "data/decoys/reach/splits"
KINDS = ("truth", "nearest", "np", "uniform", "reach", "reach_db")
TRUTH, NEAREST, NP_KIND, UNIFORM, REACH_GEN, REACH_DB = range(len(KINDS))
QUOTA = ((NEAREST, .25), (REACH_DB, .15), (REACH_GEN, .35), (NP_KIND, .05))
DB_DRAWN = 0.5
CAND_SCHEMA = {"group": pl.Int64, "kind": pl.UInt8, "owner": pl.Int64, "key": pl.String, "skel": pl.UInt64,
               "ident": pl.UInt64, "db_row": pl.Int64, "drawn": pl.Boolean, "seed": pl.Int16, "site": pl.Int16,
               "sub": pl.String}


def member(sorted_keys: np.ndarray, x: np.ndarray) -> np.ndarray:
    if not len(sorted_keys):
        return np.zeros(len(x), bool)
    at = np.minimum(np.searchsorted(sorted_keys, x), len(sorted_keys) - 1)
    return sorted_keys[at] == x


def a3_keys() -> tuple[np.ndarray, np.ndarray]:
    a3 = pl.read_parquet(A3_SHORT, columns=["ik14", "is_true"])
    every = np.unique(a3["ik14"].cast(pl.Binary).to_numpy().astype("S14"))
    wrong = np.unique(a3.filter(~pl.col("is_true"))["ik14"].cast(pl.Binary).to_numpy().astype("S14"))
    return every, wrong


def training_spectra(spectra: SpectrumStore, fwd_cfg) -> dict[int, np.ndarray]:
    from casmi.nn.training import eligible_spectra, group_by_mol

    corpus = MolStore(ROOT / fwd_cfg.molstore)
    keys = pl.read_parquet(STRUCTURES, columns=["key"])["key"].to_numpy()
    held = np.isin(keys, held_out_keys(SPLITS))
    train = eligible_spectra(spectra, corpus, fwd_cfg)
    train[np.isin(spectra.mol_id, np.load(SPLITS / "train_excluded_mols.npy"))] = False
    train[np.load(SPLITS / "train_excluded_spectra.npy")] = False
    train[np.load(SPLITS / "val_spectra.npy")] = False
    train &= ~held[spectra.mol_id]
    return group_by_mol(np.flatnonzero(train), spectra.mol_id)


def records(smiles: pl.Series, workers: int, log=print) -> pl.DataFrame:
    cache, distinct = mol_cache(), smiles.unique()
    found = cache.found(distinct)
    cached = len(found)
    log(f"{len(distinct)} distinct structures; {cached} in the shared molecule cache, {len(distinct) - cached} to featurise into it")
    if cached == len(distinct):
        return (distinct.to_frame("smiles").join(found, on="smiles", how="left", maintain_order="left")
                .rename({"row": "idx"}))
    del found
    idx = cache.rows(distinct, workers)
    log("featurised")
    return pl.DataFrame({"smiles": distinct, "idx": idx})


def committed_before(cache: CSRCache, when: float) -> int:
    later = [int(p.stem) for p in (cache.root / "index").glob("*.parquet") if p.stat().st_mtime > when]
    return min(later) if later else len(cache)


def _canonical(smiles: str) -> bool:
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    return mol is not None and Chem.MolToSmiles(mol) == smiles


def recover_smiles(out: Path, sample: int = 5000, workers: int = 8, seed: int = 0, log=print) -> tuple[pl.DataFrame, dict]:
    from casmi.models.e2s.kpack import source_rows
    from casmi.core.eval.candidates import metric_keys

    packed = MolStore(out / "packed")
    cache = mol_cache()
    n_source = committed_before(cache, (out / "packed/packed.json").stat().st_mtime)
    off, cand = source_rows(packed, MolStore(cache), n_source)
    n = np.diff(off)
    graph = {"records": len(packed), "source_rows": n_source, "one": int((n == 1).sum()), "several": int((n > 1).sum()),
             "none": int((n == 0).sum()), "most": int(n.max())}
    log(f"graph matches {graph}")
    assert graph["none"] == 0, "a packed record no cache row holds"
    found = cache.index().filter(pl.col("row").is_in(pl.Series(np.unique(cand)).implode())).collect(engine="streaming")
    spelled = pl.DataFrame({"row": cand}).join(found, on="row", how="left", maintain_order="left")["smiles"]
    assert spelled.null_count() == 0
    spelled = np.array(spelled.to_list(), object)
    owner = np.repeat(np.arange(len(n)), n)
    ok = np.ones(len(cand), bool)

    members = pl.read_parquet(out / "members.parquet", columns=["mol_id", "group", "formula", "row", "list_row", "drawn"])
    cands = pl.read_parquet(out / "cands.parquet", columns=["group", "kind", "key", "row", "drawn"])
    structures = pl.read_parquet(STRUCTURES, columns=["key", "smiles"])
    store = IsomerStore.open(STORE, SPLITS)
    mol = members["mol_id"].to_numpy()
    own = store.anchors.own[mol]
    truth = np.array(structures["smiles"].gather(mol).to_list(), object)
    truth[own >= 0] = store.smiles(own[own >= 0])
    is_truth = np.zeros(len(n), bool)
    is_truth[members["row"].to_numpy()] = True
    want = np.empty(len(n), object)
    want[members["row"].to_numpy()] = truth
    ok &= ~is_truth[owner] | (spelled == want[owner])
    group_formula = members.select("group", "formula").unique("group")
    several = n > 1
    db = (cands.filter(~pl.col("drawn") & pl.col("row").is_in(pl.Series(np.flatnonzero(several & ~is_truth)).implode()))
          .join(group_formula, on="group").unique(["row", "key"]))
    allowed: dict[int, set[str]] = {}
    for (f,), part in db.group_by("formula"):
        g = store.group(f)
        mine = store.ik14[g.start:g.stop]
        for r, k in zip(part["row"].to_list(), part["key"].to_list(), strict=True):
            at = g.start + np.flatnonzero(mine == np.bytes_(k))
            allowed.setdefault(r, set()).update(store.smiles(at))
    in_db = np.array([o not in allowed or s in allowed[o] for o, s in zip(owner.tolist(), spelled.tolist(), strict=True)])
    ok &= in_db
    drawn = np.zeros(len(n), bool)
    drawn[cands.filter("drawn")["row"].to_numpy()] = True
    drawn[members.filter("drawn")["list_row"].to_numpy()] = True
    drawn &= ~is_truth & ~np.isin(np.arange(len(n)), db["row"].to_numpy())
    stereo = pl.Series(spelled.tolist(), dtype=pl.String).str.contains(r"[@/\\]").to_numpy()
    one = np.flatnonzero(drawn & ~several)
    graph["drawings_of_one_spelling"] = {"records": len(one), "with_stereo": int(stereo[off[one]].sum())}
    drawn &= several
    at = np.flatnonzero(drawn[owner])
    ok[at] &= ~stereo[at] & np.array([_canonical(s) for s in spelled[at].tolist()], bool)
    while True:
        left = np.bincount(owner[ok], minlength=len(n))
        taken = np.unique(cand[ok & (left[owner] == 1)])
        drop = ok & (left[owner] > 1) & np.isin(cand, taken)
        if not drop.any():
            break
        ok &= ~drop
    left = np.bincount(owner[ok], minlength=len(n))
    decided = {"exact": int((left == 1).sum()), "ambiguous": int((left > 1).sum()), "missing": int((left == 0).sum()),
               "several_spellings": {"member_truth": int((several & is_truth).sum()), "database": int(len(allowed)),
                                     "drawing": int(drawn.sum())}}
    undecided = np.flatnonzero(left > 1)
    decided["undecided_by"] = {"database": int(np.isin(undecided, db["row"].to_numpy()).sum()), "drawing": int(drawn[undecided].sum())}
    decided["undecided_examples"] = [[int(r), spelled[off[r]:off[r + 1]][ok[off[r]:off[r + 1]]].tolist()] for r in undecided[:20].tolist()]
    log(f"decided {decided}")
    assert decided["missing"] == 0, "a record none of whose spellings its provenance allows"
    keep = np.flatnonzero(ok)
    keep = keep[np.r_[True, owner[keep][1:] != owner[keep][:-1]]]
    assert np.array_equal(owner[keep], np.arange(len(n)))
    smiles = pl.DataFrame({"row": np.arange(len(n), dtype=np.int64), "smiles": spelled[keep].tolist()},
                          schema={"row": pl.Int64, "smiles": pl.String})
    assert smiles["smiles"].n_unique() == smiles.height, "two records of one SMILES"
    assert (smiles["smiles"].gather(members["row"]).to_numpy() == truth).all()

    rng = np.random.default_rng(seed)
    rows = np.sort(rng.choice(len(n), min(sample, len(n)), replace=False))
    keyed = pl.concat([
        members.select("row", key=pl.Series(structures["key"].gather(mol)), source=pl.lit("member_truth")),
        members.filter("drawn").select(row="list_row", key=pl.Series(structures["key"].gather(members.filter("drawn")["mol_id"])),
                                       source=pl.lit("truth_drawing")),
        cands.filter(pl.col("drawn") & (pl.col("key") != "")).select("row", "key", source=pl.lit("drawn_candidate")),
    ]).filter(pl.col("row").is_in(pl.Series(rows).implode())).unique(["row", "key"])
    got = metric_keys(smiles["smiles"].gather(keyed["row"]).unique().to_list(), workers)
    keyed = (keyed.join(smiles, on="row").join(got, on="smiles", how="left", suffix="_recovered")
             .with_columns(equal=pl.col("key") == pl.col("key_recovered")))
    check = {"sample": len(rows), **{s: {"checked": p.height, "equal": int(p["equal"].sum())}
                                     for (s,), p in keyed.group_by("source")}}
    sdb = (cands.filter(~pl.col("drawn") & (pl.col("kind") != TRUTH) & pl.col("row").is_in(pl.Series(rows).implode()))
           .join(group_formula, on="group").unique(["row", "key"]).join(smiles, on="row"))
    stored = 0
    for f, k, s in sdb.select("formula", "key", "smiles").iter_rows():
        g = store.group(f)
        at = g.start + np.flatnonzero(store.ik14[g.start:g.stop] == np.bytes_(k))
        stored += s in set(store.smiles(at))
    check["database_candidate"] = {"checked": sdb.height, "stored_row_with_key": stored}
    log(f"sample check {check}")
    return smiles, {"graph": graph, "decided": decided, "check": check}


@dataclass
class GroupConfig:
    max_members: int = 6
    r_share: float = 0.25
    rank_groups: int = 20_000
    all_eligible: bool = False
    cands: int = 64
    profile: int = 0
    seed: int = 0
    workers: int = 8


def chunk_formulas(mols: np.ndarray, formula: np.ndarray, max_members: int, rng: np.random.Generator) -> np.ndarray:
    group = np.empty(len(mols), np.int64)
    order = np.lexsort((rng.random(len(mols)), formula))
    f = formula[order]
    starts = np.flatnonzero(np.r_[True, f[1:] != f[:-1]])
    ends = np.r_[starts[1:], len(f)]
    g = 0
    for a, b in zip(starts.tolist(), ends.tolist(), strict=True):
        k = -(-(b - a) // max_members)
        for part in np.array_split(order[a:b], k):
            group[part] = g
            g += 1
    return group


def list_tiers(eligible: np.ndarray, rank_groups: int, all_eligible: bool, rng: np.random.Generator) -> list[np.ndarray]:
    first = np.sort(rng.choice(eligible, min(rank_groups, len(eligible)), replace=False))
    return [first, np.setdiff1d(eligible, first)] if all_eligible else [first]


def tier_streams(rng: np.random.Generator, seed: int, tiers: int) -> list[np.random.Generator]:
    return [rng, *(np.random.default_rng((seed, t)) for t in range(1, tiers))]


def draw_truths(reachable: np.ndarray, tier: np.ndarray, rngs: list[np.random.Generator], target: float) -> tuple[np.ndarray, list[float]]:
    drawn, p = np.zeros(len(tier), bool), []
    for t, r in enumerate(rngs):
        in_t = tier == t
        p.append(min(1.0, target * int(in_t.sum()) / max(int((reachable & in_t).sum()), 1)))
        drawn |= reachable & in_t & (r.random(len(tier)) < p[t])
    return drawn, p


def generated_truth_share(owners: pl.DataFrame, budget: int = ROWS) -> float:
    novel = owners.filter(pl.col("status").is_null() & ~pl.col("unblocked") & ~pl.col("known"))
    made = float((novel["made"].cast(pl.Int64).fill_null(budget) < budget).mean())
    c3 = CLASS_MIX["C3"] * made
    return c3 / (c3 + CLASS_MIX["C1"] + CLASS_MIX["C2"])


class Reach:
    COLUMNS = ("mol_id", "order", "key", "skel", "ident", "seed", "site", "sub", "db_row")

    def __init__(self, path: Path, owners: np.ndarray, version: int = VERSION):
        self.path = path
        inputs = json.loads((path / "manifest.json").read_text())["inputs"]
        if inputs["version"] != version or inputs["parameters"]["rows"] != ROWS:
            raise ValueError(f"{path}: reach rows of version {inputs['version']}, {inputs['parameters']['rows']} a list; "
                             f"this reads version {version}, {ROWS}")
        want = pl.Series(np.asarray(owners).astype(np.uint32)).implode()

        def read(name: str) -> pl.LazyFrame:
            return pl.scan_parquet(path / name).filter(~pl.col("deleted") & pl.col("mol_id").is_in(want)).select(self.COLUMNS)

        t = pl.concat([read("rows.parquet"), read("self.parquet")]).collect()
        self.t = t.sort("mol_id", pl.col("seed") < 0, "order", maintain_order=True)
        m = self.t["mol_id"].to_numpy().astype(np.int64)
        self.mols, start = np.unique(m, return_index=True)
        self.off = np.r_[start, len(m)]
        self.n_main = np.bincount(np.searchsorted(self.mols, m)[self.t["seed"].to_numpy() >= 0], minlength=len(self.mols))
        self.seeds = (pl.scan_parquet(path / "seeds.parquet").filter(pl.col("mol_id").is_in(want))
                      .select("mol_id", "seed", "smiles").collect())
        self.owners = pl.read_parquet(path / "owners.parquet", columns=["mol_id", "known", "unblocked", "status", "made", "made_smiles"])

    def check(self, inputs: dict) -> None:
        made = json.loads((self.path / "manifest.json").read_text())["inputs"]
        differ = sorted(k for k, v in inputs.items() if json.loads(json.dumps(made.get(k))) != json.loads(json.dumps(v)))
        if differ:
            raise ValueError(f"{self.path}: reach rows made from other inputs ({', '.join(differ)})")

    def rows(self, mol: int, self_rows: bool = True) -> pl.DataFrame:
        i = int(np.searchsorted(self.mols, mol))
        if i == len(self.mols) or self.mols[i] != mol:
            return self.t.clear()
        n = int(self.off[i + 1] - self.off[i]) if self_rows else int(self.n_main[i])
        return self.t.slice(int(self.off[i]), n)

    def made(self, mols: np.ndarray) -> tuple[np.ndarray, list[str | None]]:
        t = pl.DataFrame({"mol_id": np.asarray(mols).astype(np.uint32)}).join(self.owners, on="mol_id", how="left", maintain_order="left")
        made = t["made"].cast(pl.Int64).fill_null(-1).to_numpy()
        return np.where(made < ROWS, made, -1), t["made_smiles"].to_list()


def store_inputs(store: IsomerStore, splits: Path) -> dict:
    return {"build": store.meta["build"], "splits": split_identity(splits), "masks": file_digest(store.exclusions),
            "blocked_skeletons": file_digest(store.exclusions.with_name("skels.npy")), "skeleton": store.skeleton_definition}


def uid() -> pl.Expr:
    return (pl.when(pl.col("db_row") >= 0).then(pl.format("db:{}", pl.col("db_row")))
            .when(pl.col("key") != "").then(pl.col("key")).otherwise(pl.format("id:{}", pl.col("ident"))))


def drop_ambiguous(c: pl.DataFrame, mem: pl.DataFrame) -> pl.DataFrame:
    seen = c.select("group", "skel", uid=uid()).unique()
    shared = (pl.concat([seen.select("group", "skel"), mem.select("group", "skel").unique()])
              .group_by("group", "skel").len().filter(pl.col("len") > 1).select("group", "skel", shared=pl.lit(True)))
    flag = c.join(shared, on=["group", "skel"], how="left", maintain_order="left")["shared"].fill_null(False)
    return c.filter(~(flag & (c["key"] == "") & (c["db_row"] < 0)))


def select(c: pl.DataFrame, mem: pl.DataFrame, size: np.ndarray, cands: int) -> pl.DataFrame:
    c = c.join(mem.select("group", "key"), on=["group", "key"], how="anti", maintain_order="left")
    n = size[c["group"].to_numpy()]
    quota = (cands - n) // n
    share = c["kind"].replace_strict(dict(QUOTA), default=1.0, return_dtype=pl.Float64).to_numpy()
    cap = np.where(share < 1.0, np.maximum(np.round(share * quota), 1), quota).astype(np.int64)
    c = (c.with_columns(uid=uid(), cap=pl.Series(cap, dtype=pl.Int64), quota=pl.Series(quota, dtype=pl.Int64), at=pl.int_range(pl.len()))
         .unique(["group", "owner", "uid"], keep="first", maintain_order=True))
    within = pl.int_range(pl.len()).over("group", "owner", "kind") < pl.col("cap")
    c = (c.with_columns(within=within).sort("group", "uid", ~pl.col("within"), "at")
         .unique(["group", "uid"], keep="first", maintain_order=True).sort("at"))
    order = {k: n for n, (k, _) in enumerate(QUOTA)} | {UNIFORM: len(QUOTA)}
    c = c.with_columns(rank=pl.int_range(pl.len()).over("group", "owner", "kind"),
                       src_order=pl.col("kind").replace_strict(order, return_dtype=pl.Int64))
    return (c.filter(pl.col("rank") < pl.col("cap")).sort("group", "owner", "src_order", "rank", maintain_order=True)
            .filter(pl.int_range(pl.len()).over("group", "owner") < pl.col("quota"))
            .select(list(CAND_SCHEMA)))


class Candidates:
    def __init__(self, ik14: np.ndarray, skel: np.ndarray):
        self.ik14, self.skel = ik14, skel
        self.cols: dict[str, list] = {name: [] for name in CAND_SCHEMA}

    def _add(self, g: int, kind: int, owner: int, **cols) -> None:
        n = len(cols["db_row"])
        for name, v in (("group", [g] * n), ("kind", [kind] * n), ("owner", [owner] * n), *cols.items()):
            self.cols[name] += list(v)

    def add_db(self, g: int, kind: int, owner: int, rows: np.ndarray) -> None:
        skel = np.asarray(self.skel[rows], np.uint64)
        n = len(rows)
        self._add(g, kind, owner, key=self.ik14[rows].astype("U14").tolist(), skel=skel.tolist(), ident=[0] * n,
                  db_row=rows.tolist(), drawn=[False] * n, seed=[None] * n, site=[None] * n, sub=[None] * n)

    def add_reach(self, g: int, owner: int, rr: pl.DataFrame, owns: np.ndarray, want_db: int, want_gen: int,
                  rng: np.random.Generator) -> None:
        db = rr.filter((pl.col("db_row") >= 0) & ~pl.col("db_row").is_in(pl.Series(owns, dtype=pl.Int64).implode())).head(want_db)
        drawn = rng.random(db.height) < DB_DRAWN
        rows = db["db_row"].to_numpy()
        skel = np.where(drawn, db["skel"].to_numpy(), np.asarray(self.skel[rows], np.uint64))
        self._add(g, REACH_DB, owner, key=np.where(drawn, db["key"].fill_null("").to_numpy(), self.ik14[rows].astype("U14")).tolist(),
                  skel=skel.tolist(), ident=np.where(drawn, db["ident"].to_numpy(), 0).tolist(), db_row=rows.tolist(),
                  drawn=drawn.tolist(), **{k: [x if d else None for x, d in zip(db[k].to_list(), drawn.tolist(), strict=True)]
                                           for k in ("seed", "site", "sub")})
        gr = rr.filter(pl.col("db_row") < 0)
        gr = gr.gather(np.sort(rng.choice(gr.height, min(want_gen, gr.height), replace=False)))
        self._add(g, REACH_GEN, owner, key=gr["key"].fill_null("").to_list(), drawn=[True] * gr.height,
                  **{k: gr[k].to_list() for k in ("skel", "ident", "db_row", "seed", "site", "sub")})

    def frame(self) -> pl.DataFrame:
        return pl.DataFrame(self.cols, schema=CAND_SCHEMA)


def profile(out: Path, cfg: GroupConfig, smiles: pl.Series, stages: dict[str, float], counts: dict) -> None:
    from casmi.models.e2s.kpack import pack_store

    cached = mol_cache().found(smiles)
    missing = smiles.filter(~smiles.is_in(cached["smiles"].implode()))
    sample = missing.sample(min(cfg.profile, len(missing)), seed=cfg.seed).to_list()
    assert sample, "every record is cached: nothing to time"
    scratch = out / "profile_store"
    if scratch.exists():
        shutil.rmtree(scratch)
    t = time.perf_counter()
    private = CSRCache(scratch / "src", _record_columns, GROUPS)
    private.rows(pl.Series(sample, dtype=pl.String), workers=1, chunk=256)
    featurise_us = 1e6 * (time.perf_counter() - t) / max(len(sample), 1)
    src = MolStore(private)
    t = time.perf_counter()
    pack_store([(src, i) for i in range(len(src))], scratch / "packed")
    pack_us = 1e6 * (time.perf_counter() - t) / max(len(src), 1)
    size = sum(f.stat().st_size for f in (scratch / "packed").iterdir())
    shutil.rmtree(scratch)
    result = {"config": asdict(cfg), "counts": counts, "stages_wall_s": stages,
              "per_row_us": {"featurise_and_write_one_process": featurise_us, "pack_one_process": pack_us},
              "packed_bytes_per_row": size / max(len(sample), 1), "records_missing_from_cache": len(missing),
              "records_cached": cached.height}
    (out / "profile.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1), flush=True)


def build(out: Path, cfg: GroupConfig, reach_dir: Path = REACH, reach_version: int = VERSION) -> None:
    t0 = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    stages: dict[str, float] = {}
    last = [t0]

    def log(m: str, stage: str | None = None) -> None:
        now = time.monotonic()
        if stage:
            stages[stage] = now - last[0]
            last[0] = now
        print(f"[{now - t0:7.0f}s] {m}", flush=True)

    import torch

    from casmi.models.e2s.kpack import PackedSpectra, pack_store
    from casmi.models.forward.score import load_model

    rng = np.random.default_rng(cfg.seed)
    spectra = SpectrumStore()
    _, fwd_cfg = load_model(FWD_V2, torch.device("cpu"))
    structures = pl.read_parquet(STRUCTURES, columns=["mol_id", "key", "smiles", "formula", "libs"])
    by_mol = training_spectra(spectra, fwd_cfg)
    store = IsomerStore.open(STORE, SPLITS)
    a = store.anchors
    index = SliceIndex(INDEX)
    index.check(store)
    log(f"{len(by_mol)} training molecules", "training_spectra")

    mols = np.array(sorted(m for m in by_mol if a.group[m] >= 0 and a.trainable[m]), np.int64)
    st = structures[mols]
    formula = st["formula"].to_numpy()
    group = chunk_formulas(mols, formula, cfg.max_members, rng)
    own = a.own[mols]
    truth_smiles = [store.smiles([o])[0] if o >= 0 else s for o, s in zip(own.tolist(), st["smiles"].to_list(), strict=True)]
    log("members grouped", "groups")
    in_r = scaffold_split(st["smiles"].to_list(), cfg.r_share, cfg.workers)
    e180 = st.select((pl.col("libs") == pl.lit(["enveda-180"])).fill_null(False)).to_series().to_numpy()
    keys = st["key"].to_list()
    log(f"{len(mols)} members in {group.max() + 1} groups; R {in_r.mean():.3f}; e180 {e180.mean():.3f}", "scaffolds")

    size = np.bincount(group)
    has_r = np.bincount(group, weights=in_r) > 0
    eligible = np.flatnonzero((size >= 2) & has_r)
    tiers = list_tiers(eligible, cfg.rank_groups, cfg.all_eligible, rng)
    rngs = tier_streams(rng, cfg.seed, len(tiers))
    ranked = np.sort(np.concatenate(tiers))
    tier_of = np.full(len(size), -1, np.int64)
    for t, gs in enumerate(tiers):
        tier_of[gs] = t
    log(f"{len(eligible)} groups eligible for lists; {len(ranked)} listed, by tier {[len(t) for t in tiers]}")
    pos = np.argsort(group, kind="stable")
    g_start = np.r_[0, np.cumsum(size)]
    m_tier = tier_of[group]
    in_list = m_tier >= 0
    listed = np.flatnonzero(in_list)

    reach = Reach(reach_dir, mols[in_list], reach_version)
    reach.check(store_inputs(store, SPLITS))
    log(f"reach rows for {len(reach.mols)} of {len(listed)} list members", "sources")
    made, made_smiles = reach.made(mols)
    novel = ~pl.DataFrame({"mol_id": mols.astype(np.uint32)}).join(reach.owners, on="mol_id", how="left", maintain_order="left")["known"].fill_null(True).to_numpy()
    reachable = in_list & novel & (made >= 0) & np.array([s is not None for s in made_smiles])
    target = generated_truth_share(reach.owners)
    drawn_truth, p_drawn = draw_truths(reachable, m_tier, rngs, target)
    log(f"truths made within {ROWS} rows: {reachable.sum()} of {len(listed)}; serving's generated share {target:.3f}; "
        f"listed as drawn {drawn_truth.sum()} (p by tier {[round(p, 3) for p in p_drawn]})")
    prefixes = [prefix(store, a.group[mols[pos[g_start[gs]]]], 256) for gs in tiers]
    log("uniform prefixes", "prefix")
    member_skel = np.zeros(len(mols), np.uint64)
    stored = listed[own[listed] >= 0]
    member_skel[stored] = store.skel[own[stored]]
    rest = listed[own[listed] < 0]
    member_skel[rest] = skeletons([truth_smiles[i] for i in rest.tolist()], cfg.workers)
    assert (member_skel[listed] != 0).all(), "a member truth without a skeleton"
    log("member skeletons", "member_skeletons")

    cands = Candidates(store.ik14, store.skel)
    reach_seen = 0
    for t, (gs, r, (first, runs)) in enumerate(zip(tiers, rngs, prefixes, strict=True)):
        for j, g in enumerate(gs.tolist()):
            idx = pos[g_start[g]:g_start[g + 1]]
            quota = (cfg.cands - len(idx)) // len(idx)
            owns = own[idx][own[idx] >= 0]
            for i in idx.tolist():
                m = int(mols[i])
                want = {k: int(np.ceil(1.5 * share * quota)) for k, share in QUOTA}
                near = a.knn[m]
                near = near[(near >= 0) & ~np.isin(near, owns)]
                cands.add_db(g, NEAREST, m, near[~store.blocked[near]][: want[NEAREST]])
                rr = reach.rows(m, self_rows=not drawn_truth[i])
                reach_seen += rr.height > 0
                cands.add_reach(g, m, rr, owns, want[REACH_DB], want[REACH_GEN], r)
                nps = index.members(int(a.group[m]))
                nps = nps[~np.isin(nps, owns) & ~store.blocked[nps]]
                cands.add_db(g, NP_KIND, m, r.permutation(nps)[: want[NP_KIND]])
                uni = first[runs[j]:runs[j + 1]]
                cands.add_db(g, UNIFORM, m, r.permutation(uni[~np.isin(uni, owns)])[: quota])
            if j % 2000 == 0:
                log(f"tier {t}: lists {j}/{len(gs)}")
    c = cands.frame()
    log(f"pass 1: {c.height} rows; {reach_seen} of {len(listed)} list members with reach rows", "draw")
    pass1 = c.height

    mem = pl.DataFrame({"group": group[listed], "skel": member_skel[listed], "key": [keys[i] for i in listed.tolist()]},
                       schema={"group": pl.Int64, "skel": pl.UInt64, "key": pl.String})
    n = c.height
    c = drop_ambiguous(c, mem)
    ambiguous = n - c.height
    blocked_skels = store.blocked_skeletons()
    db_row = c["db_row"].to_numpy()
    blocked_db = (db_row >= 0) & np.isin(store.skel[np.maximum(db_row, 0)], blocked_skels)
    blocked_db_by_kind = {KINDS[x]: int((blocked_db & (c["kind"].to_numpy() == x)).sum()) for x in range(1, len(KINDS))}
    c = c.filter(pl.Series(~blocked_db))
    log(f"dropped {ambiguous} keyless rows sharing a skeleton within their group, {int(blocked_db.sum())} database rows "
        "on a blocked skeleton")
    c = select(c, mem, size, cfg.cands)
    log(f"pass 2: {c.height} rows; by kind {dict(c.group_by('kind').len().sort('kind').iter_rows())}", "select")

    every, _ = a3_keys()
    k = c["key"].cast(pl.Binary).to_numpy().astype("S14")
    known = c["key"].to_numpy() != ""
    db_row = c["db_row"].to_numpy()
    db = db_row >= 0
    drawn = c["drawn"].to_numpy()
    leak = {"rows": c.height, "a3_key": int(member(every, k[known]).sum()),
            "held_out_key": int(np.isin(k[known], held_out_keys(SPLITS).astype("S14")).sum()),
            "blocked_store_row": int(store.blocked[db_row[db]].sum()),
            "blocked_skeleton_db": int(np.isin(store.skel[db_row[db]], blocked_skels).sum()),
            "blocked_skeleton_drawn": int(np.isin(c["skel"].to_numpy()[drawn], blocked_skels).sum()),
            "blocked_skeleton_db_dropped": blocked_db_by_kind, "ambiguous_dropped": ambiguous,
            "member_identity": int(c.join(pl.DataFrame({"group": group, "db_row": own}).filter(pl.col("db_row") >= 0),
                                          on=["group", "db_row"], how="semi").height),
            "drawn_truth_blocked_skeleton": int(np.isin(member_skel[drawn_truth], blocked_skels).sum())}
    log(f"final checks {leak}")
    assert leak["a3_key"] == leak["held_out_key"] == leak["blocked_store_row"] == 0, leak
    assert leak["blocked_skeleton_db"] == leak["blocked_skeleton_drawn"] == leak["member_identity"] == 0, leak

    seed_smiles = (c.select(mol_id=pl.col("owner").cast(pl.UInt32), seed="seed")
                   .join(reach.seeds, on=["mol_id", "seed"], how="left", maintain_order="left")["smiles"])
    seeds = pl.DataFrame({"seed": c["seed"], "listed": seed_smiles, "corpus": structures["smiles"].gather(c["owner"].cast(pl.UInt32))})
    seeds = seeds.select(seed_smiles=pl.when(pl.col("seed") < 0).then("corpus").otherwise("listed"), site=c["site"], sub=c["sub"])
    seeds = seeds.filter(pl.Series(drawn))
    assert seeds["seed_smiles"].null_count() == 0, "a drawn row whose seed reach does not list"
    smiles = np.empty(c.height, object)
    smiles[db & ~drawn] = store.smiles(db_row[db & ~drawn])
    smiles[drawn] = drawings(seeds, reach_dir / "graphs", cfg.workers)
    undrawable = int(sum(s is None for s in smiles[drawn]))
    c = c.with_columns(smiles=pl.Series(smiles.tolist(), dtype=pl.String)).filter(pl.col("smiles").is_not_null())
    log(f"{int(drawn.sum())} rows drawn, {undrawable} undrawable (left out)", "drawings")

    list_smiles = [s if d else t for s, d, t in zip(made_smiles, drawn_truth.tolist(), truth_smiles, strict=True)]
    truths = pl.DataFrame({"mol_id": mols, "group": group, "formula": formula, "split": np.where(in_r, "R", "L"),
                           "e180": e180, "smiles": truth_smiles, "list_smiles": list_smiles, "drawn": drawn_truth,
                           "key": keys, "spectra": [by_mol[int(m)].tolist() for m in mols]},
                          schema_overrides={"spectra": pl.List(pl.Int64)})
    c_tier = tier_of[c["group"].to_numpy()]
    order = list(truth_smiles)
    for t in range(len(tiers)):
        order += [made_smiles[i] for i in np.flatnonzero(drawn_truth & (m_tier == t)).tolist()]
        order += c.filter(pl.Series(c_tier == t))["smiles"].to_list()
    smiles = pl.Series(list(dict.fromkeys(order)), dtype=pl.String)
    log(f"{len(smiles)} distinct records", "checks")
    counts = {"members": len(mols), "list_members": len(listed), "list_groups": len(ranked), "eligible_groups": len(eligible),
              "tiers": [len(t) for t in tiers],
              "reach_members": reach_seen, "truths_made": int(reachable.sum()), "truths_drawn": int(drawn_truth.sum()),
              "generated_truth_share": target, "p_drawn": p_drawn, "pass1_rows": pass1,
              "kept_rows": c.height, "drawn_rows": int(c["drawn"].sum()), "undrawable": undrawable, "records": len(smiles)}
    if cfg.profile:
        profile(out, cfg, smiles, stages, counts)
        return
    located = smiles.to_frame("smiles").join(records(smiles, cfg.workers, log), on="smiles", how="left", maintain_order="left")
    assert located.height == len(smiles) and located["idx"].null_count() == 0
    mols = MolStore(mol_cache())
    refs = [(mols, int(i)) for i in located["idx"].to_list()]
    row_of = {s: n for n, s in enumerate(smiles.to_list())}
    t = time.monotonic()
    pack_store(refs, out / "packed")
    log(f"packed {len(refs)} records in {time.monotonic() - t:.0f}s")
    ok = np.load(out / "packed/status.npy") != 2

    def rows_of(s: pl.Series) -> pl.Series:
        return pl.Series([row_of[x] for x in s.to_list()], dtype=pl.Int64)

    truths = truths.with_columns(row=rows_of(truths["smiles"]), list_row=rows_of(truths["list_smiles"]))
    c = c.with_columns(row=rows_of(c["smiles"]))
    bad_drawing = truths["drawn"].to_numpy() & ~ok[truths["list_row"].to_numpy()]
    truths = truths.with_columns(drawn=pl.Series(truths["drawn"].to_numpy() & ~bad_drawing),
                                 list_row=pl.Series(np.where(bad_drawing, truths["row"].to_numpy(), truths["list_row"].to_numpy())))
    bad = {"truth": int((~ok[truths["row"].to_numpy()]).sum()), "truth_drawing": int(bad_drawing.sum()),
           "cand": int((~ok[c["row"].to_numpy()]).sum())}
    truths = truths.filter(pl.Series(ok[truths["row"].to_numpy()]))
    c = c.filter(pl.Series(ok[c["row"].to_numpy()]))
    kept = (truths.filter(pl.col("group").is_in(pl.Series(ranked).implode())).group_by("group")
            .agg(n=pl.len(), r=(pl.col("split") == "R").any()).filter((pl.col("n") >= 2) & pl.col("r"))["group"])
    bad["lists_left_short"] = int(len(ranked) - len(kept))
    c = c.filter(pl.col("group").is_in(kept.implode()))
    lists = truths.filter(pl.col("group").is_in(kept.implode()))
    c = pl.concat([lists.select("group", pl.lit(TRUTH, pl.UInt8).alias("kind"), pl.col("mol_id").alias("owner"), "key",
                                pl.col("list_row").alias("row"), "drawn"),
                   c.select("group", "kind", "owner", "key", "row", "drawn")]).sort("group", "kind", maintain_order=True)
    smiles.to_frame("smiles").with_row_index("row").cast({"row": pl.Int64}).write_parquet(out / "smiles.parquet")
    truths.select("mol_id", "group", "formula", "split", "e180", "row", "list_row", "drawn", "spectra").write_parquet(out / "members.parquet")
    c.write_parquet(out / "cands.parquet")
    ids = np.unique(np.concatenate([np.asarray(s, np.int64) for s in truths["spectra"].to_list()]))
    PackedSpectra.build(spectra, ids, max_peaks=fwd_cfg.max_peaks, power=fwd_cfg.intensity_power).save(out / "spectra")
    per = c.group_by("group").len()["len"]
    truth_rows = c.filter(pl.col("kind") == TRUTH)
    summary = {"config": asdict(cfg), "counts": counts, "members": truths.height, "groups": int(group.max() + 1),
               "r_share": float((truths["split"] == "R").mean()), "e180": int(truths["e180"].sum()),
               "list_groups": int(c["group"].n_unique()), "cands": c.height,
               "cands_per_group": {"p50": float(per.median()), "min": int(per.min()), "max": int(per.max())},
               "by_kind": {KINDS[x]: n for x, n in c.group_by("kind").len().sort("kind").iter_rows()},
               "drawn_by_kind": {KINDS[x]: n for x, n in c.filter("drawn").group_by("kind").len().sort("kind").iter_rows()},
               "list_truths_drawn": float(truth_rows["drawn"].mean()),
               "packed_records": len(refs), "unfeaturisable": bad, "spectra": int(len(ids)), "leak": leak,
               "reach": {"path": str(reach_dir), "version": reach_version, "manifest_rows": json.loads((reach_dir / "manifest.json").read_text()).get("rows")},
               "seconds": time.monotonic() - t0}
    (out / "build.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")
    log(json.dumps(summary, default=str))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--recover-smiles", action="store_true",
                    help="write smiles.parquet of a build made before builds wrote it (`recover_smiles`), and nothing else")
    ap.add_argument("--reach", type=Path, default=REACH, help="sealed reach tables")
    ap.add_argument("--reach-version", type=int, default=VERSION,
                    help="the making the reach tables must be of (default reach.VERSION; 6 rebuilds data/e2s/kgroups)")
    for f, v in asdict(GroupConfig()).items():
        if isinstance(v, bool):
            ap.add_argument(f"--{f.replace('_', '-')}", action=argparse.BooleanOptionalAction, default=v)
        else:
            ap.add_argument(f"--{f.replace('_', '-')}", type=type(v), default=v)
    args = ap.parse_args()
    if args.recover_smiles:
        from casmi.core.usage import Scope, process

        with Scope() as scope:
            smiles, report = recover_smiles(args.out, workers=args.workers)
            smiles.write_parquet(args.out / "smiles.parquet")
        report |= {"scope": scope.report(), "main": process()}
        (args.out / "smiles.json").write_text(json.dumps(report, indent=1) + "\n")
        print(json.dumps(report))
        return
    build(args.out, GroupConfig(**{f: getattr(args, f) for f in asdict(GroupConfig())}), args.reach, args.reach_version)


if __name__ == "__main__":
    main()
