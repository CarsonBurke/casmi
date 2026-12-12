"""Measure matched isomer support without observing any confirmation spectra."""

from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.chem import morgan_cache, pack_morgan
from casmi.e2s.kpack import PackedSpectra
from casmi.eval.replay import require
from casmi.molstore import mol_cache
from casmi.oof_folds import OOF_SPLIT_MODE, oof_folds_for_skel_and_ik14, resolve_ik14_to_skel
from casmi.usage import process
from scripts.v33.blind_split import BAGS, EPOCH, FORWARD, _sha
from scripts.v33.confirm_pair import ROOT as SPLIT
from scripts.v33.verify_blind_split import ARM_A_SHA256, _check_hash

OUT = Path("data/tmp/v33_ion_pairs_20261211")
SPECTRA = EPOCH / "packed_spectra"
CELLS = ["formula", "lib", "domain", "adduct", "charge", "instrument", "adduct_id", "energy"]


def exclusive_owners(base: pl.DataFrame, external: pl.DataFrame) -> pl.DataFrame:
    """Exclude all shared alias owners, even if both are in the permitted fold."""
    aliases = (
        base.select("mol_id", pl.concat_list("key", "train_ik14s").alias("alias"))
        .explode("alias", empty_as_null=False)
        .filter(pl.col("alias").is_not_null() & (pl.col("alias") != ""))
        .unique()
    )
    shared = aliases.filter(pl.len().over("alias") > 1).select("mol_id")
    used = pl.concat([external.select(pl.col(c).alias("alias")) for c in ("metric_key", "ik14", "key")])
    exposure = aliases.join(used.unique(), on="alias", how="semi").select("mol_id")
    return base.filter((pl.col("fold") == 1) & (pl.col("sk") != 0)).join(
        pl.concat([shared, exposure]), on="mol_id", how="anti"
    )


def population() -> tuple[pl.DataFrame, dict]:
    path = SPLIT / "manifest.json"
    _check_hash(path, ARM_A_SHA256)
    bound = json.loads(path.read_bytes())["inputs_sha256"]
    config = FORWARD.with_name("config.json")
    _check_hash(config, bound[str(config)])
    cfg = json.loads(config.read_bytes())
    split = cfg["oof_exclusion"]
    require(
        split["excluded_folds"] == [0, 1]
        and split["split_mode"] == OOF_SPLIT_MODE
        and split["n_skeleton_folds"] == 4,
        "OOF policy changed",
    )
    meta = EPOCH / "scan_meta.parquet"
    training = BAGS / "foldA_pretrain_truth_ik14.txt"
    structures = Path("data/library_open_v2/structures.parquet")
    ext = Path(cfg["extra_clean_spectra"]["path"])
    files = [
        FORWARD,
        config,
        training,
        structures,
        meta,
        EPOCH / "epoch/manifest.json",
        EPOCH / "epoch/roster.npy",
        ext,
    ]
    for f in files:
        _check_hash(f, bound[str(f)])
    scans = pl.read_parquet(meta, columns=["scan_id", "mol_id", "lib", "domain", "adduct"])
    require(scans["scan_id"].is_unique().all() and scans.height == 1_547_387, "unexpected epoch")
    base = pl.read_parquet(structures, columns=["mol_id", "formula", "smiles", "key", "train_ik14s"]).join(
        scans.select("mol_id").unique(), on="mol_id", how="semi"
    )
    external = pl.read_parquet(ext, columns=["key", "metric_key", "ik14"])
    keys = [s.to_numpy().astype("S14") for s in (base["key"], external["ik14"])]
    sk = resolve_ik14_to_skel(keys)
    folds = [oof_folds_for_skel_and_ik14(k, s, 4) for k, s in zip(keys, sk, strict=True)]
    base = base.with_columns(fold=pl.Series(folds[0]), sk=pl.Series(sk[0]))
    require(
        set(base.filter(pl.col("fold") >= 2)["key"]) == set(training.read_text().splitlines()),
        "fit roster differs",
    )
    extra = external.filter(folds[1] >= 2)
    require(extra.height == cfg["extra_clean_spectra"]["n_kept"], "wrong external fit")
    eligible = exclusive_owners(base, extra)
    scan = scans.filter(~pl.col("lib").str.contains("multiplex")).join(
        eligible, on="mol_id", how="inner", validate="m:1"
    )
    sp = PackedSpectra.load(SPECTRA)
    sid = scan["scan_id"].to_numpy()
    require(sp.kept[sid].all(), "scan not retained")
    ce = np.asarray(sp.ce[sid]).copy()
    ce[~(np.isfinite(ce) & (ce > 0))] = 0.0
    ok = (ce.max(axis=1) > 0) & (sp.charge[sid] != 0) & (sp.domain_id[sid] >= 0) & (sp.adduct_id[sid] >= 0)
    scan = scan.with_columns(
        energy=pl.Series(ce.view("S24").reshape(-1).tolist(), dtype=pl.Binary),
        charge=pl.Series(sp.charge[sid]),
        instrument=pl.Series(sp.domain_id[sid]),
        adduct_id=pl.Series(sp.adduct_id[sid]),
    ).filter(ok)
    cells = (
        scan.select(*CELLS, "mol_id", "scan_id")
        .sort(["mol_id", "scan_id"])
        .unique([*CELLS, "mol_id"], keep="first")
        .filter(pl.len().over(CELLS) >= 2)
    )
    cells = cells.select("mol_id", "scan_id", "domain", "lib", group=pl.struct(CELLS).rank("dense")).join(
        eligible.select("mol_id", "formula", "sk", "smiles"), on="mol_id", validate="m:1"
    )
    return cells, dict(
        owners_f1=int((folds[0] == 1).sum()),
        owners_eligible=eligible.height,
        eligible_scans=scan.height,
        candidate_owners=cells["mol_id"].n_unique(),
        groups=cells["group"].n_unique(),
        input_hashes={str(f): bound[str(f)] for f in files},
    )


def greedy(edges: list[tuple], n: int) -> list[tuple]:
    """Take nearest feasible neighbor first, globally unique owners."""
    free = np.ones(n, dtype=bool)
    pairs = []
    for neg_sim, x, y, s, t in sorted(edges):
        if free[x] and free[y]:
            free[x] = free[y] = False
            pairs.append((x, y, s, t, -neg_sim))
    return pairs


def nearest(cells: pl.DataFrame, fps: np.ndarray) -> list[tuple]:
    """Keep one measured block per unordered pair. Cost linear in distinct comparisons."""
    edges = {}
    for _, group in itertools.groupby(
        cells.select("group", "ix", "scan_id").sort("group", "ix").iter_rows(), lambda r: r[0]
    ):
        for (_, x, s), (_, y, t) in itertools.combinations(group, 2):
            edges[(x, y)] = min(edges.get((x, y), (s, t)), (s, t))
    ids = np.asarray(list(edges), np.int64)
    bits = np.bitwise_count(fps).sum(1)
    require(bool((bits > 0).all()), "empty fingerprint")
    sim = np.empty(len(edges), np.float64)
    for j in range(0, len(ids), 16384):
        a, b = ids[j : j + 16384].T
        hits = np.bitwise_count(fps[a] & fps[b]).sum(1)
        sim[j : j + len(a)] = hits / (bits[a] + bits[b] - hits)
    return greedy(
        [(-float(v), x, y, s, t) for ((x, y), (s, t)), v in zip(edges.items(), sim, strict=True)], len(fps)
    )


def components(rows: list[tuple]) -> list[str]:
    """The local learner never trains on an evaluation formula or skeleton."""
    links = {}

    def find(x):
        node = x
        while links.get(node, node) != node:
            node = links[node]
        links[x] = node
        return node

    for formula, a, b in rows:
        for sk in (a, b):
            x, y = find(formula), find(f"#{sk}")
            links[max(x, y)] = min(x, y)
    return [hashlib.sha256(find(f).encode()).hexdigest()[:16] for f, _, _ in rows]


def main():
    cells, receipt = population()
    print("eligible", {k: v for k, v in receipt.items() if isinstance(v, int)}, flush=True)
    owners = (
        cells.select("mol_id", "formula", "sk", "smiles").unique("mol_id").sort("mol_id").with_row_index("ix")
    )
    names = owners["smiles"]
    cache = morgan_cache()
    receipt["fp_fills"] = names.n_unique() - cache.found(names).height
    fp_rows = cache.rows(names, workers=1)
    idx, _, off = cache.arrays()
    fps = pack_morgan(idx, off, fp_rows)
    pairs = nearest(cells.join(owners.select("mol_id", "ix"), on="mol_id"), fps)
    tab = pl.DataFrame(pairs, schema=["x", "y", "s", "t", "similarity"], orient="row")
    selected = owners.filter(pl.col("ix").is_in(pl.concat([tab["x"], tab["y"]]).implode()))
    selected = selected.join(mol_cache().found(selected["smiles"]), on="smiles", how="left", validate="m:1")
    require(selected["row"].null_count() == 0, "unregistered molecule")
    for i, scan in zip("xy", "st", strict=True):
        lookup = selected.select(
            "ix",
            pl.col("formula"),
            pl.col("sk").alias(f"sk_{i}"),
            pl.col("row").alias(f"row_{i}"),
            pl.col("mol_id").alias(f"owner_{i}"),
        )
        tab = tab.join(lookup, left_on=i, right_on="ix", validate="1:1").join(
            cells.select("scan_id", "domain", "lib", "mol_id"),
            left_on=scan,
            right_on="scan_id",
            validate="1:1",
        )
        require((tab[f"owner_{i}"] == tab["mol_id"]).all(), "owner mismatch")
        tab = tab.drop("mol_id")
    for c in ["formula", "domain", "lib"]:
        require((tab[c] == tab[f"{c}_right"]).all(), "incompatible pair")
        tab = tab.drop(f"{c}_right")
    comp = components(tab.select("formula", "sk_x", "sk_y").rows())
    tab = tab.with_columns(component=pl.Series(comp)).drop("sk_x", "sk_y")
    tab = tab.with_columns(fold=pl.Series([int(v, 16) % 5 for v in comp])).sort(
        "similarity", "s", "t", descending=[True, False, False]
    )
    receipt.update(
        n_pairs=tab.height,
        n_components=len(set(comp)),
        by_domain=tab.group_by("domain")
        .agg(pl.len(), near=(pl.col("similarity") >= 0.5).sum())
        .sort("domain")
        .to_dicts(),
        folds=tab.group_by("fold").len().sort("fold").to_dicts(),
    )
    OUT.mkdir(exist_ok=True)
    file = OUT / "pairs.parquet"
    require(not file.exists(), "pair receipt already issued")
    tab.write_parquet(file)
    receipt.update(usage=process(), sha256=_sha(file), script=_sha(Path(__file__)))
    (OUT / "pairs.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print({k: v for k, v in receipt.items() if k != "input_hashes"})


if __name__ == "__main__":
    main()
