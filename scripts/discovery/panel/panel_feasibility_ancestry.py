"""Read training lineage only. No query tapes, predictions, scores or protected rosters."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit

from casmi.cache import CACHE, ValueStore, cached_values
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.structure.digests import DigestStore
from casmi.structure.graph import graph_cache
from scripts.discovery import panel_capacity_cohort as cohort
from scripts.discovery.lineage_core import _popcount

DATA = Path("data")
TMP = DATA / "tmp"
PAIRS = TMP / "v33_ion_pairs_20261211"
FOLD = Path("runs/forward_v10_oof2fold/full/foldA/stage1")
EPOCH = DATA / "cache/forward_v6_libopen2_epoch_v3_clean_b4"
STUDY = TMP / "v34_slate_20261211"
RAW = TMP / "v34_raw_reader_20261211/package"
PACK = TMP / "writer_v5_v4_20261128/roles-fit/pack"
WPACK = DATA / "aligned/wpack2"
LIB = DATA / "library_open_v2/structures.parquet"
FOLD_KEYS = TMP / "v33_joint_bags_20261211/foldA_pretrain_truth_ik14.txt"
LARGE = TMP / "discovery_far_panel_20261211/large.json"
FROZEN = TMP / "v33_physical_correction_20261211/frozen.json"
PHYSICAL = TMP / "v34_physics_20261211/receipt.json"
SCAFFOLDS = TMP / "aligned_20261116/agents/novel-eval/corpus_murcko.parquet"
STORE = LIB.parent / "spectra_store"
PINS = {
    SCAFFOLDS: "8026c25cd8a1abf0779109b38fd71958f909839813bc1b74233c179b672a453b",
    STORE / "meta.parquet": "8bec3d6eac5f5ec668704ca444650f800c0a04df7717e2a5ca5cbd04e887e8cd",
    STORE / "ce.npy": "fbbcc183156de9f03ef7c6b202fc84006d0870fdd83fc302295f72a44c39dc9c",
    PAIRS / "pairs.json": "6310865d6be7985119e646845733890dc006486130706c52ae696e1b6a95b979",
    RAW / "manifest.json": "817be55c76e376667b01df75fb602bbbf364e9bcbf7ad3c794018fc1de5d67f1",
    STUDY
    / "physics_domains/receipt.json": "22df6343ee06333a05d8b28c9968320e1425a15122e1b97399952f053cb2ba7f",
    STUDY / "model_domains/receipt.json": "bd417cfa501dfcd3353aa358e6fdf2b4a97ac1e38e8683bf0f8049f54acadd35",
    FROZEN: "82065f5997e7d04b5d74f5dca0d0a2ab6b3efaaccbb64a328a7fe96e2bf727eb",
    PHYSICAL: "8472ea66bd84962fc88bfa16b485270fb37f37b0f62ad30c49810070eb83549f",
    # Historical decision audit binds molecules. The two scanner files are local supplements.
    WPACK / "molecules.parquet": "ff3abf32e19c9df094c3c51a58edac7bf66cfd7eef995759cb1b633e8b916ee0",
    WPACK / "spectra.parquet": "a18bf04b0770e562317480c4f08c7bc56ebeb9ab37381b137589e64090f4715c",
    WPACK / "s_role.npy": "ab85b04f1878a584449d28253e396ebf80540acc781072da45489066434a28c1",
    PACK.parents[1]
    / "outer-issue/issue.json": "dca095f63af61418210e2f49c63ad867376c172dd541397fe47a67d2b7243255",
}


def _json(path):
    return json.loads(checked(path, PINS[path]).read_bytes())


def response():
    """Bind the corrected full-slate and raw adapters to the same Forward and pair correction."""
    raw = _json(RAW / "manifest.json")["files"]
    model = _json(STUDY / "model_domains/receipt.json")
    physics = _json(STUDY / "physics_domains/receipt.json")
    fit = _json(FROZEN)["bindings"]
    parent = _json(PHYSICAL)
    meta = _json(PAIRS / "pairs.json")
    inputs = meta["input_hashes"]
    require(
        model["physics"] == PINS[STUDY / "physics_domains/receipt.json"]
        and model["calibration"] == raw["assets/conditional.json"]
        and model["forward"]
        == physics["forward"]
        == raw["assets/forward.pt"]
        == fit["forward"]
        == parent["inputs"]["checkpoint"]
        == inputs[str(FOLD / "ema_best.pt")]
        and physics["config"] == raw["assets/config.json"] == inputs[str(FOLD / "config.json")]
        and physics["training"] == fit["physics"] == PINS[PHYSICAL]
        and meta["sha256"] == parent["pairs"] == fit["pairs"],
        "changed V34 lineage",
    )
    for name in ("forward.pt", "config.json", "conditional.json"):
        checked(RAW / "assets" / name, raw["assets/" + name])
    pairs = pl.read_parquet(
        checked(PAIRS / "pairs.parquet", meta["sha256"]),
        columns=["owner_x", "owner_y", "s", "t", "fold", "formula", "component"],
    )
    # Internal response fold zero is within training skeleton fold one.
    rows = pl.concat(
        [
            pairs.select(
                "fold", "formula", "component", mol_id=f"owner_{side}", scan=pl.col(scan).cast(pl.UInt32)
            )
            for side, scan in (("x", "s"), ("y", "t"))
        ]
    )
    require(
        len(rows) == rows["mol_id"].n_unique() == rows["scan"].n_unique() == 33700
        and rows["component"].n_unique() == 5846
        and (rows["fold"] == 0).sum() == 6408,
        "unregistered training study",
    )
    return inputs, rows


def _project(source, field, ids, *columns):
    return (
        pl.scan_parquet(source).filter(pl.col(field).is_in(ids.implode())).select(field, *columns).collect()
    )


def confirm_mapping(scans, records):
    """Require each observed row to preserve physical ownership, including nonrepresentatives."""
    joined = scans.select("mol_id", "scan").join(records.select("mol_id", "scan"), on="scan", validate="1:1")
    require(joined["mol_id"].equals(joined["mol_id_right"]), "physical scan changed owner")
    return joined["scan"]


def support_flags(meta, prior, energy):
    """Proxy the 845 evaluation support rule, preserving every physical acquisition."""
    require(energy.ndim == 2 and len(energy) == len(meta), "unaligned energies")
    pair = ["domain", "adduct"]
    cells = (
        prior.filter(pl.col("fold") != 0)
        .join(meta, on=["mol_id", "scan"], validate="1:1")
        .select(pair)
        .unique()
        .with_columns(in_fit=pl.lit(True))
    )
    return (
        meta.join(cells, on=pair, how="left", validate="m:1", maintain_order="left")
        .with_columns(positive_energy=pl.Series((np.isfinite(energy) & (energy > 0)).any(1)))
        .select(
            "mol_id",
            "scan",
            "domain",
            "positive_energy",
            supported=(
                pl.col("in_fit").fill_null(False)
                & pl.col("positive_energy")
                & pl.col("high_res")
                & (pl.col("adduct_id") >= 0)
            ).fill_null(False),
        )
    )


def support(scans, prior):
    """Stored energy, recorded adduct and domain only. No raw packing or candidate scoring."""
    rows = pl.concat([scans.select("mol_id", "scan"), prior.select("mol_id", "scan")])
    meta = (
        pl.scan_parquet(checked(STORE / "meta.parquet", PINS[STORE / "meta.parquet"]))
        .with_row_index("scan")
        .filter(pl.col("scan").is_in(rows["scan"].implode()))
        .select("mol_id", "scan", "domain", "adduct", "adduct_id", "high_res")
        .collect()
    )
    require(len(confirm_mapping(rows, meta)) == len(rows), "incomplete scan metadata")
    energy = np.load(checked(STORE / "ce.npy", PINS[STORE / "ce.npy"]), mmap_mode="r", allow_pickle=False)
    flags = support_flags(meta, prior, energy[meta["scan"].to_numpy()])
    result = scans.join(flags, on=["mol_id", "scan", "domain"], validate="1:1", maintain_order="left")
    require(len(result) == len(scans), "acquisition domains differ")
    return result


def fold(inputs, owners, scans, prior):
    """Selection and admission, without assuming a gradient for each admitted recording."""

    def signed(path):
        return checked(path, inputs[str(path)])

    signed(FOLD / "ema_best.pt")
    config = json.loads(signed(FOLD / "config.json").read_bytes())
    rule = config["oof_exclusion"]
    require(
        rule["split_mode"] == "skeleton_disjoint_v1"
        and rule["excluded_folds"] == [0, 1]
        and rule["n_skeleton_folds"] == 4
        and not rule["exclude_eval_panels"]
        and not config.get("init_ckpt")
        and config["fixed_steps"] == 11988
        and config["audit"]["library_structures_sha256"] == inputs[str(LIB)]
        and config["epoch_tape"]["sha256"] == inputs[str(EPOCH / "epoch/manifest.json")],
        "wrong FoldA training config",
    )
    signed(EPOCH / "epoch/manifest.json")
    keys = signed(FOLD_KEYS).read_text().splitlines()
    require(len(keys) == len(set(keys)) == rule["kept_owners"] == 121058, "different training keys")
    selected = pl.concat([owners["mol_id"], prior["mol_id"]]).unique()
    structures = _project(signed(LIB), "mol_id", selected, "key", "smiles", "formula")
    require(len(structures) == structures["mol_id"].n_unique() == len(selected), "missing training chemistry")
    selected = structures.filter(pl.col("key").is_in(keys))
    epoch = _project(
        signed(EPOCH / "scan_meta.parquet"), "mol_id", selected["mol_id"], pl.col("scan_id").alias("scan")
    )
    roster = np.load(signed(EPOCH / "epoch/roster.npy"), mmap_mode="r", allow_pickle=False)[:, 1]
    target = epoch["scan"].to_numpy()
    require(
        len(roster) == rule["excluded_scans"] + rule["kept_scans"]
        and np.array_equal(np.sort(roster[np.isin(roster, target)]), np.sort(target)),
        "epoch roster disagrees with projected rows",
    )
    return structures, epoch["mol_id"].unique(), confirm_mapping(scans, epoch), epoch


def writer_inputs():
    census = json.loads(checked(cohort.ELIGIBLE / "census.json", cohort.CENSUS).read_bytes())
    signed = json.loads(checked(LARGE, census["inputs"][str(LARGE)]).read_bytes())["bindings"]
    issue = _json(PACK.parents[1] / "outer-issue/issue.json")
    folder = PACK.parents[1] / "fit"
    fit = json.loads(checked(folder / "fit.json", issue["fit"]["sha256"]).read_bytes())
    require(
        issue["checkpoint"] == fit["outputs"]["generator_checkpoint"]
        and issue["fit"]["sha256"] == signed[str((folder / "fit.json").relative_to(DATA))]
        and fit["best_step"] == 23000
        and fit["training_owner_count"] == 236189,
        "different Direct generator",
    )
    checked(folder / "best.pt", issue["checkpoint"]["sha256"])
    return {
        PACK / name: signed[str((PACK / name).relative_to(DATA))]
        for name in ("molecules.parquet", "spectra.parquet", "s_role.npy")
    }


def writer(root, pins, owners, scans):
    """Project pack pointers and true training flags before joining to any selected recording."""

    def path(name):
        return checked(root / name, pins[root / name])

    roles = np.load(path("s_role.npy"), mmap_mode="r", allow_pickle=False)
    inventory = (
        pl.scan_parquet(path("molecules.parquet"))
        .with_row_index("mol")
        .filter(pl.col("train") & pl.col("mol_id").is_in(owners["mol_id"].implode()))
        .select("mol", "mol_id")
        .collect()
    )
    table = (
        pl.scan_parquet(path("spectra.parquet"))
        .with_row_index("row")
        .filter(pl.col("mol").is_in(inventory["mol"].cast(pl.Int32).implode()))
        .select(pl.col("mol").cast(pl.UInt32), "row", "role", pl.col("spec_id").cast(pl.UInt32).alias("scan"))
        .collect()
    )
    allowed = roles[table["row"].to_numpy()]
    if root == WPACK:
        require(np.array_equal(allowed, table["role"].to_numpy()), "supplemental wpack2 role mismatch")
    active = table.filter(pl.Series(allowed & 1) == 1).join(inventory, on="mol", validate="m:1")
    return inventory["mol_id"], confirm_mapping(scans, active), active.select("mol_id", "scan")


@njit(cache=True)
def _hit(left, right, parity_a, parity_b, na, nb, start, stop):
    """Exact Morgan T >= .65 via the same parity lower bound as the 37192 closure."""
    linked = np.zeros(len(left), np.bool_)
    for i in range(len(left)):
        for j in range(start[i], stop[i]):
            limit = 7 * (na[i] + nb[j])
            h = 0
            for k in range(4):
                h += _popcount(parity_a[i, k] ^ parity_b[j, k])
            if 33 * h > limit:
                continue
            h = 0
            for k in range(32):
                h += _popcount(left[i, k] ^ right[j, k])
            if 33 * h <= limit:
                linked[i] = True
                break
    return linked


def morgan_links(left, right):
    counts = [np.bitwise_count(x).sum(axis=1, dtype=np.int64) for x in (left, right)]
    a, b = counts
    require(a.min() > 0 and b.min() > 0, "empty chemistry")
    order = np.argsort(b)
    right = right[order]
    b = b[order]
    lo = np.searchsorted(b, (13 * a + 19) // 20)
    hi = np.searchsorted(b, (20 * a) // 13, side="right")
    p, q = [np.bitwise_xor.reduce(x.reshape(-1, 8, 4), axis=1) for x in (left, right)]
    return _hit(left, right, p, q, a, b, lo, hi)


def _cold_scaffold(smiles):
    from scripts.bench.refit_rank_data import structure_chunk

    return [(core,) for core, _ in structure_chunk(smiles)]


def _scaffolds(structures):
    """Use the same fallback stores as far_panel_chemistry for six non-corpus training drawings."""
    known = _project(checked(SCAFFOLDS, PINS[SCAFFOLDS]), "mol_id", structures["mol_id"], "scaffold")
    missing = structures.select("mol_id", "smiles").join(known, on="mol_id", how="anti")
    require(len(missing) == 6, "unexpected non-corpus roster")
    source = ValueStore(
        CACHE / "murcko_stereo_free_v1", {"parsed_scaffold": pl.String, "parsed_hill": pl.String}
    )
    first = source.get(missing["smiles"]).select("smiles", scaffold="parsed_scaffold")
    remaining = missing.join(first, on="smiles", how="anti")
    second = cached_values(
        CACHE / "murcko_scaffolds_stereo_free",
        remaining["smiles"].to_list(),
        _cold_scaffold,
        {"scaffold": pl.String},
        workers=1,
    )
    extra = missing.join(pl.concat([first, second]), on="smiles", validate="m:1")
    return pl.concat([known, extra.select("mol_id", "scaffold")])


def prior_links(owners, prior, structures):
    """Direct links to response training and validation. Close over whole families in allocation."""
    route = json.loads(checked(cohort.ROUTE / "manifest.json", cohort.MANIFEST).read_bytes())
    keys = _project(
        checked(cohort.ROUTE / "keys.parquet", route["outputs"]["keys.parquet"]["sha256"]),
        "qid",
        prior["mol_id"].cast(pl.Int64),
        "component_key",
    )
    left = owners.select("mol_id", "component_key").join(
        structures, on="mol_id", validate="1:1", maintain_order="left"
    )
    right = prior.join(structures, on=["mol_id", "formula"], validate="1:1")
    require(len(left) == len(owners) and len(right) == len(prior), "response inventory mismatch")
    scaffolds = _scaffolds(structures)
    require(len(scaffolds) == len(structures) and not scaffolds["scaffold"].null_count(), "missing scaffold")
    prior_scaffolds = scaffolds.join(right.select("mol_id"), on="mol_id", how="semi").filter(
        pl.col("scaffold") != ""
    )
    current = left.select("mol_id").join(scaffolds, on="mol_id", validate="1:1", maintain_order="left")
    names = pl.concat([left["smiles"], right["smiles"]])
    rows = cohort._rows(graph_cache(), names)
    store = DigestStore()
    store.check()
    require(rows.max() < len(store), "unknown skeleton")
    skeletons = store.skeleton[rows]
    require(skeletons.min() > 0, "unresolved skeleton")
    bits = cohort._bits(names)
    n = len(left)
    return dict(
        component=left["component_key"].is_in(keys["component_key"].implode()).to_numpy(),
        scaffold=current["scaffold"].is_in(prior_scaffolds["scaffold"].implode()).to_numpy(),
        formula=left["formula"].is_in(right["formula"].implode()).to_numpy(),
        skeleton=np.isin(skeletons[:n], skeletons[n:]),
        morgan=morgan_links(bits[:n], bits[n:]),
    ), len(right) - keys["qid"].n_unique()
