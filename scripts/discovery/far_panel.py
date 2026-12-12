"""Construct a prospective NP-like training-only cohort without reading outcomes.

Only the pure fold-1 shard names are eligible. Never load a split manifest,
joint bag, scored slate, checkpoint, or a held owner table.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import polars as pl
from numba import config, set_num_threads

from casmi import receipt, usage
from casmi.cache import CACHE, ValueStore
from casmi.chem import morgan_cache
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.structure.digests import DigestStore
from casmi.structure.graph import graph_cache
from scripts.discovery.lineage import CORPUS, MEMBERS, ORIGIN, PACK, base_inputs, cached_bits
from scripts.discovery.lineage_core import check, nearest
from scripts.discovery.writer_offers import DATA, _signed
from scripts.v33.masked_policy import DATASET, curated, hits, opaque, population

ROOT = Path(os.environ.get("CASMI_FAR_PANEL_ROOT", "data/tmp/discovery_far_panel_20261211"))
SOURCE = DATA / "tmp/pretrain_slates_20261211/queries"
PARENT = DATA / "tmp/v33_training_slates_20261211"
VETO = DATA / "tmp/v33_augment_acquisitions_20261211/quarantine.json"
OPEN = DATA / "library_open_v2/structures.parquet"
PLAN = "aaa18c64b1e0dbd3c739c22eea7fa38763ba823e95fc2a54d041ac4769f756c5"
VETO_SHA = "61a05afa6246aae0b265a18095d6ccc13542f6f74a5ffba76ddc4433ea446582"
SHARDS = "ed468d80477d621990b6f8d902331a61180a5cfdf47270bdd937473709457ef1"
OPEN_SHA = "d2f5772f5af56ee992b1450f08f6d3145355da446da659790b0fb83dca5b59cc"
OBS = {
    "scan_precursor_mz": "precursor_mz",
    "scan_adduct": "adduct",
    "scan_ce": "collision_energy_ev",
    "scan_instrument": "instrument_type",
    "scan_raw_mzs": "ms2_mzs",
    "scan_raw_ints": "ms2_normalized_intensities",
}
FIELDS = [
    "owner_id",
    "family_id",
    "fold_id",
    "regime",
    "truth_key",
    "truth_ik14",
    "truth_aliases",
    "truth_smiles",
    "truth_formula",
    "truth_mass",
    "scan_ids",
    "is_np_owner",
    "is_np_like_owner",
    "truth_np_likeness",
    "is_timstof_owner",
    "is_e180_owner",
    *OBS,
]
INPUTS = {
    "test.parquet": "test_sha256",
    "references.json": "exclusions_sha256",
    "catalogue.json": "catalogue_exclusions_sha256",
}


def identifier(raw):
    return hashlib.sha256(f"prospective-np-v1/{raw}".encode()).hexdigest()[:20]


def source():
    files = sorted(SOURCE.glob("*-f1.parquet"))
    h = hashlib.sha256()
    for file in files:
        h.update(file.name.encode() + b"\0" + hashlib.sha256(file.read_bytes()).digest())
    check(len(files) == 92 and h.hexdigest() == SHARDS, "fold-1 shards")
    rows = pl.read_parquet(files, columns=FIELDS)
    veto = json.loads(checked(VETO, VETO_SHA).read_bytes())
    check(
        veto["plan_sha256"] == PLAN and veto["n_owners"] == len(rows) == 6810 and veto["n_eligible"] == 6689,
        "guard census",
    )
    check(
        (rows["fold_id"] == 1).all()
        and rows["owner_id"].n_unique() == len(rows)
        and rows["scan_ids"].explode(empty_as_null=False).is_unique().all(),
        "foreign role or source collision",
    )
    plan = json.loads(checked(PARENT / "plan.json", PLAN).read_bytes())
    paths = {
        key: checked(PARENT / "inputs" / key, plan["provenance"][field]) for key, field in INPUTS.items()
    }
    refs = json.loads(paths["references.json"].read_bytes())
    catalogue = json.loads(paths["catalogue.json"].read_bytes())
    q = rows.with_columns(pl.Series("id", [opaque(f"train-f1/{o}") for o in rows["owner_id"]])).sort("id")
    observed = (
        q.select(pl.col("id").alias("molecule_id"), *OBS).explode(list(OBS), empty_as_null=False).rename(OBS)
    )
    raw = pl.read_parquet(paths["test.parquet"]).drop("spectrum_id")
    check(q["id"].to_list() == refs["roster"] and observed.equals(raw), "raw physical input mismatch")
    q = q.drop(*OBS).with_columns(
        pl.Series("approved", [str(mid) not in veto["excluded"] for mid in q["owner_id"]]),
        pl.Series("multi_pmz", [(max(x) - min(x)) > 0.05 for x in q["scan_precursor_mz"].to_list()]),
        (pl.col("scan_ids").list.len() > 1).alias("multi_scan"),
    )
    check(
        q["approved"].sum() == 6689
        and (
            q["is_np_like_owner"] == (q["truth_np_likeness"].is_finite() & (q["truth_np_likeness"] > 0))
        ).all(),
        "qualification drift",
    )
    structures = (
        pl.scan_parquet(checked(OPEN, OPEN_SHA))
        .filter(pl.col("mol_id").is_in(q["owner_id"].implode()))
        .select(pl.col("mol_id").cast(pl.Int64).alias("owner_id"), "key", "smiles", "train_ik14s")
        .collect()
    )
    q = q.join(structures, on="owner_id", how="left", maintain_order="left", validate="1:1")
    check(
        q["key"].equals(q["truth_key"]) and q["smiles"].equals(q["truth_smiles"]), "owner chemistry mismatch"
    )
    parents = pl.concat_list("key", "truth_ik14", "truth_aliases", "train_ik14s")
    q = q.with_columns(parents.list.drop_nulls().list.unique().list.sort().alias("aliases"))
    check(q["aliases"].explode(empty_as_null=False).str.contains("^[A-Z]{14}$").all(), "malformed alias")
    return q, raw, catalogue, refs


def expand(groups, tables):
    """Connected identity components across raw, normalized and issuer keys."""
    graph = {}
    for group in groups:
        keys = {key.encode() for key in group}
        check(bool(keys) and all(len(x) == 14 for x in keys), "bad key set")
        for key in keys:
            graph.setdefault(key, set()).update(keys)
    frontier = set(graph)
    while frontier:
        adjacent = set()
        for left, right in tables:
            check(len(left) == len(right), "alias table length")
            rows = np.union1d(hits(left, frontier), hits(right, frontier))
            for a, b in zip(left[rows].tolist(), right[rows].tolist(), strict=True):
                if a and b:
                    if a not in graph:
                        adjacent.add(a)
                    if b not in graph:
                        adjacent.add(b)
                    graph.setdefault(a, set()).add(b)
                    graph.setdefault(b, set()).add(a)
        frontier = adjacent
    result = []
    for group in groups:
        todo = {group[0].encode()}
        seen = set()
        while todo:
            item = todo.pop()
            seen.add(item)
            todo |= graph[item] - seen
        result.append(tuple(sorted(seen)))
    return result


def archived(q, catalogue, refs):
    pins = catalogue["sha256"]

    def load(table, stem):
        root = DATA / "e2s/isomers" if table == "isomers" else DATASET / "reflib_v2"
        return np.load(checked(root / f"{stem}.npy", pins[f"{table}/{stem}.npy"]), mmap_mode="r")

    raw = load("isomers", "ik14")
    sparse_pos = load("isomers", "key_rows")
    sparse_key = load("isomers", "key")
    references = (load("reflib", "mol_ik14"), load("reflib", "mol_metric_key"))
    cp = curated(checked(DATASET / "curated_prior_v2.parquet", pins["curated_prior"]))
    cm = curated(checked(DATASET / "curated_missing_structures_v2.parquet", pins["curated_missing"]))
    old = population(DATA)
    groups = q["aliases"].to_list() + old.select("truth_key", "truth_ik14", "key").rows()
    aliases = expand(groups, [cp, cm, references, (raw[sparse_pos], sparse_key)])
    old_aliases = set().union(*aliases[len(q) :])
    aliases = aliases[: len(q)]
    wanted = set().union(*aliases)
    direct = hits(raw, wanted)
    normalized = hits(sparse_key, wanted)
    blocked_db = np.asarray(catalogue["isomer_rows"])
    db = set(raw[direct].tolist()) | set(sparse_key[normalized].tolist())
    retained = set(raw[np.setdiff1d(direct, blocked_db)].tolist()) | set(
        sparse_key[normalized[~np.isin(sparse_pos[normalized], blocked_db)]].tolist()
    )
    curated_keys = set()
    for table, name in ((cp, "curated_prior_rows"), (cm, "curated_missing_rows")):
        for col in table:
            loc = hits(col, wanted)
            curated_keys.update(col[loc].tolist())
            retained.update(col[np.setdiff1d(loc, catalogue[name])].tolist())
    mol = load("reflib", "spec_mol")
    orig = load("reflib", "spec_orig_row")
    keep = np.ones(len(mol), bool)
    keep[refs["global_rows"]] = False
    residual = set().union(*(set(col[np.unique(mol[keep])].tolist()) for col in references))
    active_orig = set(orig[keep].tolist())

    def membership(values):
        return np.array([not values.isdisjoint(row) for row in aliases])

    def mask(values):
        return membership(values) & (q["regime"].to_numpy() != "C1")

    check(not (membership(retained) & (q["regime"].to_numpy() == "C3")).any(), "catalogue alias retained")
    check(not mask(residual).any(), "reference alias retained")
    check(
        all(active_orig.isdisjoint(scans) for scans in q["scan_ids"].to_list()),
        "physical acquisition retained",
    )
    classes = {
        "old_alias": membership(old_aliases),
        "isomer": membership(db),
        "curated": membership(curated_keys),
        "searchable": membership(retained),
    }
    return q.with_columns(
        pl.Series("closure", [[key.decode() for key in group] for group in aliases]),
        *[pl.Series(k, v) for k, v in classes.items()],
    )


def chemistry(q):
    old = population(DATA)
    smiles = pl.concat([q["smiles"], old["smiles"]])
    cache = ValueStore(
        CACHE / "murcko_stereo_free_v1", {"parsed_scaffold": pl.String, "parsed_hill": pl.String}
    )
    unique = cache.get(smiles).select("smiles", "parsed_scaffold")
    table = smiles.to_frame("smiles").join(
        unique, on="smiles", how="left", maintain_order="left", validate="m:1"
    )
    store = DigestStore()
    store.check()
    positions = graph_cache().found(smiles).filter(pl.col("row") < len(store))
    table = table.join(positions, on="smiles", how="left", maintain_order="left", validate="m:1")
    graph = np.zeros(len(smiles), np.uint64)
    loc = table["row"].is_not_null().to_numpy()
    graph[loc] = store.skeleton[table["row"].drop_nulls().to_numpy()]
    scaffold = table["parsed_scaffold"]
    check(not scaffold.tail(len(old)).null_count() and graph[len(q) :].min() > 0, "unresolved previous owner")
    known = smiles.is_in(morgan_cache().found(smiles)["smiles"].implode()).to_numpy()
    check(known[len(q) :].all(), "missing development fingerprint")
    bits = cached_bits(smiles.filter(pl.Series(known)))
    _, close = nearest(bits[-len(old) :], bits[: -len(old)], np.ones((1, len(bits) - len(old)), bool))
    near = np.zeros(len(q), bool)
    near[known[: len(q)]] = close
    new = scaffold.head(len(q))
    common = ((new != "") & new.is_in(scaffold.tail(len(old)).implode())).fill_null(False)
    complete = known[: len(q)] & (graph[: len(q)] != 0) & new.is_not_null().to_numpy()
    return q.with_columns(
        new.alias("scaffold"),
        common.alias("old_scaffold"),
        pl.Series("skeleton", graph[: len(q)]),
        pl.Series("complete", complete),
        pl.Series("old_skeleton", np.isin(graph[: len(q)], graph[len(q) :])),
        pl.Series("old_near", near),
    )


def qualify(q):
    conflict = pl.any_horizontal("old_alias", "old_near", "old_scaffold", "old_skeleton")
    base = pl.col("approved") & pl.col("is_np_like_owner") & ~pl.col("is_e180_owner")
    q = q.with_columns(base.alias("np_base"), (base & pl.col("complete") & ~conflict).alias("independent"))
    q = q.with_columns(pl.Series("opaque", [identifier(x) for x in q["id"]]))
    control = (
        q.filter(pl.col("independent") & (pl.col("regime") == "C2") & pl.col("searchable"))
        .sort("opaque")
        .head(256)
    )
    use = pl.col("independent") & ((pl.col("regime") == "C3") | pl.col("id").is_in(control["id"].implode()))
    return q.with_columns(
        use.alias("selected"), (~pl.col("isomer") & ~pl.col("curated")).alias("naturally_absent")
    )


def supervision(q):
    i, _, synth, _, _ = base_inputs()
    measured = pl.read_parquet(
        i.bind(PACK + "molecules.parquet", i.guard["overlays"]["molecules.parquet"]), columns=["train", "key"]
    )
    teacher = pl.read_parquet(
        i.bind(MEMBERS, _signed(i.roles["inputs"], MEMBERS)), columns=["mol_id", "spectra"]
    ).filter(pl.col("spectra").list.len() > 0)
    owners = pl.read_parquet(
        i.bind(CORPUS, _signed(i.roles["inputs"], CORPUS)), columns=["mol_id", "metric_key", "key"]
    )
    more = teacher.join(owners, on="mol_id", validate="1:1")

    def presence(keys):
        return [not keys.isdisjoint(row) for row in q["closure"].to_list()]

    direct = presence(set(measured.filter("train")["key"]))
    indirect = presence(set(more["key"]) | set(more["metric_key"]))
    active = ~np.load(i.bind(PACK + "prior_held.npy", i.guard["overlays"]["prior_held.npy"]))
    eligible = np.load(i.bind(ORIGIN + "synth/eligible.npy", synth["outputs"]["eligible.npy"]))
    denovo = "denovo/corpus/corpus.parquet"
    path = i.bind(denovo, _signed(i.roles["inputs"], denovo))
    targets = q["closure"].explode(empty_as_null=False).unique()
    match = (
        pl.scan_parquet(path)
        .filter(~pl.col("excluded"))
        .select("ik14")
        .with_row_index("prior_row")
        .filter(pl.col("ik14").is_in(targets.implode()))
        .collect()
    )
    where = match["prior_row"].to_numpy()
    prior = presence(set(match["ik14"].filter(pl.Series(active[where]))))
    sim = presence(set(match["ik14"].filter(pl.Series(eligible[where]))))
    return q.with_columns(
        pl.Series("writer_positive", direct),
        pl.Series("teacher_positive", indirect),
        pl.Series("prior_direct", prior),
        pl.Series("simulation_direct", sim),
    )


def summary(rows):
    bools = [k for k, v in rows.schema.items() if v == pl.Boolean]

    def counts(frame):
        return {
            "n": len(frame),
            "scans": int(frame["scan_ids"].list.len().sum()),
            **{key: int(frame[key].sum()) for key in bools},
        }

    picked = rows.filter("selected")
    masked = picked.filter(pl.col("regime") == "C3")
    out = {
        "source": rows,
        "eligible_np": rows.filter("np_base"),
        "independent": rows.filter("independent"),
        "panel": picked,
        "masked": masked,
        "natural": masked.filter("naturally_absent"),
        "deleted": masked.filter(~pl.col("naturally_absent")),
        "controls": picked.filter(pl.col("regime") == "C2"),
    }
    return {k: counts(frame) for k, frame in out.items()}


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    check(not (ROOT / "census.json").exists(), "use a fresh CASMI_FAR_PANEL_ROOT")
    scope = usage.Scope()
    set_num_threads(min(grant(), config.NUMBA_NUM_THREADS))
    q, _, catalogue, refs = source()
    q = archived(q, catalogue, refs)
    q = supervision(qualify(chemistry(q)))
    details = summary(q)
    target = ROOT / "custody.parquet"
    q.write_parquet(target)
    result = {
        "plan": PLAN,
        "fold": SHARDS,
        "quarantine": VETO_SHA,
        "open": OPEN_SHA,
        "tables": details,
        "custody": receipt.file_digest(target),
        "source": receipt.file_digest(Path(__file__)),
        "usage": scope.report(),
        "process": usage.process(),
    }
    receipt.write(ROOT / "census.json", result)
    for k in ("panel", "natural", "deleted", "controls"):
        print(k, details[k], flush=True)
    print(result["process"], flush=True)


if __name__ == "__main__":
    main()
