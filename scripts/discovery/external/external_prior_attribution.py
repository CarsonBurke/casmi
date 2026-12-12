"""Count independent opportunities and their loss. No release or query-level diagnostics."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl

from casmi import chem, usage
from scripts.discovery import external_prior as base
from scripts.discovery import external_prior_copy as guard
from scripts.discovery import external_prior_family as family
from scripts.discovery import prospective_families as connected
from scripts.discovery.prospective_frame import require, sha

INDEX = Path("data/tmp/dup_scan_audit_20261209/contradictory_train_ids.parquet")
INDEX_SHA = "a63beaee855fa943e7fefc223ac8ecb63a98a2227f8a2fd82401bb0da5e6adde"
OUTPUT = base.ROOT / "attribution.json"


def masks(table, canonical, cert, scaffold, blocked):
    n = len(table)
    ids = np.arange(n)
    aliases = pl.concat(
        [
            table.select("mol_id", alias="key"),
            table.select("mol_id", alias="train_ik14s").explode("alias", empty_as_null=False),
        ]
    ).drop_nulls()
    links = connected.links(
        aliases["mol_id"].to_numpy(), aliases["alias"].cast(pl.Categorical).to_physical().to_numpy()
    )
    raw = connected.closure(n, [links])
    macro = family.static(table, canonical, cert, scaffold)
    both = family.static(table, canonical, ids + 1, pl.Series([""] * n))
    cores = scaffold.cast(pl.Categorical).to_physical().to_numpy()
    used = scaffold.to_numpy() != ""
    return {
        "direct_veto": blocked,
        "raw_alias": connected.touches(raw, blocked),
        "any_alias": connected.touches(both, blocked),
        "skeleton": connected.touches(cert, blocked),
        "scaffold": used & connected.touches(cores, blocked & used),
        "static": connected.touches(macro, blocked),
    }


def chemistry(table, canonical, cert, scaffold, blocked, strict, active, bits):
    flags = masks(table, canonical, cert, scaffold, blocked)
    # Direct chemistry against all prefix owners plus all opaque suffix vetoes.
    # Strict survivors already have a proof of no hit. Static bridge losses
    # are checked for direct Morgan hits as well to isolate pure propagation.
    direct = flags["any_alias"] | flags["skeleton"] | flags["scaffold"]
    require(
        not (flags["static"] & strict).any() and not (direct & ~flags["static"]).any(),
        "inconsistent static closure",
    )
    selected = np.flatnonzero(active & ~direct & ~strict)
    near, work = family.hits(bits[selected], bits[blocked])
    proximity = np.zeros(len(blocked), bool)
    proximity[selected] = near
    flags.update(morgan_on_residual=proximity, all_chemistry=~strict)
    return flags, work


def mass_masks(table):
    letters = table["formula"].str.contains("N").to_numpy()
    # Parse the actual counts once per *distinct formula*. Formula strings may
    # contain Na or Ni, so the initial letter check alone is insufficient.
    unique, ix = np.unique(table["formula"].to_numpy(), return_inverse=True)
    counts = [chem.parse_formula(x) for x in unique]
    free = np.array([not x.get("N") for x in counts])[ix]
    require(not (~letters & ~free).any(), "unresolved formula")
    rich = np.array([x.get("O", 0) >= 4 for x in counts])[ix]
    names = table["smiles"][base.PREFIX :]
    prior = base.ValueStore(base.CACHE / "np_score_rdkit", {"np_score": pl.Float64}).get(names)
    score = (
        names.to_frame()
        .join(prior, on="smiles", how="left", validate="m:1", maintain_order="left")["np_score"]
        .to_numpy()
    )
    return dict(
        heavy=table["mass"].to_numpy() >= 550,
        no_n=free,
        no_n_ge4o=free & rich,
        positive_np=np.r_[np.zeros(base.PREFIX, bool), score > 0],
        unknown_np=np.r_[np.zeros(base.PREFIX, bool), ~np.isfinite(score)],
    )


def terms(flags):
    direct = flags["any_alias"] | flags["skeleton"] | flags["scaffold"]
    residual = flags["morgan_on_residual"]
    all_chem = flags["all_chemistry"]
    cases = dict(
        raw_hard=flags["direct_veto"],
        raw_alias=flags["raw_alias"],
        any_alias=flags["any_alias"],
        skeleton=flags["skeleton"],
        scaffold=flags["scaffold"],
        morgan_direct=residual,
        static_bridge=flags["static"],
        morgan_bridge=all_chem,
        strict=~all_chem,
    )
    assigned = np.zeros(len(direct), bool)
    for name, mask in cases.items():
        cases[name] = mask & ~assigned
        assigned |= mask
    require(
        assigned.all() and np.array_equal(cases["strict"], ~all_chem) and not (direct & residual).any(),
        "ambiguous chemistry attribution",
    )
    return cases


def count(rows, mask, fields):
    owner = rows["mol_id"].to_numpy()
    selected = mask[owner]
    unique = np.unique(owner[selected])
    return dict(
        scans=int(selected.sum()),
        owners=len(unique),
        **{name: int(x[unique].sum()) for name, x in fields.items()},
    )


def inventory(rows, flags, fields):
    n = len(flags["direct_veto"])
    levels = terms(flags)
    waterfall = {key: count(rows, mask, fields) for key, mask in levels.items()}
    hard = flags["any_alias"]
    skeleton = flags["skeleton"]
    core = flags["scaffold"]
    light = ~hard
    tags = dict(
        all=np.ones(n, bool),
        aliases=light,
        skeleton=light & ~skeleton,
        scaffold=light & ~core,
        either=light & ~(skeleton | core),
        one_hop=light & ~(skeleton | core | flags["morgan_on_residual"]),
        no_static=~flags["static"],
    )
    bylib = {
        lib: dict(
            all=count(part, light, fields),
            skeleton=count(part, light & ~skeleton, fields),
            core=count(part, light & ~core, fields),
            strict=count(part, levels["strict"], fields),
        )
        for lib, part in ((k[0], f) for k, f in rows.group_by("lib", maintain_order=True))
    }
    return dict(
        waterfall=waterfall, controls={key: count(rows, m, fields) for key, m in tags.items()}, bylib=bylib
    )


def physical_ids(rows, x):
    # Temporary join key. Never retained or issued as a feature.
    digests = np.empty(len(rows), "V32")
    for i, j in enumerate(rows):
        a, b = x.peak_off[j : j + 2]
        h = hashlib.sha256(x.mz[a:b])
        h.update(x.intensity[a:b])
        digests[i] = h.digest()
    return np.unique(digests, return_inverse=True)[1].ravel()


def sharing(table, idx, bits):
    a = table["mol_id"].to_numpy()
    order = np.argsort(idx, kind="stable")
    groups = idx[order]
    start = np.flatnonzero(np.r_[True, groups[1:] != groups[:-1]])
    sorted_bits = bits[a[order]]
    low = np.bitwise_and.reduceat(sorted_bits, start, axis=0)
    high = np.bitwise_or.reduceat(sorted_bits, start, axis=0)
    n = np.bitwise_count(low).sum(axis=1)
    m = np.bitwise_count(high).sum(axis=1)
    require((m > 0).all(), "empty chemistry")
    return dict(
        consensus_over_union=float(np.mean(n / m)),
        shared_bits=float(np.mean(n)),
        empty_intersection=int((n == 0).sum()),
    )


def deposited(rows, canonical, cert, formula, core, bits):
    if not len(rows):
        return dict(scans=0)
    owners = rows["mol_id"].to_numpy()
    labels = rows.with_columns(
        label=pl.Series(canonical[owners], dtype=pl.Binary),
        composition=formula.gather(owners),
        core=core.gather(owners),
        cert=pl.Series(cert[owners]),
    )
    cross = labels.group_by("peaks").agg(
        entries=pl.len(),
        chemical=pl.col("label").n_unique(),
        owners=pl.col("mol_id").n_unique(),
        formula=pl.col("composition").n_unique(),
        common=((pl.col("core").n_unique() == 1) & (pl.col("core").first() != "")),
        skeleton=pl.col("cert").n_unique(),
        pmz=pl.col("precursor_mz").n_unique(),
    )
    different = cross.filter(pl.col("owners") > 1)
    mixed = different.filter(pl.col("chemical") > 1)
    uniform = mixed.filter(pl.col("formula") == 1)
    records = labels.join(uniform.select("peaks"), on="peaks", how="semi")
    return dict(
        scans=len(rows),
        physical=len(cross),
        duplicate_rows=int(different["entries"].sum()),
        multi_owner=len(different),
        same_metric=len(different) - len(mixed),
        multi_metric=len(mixed),
        same_formula=len(uniform),
        different_skeleton=int((uniform["skeleton"] > 1).sum()),
        same_core=int(uniform["common"].sum()),
        same_pmz=int((uniform["pmz"] == 1).sum()),
        native_entries=len(records),
        distinct_owners=records["mol_id"].n_unique(),
        formulas=records["composition"].n_unique(),
        multiplicity=uniform.group_by("chemical").len().sort("chemical").rows(),
        consensus=sharing(records, records["peaks"].to_numpy(), bits) if len(records) else None,
    )


def annotated(v4, b4, aliases, table, canonical, cert, scaffold, bits):
    require(sha(INDEX) == INDEX_SHA, "wrong duplicate inventory")
    marks = pl.read_parquet(INDEX, columns=["scan_id", "mol_id", "cluster_id"])
    require(
        marks["scan_id"].n_unique() == len(marks) and marks["scan_id"].max() < base.N,
        "unexpected collision index",
    )
    sizes = marks.group_by("cluster_id").len("total")
    matched = v4.join(marks, on=["scan_id", "mol_id"], how="inner", validate="1:1")
    apart = v4.join(b4.select("scan_id"), on="scan_id", how="anti")
    require(len(matched.join(b4.select("scan_id"), on="scan_id", how="inner")) == 0, "B4 collision")
    rows = matched.filter(pl.Series(~aliases[matched["mol_id"].to_numpy()]))
    x = guard.physical._arrays(base.LIB, guard.physical.PHYSICAL)
    k = physical_ids(rows["scan_id"].to_numpy(), x)
    local = (
        rows.with_columns(peaks=pl.Series(k))
        .join(sizes, on="cluster_id", how="left", validate="m:1")
        .with_columns(complete=pl.len().over("cluster_id") == pl.col("total"))
    )
    # A byte-exact peak list spanning any unresolved collision cluster is also blocked.
    closed = local.filter(pl.col("complete").all().over("peaks"))

    def read(sub):
        return deposited(sub, canonical, cert, table["formula"], scaffold, bits)

    return dict(
        dropped=len(apart),
        matched=len(matched),
        gap=len(apart) - len(matched),
        unblocked=read(local),
        closed=read(closed),
        clusters=local["cluster_id"].n_unique(),
        closed_clusters=closed["cluster_id"].n_unique(),
        bylib={k[0]: read(v) for k, v in local.group_by("lib", maintain_order=True)},
    )


def run(scope):
    require(not OUTPUT.exists(), "audit already issued")
    t = perf_counter()
    groups, fit, counts = guard.load_family()
    strict = np.r_[np.zeros(base.PREFIX, bool), (groups >= 0) & ~fit]
    blocked = base.blocked()
    blocked[: base.PREFIX] = True
    table = base.owners()
    names = table["smiles"]
    cert, miss = family.skeleton.certificates(names)
    require(not len(miss), "unresolved skeleton")
    v4 = base.roster()
    b4 = family.clean(v4)
    active = np.zeros(len(table), bool)
    active[v4["mol_id"].to_numpy()] = True
    bits = family.cohort._bits(names)
    canonical = chem._held_keys(names)
    scaffold = base.scaffolds(names)
    flags, work = chemistry(table, canonical, cert, scaffold, blocked, strict, active, bits)
    fields = mass_masks(table)
    rows = {k: inventory(v, flags, fields) for k, v in (("V4", v4), ("B4", b4))}
    for key, old in (("V4", "unsigned_v2"), ("B4", "strict")):
        end = rows[key]["waterfall"]["strict"]
        require(
            end["owners"] == counts[old]["owners"] and end["scans"] == counts[old]["scans"],
            "wrong independent cohort",
        )
    print("Attribution", rows["B4"]["waterfall"], usage.process(), flush=True)
    collisions = annotated(v4, b4, flags["any_alias"], table, canonical, cert, scaffold, bits)
    doc = dict(
        role="aggregate_diagnostic",
        allow_training=False,
        allow_promotion=False,
        family=guard.FAMILY,
        physical=guard.physical.PHYSICAL,
        conflicts=INDEX_SHA,
        producer=sha(__file__),
        rows=rows,
        collision=collisions,
        morgan=work,
        elapsed=perf_counter() - t,
        process=usage.process(),
        scope=scope.report(),
    )
    with OUTPUT.open("x") as f:
        f.write(json.dumps(doc, indent=2, allow_nan=False) + "\n")
    print("Physical", collisions["closed"], "Frozen", sha(OUTPUT), usage.process(), flush=True)


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
    print(scope.report())
