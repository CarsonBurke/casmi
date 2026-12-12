"""FIT ancestry of the exposed 845 only. No sealed assignment, outcome or private roster."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import usage
from casmi.cache import CACHE, cached_values
from scripts.discovery import external_prior_family as relation
from scripts.discovery import external_prior_scaffolds as scaffolds
from scripts.discovery import fit_projection as fit
from scripts.discovery import observed_search as search
from scripts.discovery import prospective_audit as audit
from scripts.discovery import prospective_c1_cover as cover
from scripts.discovery import prospective_capacity as capacity
from scripts.discovery import prospective_custody as custody
from scripts.discovery import prospective_families as family
from scripts.discovery import raw_references_library as library
from scripts.discovery.prospective_frame import require, sha
from scripts.v33 import masked_policy

OUTPUT = Path("data/tmp/discovery_prospective_history_contact_20261212")
PIN = "3ca1f9a7650adac7c2c380bac85f925109bd1294b58ac05fbd026f04a10268f5"
N = custody.N


def history():
    projection = search.load("history", PIN)
    population = masked_policy.population(Path("data"))
    require(sha(capacity.HISTORICAL) == capacity.HISTORICAL_SHA, "changed exposed identities")
    ledger = pl.read_parquet(capacity.HISTORICAL, columns=["uid", "truth_key", "merged_family"])
    axis = pl.DataFrame({"id": projection.ids})
    q = axis.join(population, on="id", how="left", validate="1:1", maintain_order="left").join(
        ledger, on=["uid", "truth_key"], how="left", validate="1:1", maintain_order="left"
    )
    require(
        len(q) == q["truth_key"].n_unique() == 845
        and not q["merged_family"].null_count()
        and q["merged_family"].n_unique() == 581,
        "wrong historical axis",
    )
    pairs = fit.fit_rows()
    require(len(pairs) == 424020 and len(np.unique(pairs[:, 1])) == 70902, "wrong FIT scope")
    return q, pairs


def peaks(q):
    require(sha(search.HISTORY) == search.DATA["history"][1], "changed raw observation")
    raw = pl.read_parquet(
        search.HISTORY,
        columns=[
            "molecule_id",
            "precursor_mz",
            "ionization_mode",
            "instrument_type",
            "ms2_mzs",
            "ms2_normalized_intensities",
        ],
    )
    rows = q.select(pl.col("id").alias("molecule_id")).with_row_index("group")
    meta = raw.select("molecule_id").join(
        rows, on="molecule_id", how="left", validate="m:1", maintain_order="left"
    )
    require(not meta["group"].null_count() and meta["group"].n_unique() == len(q), "unmapped historical scan")
    meta = meta.with_columns(scan=pl.lit(None, dtype=pl.UInt32), n_peaks=pl.lit(None, dtype=pl.UInt32))
    x = audit.query_peaks(meta, raw)
    tims = raw["instrument_type"].str.to_lowercase().eq("timstof").fill_null(False).to_numpy()
    return x, np.bincount(x.group[~tims], minlength=len(q)) == 0


def acquires(q, pairs):
    x, tims = peaks(q)
    require(sha(cover.META) == cover.panel_spectra.LIBRARY_META, "changed store")
    store = library._arrays(cover.panel_spectra.LIBRARY, library.PHYSICAL)
    metadata = pl.read_parquet(cover.META, columns=["mol_id", "precursor_mz", "mode"])[pairs[:, 0]]
    require(np.array_equal(metadata["mol_id"].to_numpy(), pairs[:, 1]), "unmatched physical owner")
    mode = (
        metadata["mode"].replace_strict({"positive": 1, "negative": -1}, default=0).to_numpy().astype(np.int8)
    )
    pmz = metadata["precursor_mz"].to_numpy().astype(np.float64)
    order = np.argsort(x.pmz)
    hits = np.zeros((1, len(x.pmz), 3), bool)
    tested = 0
    for i in range(0, len(pairs), 4096):
        rows = pairs[i : i + 4096, 0]
        lo = store.peak_off[rows]
        counts = store.peak_off[rows + 1] - lo
        pix = audit._indices(lo, counts)
        span = slice(i, i + len(rows))
        block = audit.Peaks(
            np.full(len(rows), -1, np.int64),
            pmz[span],
            mode[span],
            np.r_[0, counts.cumsum(dtype=np.int64)],
            store.mz[pix],
            store.intensity[pix],
        )
        tested += audit.contacts(x, block, np.zeros(len(rows), np.int8), hits, order)
        if not i:
            print("Initial physical comparisons", tested, usage.process(), flush=True)
    records = {
        name: np.bincount(x.group[hits[0, :, j]], minlength=len(q)) > 0
        for j, name in enumerate(["fit_mirror", "fit_processed", "fit_short"])
    }
    records["fit_copy"] = records["fit_mirror"] | records["fit_processed"] | records["fit_short"]
    return records, tims, tested


def public_aliases(q, table, canonical):
    require(len(canonical) == len(table) and (canonical != b"").all(), "unresolved canonical alias")
    # Virtual historical IDs occur only inside this public ancestry pass.
    virtual = q.select(key="truth_key", train_ik14s=pl.concat_list("key", "truth_ik14")).with_row_index(
        "mol_id", offset=len(table)
    )
    names = pl.concat([table.select("mol_id", "key", "train_ik14s"), virtual], how="vertical_relaxed")
    canonical_table = table.select("mol_id", metric_key=pl.Series(canonical, dtype=pl.Binary).cast(pl.String))
    roots = cover.aliases(names, canonical_table)
    return np.r_[roots[:N], roots[len(table) :]]


def query_cores(smiles, known):
    universe = pl.concat([smiles, known])
    core = relation.base.scaffolds(universe)
    missing = core.is_null()
    if missing.any():
        words = universe.filter(missing).unique()
        old = pl.DataFrame({"smiles": smiles, "scaffold": core.head(len(smiles))})
        found = words.to_frame().join(old, on="smiles", how="inner", validate="1:1")
        remaining = words.filter(~words.is_in(found["smiles"].implode()))
        if len(remaining):
            added = cached_values(
                CACHE / "murcko_scaffolds_stereo_free",
                remaining.to_list(),
                scaffolds.murcko,
                {"scaffold": pl.String},
                workers=1,
            )
            found = pl.concat([found, added])
        projected = universe.to_frame().join(
            found, on="smiles", how="left", validate="m:1", maintain_order="left"
        )["scaffold"]
        core = core.fill_null(projected)
    require(not core.null_count(), "unresolved exposed core")
    return core


def recording_edges():
    for path in (custody.META, custody.COPIES, custody.MIRRORS):
        require(sha(path) == custody.PINS[path], "changed recording edges")
    mol = pl.read_parquet(custody.META, columns=["mol_id"])["mol_id"].to_numpy()
    exact = np.load(custody.MIRRORS, allow_pickle=False, mmap_mode="r")[: len(mol)]
    with np.load(custody.COPIES, allow_pickle=False) as z:
        processed = family.links(mol[z["scan"]], z["root"])
    return [family.links(mol, exact), processed]


def direct_membership(values, fit_scope, valid):
    require(len(values) == len(valid) == len(fit_scope), "misaligned family flags")
    return valid & family.touches(values, valid & fit_scope)


def chemistry(q, pairs, copies):
    require(sha(custody.SCAFFOLDS) == custody.PINS[custody.SCAFFOLDS], "wrong core store")
    table = relation.base.owners()
    canonical = relation.chem._held_keys(table["smiles"])
    alias = public_aliases(q, table, canonical)
    core = query_cores(table["smiles"].head(N), q["smiles"])
    names = pl.concat([table["smiles"].head(N), q["smiles"]])
    core_id = core.cast(pl.Categorical).to_physical().to_numpy()
    active = core.to_numpy() != ""
    size = len(names)
    fit_scope = np.zeros(size, bool)
    fit_scope[pairs[:, 1]] = True
    labels = [
        family.links(np.arange(size), alias),
        family.links(np.flatnonzero(active), core_id[active]),
        *recording_edges(),
    ]
    initial = family.closure(size, labels)
    cert, missing = relation.skeleton.certificates(names)
    bits = relation.cohort._bits(names)
    resolved = (cert > 0) & bits.any(axis=1)
    require(resolved[fit_scope].all(), "unresolved FIT molecule")
    direct = dict(
        fit_alias=family.touches(alias, fit_scope)[N:],
        fit_scaffold=direct_membership(core_id, fit_scope, active)[N:],
        fit_skeleton=direct_membership(cert, fit_scope, cert > 0)[N:],
    )
    sub = resolved[N:]
    hit, _ = relation.hits(bits[N:][sub], bits[fit_scope])
    direct["fit_morgan"] = np.zeros(len(q), bool)
    direct["fit_morgan"][sub] = hit
    print(
        "Direct chemical contacts",
        len(missing),
        {k: int(v.sum()) for k, v in direct.items()},
        usage.process(),
        flush=True,
    )
    groups, work = relation.cohort.connected(initial[resolved], cert[resolved], bits[resolved])
    # Join unresolved nodes only via their proven alias, scaffold and copy links.
    combined = family.closure(
        size, [family.links(np.arange(size), initial), family.links(np.flatnonzero(resolved), groups)]
    )
    broad = fit_scope.copy()
    broad[N:] |= copies
    direct["fit_direct"] = np.logical_or.reduce(list(direct.values())) | copies
    direct["fit_family"] = family.touches(combined, broad)[N:]
    direct["fit_unresolved"] = family.touches(combined, ~resolved)[N:]
    require(
        not (direct["fit_direct"] & ~direct["fit_family"]).any(), "family closure missed a direct contact"
    )
    direct["fit_family_clear"] = ~(direct["fit_family"] | direct["fit_unresolved"])
    return direct, work


def protocol():
    return dict(
        producer=sha(__file__),
        source=PIN,
        history=capacity.HISTORICAL_SHA,
        raw=search.DATA["history"][1],
        measured=fit.PAIRS_SHA,
        owner_count=70902,
        corpus=custody.PINS[custody.STRUCTURES],
        library=library.PHYSICAL,
        helper={
            m.__name__: sha(m.__file__)
            for m in (
                audit,
                relation,
                relation.cohort,
                relation.skeleton,
                family,
                cover,
                fit,
                masked_policy,
                search,
            )
        },
        allow_training=False,
        allow_inference=False,
        allow_promotion=False,
    )


def run(scope):
    require(not OUTPUT.exists(), "contact receipt already exists")
    proof = protocol()
    q, pairs = history()
    scanned, tims, tests = acquires(q, pairs)
    structure, work = chemistry(q, pairs, scanned["fit_copy"])
    masks = {**scanned, **structure}
    strata = dict(all=np.ones(len(q), bool), tims=tims, heavy=q["mass"].to_numpy() > 550)
    strata["tims_heavy"] = strata["tims"] & strata["heavy"]
    summary = {
        k: dict(owners=int(ix.sum()), **{name: int(val[ix].sum()) for name, val in masks.items()})
        for k, ix in strata.items()
    }
    require(protocol() == proof, "version changed")
    with TemporaryDirectory(dir=OUTPUT.parent) as d:
        p = Path(d) / "history"
        p.mkdir()
        np.savez(p / "masks.npz", ids=np.array(q["id"].to_list()), **masks)
        report = dict(
            schema="casmi.history.contacts.v1",
            binding=proof,
            summary=summary,
            tested=tests,
            family=work,
            axis=sha(p / "masks.npz"),
            process=usage.process(),
            scope=scope.report(),
        )
        (p / "receipt.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        p.rename(OUTPUT)
    print(sha(OUTPUT / "receipt.json"), summary, flush=True)


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
    print(usage.process(), scope.report())
