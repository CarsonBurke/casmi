"""Controller-only donor projections for the signed system roster."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.eval.transfer import checked
from scripts.discovery.far_panel_replay import RELEASE, bound
from scripts.discovery.far_proposer_grammar import FIT, OWNER_SHA, SCAN_SHA, require
from scripts.discovery.far_proposer_source import SOURCE
from scripts.discovery.far_proposer_stress import DOMAINS, eligible
from scripts.discovery.system_donors_pin import RELEASE_SHA as RELEASE_SHA

ROOT = Path("data/tmp/discovery_system_donors_20261211")
QUERY = Path("data/tmp/discovery_system_queries_20261211")
META = "c3c4efe11b37fd783266cbc938a57c30d4c829d1bd8497a46c7d2c20e17f6790"
SPLITS = "28d45e3df1e434f293e58b2c51777d6841a1dffe3e23f1822efa5a43cf876e6f"
FIT_PROOF = "d20e61f86c286187054d47ad1a2717da4a5c50c7f4180c5db0f8b1ff55ce901e"


QUERY_SHA = "527e90bf7f1462c9aab735eee377608f2a2b5bff9b8db4fa5d405f1666d14a8e"


def acquisition_profile():
    from scripts.discovery import system_queries as sq
    from scripts.discovery.prepare_blind import RAW, RAW_SHA
    from scripts.v33.masked_policy import PANEL

    release = json.loads(checked(QUERY / "release.json", QUERY_SHA).read_bytes())
    require(
        release["inputs"] == dict(raw=RAW_SHA, panel=PANEL, queries=SPLITS, meta=META, far=RELEASE),
        "unbound primary inputs",
    )
    query = pl.read_parquet(checked(QUERY / sq.QUERY, release["outputs"][sq.QUERY]["sha256"]))
    grouped = pl.read_parquet(checked(QUERY / sq.DOMAINS, release["outputs"][sq.DOMAINS]["sha256"]))
    raw = pl.read_parquet(checked(RAW / "test.parquet", RAW_SHA))
    names = pl.read_parquet(
        checked(Path("data/tmp/reach_vs_order_20261211/panel.parquet"), PANEL), columns=["uid"]
    )
    splits = pl.read_parquet(
        checked(Path("data/splits/queries.parquet"), SPLITS), columns=["mol_id", "spectra"]
    )
    fields = sq.roster(raw, names, splits)
    lookup = pl.read_parquet(
        checked(Path("data/corpus/spectra_store/meta.parquet"), META), columns=["lib", "spec_id"]
    )
    footprint = lookup[fields["scan"].to_numpy()]
    require(
        len(grouped) == 845 and len(query) == 2053 and sq.domains(query, footprint["lib"]).equals(grouped),
        "changed query profiles",
    )
    return grouped, footprint, query


def historical():
    from scripts.discovery import assembly_rank_fit as ranked
    from scripts.discovery.far_panel_replay import load as compact

    source = bound(RELEASE)
    owners = pl.read_parquet(checked(FIT / "owners.parquet", OWNER_SHA))
    scans = pl.read_parquet(checked(FIT / "scans.parquet", SCAN_SHA))
    require(
        len(owners) == 4492
        and len(scans) == 11009
        and scans["molecule_id"].unique(maintain_order=True).equals(owners["molecule_id"]),
        "wrong donor axes",
    )
    _, profile = eligible(
        compact("query/test.parquet")["molecule_id"].unique(maintain_order=True), owners["molecule_id"]
    )
    proof = json.loads(checked(ranked.PROOF, FIT_PROOF).read_bytes())
    require(proof["domains"] == DOMAINS, "different fit role source")
    with np.load(checked(ranked.PARAMS, proof["parameters"]), allow_pickle=False) as f:
        deployment = f["deployment"]
    with np.load(SOURCE / "roles.npz", allow_pickle=False) as f:
        require(np.array_equal(f["roles"], deployment), "fit and dictionary exclusions differ")
    refs = profile.tail(len(owners))
    return source, owners, scans, refs, deployment


def masks(targets, references, old, allowed):
    refs = [frozenset(v) for v in references]
    groups = [frozenset(v) for v in targets]
    require(all(groups) and all(refs) and len(refs) == len(allowed) and allowed.dtype == bool, "invalid axes")
    roster = sorted(set(groups), key=lambda k: tuple(sorted(k)))
    raw = np.array([[g.isdisjoint(s) for s in refs] for g in roster], dtype=bool) & allowed
    require(raw.any(axis=1).all(), "empty source deployment")
    ids = np.array([roster.index(k) for k in groups])
    deployment, inverse = np.unique(raw, axis=0, return_inverse=True)
    group = inverse.ravel()[ids].astype(np.int64)
    lookup = {v.tobytes(): i for i, v in enumerate(old)}
    require(len(lookup) == len(old), "ambiguous earlier deployment")
    historic = np.array([lookup.get(v.tobytes(), -1) for v in deployment], dtype=np.int64)
    return dict(matched=deployment[group], deployment=deployment, group=group, historical=historic)


def audit():
    from numba import config, set_num_threads

    from casmi.cache import CACHE, ValueStore
    from casmi.compile_cache import grant
    from casmi.structure.digests import skeletons
    from scripts.discovery.far_panel_release import copy_indices, inputs, library, observed, project
    from scripts.discovery.far_panel_scope import provenance
    from scripts.discovery.lineage import cached_bits
    from scripts.discovery.lineage_core import nearest
    from scripts.discovery.system_queries import domains
    from scripts.v33.masked_policy import population

    set_num_threads(min(grant(), config.NUMBA_NUM_THREADS))
    source, owners, scans, refs, old = historical()
    cases, footprint, query = acquisition_profile()
    q, _, raw = inputs(source["population"])
    donors = q.filter(pl.col("opaque").is_in(owners["molecule_id"].implode())).sort("opaque")
    require(
        project(raw, donors).equals(scans)
        and donors.select(
            pl.col("opaque").alias("molecule_id"), "truth_key", "smiles", "truth_formula"
        ).equals(owners),
        "different resolved compact donors",
    )
    provenance_fit = provenance(donors, scans)
    require(domains(scans, provenance_fit["lib"]).equals(refs), "compact source labels drifted")
    linked = (
        provenance_fit.with_row_index("row")
        .join(footprint, on=["lib", "spec_id"], how="semi")["row"]
        .to_numpy()
    )
    copy = copy_indices(observed(query), library(scans), np.arange(len(scans)))
    denied = set(scans[np.union1d(linked, copy).astype(np.int64)]["molecule_id"])
    print("acquisition", len(linked), len(copy), len(denied), flush=True)
    previous = population(Path("data"))
    require(previous["id"].equals(cases["molecule_id"]), "changed historical panel")
    require(
        donors["approved"].all() and donors["complete"].all() and not donors["selected"].any(),
        "unsafe donor base",
    )
    require(
        not donors.select(pl.any_horizontal("old_near", "old_alias", "old_skeleton", "old_scaffold"))
        .to_series()
        .any(),
        "signed old collision",
    )
    aliases = set(previous["truth_key"]) | set(previous["truth_ik14"]) | set(previous["key"])
    identity = np.array([not aliases.isdisjoint(v) for v in donors["closure"]])
    family_hit = donors["family_id"].is_in(previous["family"].implode()).to_numpy()
    graph = skeletons(previous["smiles"].to_list(), workers=grant(), extend=False)
    require(graph.min() > 0 and donors["skeleton"].min() > 0, "unresolved skeleton")
    skel = np.isin(donors["skeleton"].to_numpy(), graph)
    prior = ValueStore(
        CACHE / "murcko_stereo_free_v1", {"parsed_scaffold": pl.String, "parsed_hill": pl.String}
    ).get(previous["smiles"])
    require(len(prior) == 845 and prior["parsed_scaffold"].null_count() == 0, "missing prior scaffolds")
    shared = (
        donors["scaffold"]
        .is_in(prior["parsed_scaffold"].filter(prior["parsed_scaffold"] != "").implode())
        .to_numpy()
    )
    features = cached_bits(pl.concat([previous["smiles"], donors["smiles"]]))
    max_t, near = nearest(features[:845], features[845:], np.ones((1, len(donors)), bool))
    require(not (identity | family_hit | skel | shared | near).any(), "direct compact collision")
    withdrawn = set(donors.filter(pl.col("opaque").is_in(denied))["closure"].explode(empty_as_null=False))
    allowed = np.array([withdrawn.isdisjoint(names) for names in donors["closure"]])
    rules = masks(cases["source"], refs["source"], old, allowed)
    rules.update(
        queries=np.asarray(cases["molecule_id"].to_list()), owners=np.asarray(owners["molecule_id"].to_list())
    )
    audit = dict(
        linked=len(linked),
        copy=len(copy),
        withdrawn=int((~allowed).sum()),
        identity=int(identity.sum()),
        family=int(family_hit.sum()),
        skeleton=int(skel.sum()),
        scaffold=int(shared.sum()),
        near=int(near.sum()),
        max_t=float(max_t.max()),
        intersection=int(rules["deployment"].all(axis=0).sum()),
    )
    return rules, audit


def inputs():
    return dict(
        query=QUERY_SHA, compact=RELEASE, source=DOMAINS, owners=OWNER_SHA, scans=SCAN_SHA, fit=FIT_PROOF
    )


def scripts():
    from casmi.retrieval import reflib_v2
    from scripts.discovery import (
        far_panel_release,
        far_panel_scope,
        far_proposer_source,
        far_proposer_stress,
        system_queries,
    )

    files = [
        __file__,
        *(
            v.__file__
            for v in (
                far_panel_release,
                far_panel_scope,
                far_proposer_source,
                far_proposer_stress,
                system_queries,
                reflib_v2,
            )
        ),
    ]
    return {Path(p).name: receipt.file_digest(Path(p)) for p in files}


def verify(arrays, cases, refs, prior):
    """Verify exact axis order, full source veto, grouping and historical map."""
    expected = masks(cases["source"], refs["source"], prior, np.ones(len(refs), bool))
    expected.update(
        queries=np.asarray(cases["molecule_id"].to_list()), owners=np.asarray(refs["molecule_id"].to_list())
    )
    require(set(arrays) == set(expected), "unexpected fields")
    for key, value in expected.items():
        require(arrays[key].dtype == value.dtype and np.array_equal(arrays[key], value), f"wrong {key}")


def load():
    """Return read-only NumPy arrays to trusted controllers. Do not stage to workers."""
    from scripts.discovery import system_queries as sq

    release = json.loads(checked(ROOT / "release.json", RELEASE_SHA).read_bytes())
    require(release["inputs"] == inputs() and not release["allow_promotion"], "invalid donor binding")
    require(release["audit"]["withdrawn"] == 0, "requires a new withdrawal proof")
    path = checked(ROOT / "masks.npz", release["outputs"]["masks.npz"]["sha256"])
    with np.load(path, allow_pickle=False) as a:
        arrays = {k: a[k] for k in a.files}
    query = json.loads(checked(QUERY / "release.json", QUERY_SHA).read_bytes())
    cases = pl.read_parquet(checked(QUERY / sq.DOMAINS, query["outputs"][sq.DOMAINS]["sha256"]))
    profile = json.loads(checked(SOURCE / "roles.json", DOMAINS).read_bytes())
    refs = pl.read_parquet(checked(SOURCE / "domains.parquet", profile["labels"])).tail(4492)
    with np.load(checked(SOURCE / "roles.npz", profile["masks"]), allow_pickle=False) as a:
        prior = a["roles"]
    verify(arrays, cases, refs, prior)
    for value in arrays.values():
        value.flags.writeable = False
    return arrays


def publish():
    import tempfile

    require(not ROOT.exists(), "donor proof already exists")
    with tempfile.TemporaryDirectory(dir=ROOT.parent, prefix=".donors-") as root:
        stage = Path(root)
        with usage.Scope() as scope:
            values, report = audit()
            require(report["withdrawn"] == 0, "unexpected physical veto requires fresh projection")
            path = stage / "masks.npz"
            np.savez_compressed(path, **values)
            with np.load(path, allow_pickle=False) as payload:
                require(
                    set(payload.files) == set(values)
                    and all(np.array_equal(payload[k], v) for k, v in values.items()),
                    "bad serialization",
                )
        summary = dict(
            inputs=inputs(),
            scripts=scripts(),
            audit=report,
            outputs={"masks.npz": receipt.file_digest(path)},
            per_group=np.bincount(values["group"]).tolist(),
            historical=values["historical"].tolist(),
            retained=values["deployment"].sum(axis=1).tolist(),
            process=usage.process(),
            usage=scope.report(),
            allow_promotion=False,
        )
        receipt.write(stage / "release.json", summary)
        stage.rename(ROOT)
    print(
        summary["outputs"],
        summary["process"],
        summary["audit"],
        summary["historical"],
        receipt.file_digest(ROOT / "release.json"),
    )


if __name__ == "__main__":
    if ROOT.exists():
        sealed = load()
        print(sealed["matched"].shape, sealed["historical"], usage.process())
    else:
        publish()
