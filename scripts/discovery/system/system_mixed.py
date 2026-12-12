"""Project the frozen mixed primitive worker onto the approved factual 845 measurements.

Only the controller sees deployments. The existing isolated worker sees a
single physically filtered dictionary, recording bank and five scan fields.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.eval.transfer import checked
from scripts.discovery import cross_source_mixed_run as mixed
from scripts.discovery import sibling
from scripts.discovery import system_queries as queries
from scripts.discovery.assembly_union import LIMIT, pad
from scripts.discovery.cross_source_search import FIELDS
from scripts.discovery.far_proposer_contacts import subset
from scripts.discovery.far_proposer_grammar import OWNER_SHA, SCAN_SHA, require, sha
from scripts.discovery.far_proposer_stress import SOURCE, project_signal
from scripts.discovery.parent_rank_run import SIGNAL_SHA, signal

ROOT = Path("data/tmp/discovery_system_mixed_20261211")
ORIGINAL = "434528a90c19988514d5cd74ffbd823b43f5af309b5ffbd9109be225d47b41c6"
# Original shared mass and ion kernels (primitive issuer fcffbb78) and
# null-slot handling (assembly union 43246165) also affect this ballot.
KERNELS = "9941d454c59c9d569b35f49ec35e5e4107c4ffd680e3c81e01a7685c62dd747d"
PADDING = "bbb6e33a12d0921ab5c63e045c520618c14bcb6bd239ee855bb5334248a6e6f7"
QUERIES = "527e90bf7f1462c9aab735eee377608f2a2b5bff9b8db4fa5d405f1666d14a8e"
DONORS = "63d2ead3ec12c34a8ccab1a0f992de1dfd257d17b689feb4d0439a460d1ffe77"


def matched_views():
    """Map fingerprints of old matched masks to their exact projected artifacts."""
    source = json.loads(checked(mixed.RESULT / "issue.json", ORIGINAL).read_bytes())
    checked(Path(__file__).parents[1].joinpath("cross/cross_source_search.py"), KERNELS)
    checked(Path(__file__).parents[1].joinpath("assembly/assembly_union.py"), PADDING)
    require(
        source["worker"] == sha(mixed.WORKER)
        and source["runner"] == sha(Path(mixed.__file__))
        and source["grammar"] == mixed.LOCK
        and source["sites"] == mixed.SITE_PROOF
        and source["base"] == mixed.INDEX_SHA
        and source["expanded"] == mixed.SIDES
        and source["domains"] == mixed.DOMAINS,
        "changed 36849 policy",
    )
    cols = json.loads(checked(SOURCE / "roles.json", mixed.DOMAINS).read_bytes())
    with np.load(checked(SOURCE / "roles.npz", cols["masks"]), allow_pickle=False) as archive:
        roles = archive["roles"]
    views = source["outputs"]["matched"]["views"]
    require(roles.dtype == bool and roles.shape == (32, 4492), "changed compact roles")
    unique = np.unique(roles, axis=0)
    return {a.tobytes(): b for a, b in zip(unique, views, strict=True)}


def validate_inputs(raw, rules, spec):
    roster = raw["molecule_id"].unique(maintain_order=True)
    require(
        tuple(raw.columns) == FIELDS
        and len(raw) == spec["scans"]
        and len(roster) == spec["owners"]
        and not roster.null_count()
        and queries.order_digest(roster) == spec["order_sha256"]
        and np.array_equal(roster.to_numpy(), rules["queries"]),
        "physical input drift",
    )
    allowed, group = rules["deployment"], rules["group"]
    require(
        allowed.dtype == bool
        and allowed.ndim == 2
        and allowed.shape[1] == len(rules["owners"])
        and allowed.any(1).all()
        and group.shape == (len(roster),)
        and group.dtype == np.int64
        and np.array_equal(np.unique(group), np.arange(len(allowed)))
        and len(np.unique(allowed, axis=0)) == len(allowed)
        and rules["matched"].dtype == bool
        and np.array_equal(rules["matched"], allowed[group]),
        "invalid deployment",
    )
    return roster


def inputs():
    from scripts.discovery import system_donors as donors

    spec = json.loads(checked(queries.ROOT / "release.json", QUERIES).read_bytes())
    require(
        (spec["owners"], spec["scans"], spec["allow_promotion"]) == (845, 2053, False),
        "wrong measurement release",
    )
    raw = pl.read_parquet(
        checked(queries.ROOT / queries.QUERY, spec["outputs"][queries.QUERY]["sha256"]), columns=list(FIELDS)
    )
    require(
        donors.RELEASE_SHA == DONORS
        and donors.QUERY_SHA == QUERIES
        and donors.OWNER_SHA == OWNER_SHA
        and donors.SCAN_SHA == SCAN_SHA,
        "changed donor controller",
    )
    rules = donors.load()
    roster = validate_inputs(raw, rules, spec)
    require(len(rules["owners"]) == 4492, "incorrect compact bank")
    return raw, roster, rules, spec


def project(batch, keep, refs, spectra, expected):
    """Delete all owner-specific incidences before scoring site novelty."""
    table = subset(*refs, keep).drop("skeleton")
    require(table["mass"].is_sorted(), "unsorted projected masses")
    table.write_ipc(batch / "parts.arrow")
    project_signal(*spectra, keep, batch / "measured.npz")
    view = dict(
        fit=int(keep.sum()),
        parts=len(table),
        dictionary=sha(batch / "parts.arrow"),
        signal=sha(batch / "measured.npz"),
    )
    if expected is not None:
        require(all(expected[k] == x for k, x in view.items()), "historical projection drift")
    return dict(**view, matched=expected is not None, mask=hashlib.sha256(keep.tobytes()).hexdigest())


def ballot(ids, response):
    """Consume the mixed stream only. Keep blank slots and unsupported owners."""
    require(
        response["molecule_id"].equals(ids)
        and response["smiles"].dtype == pl.List(pl.String)
        and not response["smiles"].null_count()
        and response["routes"].dtype == pl.Int64
        and not response["routes"].null_count()
        and (response["routes"] >= response["smiles"].list.len().cast(pl.Int64)).all(),
        "invalid mixed response",
    )
    slots = [pad(row) for row in response["smiles"].to_list()]
    return ids.to_frame().with_columns(pl.Series("smiles", slots, dtype=pl.List(pl.String)))


def issue(root, raw, roster, rules):
    old = matched_views()
    refs = mixed.expanded()
    measures = json.loads(checked(mixed.DEST / mixed.SIGNAL[1], SIGNAL_SHA).read_bytes())
    require(
        measures["builder"] == sha(Path(__file__).parents[1].joinpath("far/far_proposer.py"))
        and measures["owners"] == OWNER_SHA
        and measures["scans"] == SCAN_SHA,
        "different measured bank",
    )
    spectra = signal()
    require(np.array_equal(np.unique(spectra[1]), np.arange(len(rules["owners"]))), "missing measured owner")
    parts, views = [], []
    with mixed.isolate(root) as proc:
        batch = root / "batch"
        for g, keep in enumerate(rules["deployment"]):
            ids = roster.filter(pl.Series(rules["group"] == g))
            view = project(batch, keep, refs, spectra, old.get(keep.tobytes()))
            require(view["matched"] == (rules["historical"][g] >= 0), "historical deployment mismatch")
            scan = raw.filter(pl.col("molecule_id").is_in(ids.implode()))
            scan.write_ipc(batch / "test.arrow")
            proc.stdin.write("issue\n")
            proc.stdin.flush()
            require(proc.stdout.readline().strip() == "done", "isolated worker failed")
            result = pl.read_ipc(batch / "offers.arrow", memory_map=False)
            parts.append(ballot(ids, result))
            view.update(
                group=g,
                queries=len(ids),
                scans=len(scan),
                routes=int(result["routes"].sum()),
                input=sha(batch / "test.arrow"),
                output=sha(batch / "offers.arrow"),
            )
            views.append(view)
            for path in batch.iterdir():
                path.unlink()
    frame = roster.to_frame().join(
        pl.concat(parts), on="molecule_id", how="inner", validate="1:1", maintain_order="left"
    )
    require(
        frame["molecule_id"].equals(roster)
        and frame["smiles"].list.len().eq(LIMIT).all()
        and sum(row["scans"] for row in views) == len(raw),
        "incomplete projection",
    )
    return frame, views


def run():
    require(not ROOT.exists(), "already published")
    with usage.Scope() as scope, tempfile.TemporaryDirectory(dir=ROOT.parent, prefix=".mixed-") as tmp:
        raw, roster, rules, spec = inputs()
        frame, views = issue(Path(tmp).resolve() / "isolated", raw, roster, rules)
        out = Path(tmp) / "ready"
        out.mkdir()
        dest = out / "mixed.parquet"
        frame.write_parquet(dest)
        require(frame.equals(pl.read_parquet(dest)), "changed serialization")
        counts = frame["smiles"].list.drop_nulls().list.len().to_numpy()
        sources = (
            "cross_source_mixed_run",
            "cross_source_mixed",
            "cross_source_search",
            "far_proposer",
            "far_proposer_grammar",
            "far_proposer_contacts",
            "far_proposer_stress",
            "parent_rank_run",
            "assembly_union",
            "system_donors",
            "system_queries",
            "system_mixed",
        )
        report = dict(
            allow_promotion=False,
            queries=QUERIES,
            donors=DONORS,
            order_sha256=spec["order_sha256"],
            raw=spec["outputs"][queries.QUERY]["sha256"],
            original=ORIGINAL,
            expanded=mixed.SIDES,
            grammar=mixed.LOCK,
            sites=mixed.SITE_PROOF,
            measured=SIGNAL_SHA,
            views=views,
            counts=dict(
                owners=len(frame),
                routes=sum(view["routes"] for view in views),
                occupied=int(counts.sum()),
                empty=int((counts == 0).sum()),
                full=int((counts == LIMIT).sum()),
            ),
            outputs={dest.name: receipt.file_digest(dest)},
            code={k: sha(sibling(k + ".py")) for k in sources},
            usage=scope.report(),
            process=usage.process(),
        )
        receipt.write(out / "release.json", report)
        out.rename(ROOT)
    print(sha(ROOT / "release.json"), report["outputs"], report["counts"], report["process"], report["usage"])


if __name__ == "__main__":
    run()
