"""Issue measured parent and protected-site ballots from the isolated 739 worker."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.eval.transfer import checked
from scripts.discovery import attachment_apply_run as original
from scripts.discovery import parent_rank_run as parent
from scripts.discovery import system_measured_fit as fit
from scripts.discovery import system_queries
from scripts.discovery.assembly_union import LIMIT, pad
from scripts.discovery.attachment_apply_judge import ISSUED
from scripts.discovery.far_proposer_grammar import BASE, OWNER_SHA, SCAN_SHA, load_index, require, sha
from scripts.discovery.parent_rank import joint

ROOT = Path("data/tmp/discovery_system_measured_20261211")
QUERY_SHA = "527e90bf7f1462c9aab735eee377608f2a2b5bff9b8db4fa5d405f1666d14a8e"
BALLOTS = {"parent": "fit", "site": "site"}


def measurements():
    release = json.loads(checked(system_queries.ROOT / "release.json", QUERY_SHA).read_bytes())
    path = system_queries.ROOT / system_queries.QUERY
    require(receipt.file_digest(path) == release["outputs"][system_queries.QUERY], "changed scans")
    raw = pl.read_parquet(path)
    roster = raw["molecule_id"].unique(maintain_order=True)
    require(
        len(roster) == release["owners"] == 845
        and len(raw) == release["scans"] == 2053
        and roster.is_sorted()
        and system_queries.order_digest(roster) == release["order_sha256"],
        "query axis",
    )
    return raw, roster


def verify_roles(roles, roster, previous):
    masks, group = roles["deployment"], roles["group"]
    require(roles["queries"].tolist() == roster.to_list(), "query order")
    require(
        masks.dtype == previous.dtype == roles["matched"].dtype == bool
        and masks.ndim == previous.ndim == 2
        and masks.shape[1] == previous.shape[1]
        and masks.any(axis=1).all()
        and not masks.all(axis=1).any()
        and len(np.unique(masks, axis=0)) == len(masks),
        "unsafe deployment",
    )
    require(
        group.shape == (len(roster),)
        and group.dtype == np.int64
        and np.array_equal(np.unique(group), np.arange(len(masks)))
        and np.array_equal(masks[group], roles["matched"]),
        "query deployment",
    )
    lookup = {mask.tobytes(): i for i, mask in enumerate(previous)}
    historical = [lookup.get(mask.tobytes(), -1) for mask in masks]
    require(
        len(lookup) == len(previous)
        and roles["historical"].dtype == np.int64
        and np.array_equal(roles["historical"], historical),
        "projection mismatch",
    )


def archive():
    doc = json.loads(checked(original.DEST / "issue.json", ISSUED).read_bytes())
    require(
        doc["controller"] == sha(Path(original.__file__))
        and doc["worker"] == sha(original.WORKER)
        and doc["reader"] == sha(Path(original.reader.__file__))
        and doc["site"] == original.FIT_SHA
        and doc["parent"] == original.ISSUED,
        "changed historical worker",
    )
    groups = {item["index"]: item for item in doc["groups"]}
    require(set(groups) == set(range(32)) and len(doc["groups"]) == 32, "missing historical deployments")
    return groups


def project(folder, assets, keep, weights, historical):
    table, contacts, matrix, owners = assets
    parts = parent.subset(table, contacts, keep).drop("skeleton")
    require(len(parts) > 0, "empty projection")
    parts.write_ipc(folder / "parts.arrow")
    parent.project_signal(matrix, owners, keep, folder / "measured.npz")
    base, prior, full = weights
    np.save(folder / "weights.npy", base)
    np.savez(folder / "site.npz", prior=prior, full=full)
    proof = {n: sha(folder / n) for n in ("parts.arrow", "measured.npz", "weights.npy")}
    site = sha(folder / "site.npz")
    if historical is not None:
        require(proof == historical["fit"] and site == historical["site"], "changed original projection")
    return dict(parts=len(parts), donors=int(keep.sum()), fit=proof, site=site)


def stream(tmp, raw, roster, roles, stage):
    old = archive()
    masks, base, prior, full = original.coefficients()
    require(masks.shape == (33, 4492) and masks[-1].all(), "missing control")
    verify_roles(roles, roster, masks[:-1])
    table = load_index(BASE, parent.INDEX_SHA)
    contacts = parent.partner()
    new, stats = fit.fit_new(table, contacts, roles, masks[:-1])
    if new:
        np.savez(
            stage / "models.npz",
            **{
                f"{key}_{g}": array
                for g, weights in new.items()
                for key, array in zip(("parent", "prior", "full"), weights, strict=True)
            },
        )
    print("fit", stats, usage.process(), flush=True)
    assets = (table, contacts, *parent.signal())
    folder = tmp / "worker"
    results, logs = [], []
    with original.worker(folder) as proc:
        for g, keep in enumerate(roles["deployment"]):
            ix = int(roles["historical"][g])
            weights = new[g] if ix == -1 else (base[ix], prior[ix], full[ix])
            log = project(folder, assets, keep, weights, None if ix == -1 else old[ix])
            ids = roster.filter(pl.Series(roles["group"] == g))
            path = folder / "test.arrow"
            raw.filter(pl.col("molecule_id").is_in(ids.implode())).write_ipc(path)
            log.update(group=g, index=ix, queries=len(ids), input=sha(path))
            proc.stdin.write("issue\n")
            proc.stdin.flush()
            reply = proc.stdout.readline().split()
            require(len(reply) == 3 and reply[0] == "done", "no worker receipt")
            response = folder / "response.arrow"
            frame = pl.read_ipc(response, memory_map=False)
            require(frame["molecule_id"].equals(ids), "wrong query set")
            log.update(response=sha(response), cpu=float(reply[1]), rss=float(reply[2]))
            logs.append(log)
            results.append(frame)
            print("issued", g, ix, len(ids), reply, flush=True)
            for item in folder.iterdir():
                item.unlink()
    return pl.concat(results).sort("molecule_id"), logs, stats


def listings(frame, roster):
    require(frame["molecule_id"].equals(roster) and roster.n_unique() == len(roster), "query coverage")
    out = {}
    for key, prefix in BALLOTS.items():
        lists = []
        for bridge, ring, reported in frame.select(
            prefix + "_bridge", "fit_ring", prefix + "_joint"
        ).iter_rows():
            require(
                all(isinstance(row, list) and len(row) <= LIMIT for row in (bridge, ring, reported))
                and joint(bridge, ring) == reported,
                "changed joint ballot",
            )
            lists.append(pad(reported))
        out[key] = pl.DataFrame({"molecule_id": roster, "smiles": pl.Series(lists, dtype=pl.List(pl.String))})
    return out


def publish(stage, frame, roster):
    ballots = listings(frame, roster)
    outputs, summary = {}, {}
    for key, rows in ballots.items():
        path = stage / (key + ".parquet")
        rows.write_parquet(path)
        require(pl.read_parquet(path).equals(rows), "changed listing")
        outputs[path.name] = receipt.file_digest(path)
        lengths = rows["smiles"].list.drop_nulls().list.len()
        summary[key] = dict(
            nonempty=int((lengths > 0).sum()), full=int((lengths == LIMIT).sum()), slots=int(lengths.sum())
        )
    summary["changed"] = int((ballots["parent"]["smiles"] != ballots["site"]["smiles"]).sum())
    routes = frame.select("molecule_id", "fit_bridge", "fit_ring", "site_bridge", *original.issuer.COUNTS)
    routes.write_parquet(stage / "routes.parquet")
    summary["counts"] = routes.select(original.issuer.COUNTS).sum().row(0, named=True)
    return outputs, summary


def main():
    from scripts.discovery import system_donors

    require(not ROOT.exists(), "already frozen")
    with usage.Scope() as scope, tempfile.TemporaryDirectory(dir=ROOT.parent, prefix=".measured-") as name:
        tmp = Path(name).resolve()
        stage = tmp / "stage"
        stage.mkdir()
        raw, roster = measurements()
        checked(system_donors.ROOT / "release.json", system_donors.RELEASE_SHA)
        roles = system_donors.load()
        frame, logs, stats = stream(tmp, raw, roster, roles, stage)
        outputs, summary = publish(stage, frame, roster)
        doc = dict(
            query=QUERY_SHA,
            masks=system_donors.RELEASE_SHA,
            order_sha256=system_queries.order_digest(roster),
            owners=len(roster),
            scans=len(raw),
            allow_promotion=False,
            outputs=outputs,
            routes=receipt.file_digest(stage / "routes.parquet"),
            summary=summary,
            historical=ISSUED,
            source_owners=OWNER_SHA,
            source_scans=SCAN_SHA,
            controller=sha(Path(__file__)),
            trainer=sha(Path(fit.__file__)),
            worker=sha(original.WORKER),
            groups=logs,
            fresh=stats,
            process=usage.process(),
            usage=scope.report(),
        )
        if stats:
            doc["models"] = receipt.file_digest(stage / "models.npz")
        receipt.write(stage / "release.json", doc)
        stage.rename(ROOT)
    print(sha(ROOT / "release.json"), summary, doc["usage"])


if __name__ == "__main__":
    main()
