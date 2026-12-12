"""Issue 40125 W proposals from measured owners, separating CUDA from CPU chemistry."""

from __future__ import annotations

import argparse
import json
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import analog_parent as writer
from scripts.discovery import analog_parent_audit as audit
from scripts.discovery import analog_parent_proof as proof
from scripts.discovery import analog_parent_routes as routes
from scripts.discovery import observed_issue_release, observed_search, observed_writer_release
from scripts.discovery.observed_bundle import require

ROOT = audit.ROOT.with_name("discovery_live_donors_20261212")
ROLES = {"diagnostic": audit.ROLES, "visible": ("test",)}
ROUTE = "33f051b256543a40c4d8b4d77a21fa7f9f87cd189512f8cea1feeb258c8df185"


def save(path, **values):
    with path.open("xb") as f:
        np.savez(f, **values)
    return audit.sha(path)


def load(path, pin):
    require(audit.sha(path) == pin, "changed input " + str(path))
    with np.load(path, allow_pickle=False) as d:
        return dict(d)


def prior(path, pin):
    require(pin and audit.sha(path) == pin, "changed upstream receipt")
    return json.loads(path.read_bytes())


def prepare(root, roles, pin):
    require(roles == ("test",), "exposed routes already available")
    asset = proof.reader(routes.PARENT)
    projection = observed_search.load("test", observed_issue_release.PINS["test"][0])
    plan = writer.law.routes(asset.sid, observed_search.catalogue(proof.BUNDLE), projection)
    digest = save(root / "plan.npz", **{k: getattr(plan, k) for k in plan.__dataclass_fields__})
    return dict(plan=digest, owners=routes.digest(projection.ids), prices=int(plan.width.sum()))


def price(root, roles, pin):
    import torch

    from scripts.discovery import observed_writer_query as queries

    asset = proof.reader(routes.PARENT)
    if roles == audit.ROLES:
        reports = prior(audit.ROOT / "routes.json", ROUTE)["reports"]
        owners = [reports[r]["owners"] for r in roles]
        plans = [routes.archived(r) for r in roles]
    else:
        source = prior(root / "prepare.json", pin)
        owners = [source["owners"]]
        plans = [writer.law.Routes(**load(root / "plan.npz", source["plan"]))]
    with queries.reader(roles) as reader:
        require(owners == [reader.proof["reports"][r]["owners"] for r in roles], "different query order")
        values, parent = writer.parent_values(asset, plans, reader, grant())
        if roles == audit.ROLES:
            report = proof.record("bits", proof.PROJECTION)
            require(parent["sid"] == report["sids"] and parent["parents"] == report["rows"], "changed parent set")
        rows = writer.select(plans, asset, values)
        digest = save(root / "rows.npz", **rows)
        return dict(rows=digest, owners=owners, parent=parent, reserved=torch.cuda.max_memory_reserved() / 2**30)


def geometry(root, roles, pin):
    from scripts.discovery import observed_writer_control as control
    from scripts.discovery import observed_writer_inventory as inventory

    source = prior(root / "price.json", pin)
    require(tuple(source["roles"]) == roles, "different acquisition authority")
    rows = load(root / "rows.npz", source["rows"])
    asset = proof.reader(routes.PARENT)
    grid = observed_search.catalogue(proof.BUNDLE)
    products, graph = writer.expand(rows, grid, writer._native_blocks(asset, rows), grant())
    print("geometry", graph, flush=True)
    table = inventory.Table.read(
        control.ASSET, control.PIN, grid, inventory.exclusions([]), asset.graph, asset.graph_pin
    )
    tables = [
        inventory.Table(table.tags, grid, observed_search.exclusions(role), asset.graph, asset.graph_pin)
        for role in roles
    ]
    query = prior(observed_writer_root() / root.name / "query.json", observed_writer_release.PINS[roles])
    counts = [query["reports"][r]["n"] for r in roles]
    require([query["reports"][r]["owners"] for r in roles] == source["owners"], "unverified owners")
    data, ledger = writer.private(rows, products, tables, counts)
    print("ledger", ledger, flush=True)
    del rows, products, table, tables
    digest = save(root / "data.npz", **data)
    bits = root / "bits.u8"
    with bits.open("xb") as stream:
        for batch in writer.features(data, grant()):
            batch.tofile(stream)
        require(stream.tell() == len(data["digest"]) * 1152, "missing private features")
    return dict(
        data=digest, owners=source["owners"], counts=counts, graph=graph, ledger=ledger,
        bits=audit.sha(bits), inventory=control.PIN,
    )


def observed_writer_root():
    return ROOT.with_name("discovery_observed_writer_20261212")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("authority", choices=ROLES)
    parser.add_argument("step", choices=("prepare", "price", "geometry"))
    parser.add_argument("--pin")
    args = parser.parse_args()
    roles = ROLES[args.authority]
    root = ROOT / args.authority
    root.mkdir(exist_ok=True, parents=True)
    start = perf_counter()
    with usage.Scope() as scope:
        doc = globals()[args.step](root, roles, args.pin)
    doc.update(
        binding=observed_writer_release.PINS[roles], roles=roles, source=routes.PARENT,
        operators={m.__name__: audit.sha(m.__file__) for m in (writer, writer.graphs, writer.law)},
        upstream=args.pin, elapsed=perf_counter()-start, code=audit.sha(__file__),
        usage=usage.process(), scope=scope.report(),
    )
    print(doc, flush=True)
    audit.stamp(root / (args.step + ".json"), doc)


if __name__ == "__main__":
    main()
