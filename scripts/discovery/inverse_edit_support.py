"""Compile the complete answer-free 40452 parent nomination axes for inverse transport."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.inverse import local_parent
from scripts.discovery import deployment_inverse_stream as stream
from scripts.discovery import (
    fit_routes,
    fit_structure,
    novel_full_sources,
    novel_full_supervision,
    observed_bank_release,
    observed_search,
)
from scripts.discovery import inverse_view_support as shared
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_inverse_edit_transport_20261212")
STAGE = ROOT / "stage"
FIT = "663d21efae0d06751a1f62ccc42fa5ad76a365e9cb4dd5277105d10b4039e4f6"
OFFERS = "65d2040f628db9bc67b3ebab7a4481d854f0e5c6f4241d57fd09a5cc0b0cc74c"
D = len(local_parent.SHIFT)
SCOPE = dict(role="fit", allow_evaluation=False, allow_promotion=False, roles=["fit"])


def binding():
    return dict(
        schema="casmi.inverse.edit-support.v1",
        producer=data.digest(__file__),
        offers=OFFERS,
        model=FIT,
        shift=data.sha(local_parent.SHIFT),
        bank=observed_bank_release.SHA,
        inputs={
            m.__name__: data.digest(m.__file__)
            for m in (novel_full_sources, fit_structure, fit_routes, shared, stream, local_parent)
        },
        **SCOPE,
    )


def index(rows, grid, owners, routing):
    """Assign every original occurrence to an owner, legal displacement and physical donor."""
    who = rows["who"]
    require(
        len(who)
        and len(np.unique(who)) == len(who)
        and np.all((who >= 0) & (who < len(owners)))
        and np.array_equal(owners[who], rows["identities"]),
        "unsupported FIT owners",
    )
    words = np.full(len(owners), -1, np.int32)
    order = np.sort(who)
    words[order] = np.arange(len(who))
    owner = words[rows["owner"]]
    group = rows["group"]
    shift = rows["shift"].astype(np.int32)
    sid = rows["sid"]
    require(
        np.all(owner >= 0)
        and np.all((group >= 0) & (group < len(grid.reps)))
        and np.all((shift >= 0) & (shift < D))
        and np.isfinite(rows["native"]).all()
        and np.array_equal(grid.formula[group] + local_parent.DELTA[shift], rows["formula"][rows["target"]])
        and np.array_equal(np.unique(owner), np.arange(len(who))),
        "misaligned parent, donor or shift",
    )
    offset = sid - grid.off[group]
    require(
        np.all((offset >= 0) & (offset < grid.reps[group]))
        and not np.isin(sid, observed_search.exclusions("fit")).any(),
        "nonrepresentative parent",
    )
    base = np.cumsum(grid.reps, dtype=np.int64) - grid.reps
    logical, draw = np.unique((base[group] + offset).astype(np.int32), return_inverse=True)
    keys, query = np.unique(owner * D + shift, return_inverse=True)
    routed = routing[order]
    require(
        np.all((routed == 0) | (routed == 1))
        and np.array_equal(keys[query] // D, owner)
        and np.array_equal(keys[query] % D, shift)
        and np.array_equal(logical[draw], base[group] + offset),
        "uncertified address",
    )
    return dict(
        first=order.astype(np.int32),
        route=routed.astype(np.uint8),
        owner=owner,
        keys=keys,
        query=query.astype(np.int32),
        draw=draw.astype(np.int32),
        logical=logical,
        native=rows["native"],
    )


def prepare():
    require(
        novel_full_supervision.PIN == OFFERS
        and D == 102
        and data.digest(fit_structure.ROOT / "fit.json") == FIT,
        "changed FIT evidence",
    )
    doc = json.loads((fit_structure.ROOT / "fit.json").read_bytes())
    plan = fit_structure._plan()
    owners, routing = fit_structure._axes(plan)
    require(
        doc["contract"] == fit_structure._contract(plan) and np.array_equal(owners, fit_routes.owners()),
        "wrong OOF assignment",
    )
    _, rows = novel_full_sources.load(OFFERS, role="fit")
    x = index(rows, observed_search.catalogue(), owners, routing)
    table = stream.source()
    windows = stream.windows(table, x["logical"])
    occurrence = np.bincount(x["query"])
    distinct = np.diff(np.r_[0, np.searchsorted(x["keys"], np.arange(1, len(x["first"]) + 1) * D)])
    route = x["route"][x["owner"]]
    require(len(x["first"]) == 3329 and len(x["query"]) == 2051173, "unregistered FIT menu")
    info = dict(
        queries=len(x["first"]),
        requests=len(x["keys"]),
        min_per_owner=int(distinct.min()),
        max_per_owner=int(distinct.max()),
        max_offers_per_view=int(occurrence.max()),
        draws=len(x["draw"]),
        logical=len(x["logical"]),
        routed=int(sum(len(np.unique(x["draw"][route == i])) for i in range(2))),
        blocks=len(windows),
        compressed=sum(int(table.off[i + 1] - table.off[i]) for i, _, _ in windows),
        roles=np.bincount(x["route"]).tolist(),
    )
    return x, info


def run(stage):
    start = perf_counter()
    with usage.Scope() as scope:
        x, info = prepare()
        print("Axes", info, flush=True)
        if stage:
            ROOT.mkdir(exist_ok=True)
            require(not STAGE.exists(), "existing stage")
            with TemporaryDirectory(dir=ROOT) as tmp:
                folder = Path(tmp)
                np.savez(folder / "index.npz", **x)
                read = shared.gather(x["logical"], folder / "rows.npy")
                require(
                    info["logical"] == read["drawings"]
                    and info["blocks"] == read["blocks"]
                    and info["compressed"] == read["compressed"],
                    "different physical support",
                )
                files = {}
                for p in folder.iterdir():
                    p.chmod(0o444)
                    files[p.name] = data.digest(p)
                record = dict(
                    binding=binding(),
                    axes=info,
                    files=files,
                    read=read,
                    columns={k: data.sha(v) for k, v in x.items()},
                    seconds=perf_counter() - start,
                )
                folder.rename(STAGE)
    print(usage.process(), scope.report())
    if stage:
        record.update(process=usage.process(), scope=scope.report())
        print(shared.save(record, ROOT / "support.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", action="store_true")
    run(parser.parse_args().stage)
