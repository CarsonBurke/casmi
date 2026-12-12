"""Issue measured-pair, attachment-rooted localized transfer channels."""

from __future__ import annotations

import argparse
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.inverse import analog_memory_local as model
from scripts.discovery import (
    analog_memory as global_memory,
)
from scripts.discovery import (
    analog_memory_donors,
    analog_memory_issue,
    ion_bridge,
    ion_bridge_release,
    rel_ions,
    rel_issue,
    rel_site_inputs,
    rel_sites_release,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

DONORS = "62fc63591ff7288d8920f101edc5f0787b9732bfc9214be248234567c8d65051"
ROOT = analog_memory_issue.ROOT / "local"


def header(role):
    return dict(
        **global_memory.columns(role),
        schema="casmi.discovery.analog-local.v1",
        donors=DONORS,
        ions=getattr(rel_ions, role.upper()),
        bridges=getattr(ion_bridge_release, role.upper()),
        sites=getattr(rel_sites_release, role.upper()),
        names=list(model.NAMES),
        controls=list(model.CONTROLS),
        sources={
            m.__name__: data.digest(m.__file__)
            for m in (
                global_memory,
                analog_memory_donors,
                analog_memory_issue,
                ion_bridge,
                rel_ions,
                rel_issue,
                rel_site_inputs,
                model,
                global_memory.model,
            )
        },
        producer=data.digest(__file__),
    )


def load(role, *, controls=False):
    from scripts.discovery import analog_memory_local_release

    spec = header(role)
    pin = getattr(analog_memory_local_release, role.upper())
    return global_memory.read_release(ROOT / role, spec, pin, controls=controls)


def run(role, profile, scope):
    start = perf_counter()
    spec = header(role)
    graph = ion_bridge.load(role)
    sites = rel_site_inputs.load(role)
    menu = getattr(rel_issue, "load_" + role)()
    archive = analog_memory_donors.load(DONORS)
    if role == "fit":
        refs = graph.values
        owners = menu.owners
    else:
        library = rel_ions.load_fit()
        owners, refs = library.owners, library.values
    neighbors = analog_memory_issue.load(role, spec["neighbors"])
    require(
        np.array_equal(archive.owners, owners)
        and menu.sha256 == sites.menu == graph.menu == spec["menu"]
        and np.array_equal(sites.index, graph.index)
        and graph.sha256 == spec["bridges"]
        and sites.sha256 == spec["sites"],
        "different donor or menu support",
    )
    ids = np.arange(len(menu.sid))
    if profile:
        ids = np.linspace(0, len(menu.sid) - 1, 1024).round().astype(np.int64)
    begin = perf_counter()
    values = model.measure(ids, graph, sites.unique, archive, refs, neighbors)
    elapsed = perf_counter() - begin
    stats = dict(role=role, load_s=begin - start, compute_s=elapsed, owners=len(ids))
    if profile:
        repeat = perf_counter()
        warm = model.measure(ids, graph, sites.unique, archive, refs, neighbors)
        stats.update(warm_s=perf_counter() - repeat)
        require(np.array_equal(values, warm), "nondeterministic assignment")
    require(
        np.isfinite(values).all()
        and values.min() >= 0
        and values.max() <= 1.00001
        and not values[~menu.valid[ids]].any()
        and (values[:, :, 0] <= values[:, :, 9] + 1e-6).all()
        and (values[:, :, 1] <= values[:, :, 0] + 1e-6).all()
        and (values[:, :, 4] <= values[:, :, 1] + 1e-6).all()
        and (values[:, :, 6] <= values[:, :, 4] + 1e-6).all(),
        "invalid containment, double allocation or padding",
    )
    stats.update(
        nonzero=np.count_nonzero(values, axis=(0, 1)).tolist(),
        any_slot=np.count_nonzero(values.max(1), axis=0).tolist(),
        means=values.mean(axis=(0, 1), dtype=np.float64).tolist(),
    )
    print("Rooted transfer", stats, flush=True)
    if not profile:
        require(header(role) == spec, "changed transfer contract")
        global_memory.publish(ROOT / role, spec, menu, values, stats, scope)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("fit", "receiver"))
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    with usage.Scope() as scope:
        run(args.role, args.profile, scope)
    print(usage.process(), scope.report())
