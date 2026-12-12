"""Issue paired bridge densities on signed receiver sites and physical generated drawings."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from casmi import cache, usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.inverse import completion_rewire as calc
from casmi.structure.pickled import ATOMIC_NUMBERS
from scripts.discovery import counterjoin_pairs, rel_issue, rel_site_inputs, rel_sites_release
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import rel_completion_density as donor
from scripts.discovery.frontier_real import require

ROOT = Path("data/tmp/discovery_rel_rewire_20261212")
SPLICE = "5490b5ca05a3920ad74c4390be9d7b1a12ba52eeb0848dfc9640ec935c8d43e2"


def binding():
    return dict(
        anchor=donor.binding(),
        splice=SPLICE,
        sites=rel_sites_release.RECEIVER,
        method=grammar.digest(calc.__file__),
        issuer=grammar.digest(__file__),
        fields=list(calc.COLUMNS),
        allow_promotion=False,
        oracle_inventory=True,
    )


def restore(menu, inputs, rows, values, tables):
    """Reopen full arrays only for a graph with a truncated bit flagged in the site input."""
    bad = np.flatnonzero(values[:, 2] == -2)
    if len(bad):
        sid = np.full(len(inputs.unique), -1, np.int32)
        sid[inputs.index] = menu.sid
        require(np.array_equal(sid[inputs.index], menu.sid), "wrong site order")
        columns = grammar.model.store_columns()
        for i in bad:
            physical = sid[rows[i]]
            require(physical >= 0 and not columns["status"][physical], "unknown physical graph")
            atoms, edges, features = grammar.graph_arrays(columns, physical)
            z = np.asarray(ATOMIC_NUMBERS)[atoms[:, 0]]
            labels = z | ((atoms[:, 3].astype(np.int64) + 16) << 8) | (atoms[:, 2].astype(np.int64) << 13)
            values[i].fill(0)
            calc.summarize(labels, edges.astype(np.int64), features[:, 0].astype(np.int64), tables, values[i])
        cache.release_random()
    return len(bad)


def project(values, selector, kernel, tables):
    def tile(lo):
        sl = slice(lo, lo + 8192)
        return kernel(values[sl if selector is None else selector[sl]], tables)

    n = len(values) if selector is None else len(selector)
    head = tile(0)
    with ThreadPoolExecutor(max_workers=grant()) as pool:
        out = np.concatenate([head, *pool.map(tile, range(8192, n, 8192))])
    require(np.isfinite(out).all() and len(out) == n, "missing sites")
    return out


def issue(profile):
    start = perf_counter()
    lex = counterjoin_pairs.load()
    tables = calc.fit(lex["key"], lex["length"], lex["cuts"])
    del lex
    fitted = perf_counter()
    menu = rel_issue.load_receiver()
    inputs = rel_site_inputs.load("receiver")
    require(inputs.menu == menu.sha256, "unaligned site input")
    rows = np.arange(len(inputs.unique))
    if profile:
        rows = np.linspace(1, len(inputs.unique) - 1, 32768, dtype=np.int64)
    ready = perf_counter()
    indexed = project(inputs.unique, rows if profile else None, calc.sites, tables)
    restore_count = restore(menu, inputs, rows, indexed, tables)
    disconnected = int(np.sum(indexed[:, 2] == -1))
    del menu, inputs
    before = perf_counter()
    (extras, _, original, _), prior = donor.load(SPLICE)
    needed, mapping, _ = donor.positions(extras, original)
    selection = np.linspace(0, len(original["exact"]) - 1, 32768, dtype=np.int64) if profile else None
    after = perf_counter()
    projected = project(original["exact"], selection, calc.scores, tables)
    if profile:
        require((projected[:, 2] > 0).all(), "bad bridge projection")
    else:
        fresh = project(extras["exact"], needed, calc.scores, tables)
        projected = np.concatenate((projected, fresh))
        orig = original["slots"]
        new = mapping[extras["novel_slots"]]
        conditional = donor.publication.materialize(extras["choices"][0], orig, new)
        for k, source in enumerate((orig, conditional)):
            require(np.allclose(projected[source, 0], prior[k][:, 0], rtol=0, atol=1e-6), "density parity")
    report = dict(
        binding=binding(),
        graph_rows=len(indexed),
        product_rows=len(projected),
        full_graph_restores=restore_count,
        disconnected=disconnected,
        no_bridge=int((indexed[:, 2] == 0).sum()) - int(not profile),
        contacts=[len(tables[0]), len(tables[1])],
        fit_s=fitted - start,
        auth_s=ready - fitted + after - before,
        sites_s=before - ready,
        products_s=perf_counter() - after,
    )
    if not profile:
        ROOT.mkdir()
        with (ROOT / "chemistry.npz").open("xb") as f:
            np.savez(
                f,
                indexed=indexed,
                generated=projected,
                mapping=mapping,
                **dict(zip(("base", "rich", "broad", "detail"), tables, strict=True)),
            )
        report["physical"] = grammar.digest(ROOT / "chemistry.npz")
    return report


def load(pin):
    """Return the signed drawing row table. Gather with rel_site_inputs.load('receiver').index."""
    doc = donor.publication.source.read_receipt(ROOT / "receipt.json", pin)
    require(doc["binding"] == binding(), "changed density")
    path = checked(ROOT / "chemistry.npz", doc["physical"])
    with np.load(path, allow_pickle=False) as f:
        values = dict(f)
    require(
        len(values["generated"]) == doc["product_rows"]
        and values["indexed"].shape == (doc["graph_rows"], len(calc.COLUMNS))
        and not values["indexed"][0].any(),
        "incorrect density rows",
    )
    return values


def receiver(pin):
    sites = rel_site_inputs.load("receiver")
    values = load(pin)["indexed"]
    require(len(values) == len(sites.unique), "wrong address axis")
    return values[sites.index]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("profile", "issue"))
    profile = parser.parse_args().mode == "profile"
    with usage.Scope() as scope:
        report = issue(profile)
    report.update(usage=usage.process(), scope=scope.report())
    print(report)
    if not profile:
        grammar.stamp(ROOT / "receipt.json", report)
