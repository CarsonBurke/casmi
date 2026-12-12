"""Enumerate literal measured-parent edits and price their locations before answer access."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import cache, usage
from casmi.inverse import (
    analog_memory_local,
)
from casmi.inverse import (
    analog_memory_placement as model,
)
from casmi.inverse import (
    analog_memory_sites as sites,
)
from casmi.inverse import (
    local_transduction as edits,
)
from casmi.structure import certify
from casmi.structure.graph import graph_cache
from scripts.discovery import (
    analog_memory,
    analog_memory_donors,
    analog_memory_issue,
    analog_memory_sites,
    inverse_writer,
    rel_ions,
    rel_issue,
    rel_issue_release,
)
from scripts.discovery import (
    analog_memory_local as measured,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery import (
    rel_completion_raw_edits as graph,
)
from scripts.discovery.refit_model_data import require

ROOT = analog_memory_sites.ROOT.parent / "placement"


def binding(profile):
    return dict(
        schema="casmi.discovery.analog-placement.v1",
        donors=measured.DONORS,
        paired=analog_memory.NEIGHBORS["receiver"],
        menu=rel_issue_release.RECEIVER,
        library=rel_ions.FIT,
        measurements=rel_ions.RECEIVER,
        columns=list(model.NAMES),
        graph=graph_cache().root.name,
        prefix=profile,
        promotion=False,
        producer=data.digest(__file__),
        source={
            m.__name__: data.digest(m.__file__)
            for m in (
                analog_memory_donors,
                analog_memory_issue,
                analog_memory_local,
                sites,
                model,
                graph,
                inverse_writer,
                edits,
                certify,
                rel_ions,
                rel_issue,
            )
        },
    )


def prefix(profile):
    if not profile:
        return {}
    blob = load("prefix", profile, None)
    table = {}
    for i, (d, k) in enumerate(blob["parents"]):
        a, b = blob["starts"][i : i + 2]
        table[(d, k)] = (blob["allowed"][a:b], blob["identity"][a:b])
    require(len(table) == len(blob["parents"]), "duplicate prefix")
    return table


def draw(parents, rules, archive, profile):
    store = graph_cache().columns()
    by_rule = [np.flatnonzero(rules == r) for r in range(rules.max() + 1)]
    table = prefix(profile)
    choices = [None] * len(parents)
    addresses = choices.copy()
    sids = archive.rows[parents[:, 0]]
    refused = 0
    start = perf_counter()
    counter = 0
    previous = -1
    for j in np.argsort(sids):
        d, k = parents[j]
        if (d, k) in table:
            choices[j], addresses[j] = table.pop((d, k))
            continue
        sid = sids[j]
        if sid != previous:
            require(0 <= sid < len(store["status"]) and not store["status"][sid], "bad physical parent")
            raw = graph.inputs(inverse_writer.graph_arrays(store, sid))
            require(len(raw[0]) == archive.whole[d, 5], "wrong topology")
            previous = sid
        cert, identity, moves = edits.products(*raw, by_rule[k])
        active = cert[:, -1] > 0
        require(np.all((identity != 0) == active), "refused product leaked a key")
        refused += int((~active).sum())
        choices[j] = moves[active]
        addresses[j] = identity[active]
        counter += 1
        if counter % 512 == 0:
            cache.release_random()
        if counter == 1:
            first = perf_counter() - start
            print("First graph", first, flush=True)
    require(not table and counter > 0, "unmatched prefix or no draws")
    cache.release_random()
    return dict(
        parents=parents,
        starts=np.r_[0, np.cumsum([len(entry) for entry in choices])],
        allowed=np.concatenate(choices).astype(np.int32),
        identity=np.concatenate(addresses),
    ), dict(
        refused_new=refused,
        new=counter,
        reused=len(parents) - counter,
        draw_s=perf_counter() - start,
        first_s=first,
    )


def repeat(starts, group):
    counts = np.diff(starts)[group]
    off = np.r_[0, counts.cumsum()]
    slots = np.arange(off[-1]) + np.repeat(starts[group] - off[:-1], counts)
    return off, slots


def project(sample, profile):
    start = perf_counter()
    menu = rel_issue.load_receiver()
    bank = menu.bits.bank
    x = rel_ions.load_receiver()
    library = rel_ions.load_fit()
    archive = analog_memory_donors.load(measured.DONORS)
    aligned = analog_memory_issue.load("receiver", analog_memory.NEIGHBORS["receiver"])
    require(
        np.array_equal(x.owners, menu.owners)
        and np.array_equal(library.owners, archive.owners)
        and len(menu.owners) == 18038
        and not np.isin(archive.owners, x.owners).any(),
        "aligned role disagreement",
    )
    ids = np.linspace(0, len(x) - 1, 1024).round().astype(np.int64) if sample else np.arange(len(x))
    formula = bank.formula[bank.group]
    owner, column, parents, index, rules = model.groups(formula, aligned, archive, ids)
    stats = dict(
        open_s=perf_counter() - start,
        owners=len(ids),
        carriers=len(parents),
        pairs=len(owner),
        candidates=len(np.unique(owner)),
    )
    print("Scope", stats, flush=True)
    products, bench = draw(parents, rules, archive, profile)
    stats.update(bench)
    off, slots = repeat(products["starts"], index)
    moves = products["allowed"][slots]
    donor = analog_memory_local.Graphs(
        archive.sites,
        archive.whole,
        archive.cut_off,
        archive.cuts,
        archive.mask,
        archive.peak_off,
        archive.hits,
    )
    args = (x.values, library.values, donor, aligned.rows, aligned.assignments, owner, column, off, moves)
    begin = perf_counter()
    scores, counts = model.evaluate(*args)
    stats["price_s"] = perf_counter() - begin
    if sample:
        begin = perf_counter()
        other = model.evaluate(*args)
        stats["warm_s"] = perf_counter() - begin
        require(np.array_equal(scores, other[0]) and np.array_equal(counts, other[1]), "unstable projection")
        ref = sites.locate(
            x.values[ids],
            library.values,
            archive,
            aligned._replace(rows=aligned.rows[ids], assignments=aligned.assignments[ids]),
        )
        qi = np.searchsorted(ids, owner)
        require(
            np.allclose(ref.support[qi, column], counts[:, :2].sum(1), rtol=0, atol=1e-6),
            "site support changed",
        )
        row = np.repeat(np.arange(len(owner)), np.diff(off))
        u = moves[:, 1]
        v = np.where(
            np.isin(edits.RULES[moves[:, 0], 0], [edits.ADD, edits.DROP, edits.CONTRACT, edits.REPLACE]),
            u,
            moves[:, 2],
        )
        vals = ref.site[qi, column]
        approx = 0.5 * (vals[row, u] + vals[row, v])
        require(np.allclose(approx, scores[:, 0], rtol=0, atol=1e-6), "site price changed")
    require(
        np.isfinite(scores).all()
        and (scores[:, :4] >= -1e-12).all()
        and (scores[:, 4] <= 1e-12).all()
        and (scores[:, 3] <= scores[:, 0] + 1e-12).all()
        and np.allclose(
            scores[:, 0] + scores[:, 2], np.repeat(counts[:, :2].sum(1), np.diff(off)), atol=1e-12
        ),
        "bad site weighting",
    )
    stats.update(
        generated=len(products["identity"]),
        offers=len(slots),
        max_per_parent=int(np.diff(off).max()),
        proposed=len(np.unique(owner[np.diff(off) > 0])),
        nontrivial=len(np.unique(owner[np.diff(off) > 1])),
        direct=int(np.count_nonzero(counts[:, 0])),
        shifted=int(np.count_nonzero(counts[:, 1])),
        both=int(np.count_nonzero(np.min(counts[:, :2], 1))),
    )
    print("Projection", stats, flush=True)
    return products if sample else {
        **products,
        "owner": owner,
        "column": column,
        "index": index,
        "scores": scores,
        "counts": counts,
    }, stats


def issue(sample, profile, scope):
    kind = "prefix" if sample else "proposals"
    spec = binding(profile)
    require(sample == (profile is None) and not (ROOT / kind).exists(), "unexpected issue mode")
    output, stats = project(sample, profile)
    ROOT.mkdir(parents=True, exist_ok=True)
    require(binding(profile) == spec, "changed source")
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "release"
        stage.mkdir()
        np.savez(stage / "axis.npz", **output)
        doc = dict(
            header=spec,
            sha256=data.digest(stage / "axis.npz"),
            stats=stats,
            scope=scope.report(),
            process=usage.process(),
        )
        (stage / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        stage.rename(ROOT / kind)
    print("Sealed", kind, data.digest(ROOT / kind / "receipt.json"))


def load(kind, pin, profile):
    root = ROOT / kind
    require(
        kind in ("prefix", "proposals")
        and root.resolve() == Path.cwd() / root
        and {p.name for p in root.iterdir()} == {"receipt.json", "axis.npz"}
        and all(p.is_file() and not p.is_symlink() and p.stat().st_nlink == 1 for p in root.iterdir()),
        "unsafe position ledger",
    )
    raw = (root / "receipt.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == pin, "unknown placement receipt")
    doc = json.loads(raw)
    require(doc["header"] == binding(profile), "different position provider")
    with (root / "axis.npz").open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == doc["sha256"], "changed prices")
        f.seek(0)
        with np.load(f, allow_pickle=False) as x:
            return dict(x)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--reuse")
    args = parser.parse_args()
    with usage.Scope() as scope:
        issue(args.profile, args.reuse, scope)
    print(usage.process(), scope.report())
