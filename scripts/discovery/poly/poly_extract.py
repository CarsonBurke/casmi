"""Issue compressed local evidence without physical menu ranks or labels."""

from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from scripts.discovery import poly_folds, poly_rivals
from scripts.discovery import poly_signatures as sig
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_fragment_posterior_20261212")
base = sig.base
source = sig.poly_issue.source
io = sig.poly_issue.io


def binding():
    modules = (poly_folds, poly_rivals, poly_rivals.inputs, sig, sig.poly_evidence, sig.poly_issue)
    return dict(
        code=digest(__file__),
        components={m.__name__: digest(m.__file__) for m in modules},
        generators={m.NAME: source.binding(m, p) for m, p in sig.PINS.items()},
        graphs=base.graphs.PINS,
        rivals=poly_rivals.PIN,
        tree=sig.atom_isotope.poly_tree.PIN,
    )


def partition(y):
    bit = poly_folds.split(y)
    for i, m in enumerate((sig.atom_isoa, sig.atom_isob)):
        doc = read_receipt(source.directory(m) / "fit.json", sig.PINS[m])
        require(
            doc["axis"]["fold"] == i and doc["axis"]["rows"] == sha(np.flatnonzero(y.train & (bit == i))),
            "fold mismatch",
        )
    return bit


def write(name, x):
    path = ROOT / (name + ".npy")
    with path.open("xb") as f:
        np.lib.format.write_array_header_1_0(f, dict(shape=tuple(x.shape), fortran_order=False, descr="<f2"))
        for batch in x.split(524288):
            y = batch.cpu().numpy()
            require(y.dtype == np.float16 and np.isfinite(y).all(), "bad posterior")
            y.tofile(f)
    return digest(path)


@torch.no_grad()
def extract(role, scans, table, store, positions, owners, models, assignment):
    start = perf_counter()
    pos = torch.as_tensor(positions.flatten(), device="cuda")
    live = torch.where(pos >= 0)[0]
    key = pos[live]
    row = live // positions.shape[1]
    owner = torch.as_tensor(owners, device="cuda")[row]
    choice = torch.as_tensor(assignment.astype(np.int64), device="cuda")[row]
    lengths = table.lengths(key)
    require(bool((lengths > 0).all()) and torch.equal(lengths, store.lengths(key)), "inconsistent length")
    require(bool((scans.offset.diff()[owner] > 0).all()), "no scans")
    offsets = torch.nn.functional.pad(lengths.cumsum(0), (1, 0))
    atoms_for_scatter = torch.empty((int(offsets[-1]) + 1, 32), device="cuda", dtype=torch.float16)
    atoms = atoms_for_scatter[:-1]
    scores = torch.empty((len(key), 32), device="cuda", dtype=torch.float16)
    widths = sig.WIDTHS
    bucket = torch.bucketize(lengths, torch.tensor(widths, device="cuda"))
    groups = choice * len(widths) + bucket
    order = groups.argsort()
    counts = groups.bincount(minlength=len(models) * len(widths)).tolist()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for k, ids in enumerate(order.split(counts)):
            if not len(ids):
                continue
            model, w = divmod(k, len(widths))
            width = widths[w]
            chunk = min(128, 4096 // width)
            grid = torch.arange(width, device="cuda")
            idx = ids[:chunk].clone()

            def compute(idx=idx, width=width, model=model):
                return sig.evaluate(models[model], table, store, scans, key[idx], owner[idx], width)

            graph = None
            if len(ids) > chunk * 4:
                compute()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    outputs = compute()
            for part in ids.split(chunk):
                idx[: len(part)].copy_(part)
                if graph is None:
                    x, y = compute()
                else:
                    graph.replay()
                    x, y = outputs
                scores[part] = y[: len(part)].half()
                # Padding writes go to a separate sentinel, never to another
                # drawing's initial atom. Fixed shape even for partial tiles.
                dest = offsets[part, None] + grid
                mask = grid < lengths[part, None]
                atoms_for_scatter[torch.where(mask, dest, len(atoms))] = x[: len(part)].half()
            del graph
    torch.cuda.current_stream().wait_stream(stream)
    doc = dict(
        pos=sha(positions),
        owner=sha(owners),
        choice=sha(assignment),
        live=len(key),
        atoms=len(atoms),
        lengths=sha(lengths.cpu().numpy()),
        local=write(role + "_local", atoms),
        global_=write(role + "_global", scores),
    )
    print(
        role,
        doc["live"],
        doc["atoms"],
        perf_counter() - start,
        torch.cuda.max_memory_reserved() / 2**30,
        flush=True,
    )
    return doc


def train_roles():
    menu, y = base.menus.fit()
    owners = np.flatnonzero(y.train | y.validation)
    pos = poly_rivals.positions(menu, y)
    choices = (1 - partition(y)[owners]).astype(np.int64)
    raw = base.scans.load("fit")
    require(np.array_equal(raw.owners, menu.owners), "wrong scans")
    scans = sig.atom_isotope.poly.Scans(raw)
    del raw
    table = base.graphs.load("fit", base.graphs.PINS["fit"], menu)
    store = poly_rivals.load()
    models = [sig.load(m) for m in (sig.atom_isoa, sig.atom_isob)]
    fit = extract("fit", scans, table, store, pos, owners, models, choices)
    val = y.validation[owners]
    full = extract(
        "held",
        scans,
        table,
        store,
        pos[val],
        owners[val],
        [sig.load(sig.atom_isotope)],
        np.zeros(val.sum(), np.int64),
    )
    return dict(fit=fit, held=full)


def main():
    base.refit_model.configure()
    spec = binding()
    ROOT.mkdir(exist_ok=False)
    with usage.Scope() as scope:
        records = train_roles()
        net = sig.load(sig.atom_isotope)
        expected = read_receipt(sig.poly_issue.poly_tree_build.RELEASE, sig.poly_issue.poly_tree_build.ISSUE)[
            "panels"
        ]
        for role, scans, table, pos, anchor in sig.poly_issue.panels():
            require(expected[role] == source.panel_identity(pos, anchor), "exposure mismatch")
            records[role] = extract(
                role,
                scans,
                table,
                sig.atom_isotope.poly_tree.load(role),
                pos,
                np.arange(len(pos)),
                [net],
                np.zeros(len(pos), np.int64),
            )
            del scans, table
    require(spec == binding(), "source drift")
    io.publish(
        ROOT / "receipt.json",
        scope,
        binding=spec,
        records=records,
        allow_evaluation=False,
        allow_promotion=False,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
    )


if __name__ == "__main__":
    main()
