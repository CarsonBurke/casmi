"""Fit only the teacher. Issue the complete sampled support before any target read."""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy import sparse

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import frontier_real as protocol
from scripts.discovery import frontier_real_model as model
from scripts.discovery import frontier_real_search as search
from scripts.discovery import panel_nested, panel_targets, refit_spectra
from scripts.discovery.frontier_real import require

ROOT = Path("data/tmp/frontier_real_20261211")
ROUNDS = 512
STEPS = 192


def sha(data):
    return hashlib.sha256(data).hexdigest()


def code():
    return {p.name: sha(p.read_bytes()) for p in (Path(m.__file__) for m in (protocol, model, search))} | {
        Path(__file__).name: sha(Path(__file__).read_bytes())
    }


def contract():
    return dict(
        schema="casmi.discovery.frontier-real.v1",
        plan=protocol.PLAN,
        targets=protocol.TARGETS,
        formulas=protocol.FORMULAS,
        spectra=protocol.SPECTRA,
        teacher=[0],
        allow_promotion=False,
        oracle_inventory=True,
        trajectories=ROUNDS,
        steps=STEPS,
        code=code(),
    )


def observations(plan, owners, fit_idx, query_idx):
    spectra = refit_spectra.load()
    require(
        spectra.sha256 == protocol.SPECTRA and np.array_equal(spectra.owners, owners), "wrong observations"
    )
    fit = spectra.row_ids(plan.fit_rows((0,)))
    q = spectra.row_ids(plan.rows(0))
    require(
        np.isin(fit_idx, fit).all() and np.isin(query_idx, q).all() and not np.intersect1d(fit, q).size,
        "wrong physical role",
    )
    x = sparse.csr_matrix(
        (spectra.values, spectra.indices, spectra.indptr), shape=(len(spectra), spectra.width), copy=False
    )
    return (x[query_idx] @ x[fit_idx].T).toarray()


def draw_all(formulas, prior):
    def worker(f):
        return search.draw(f, prior, trajectories=ROUNDS, steps=STEPS, seed=model.seed(f))

    with ThreadPoolExecutor(max_workers=min(grant(), len(formulas))) as pool:
        yield from pool.map(worker, formulas)


def issue(train_rows, train_f, cosine_fn, query_f):
    """No parameter accepts receiving structures, keys, owner IDs or labels."""
    keep, diff, stats = model.examples(train_rows, train_f)
    prior = model.fit(diff)
    similarities = cosine_fn(keep)
    require(similarities.shape == (len(query_f), len(keep)), "unaligned physical observations")
    local = np.vstack([model.adapt(prior, diff, sim) for sim in similarities])
    stats.update(
        dict(
            prior_norm=float(np.linalg.norm(prior)),
            local_shift=float(np.mean(np.linalg.norm(local - prior, axis=1))),
            mean_best_cos=float(similarities.max(axis=1).mean()),
        )
    )
    unique, group = np.unique(np.asarray(query_f), axis=0, return_inverse=True)
    group = group.ravel()
    stats.update(dict(owners=len(query_f), formulas=len(unique)))
    inventories = [tuple(map(int, f)) for f in unique]
    all_keys = []
    skeletons = []
    initial = []
    optima = []
    traces = []
    vectors = []
    by_formula = []
    for idf, (z, starts, best, accepted, attempts) in enumerate(draw_all(inventories, prior)):
        table = {}

        def add(graph, z=z, table=table, idf=idf):
            exact = model.key(z, graph)
            if exact not in table:
                table[exact] = len(all_keys)
                all_keys.append(exact)
                skeletons.append(model.key(z, graph, skeleton=True))
                vectors.append(search.indices(z, graph))
                by_formula.append(idf)
            return table[exact]

        first = sorted({add(g) for g in starts})
        last = sorted({add(g) for g in best})
        traces.append((len(starts), accepted, attempts, len(first), len(last)))
        initial.append(first)
        optima.append(last)
    exact = np.asarray(all_keys, dtype="S")
    x = model.matrix(vectors)
    prior_scores = x @ prior
    order = []
    for idx, idf in enumerate(group):
        ids = np.asarray(optima[idf], np.int64)
        local_scores = x[ids] @ local[idx]
        ranks = []
        for score in (prior_scores[ids], local_scores):
            require(np.isfinite(score).all(), "invalid score")
            ranks.append(ids[np.lexsort((exact[ids], -score))])
        order.append(ranks)

    def padded(rows):
        out = np.full((len(rows), ROUNDS), -1, np.int32)
        for r, values in enumerate(rows):
            out[r, : len(values)] = values
        return out

    stats.update(dict(generated=len(all_keys), total=tuple(map(int, np.sum(traces, axis=0)))))
    result = dict(
        formulas=unique,
        group=group,
        traces=np.array(traces),
        by_formula=np.asarray(by_formula, np.int32),
        exact=exact,
        skeleton=np.asarray(skeletons, dtype="S"),
        initial=padded(initial),
        optima=padded(optima),
        prior=padded([r[0] for r in order]),
        spectral=padded([r[1] for r in order]),
    )
    return result, stats


def main():
    before = contract()
    plan, targets = panel_nested.Plan(), panel_targets.load()
    fit, q = protocol.split(plan, targets, train_hi=22, query_hi=14)
    require(
        len(fit.idx) == 10171 and len(q.idx) == 79 and len(set(q.inventory)) == 61,
        "unexpected inventory roster",
    )
    owners = targets.owners

    def cosine(keep):
        return observations(plan, owners, fit.idx[keep], q.idx)

    result, stats = issue(targets.rows[fit.idx], fit.formulas, cosine, q.inventory)
    require(contract() == before, "changed producer during issuance")
    ROOT.mkdir(parents=True, exist_ok=False)
    path = ROOT / "draws.npz"
    np.savez_compressed(path, **result)
    doc = dict(
        contract=before,
        statistics=stats,
        draws=sha(path.read_bytes()),
        owners=sha(owners[q.idx]),
        usage=usage.process(),
    )
    raw = (json.dumps(doc, indent=2, sort_keys=True) + "\n").encode()
    (ROOT / "receipt.json").write_bytes(raw)
    print(json.dumps(doc))
    print("receipt", sha(raw))


if __name__ == "__main__":
    main()
