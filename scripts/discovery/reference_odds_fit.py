"""Train the open-set physical evidence law using FIT-only source-held measurements."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from casmi import usage
from scripts.discovery import analog_memory_inputs as inputs
from scripts.discovery import panel_spectra, prospective_c1_scans, prospective_contacts
from scripts.discovery import raw_references_alternate as pairs
from scripts.discovery import raw_references_match as match
from scripts.discovery import reference_odds as model
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = Path("data/tmp/discovery_reference_odds_20261212")
SINGLE = 8192


def binding():
    modules = (inputs, inputs.fit_projection, prospective_c1_scans, prospective_contacts, model, pairs, match)
    return dict(
        schema="reference.cross-source.1",
        code=digest(__file__),
        sources={x.__name__: digest(x.__file__) for x in modules},
        fit=inputs.fit_projection.OWNERS_SHA,
        route=inputs.ROUTES,
        max_single=SINGLE,
        role="fit",
    )


def queries(owner, source, profile=False):
    """Hold out all rows of the chosen library from every competitor."""
    n = owner.max() + 1
    held = np.full(n, source.max() + 1, dtype=np.int64)
    np.minimum.at(held, owner, source)
    test = held[owner] == source
    many = np.bincount(owner[~test], minlength=n) > 0
    only = np.flatnonzero(~many)
    selected = many.copy()
    if len(only):
        selected[only[np.linspace(0, len(only) - 1, min(SINGLE, len(only)), dtype=int)]] = True
    chosen = np.flatnonzero(selected)
    if profile:
        chosen = chosen[::32]
        selected[:] = False
        selected[chosen] = True
    return chosen, held, many, np.flatnonzero(test & selected[owner])


def compact(peaks, rows):
    start, stop = peaks.peak_off[rows], peaks.peak_off[rows + 1]
    width = stop - start
    off = np.r_[np.int64(0), width.cumsum(dtype=np.int64)]
    ix = np.repeat(start - off[:-1], width)
    ix += np.arange(len(ix))
    return off, peaks.mz[ix], peaks.intensity[ix]


def transitive(physical, owner, pmz, source, held, multi, peaks):
    """Close same-owner copies through any third source, without reading outside FIT."""
    ix = np.flatnonzero(multi[owner])
    off, mz, power = compact(peaks, physical[ix])
    order = np.lexsort((pmz[ix], owner[ix]))
    copied = (source[ix] == held[owner[ix]]).astype(np.uint8)
    # Ignoring polarity is conservative on physical mirror and processed vetoes.
    checks = prospective_c1_scans.components(
        order, owner[ix], pmz[ix], np.ones(len(ix), np.int8), off, mz, power, copied
    )
    blocked = np.zeros(len(owner), bool)
    blocked[ix] = copied.astype(bool)
    return blocked, int(checks)


def extract(profile):
    allowed, routes = inputs.groups()
    meta = inputs.metadata("fit")
    physical = meta["scan"].to_numpy().astype(np.int64)
    owners, owner = np.unique(meta["mol_id"].to_numpy(), return_inverse=True)
    names, src = np.unique(meta["lib"].to_numpy(), return_inverse=True)
    require(len(physical) == 424020 and np.array_equal(allowed, owners), "incorrect FIT role")
    pmz = meta["precursor_mz"].to_numpy().astype(np.float64)
    mode = match.modes(meta["mode"])
    carrier = meta["adduct"].to_numpy()
    peaks = SimpleNamespace(
        **{
            k: panel_spectra._array(panel_spectra.CORPUS, k, d)
            for k, d in (("mz", "<f8"), ("intensity", "<f4"), ("peak_off", "<i8"))
        }
    )
    widths = peaks.peak_off[physical + 1] - peaks.peak_off[physical]
    require(np.array_equal(widths, meta["n_peaks"].to_numpy()), "wrong FIT peak offsets")
    chosen, held, many, selected = queries(owner, src, profile)
    counts = np.bincount(owner[selected], minlength=len(owners))[chosen]
    native = compact(peaks, physical[selected])
    q = SimpleNamespace(
        starts=np.r_[np.int64(0), counts.cumsum()],
        pmz=pmz[selected],
        owner=np.repeat(np.arange(len(chosen)), counts),
        mode=mode[selected],
        native=native,
        clean=native,
    )
    order = np.argsort(pmz, kind="stable")
    donor = SimpleNamespace(precursor_mz=pmz[order], is_neg=mode[order] < 0)
    qi, rid = match.windows(donor, q, np.ones(len(order), bool), False)
    ri = order[rid]
    other = src[selected[qi]] != src[ri]
    qi, ri = qi[other], ri[other]
    self_row = owner[selected[qi]] == owner[ri]
    require(
        (src[selected[qi]] == held[chosen[q.owner[qi]]]).all()
        and (src[ri] != src[selected[qi]]).all()
        and (mode[selected[qi]] == mode[ri]).all(),
        "source assignment failure",
    )
    donors, reverse = np.unique(ri, return_inverse=True)
    print("pairs", len(chosen), len(selected), len(qi), len(donors), usage.process(), flush=True)
    active = np.zeros_like(many)
    active[chosen] = many[chosen]
    copied, visits = transitive(physical, owner, pmz, src, held, active, peaks)
    flags, measured = pairs.pair_blocks(q, pmz[donors], physical[donors], peaks, qi, reverse)
    flags[copied[ri] & self_row] |= 16
    # Integer coding of (query, donor identity, source) avoids record-array joins.
    compound = q.owner[qi] * len(owners) + owner[ri]
    key_source = compound * len(names) + src[ri]
    veto = np.isin(key_source, np.unique(key_source[flags > 0]), kind="sort")
    ok = ~veto
    code, link = np.unique(compound[ok], return_inverse=True)
    query, rival = np.divmod(code, len(owners))
    true = chosen[query] == rival
    a, b = selected[qi[ok]], ri[ok]
    ppm = ((pmz[b] / pmz[a] - 1) * 1e6).astype(np.float32)
    raw = np.column_stack((measured[ok], ppm, carrier[a] == carrier[b])).astype(np.float32)
    features = model.encode(link, physical[a], physical[b], raw, widths[a], widths[b])
    n = np.bincount(query, minlength=len(chosen))
    stats = dict(
        owners=int(len(chosen)),
        multi=int(many[chosen].sum()),
        query_rows=int(len(selected)),
        plan=sha(np.column_stack([physical, owners[owner]])),
        held=sha(physical[selected]),
        windows=int(len(qi)),
        donors=int(len(donors)),
        component_checks=visits,
        blocked=int(veto.sum()),
        direct=int((flags != 0).sum()),
        keys=len(code),
        features=sha(features),
        positives=int(true.sum()),
        with_rivals=int((n[query[true]] > 1).sum()),
        without_rivals=int((n == 0).sum()),
        natural_null=int((n > 0).sum() - true.sum()),
        held_counts={str(k): int((held[chosen] == i).sum()) for i, k in enumerate(names)},
    )
    return features, query, true, routes[chosen], stats


def validate(x, owner, true, folds):
    """Disjoint query-family diagnostics. Reference identities play no parameter role."""
    evidence = np.zeros(len(x))
    for f in np.unique(folds):
        take = folds[owner] == f
        weights, _ = model.fit(x[~take], owner[~take], true[~take])
        evidence[take] = x[take] @ weights
    logits, total = model.access(owner, evidence, len(folds))
    best = np.full(len(folds), -np.inf)
    np.maximum.at(best, owner, logits)
    eligible = np.isfinite(total)
    available = np.zeros(len(folds), bool)
    available[owner[true]] = True
    cutoff = -model.logit(0.04)
    return dict(
        true_first=int((logits[true] == best[owner[true]]).sum()),
        positives=int(available.sum()),
        accepted_true=int(((total > cutoff) & available).sum()),
        accepted_false=int(((total > cutoff) & ~available).sum()),
        natural_null=int((eligible & ~available).sum()),
    )


def load(pin):
    path = ROOT / "fit" / "receipt.json"
    require(digest(path) == pin, "wrong likelihood pin")
    info = json.loads(path.read_text())
    weights = path.with_name("weights.npy")
    require(info["binding"] == binding() and digest(weights) == info["weights"], "changed likelihood")
    return np.load(weights, allow_pickle=False)


def main(profile):
    root = ROOT / "fit"
    require(profile or not root.exists(), "already fitted")
    x, query, true, folds, stats = extract(profile)
    print("extraction", stats, usage.process(), flush=True)
    if profile:
        return
    audit = validate(x, query, true, folds)
    weights, cost = model.fit(x, query, true)
    ROOT.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp)
        path = stage / "weights.npy"
        np.save(path, weights)
        info = dict(binding=binding(), stats=stats, audit=audit, cost=cost, weights=digest(path))
        (stage / "receipt.json").write_text(json.dumps(info, sort_keys=True, indent=2))
        stage.rename(root)
    pin = digest(root / "receipt.json")
    require(np.array_equal(load(pin), weights), "could not reopen")
    print("published", pin, cost, audit, usage.process(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["profile", "fit"])
    with usage.Scope() as scope:
        main(parser.parse_args().command == "profile")
    print(scope.report())
