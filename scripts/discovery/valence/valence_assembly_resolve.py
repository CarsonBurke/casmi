"""Resolve only ambiguous identities on the two sealed FIT menus."""

import argparse
from time import perf_counter

import numpy as np

from casmi import chem, metric, usage
from casmi.eval.transfer import checked
from casmi.inverse import completion_raw_export as export
from casmi.structure import certify
from scripts.discovery import valence_assembly_identity as ident
from scripts.discovery import valence_assembly_issue as issue
from scripts.discovery.refit_model_data import require
from scripts.discovery.rotation_grade_issue import read_receipt

io = ident.io
ROOT = ident.proof.audit.ROOT
ISSUE = "b33b8f9a7622445d06776dd3f9628013285231ef043ae5f4e04f62f20c83e6cd"
PROOF = "c8d0b6661417e114350f5af18400d78d3531a04dfae6b9068e47be274fb10079"
VOLUME = "f604d6dbc9a555b66dc68df79a151007466e560fd3042874968ec92fea08acd2"


def binding():
    return dict(
        issue=ISSUE,
        proof=PROOF,
        volume=VOLUME,
        role="fit",
        resolver=io.digest(__file__),
        identity=io.digest(ident.__file__),
        export=io.digest(export.__file__),
        allow_promotion=False,
        allow_evaluation=False,
    )


def native_keys(tape, indices):
    """Strip auxiliary ring flags and restore canonical native ordering before cache lookup."""
    offsets = np.r_[0, (tape["off"][indices + 1] - tape["off"][indices]).cumsum()]
    raw = np.empty(offsets[-1], np.int32)
    for i, address in enumerate(indices):
        z, e, k = ident.graph(tape, address)
        key = certify.certificate(z, *certify.csr_of(len(z), e, k))
        require(len(key) == offsets[i + 1] - offsets[i], "refused native projection")
        raw[offsets[i] : offsets[i + 1]] = key
    texts = export.literals(raw, offsets, np.arange(len(indices)), 1)
    return chem.metric_keys([s or None for s in texts])


def parity(rows, tape):
    """Check whether non-tied catalogue contacts received different graph descriptors."""
    first = rows.fixed
    valid = np.isfinite(rows.prices[:, first:])
    pos = ident.proof.positions(rows.native[:, 1:first], rows.native[:, first:], valid)
    r, c = np.nonzero(pos >= 0)
    public = pos[r, c] + 1
    _, tie = metric.place(rows.prices[r, first + c], rows.prices[r, public])
    menu = ident.proof.audit.fit_structure_issue.load_fit()
    bank = menu.bits.bank
    group = bank.group[tape["who"][r]]
    slots = rows.loc[r, public] - bank.rep_start[group] + bank.off[group]
    base = bank.bits[slots]
    refs = -rows.loc[r, first + c] - 1
    proposed = np.zeros_like(base)
    cursor = 0
    for part, pin in issue.PINS.items():
        source = issue.products.load(pin, part, bits=True)
        end = cursor + len(source["feature"])
        use = (refs >= cursor) & (refs < end)
        proposed[use] = source["bits"][source["feature"][refs[use] - cursor]]
        cursor = end
    require(cursor == len(tape["recipe"]) and proposed.any(1).all(), "missing projected features")
    diff = proposed != base
    return dict(
        contacts=len(r),
        non_tied=int((~tie).sum()),
        bit_changes=int(diff.any(1).sum()),
        non_tied_equal_bits=int((~tie & ~diff.any(1)).sum()),
        changed_by_channel=[int(d.any(1).sum()) for d in np.split(diff, [256, 768], axis=1)],
    )


def resolve(profile):
    doc = read_receipt(ROOT / "volume.json", VOLUME)
    tape, rows, ids, exact, where, req, work = ident.prepare(ISSUE, PROOF)
    require(doc["work"] == work and doc["source"] == io.digest(ident.__file__), "changed ambiguity")
    query = req.generated[::32] if profile else req.generated
    t = perf_counter()
    generated = native_keys(tape, query)
    summary = dict(
        binding=binding(), n=len(query), invalid=int((generated == b"").sum()), keys_s=perf_counter() - t
    )
    print(summary, flush=True)
    if profile:
        return summary
    public = ident.catalogue_keys(req.public)
    summary["exact"] = ident.check_repeats(rows, tape, exact)
    summary["merged"] = ident.settle(rows, ids, where, req, generated, public)
    # No public-public alias needs rediscovery. Their original representative was
    # already chosen against the official metric, irrespective of native tautomer.
    y = rows.labels
    fixed = rows.fixed
    baseline = y.target < fixed - 1
    known = ids[:, 1:fixed] == ids[:, :1]
    target = y.target[:, None] == np.arange(fixed - 1)
    require(not (known & ~target).any(), "public alias outside official target")
    owner = np.flatnonzero(baseline & ~known.any(1))
    p = y.target[owner] + 1
    require((rows.skeleton[owner, 0] == rows.skeleton[owner, p]).all(), "different public skeleton")
    ids[owner] = np.where(ids[owner] == ids[owner, p, None], ids[owner, :1], ids[owner])
    summary["tautomer_anchors"] = len(owner)
    summary["parity"] = parity(rows, tape)
    path = ROOT / "resolved.npz"
    with path.open("xb") as handle:
        np.savez(
            handle,
            ids=ids,
            who=tape["who"],
            prices=rows.prices,
            family=y.family,
            group=y.group,
            indexed=y.eligible,
            outside=y.outside,
            neither=y.neither,
            pairs=y.pairs,
            target=y.target,
        )
    summary.update(sha=io.digest(path), labels=y.sha256, fixed=fixed)
    return summary


def load(pin):
    doc = read_receipt(ROOT / "resolved.json", pin)
    require(doc["binding"] == binding(), "changed resolver")
    with np.load(checked(ROOT / "resolved.npz", doc["sha"]), allow_pickle=False) as f:
        return dict(f), doc


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", action="store_true")
    args = ap.parse_args()
    with usage.Scope() as scope:
        result = resolve(args.profile)
    result.update(process=usage.process(), scope=scope.report())
    print(result)
    io.stamp(ROOT / ("key_profile.json" if args.profile else "resolved.json"), result)
