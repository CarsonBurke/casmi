"""Recover each censored pre-physical proposal, independent of which reader won."""

from __future__ import annotations

from time import perf_counter
from types import SimpleNamespace

import numpy as np
from scipy.special import logit, logsumexp

from casmi import usage
from casmi.eval.transfer import checked
from casmi.inverse.completion_raw_rank import PRIORS
from scripts.discovery import analog_memory_closure_issue as frozen
from scripts.discovery import analog_memory_geometry_issue as priced
from scripts.discovery import inverse_writer as io
from scripts.discovery import observed_search_absent_lookup as universal
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = priced.ROOT
PIN = "bd870987de18a189c6e2eaed5c3b9153ae3ee254831a6766eda68749f9c03a98"
LOOKUP = "998c510c19192ae77e571af0f51f4678cf89276cae9375e98a60aee577113dd2"
layout = priced.layout
hbase, wbase = frozen.plans.old, frozen.wide.order
cbase = hbase.base
ARMS = priced.ARMS
ROLES = layout.ROLES
policy = frozen.policy


def binding():
    other = read_receipt(universal.ROOT / "lookup.json", LOOKUP)
    require(
        other["source"] == universal.signed.PINS and other["code"] == io.digest(universal.__file__),
        "unbound precursor",
    )
    return dict(
        projection=PIN,
        geometry=priced.binding(),
        closure=layout.AUTHORITY,
        authority=frozen.binding(),
        precursor=LOOKUP,
        odds=list(PRIORS),
        publisher=io.digest(__file__),
        arms=list(ARMS),
        promotion=False,
    )


def priors(role, start, m, owner, rates, checks):
    """C learned calibration. H retained availability. W signed writer partition."""
    p = cbase.old.prior
    require(p.order.selection.BRANCHES[6] == "expanded_retained_train", "unknown C support")
    k = layout.partial(role, "c", ("slots",))
    a = hbase.projection.metadata(layout.SOURCES["h"][1], role)
    b = wbase.projection.metadata(layout.SOURCES["w"][1], role)
    for tag, positions in zip("chw", (k.slots, a["slots"], b["slots"]), strict=True):
        check = checks[role + "_" + tag]
        require(check["owners"] == owner and check["slots"] == io.sha(positions), "different acquisitions")
    selected = slice(start, start + len(m.sid))
    require(np.array_equal(m.sid, rates["sid"][selected]), "changed measured menu")
    base = logsumexp(rates["joint"][selected], axis=1)
    i, j = np.nonzero(k.slots >= 0)
    c = np.full(k.slots.shape, -np.inf)
    c[i, j] = rates["scores"][6, k.slots[i, j]] - base[i]
    h = a["before"][hbase.projection.LAWS.index("contact")] + logit(PRIORS[0])
    w = b["before"][wbase.projection.ARMS.index("pair")] + logit(PRIORS[0])
    return np.column_stack((c, h, w)), b


def disjoint(h, m):
    """Sparse precomputed combinatorial correction applies only to offered formulas."""
    wide = frozen.wide
    report = read_receipt(wide.ROOT / "receipt.json", frozen.plans.QUARTETS)
    require(report["binding"] == wide.binding(), "different disjoint release")
    with np.load(checked(wide.ROOT / "prices.npz", report["sha"]), allow_pickle=False) as f:
        keys, four, six = f["position"], f["four"], f["six"]
    require(len(keys) > 0 and (np.diff(keys) > 0).all(), "ambiguous disjoint id")
    slots = h["slots"]
    indices = np.searchsorted(keys, slots).clip(max=len(keys) - 1)
    mask = (slots >= 0) & (slots == keys[indices])
    ids = indices[mask]
    g = np.zeros(slots.shape)
    g[mask] = wide.law.gains(h["price_power"][mask], h["price_pair"][mask], four[ids], six[ids])[0]
    width = np.int64(max(m.groups.max(), h["group"].max())) + 1
    owner = np.arange(len(g), dtype=np.int64)[:, None]
    measured = (owner * width + m.groups)[m.valid]
    represented = np.isin(owner * width + h["group"], measured, kind="sort")
    return np.where(represented, g, 0)


def formula(role, owners, group):
    """Evaluate each (opaque owner, element vector) only once and share across all mechanisms."""
    authority = read_receipt(wbase.projection.ROOT / "inputs.json", layout.SOURCES["w"][1])
    known = authority["known"]
    fresh = np.load(
        checked(wbase.projection.ROOT / "extension.npy", authority["extension"]), allow_pickle=False
    )
    table = universal.load(role)
    require(known == len(table.grid.formula) and np.array_equal(owners, table.ids), "wrong formula space")
    width = np.int64(known + len(fresh))
    use = group >= 0
    i, j = np.nonzero(use)
    require(np.all(group[use] < width), "unrecognized formula")
    unique, inverse = np.unique(i * width + group[i, j], return_inverse=True)
    owner, key = np.divmod(unique, width)
    indexed = key < known
    formula = np.empty((len(key), 16), np.int32)
    formula[indexed] = table.grid.formula[key[indexed]]
    formula[~indexed] = fresh[key[~indexed] - known]
    z = table.lookup(owner, formula)
    inc = z.compact + np.log1p(z.count.astype(float))
    require(np.isfinite(inc).all() and not inc[~z.covered].any(), "invalid formula score")
    # Zero is a dedicated, noncompetitive sink for padding.
    code = np.zeros(group.shape, np.int32)
    code[i, j] = 1 + inverse.ravel()
    return dict(index=code, increment=np.r_[0.0, inc]), dict(
        exposures=len(unique),
        present=int(z.present.sum()),
        catalogue=int(z.catalogue.sum()),
        absent=int((~z.covered).sum()),
        extended=int((~indexed).sum()),
        uncovered=[int(((a > 0) & np.r_[False, ~z.covered][a]).sum()) for a in np.split(code, 4, axis=1)],
    )


def verify(control, prior, before, gain, increments):
    """Round-trip each old intervention before changing the absolute evidence model."""
    restored = []
    for idx, part in enumerate(np.split(before, 3, axis=1)):
        _, free, keep = policy.compete(
            prior, control["db"], part[None], increments[idx], np.split(control["alias"], 3, axis=1)[idx]
        )
        restored.append(free[0] if idx == 0 else keep[0])
    reference = control["logits"]
    gaps = {}

    def compare(key, values, sl=slice(None)):
        expected = reference[frozen.ARMS.index(key), :, sl]
        live = np.isfinite(expected)
        require(np.allclose(expected, values, rtol=0, atol=1e-10), "inconsistent " + key)
        gaps[key] = float(np.abs(expected[live] - values[live]).max(initial=0))

    for k, z in enumerate(restored):
        compare("chw"[k], z, slice(k * 128, (k + 1) * 128))
    both = np.column_stack(restored)
    compare("all", policy.unique_prices(both[None], control["alias"])[0])
    both[:, 256:] += gain
    compare("raw", policy.unique_prices(both[None], control["alias"])[0])
    return gaps


def issue():
    begin = perf_counter()
    proven = binding()
    doc, _ = priced.load(PIN)
    del _
    old = [
        a[0]
        for a in (
            cbase.price.load(cbase.EFFECTS),
            hbase.pricing.load(hbase.PRICES),
            wbase.shift.load(wbase.PIN),
        )
    ]
    rates = cbase.old.prior.order.load(cbase.old.prior.RANKED)
    scores, menus, proof = priced.direct.prices(priced.TRIAL, priced.FIT, priced.PRIOR)
    ready = perf_counter()
    start = 0
    reports = {}
    results = {}
    for role, reference in frozen.load(layout.AUTHORITY):
        t = perf_counter()
        owner = io.sha(reference["owners"])
        m = menus[role]["products"]
        require(
            proof["reports"][role]["owners"] == owner
            and np.array_equal(m.groups, reference["db_groups"])
            and np.array_equal(m.valid, np.isfinite(reference["db"])),
            "different measured chemistry",
        )
        prior = np.where(m.valid, m.scores, -np.inf)
        db = np.stack([np.where(m.valid, scores[role]["products"][arm], -np.inf) for arm in ARMS])
        before, b = priors(role, start, menus[role]["late"], owner, rates, doc["reports"])
        start += len(m.sid)
        gain = disjoint(b, m)
        check = verify(
            reference, prior, before, gain, [x[role][cbase.price.ARMS.index("independent")] for x in old]
        )
        group = np.column_stack((np.where(m.valid, m.groups, -1), reference["groups"]))
        require(np.array_equal(group[:, 384:], b["group"]), "wrong writer formula")
        s = perf_counter()
        extra, count = formula(role, reference["owners"], group)
        data = dict(
            owners=reference["owners"],
            db=db,
            prior=prior,
            before=before,
            gain=gain,
            group=group,
            alias=reference["alias"],
            **extra,
        )
        require(np.isfinite(before).sum() and not np.isnan(before).any(), "invalid prior")
        results.update({role + "_" + k: v for k, v in data.items()})
        reports[role] = dict(owners=owner, old=check, reader_s=s - t, precursor_s=perf_counter() - s, **count)
        print(role, reports[role], usage.process(), flush=True)
    require(start == len(rates["sid"]), "owner mismatch")
    path = ROOT / "factors.npz"
    with path.open("xb") as f:
        np.savez(f, **results)
    return dict(
        binding=proven,
        sha=io.digest(path),
        reports=reports,
        ready_s=ready - begin,
        total_s=perf_counter() - begin,
    )


def load(pin):
    doc = read_receipt(ROOT / "factors.json", pin)
    require(doc["binding"] == binding(), "changed ungraded factors")
    _, scores = priced.load(PIN)
    with np.load(checked(ROOT / "factors.npz", doc["sha"]), allow_pickle=False) as f:
        for role in ROLES:
            arrays = {k.removeprefix(role + "_"): f[k] for k in f.files if k.startswith(role + "_")}
            delta = np.concatenate([scores[role + "_" + tag] for tag in "chw"], axis=2)
            yield role, SimpleNamespace(delta=delta, **arrays)


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = issue()
    doc.update(scope=scope.report(), process=usage.process())
    print({k: v for k, v in doc.items() if k not in ("reports", "binding")})
    io.stamp(ROOT / "factors.json", doc)
