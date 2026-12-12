"""Publish one exact H menu on the signed carrier axis, before opening outcomes."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from numba import njit
from scipy.special import logsumexp

from casmi import usage
from casmi.eval.transfer import checked
from casmi.structure import certify
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import join_proposals as source
from scripts.discovery import rel_completion_raw_hazard_data as k1
from scripts.discovery import rel_completion_raw_k2_data as k2
from scripts.discovery import rel_completion_raw_k2_rank as baseline
from scripts.discovery import rel_completion_raw_shift_price as price
from scripts.discovery.frontier_real import require

COSTS = "c95afd389d2d3087cd401da208e0d2de292df10ad4fd9bfc7103b9948f377278"
ROOT = price.ROOT / "physical"
LAWS = ("flat", "count", "volume", "contact")
ROLES = k1.supply.ROLES


def binding():
    return dict(
        costs=COSTS,
        code=grammar.digest(__file__),
        k1=k1.binding(),
        k2=k2.binding(),
        catalog=baseline.price.CONTROL,
        laws=list(LAWS),
        allow_promotion=False,
        oracle_inventory=False,
    )


@njit(cache=True, nogil=True)
def digests(raw, ptr):
    h = np.zeros(len(ptr) - 1, np.uint64)
    for i in range(len(h)):
        code = raw[ptr[i] : ptr[i + 1]]
        if len(code):
            h[i] = certify.digest(code)
    return h


@njit(cache=True, nogil=True)
def representatives(raw, ptr, digest, order, back):
    result = np.arange(len(digest), dtype=np.int32)
    for i in range(1, len(order)):
        a, b = order[i - 1], order[i]
        if digest[a] != digest[b]:
            continue
        x = raw[ptr[a] : ptr[a + 1]]
        y = raw[ptr[b] : ptr[b + 1]]
        if len(x) != len(y) or not np.all(x == y):
            raise ValueError("physical digest collision")
        result[b] = result[a]
    return result[back]


def activate(selected, menu, z, m, base):
    """Truncate physical exposure only after conditioning on the prior probability of each inventory."""
    slots = np.full(m.sid.shape, -1, np.int64)
    before = np.full((len(LAWS), *slots.shape), -np.inf)
    access = np.zeros(len(slots))
    for i, row in enumerate(m.valid):
        k = base + i
        a, b = selected["ptr"][k : k + 2]
        ix = np.flatnonzero(np.isfinite(z[a:b])) + a
        if not len(ix):
            continue
        groups = selected["groups"][ix]
        contact = selected["density"][ix]
        matrix = selected["features"][ix]
        logits = (z[ix] + menu["chemistry"][menu["back"][ix], 0]).astype(float)
        scores = logits + np.stack((np.zeros(len(ix)), matrix[:, 0], matrix[:, 1], contact))
        # The retained contact partition is a conservative availability estimate.
        mass = logsumexp(contact) - selected["summary"][k, 3]
        require(mass < 1e-6, "over-issued support")
        access[i] = np.exp(mass)
        prior = m.scores[i]
        normal = logsumexp(prior[row])
        for g in np.unique(groups):
            use = groups == g
            represented = row & (m.groups[i] == g)
            require(represented.any(), "unobserved formula")
            total = logsumexp(prior[represented]) - normal + mass
            scores[:, use] += total - logsumexp(scores[:, use], axis=1, keepdims=True)
        choose = np.argsort(-scores[-1], kind="stable")[: slots.shape[1]]
        slots[i, : len(choose)] = ix[choose]
        before[:, i, : len(choose)] = scores[:, choose]
    return slots, before, access


def virtual(role, values):
    base = k1.bridge.Inputs(
        **{k: values[k] for k in k1.RAW}, role=role, menu=COSTS, policy="exchange", hit_off=None, hits=None
    )
    return k1.channel.Conditional(base, **{k: values["v_" + k] for k in k1.VIRTUAL})


def project(root):
    start = perf_counter()
    selected, menu, z, doc = price.load(COSTS)
    _, raw = price.pack.drawings(doc["binding"]["products"])
    ptr = menu["ptr"]
    h = digests(raw, ptr)
    slots = representatives(raw, ptr, h, np.argsort(h), menu["back"])
    refs = baseline.references()
    ready = perf_counter()
    reports = {}
    base = 0
    for role in ROLES:
        raw_inputs = k1.supply.raw(role)
        m, _, owners = refs[role]
        require(
            grammar.sha(raw_inputs.ids) == owners == doc["roles"][role]["owners"], "changed receiver order"
        )
        indices, before, access = activate(selected, menu, z, m, base)
        base += len(m.sid)
        tic = perf_counter()
        arrays, report = k1.table(role, raw_inputs, indices, dict(slots=slots), raw, ptr)
        before[:, indices < 0] = -np.inf
        v = virtual(role, arrays)
        live = indices >= 0
        require(np.array_equal(v.sid[v.source.index[live]], slots[indices[live]]), "changed action")
        stage = perf_counter()
        second = k2.secondary.assign(v, k2.inventory(v, arrays["names"]))
        arrays.update({"two_" + k: getattr(second, k) for k in k2.FIELDS})
        arrays.update(
            before=before, availability=access, group=np.where(live, selected["groups"][indices], -1)
        )
        path = root / (role + ".npz")
        with path.open("xb") as f:
            np.savez(f, **arrays)
        report.update(
            sha=grammar.digest(path),
            k1_s=stage - tic,
            k2_s=perf_counter() - stage,
            availability=float(access.mean()),
            hit2=len(second.hits),
        )
        print(role, report, flush=True)
        reports[role] = report
        del v, second, arrays
    require(base == len(selected["owner"]), "unclosed roles")
    return dict(binding=binding(), reports=reports, load_s=ready - start)


def load(pin, role):
    doc = source.read_receipt(ROOT / "inputs.json", pin)
    require(doc["binding"] == binding(), "changed H projection")
    row = doc["reports"][role]
    with np.load(checked(ROOT / (role + ".npz"), row["sha"]), allow_pickle=False) as f:
        v = virtual(role, f)
        slots = f["slots"]
        geo = k2.codec.k2.Inventory(*(f["two_" + key] for key in k2.FIELDS[:4]))
        second = k2.secondary._wrap(v, geo, *(f["two_" + key] for key in k2.FIELDS[4:]), pin)
    require(
        grammar.sha(v.source.owners) == row["owners"]
        and grammar.sha(slots) == row["slots"]
        and np.array_equal(v.restore(v.index), v.source.index)
        and np.array_equal(slots >= 0, v.source.index > 0),
        "wrong H physical support",
    )
    return v, slots, second


def metadata(pin, role):
    doc = source.read_receipt(ROOT / "inputs.json", pin)
    require(doc["binding"] == binding(), "changed H projection")
    with np.load(checked(ROOT / (role + ".npz"), doc["reports"][role]["sha"]), allow_pickle=False) as f:
        return {
            key: f[key]
            for key in ("sid", "index", "owners", "slots", "before", "group", "names", "availability")
        }


if __name__ == "__main__":
    with TemporaryDirectory(dir=price.ROOT) as temp:
        root = Path(temp) / "physical"
        root.mkdir()
        with usage.Scope() as scope:
            doc = project(root)
        doc.update(scope=scope.report(), usage=usage.process())
        print(doc["usage"], doc["scope"])
        grammar.stamp(root / "inputs.json", doc)
        root.rename(ROOT)
