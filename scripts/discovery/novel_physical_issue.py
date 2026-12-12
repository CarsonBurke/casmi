"""Select a blind 128-drawing menu from the convergent writer and apply the shared K1/K2 acquisition."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from numba import njit
from scipy.special import logsumexp

from casmi import usage
from casmi.eval.transfer import checked
from casmi.structure.pickled import ELEMENT_OF
from scripts.discovery import inverse_writer as io
from scripts.discovery import novel_convergence_rank as rank
from scripts.discovery import refit_catalogue_build as index
from scripts.discovery import rel_completion_raw_shift_physical as reader
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_novel_physical_20261212")
PIN = "7e05506a6e3a0e34242189818cac1ce4acfac4e17be7df1ab4c7d0688e735afe"
k1, k2 = reader.k1, reader.k2
ARMS = ("structure", "count", "opportunity", "partition", "pair")
ROLES = reader.ROLES
WIDTH = 128


def binding():
    return dict(
        price=PIN,
        drawings=rank.encode.PIN,
        policy=rank.binding(),
        k1=k1.binding(),
        k2=k2.binding(),
        operator=io.digest(__file__),
        arms=list(ARMS),
        acquire="pair",
        width=WIDTH,
        allow_promotion=False,
        oracle_inventory=False,
    )


@njit(cache=True, nogil=True)
def atom_counts(indices, raw, offset):
    table = np.zeros((len(indices), 16), np.int16)
    for j, i in enumerate(indices):
        first = offset[i]
        atoms = raw[first]
        for h in range(1, atoms + 1):
            state = raw[first + h]
            e = ELEMENT_OF[state & 255]
            if e < 0:
                raise ValueError("unknown element")
            table[j, e] += 1
            table[j, 1] += (state >> 13) & 31
    return table


def formula_ids(physical, raw, off):
    """Extend the group address space only via full elemental count vectors."""
    vectors = atom_counts(physical, raw, off)
    lookup, groups, known = map(index._read, ("formula_key", "formula_group", "group_formula"))
    keys = index.formula_keys(vectors)
    pos = np.minimum(np.searchsorted(lookup, keys), len(lookup) - 1)
    destination = groups[pos].astype(np.int32)
    fresh = (lookup[pos] != keys) | (known[destination] != vectors).any(1)
    extended, ix = np.unique(vectors[fresh], axis=0, return_inverse=True)
    destination[fresh] = len(known) + ix.ravel()
    return destination, len(known), extended


def acquire(rows):
    """Fixed-width physical observations. Withdrawn candidates keep their unspent rank mass."""
    n = len(rows["ptr"]) - 1
    selected = np.full((n, WIDTH), -1, np.int64)
    before = np.full((len(ARMS), n, WIDTH), -np.inf)
    arm = np.array([rank.ARMS.index(a) for a in ARMS])
    for i in range(n):
        start, stop = rows["ptr"][i : i + 2]
        scores = rows["scores"][arm, start:stop]
        live = np.flatnonzero(np.isfinite(scores[-1]))
        if not len(live):
            continue
        top = live[np.argsort(-scores[-1, live], kind="stable")[:WIDTH]]
        selected[i, : len(top)] = top + start
        before[:, i, : len(top)] = scores[:, top] - logsumexp(scores, axis=1, keepdims=True)
    return selected, before


def virtual(role, values):
    base = k1.bridge.Inputs(
        **{k: values[k] for k in k1.RAW}, role=role, menu=PIN, policy="convergent", hit_off=None, hits=None
    )
    return k1.channel.Conditional(base, **{k: values["v_" + k] for k in k1.VIRTUAL})


def project(role, tmp, meta, slots, before, rows, raw, off, group, known):
    t = perf_counter()
    measured = k1.supply.raw(role)
    require(
        meta["roster"] == io.sha(measured.ids)
        and meta["raw"] == measured.sha256
        and len(slots) == len(measured),
        "unmatched measured owners",
    )
    arrays, report = k1.table(role, measured, slots, rows, raw, off)
    live = slots >= 0
    v = virtual(role, arrays)
    require(np.array_equal(v.sid[v.source.index[live]], rows["slots"][slots[live]]), "changed graph address")
    first = perf_counter()
    second = k2.secondary.assign(v, k2.inventory(v, arrays["names"]))
    arrays.update({"two_" + k: getattr(second, k) for k in k2.FIELDS})
    before[:, ~live] = -np.inf
    g = np.where(live, group[rows["slots"][slots]], -1)
    arrays.update(before=before, group=g)
    for key in ("precursor", "support", "power", "pair"):
        arrays["price_" + key] = np.where(live, rows[key][slots], 0)
    path = tmp / (role + ".npz")
    with path.open("xb") as f:
        np.savez(f, **arrays)
    report.update(
        sha=io.digest(path),
        one_s=first - t,
        two_s=perf_counter() - first,
        hit2=len(second.hits),
        extended=int((g >= known).sum()),
        mass=np.exp(before).sum(2).mean(1).tolist(),
    )
    print(role, report, flush=True)
    return report


def run(tmp):
    start = perf_counter()
    _, rows = rank.load(PIN)
    doc, links, raw = rank.encode.verify.load(rank.encode.PIN)
    require(np.array_equal(rows["slots"], links["slots"][rows["order"]]), "different wide addresses")
    slots, before = acquire(rows)
    off = links["offset"]
    invalid = (slots >= 0) & (raw[off[rows["slots"][slots]]] > 128)
    slots[invalid] = -1
    physical = np.unique(rows["slots"][slots[slots >= 0]])
    values, known, extra = formula_ids(physical, raw, off)
    groups = np.full(doc["physical"], -1, np.int32)
    groups[physical] = values
    path = tmp / "extension.npy"
    with path.open("xb") as f:
        np.save(f, extra, allow_pickle=False)
    ready = perf_counter()
    print(
        "acquired",
        (slots >= 0).sum(),
        "drawings",
        len(physical),
        "extended",
        len(extra),
        "oversize",
        invalid.sum(),
        flush=True,
    )
    reports = {}
    start_row = 0
    for role in ROLES:
        info = doc["roles"][role]
        end = start_row + info["n"]
        reports[role] = project(
            role, tmp, info, slots[start_row:end], before[:, start_row:end], rows, raw, off, groups, known
        )
        start_row = end
    require(start_row == len(slots), "incomplete physical issue")
    result = dict(
        binding=binding(),
        reports=reports,
        known=known,
        extra=len(extra),
        extension=io.digest(path),
        oversize=int(invalid.sum()),
        drawings=len(physical),
        load_s=ready - start,
        project_s=perf_counter() - ready,
    )
    for source in tmp.iterdir():
        target = ROOT / source.name
        require(not target.exists(), "already issued")
        source.rename(target)
    return result


def metadata(pin, role):
    doc = read_receipt(ROOT / "inputs.json", pin)
    require(doc["binding"] == binding() and role in ROLES, "foreign writer inputs")
    record = doc["reports"][role]
    with np.load(checked(ROOT / (role + ".npz"), record["sha"]), allow_pickle=False) as f:
        return {
            k: f[k]
            for k in (
                "sid",
                "index",
                "slots",
                "owners",
                "names",
                "before",
                "group",
                "price_support",
                "price_power",
                "price_pair",
                "price_precursor",
            )
        }


def load(pin, role):
    doc = read_receipt(ROOT / "inputs.json", pin)
    require(doc["binding"] == binding() and role in ROLES, "foreign writer observations")
    record = doc["reports"][role]
    with np.load(checked(ROOT / (role + ".npz"), record["sha"]), allow_pickle=False) as f:
        v = virtual(role, f)
        slots = f["slots"]
        geo = k2.codec.k2.Inventory(*(f["two_" + key] for key in k2.FIELDS[:4]))
        second = k2.secondary._wrap(v, geo, *(f["two_" + key] for key in k2.FIELDS[4:]), pin)
    require(
        io.sha(v.source.owners) == record["owners"]
        and io.sha(slots) == record["slots"]
        and np.array_equal(v.restore(v.index), v.source.index)
        and np.array_equal(slots >= 0, v.source.index > 0),
        "changed physical order",
    )
    return v, slots, second


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as folder, usage.Scope() as scope:
        result = run(Path(folder))
    result.update(scope=scope.report(), process=usage.process())
    print({k: v for k, v in result.items() if k not in ("reports", "binding")})
    io.stamp(ROOT / "inputs.json", result)
