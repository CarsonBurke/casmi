"""Transfer signed whole-molecule neighborhood evidence without changing admission or source odds."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from numba import njit

from casmi import usage
from casmi.compile_cache import grant
from casmi.structure import pickled
from scripts.discovery import duplex_regate_writer as duplex
from scripts.discovery import valence_law_fit as fit
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_valence_global_20261212")
LAW = "97182dc9f7f4b79e5ccb741ac98c8a696f671e8fa58a14b1ff63c6a982ab8bc8"
law = fit.law
src = law.sealed.src
io = src.io
SETS = dict(
    duplex="d3586493c634aeb355bce8d1952b4f9c923190527d13e5ec7ccfb9c3ed31219e", balanced=src.transfer.PRICES
)
ARMS = ("db", "external", "half", "quarter", "full", "paired", "only_db", "only_c", "only_w")
PAIRS = tuple((k, "external") for k in ARMS[2:])
FIELDS = ("atom_off", "atom", "bond_off", "bond", "bond_feat")


def binding():
    return dict(
        program=digest(__file__),
        law=LAW,
        features=fit.PIN,
        projection=digest(law.__file__),
        sources=SETS,
        graph=src.observed_writer_control.GRAPH,
        arms=list(ARMS),
        promotion=False,
    )


def exposure(system, role):
    pin = SETS[system]
    return (duplex if system == "duplex" else src.transfer.incumbent).sealed(role, pin)


def columns(system, role):
    root = duplex.ROOT if system == "duplex" else io.ROOT
    pin = read_receipt(root / "prices.json", SETS[system])["reports"][role]["render"]
    doc = read_receipt(root / role / "render.json", pin)
    return vars(io.load(root / role / "columns.npz", doc["graph"]))


@njit(cache=True)
def restore(tags, frequency):
    keys = np.zeros(1 << 21, np.uint64)
    counts = np.zeros((len(keys), 2), np.int32)
    if len(tags) * 2 >= len(keys):
        raise ValueError("index capacity")
    for j, t in enumerate(tags):
        k = law.slot(keys, t)
        if keys[k] or frequency[j] <= 0 or not t:
            raise ValueError("invalid or duplicate environment")
        keys[k] = t
        counts[k, 0] = frequency[j]
    return keys, counts


def issue(root):
    lock = read_receipt(fit.ROOT / "prices.json", LAW)
    require(lock["features"] == fit.PIN and lock["code"] == digest(fit.__file__), "changed coefficients")
    beta = np.array(lock["coef"])[[1, 3], 1 : 1 + law.DEPTH * law.TERMS]
    (keys, counts), _, _ = law.vocabulary()
    present = keys != 0
    tags = keys[present]
    freq = counts[present].sum(1, dtype=np.int32)
    require(
        len(tags) == read_receipt(fit.ROOT / "evidence" / "receipt.json", fit.PIN)["vocabulary"],
        "new graph set",
    )
    with (root / "chemistry.npz").open("xb") as f:
        np.savez_compressed(f, tags=tags, frequency=freq, beta=beta)
    vocab = restore(tags, freq)
    return (*vocab, beta), digest(root / "chemistry.npz")


@njit(cache=True, nogil=True)
def project(ao, atoms, bo, edges, flags, rows, keys, counts, beta):
    out = np.zeros((len(rows), 2), np.float64)
    values = np.empty(1 + law.DEPTH * law.TERMS, np.float64)
    for j, r in enumerate(rows):
        atom = atoms[ao[r] : ao[r + 1]]
        z = np.empty(len(atom), np.int64)
        for i in range(len(z)):
            z[i] = (
                pickled.ATOMIC_NUMBERS[atom[i, 0]] + ((16 + int(atom[i, 3])) << 8) + (int(atom[i, 2]) << 13)
            )
        a, b = bo[r], bo[r + 1]
        law.contexts(z, edges[a:b], flags[a:b, 0], keys, counts, 2, False, values)
        for k in range(beta.shape[1]):
            out[j, 0] += beta[0, k] * values[k + 1]
            out[j, 1] += beta[1, k] * values[k + 1]
    return out


def read(columns, rows, bank, pool):
    require(not columns["status"][rows].any(), "unavailable drawing")
    args = tuple(columns[k] for k in FIELDS)

    def batch(offset):
        return project(*args, rows[offset : offset + 2048], *bank)

    if not len(rows):
        return np.empty((0, 2))
    return np.concatenate(list(pool.map(batch, range(0, len(rows), 2048))))


def transfer(price, group, signal):
    n, width = price.shape
    require(
        width == 384 and group.shape == price.shape and signal.shape == (*price.shape, 2),
        "wrong support shape",
    )
    r, c = np.nonzero(np.isfinite(price))
    old = price[r, c]
    require((group[r, c] >= 0).all() and np.isfinite(signal[r, c]).all(), "invalid active position")
    key = 3 * (r * (int(group.max()) + 1) + group[r, c]) + c // 128
    order = np.lexsort((-old, key))
    scores = []
    for k, w in ((0, 0.5), (0, 0.25), (0, 1.0), (1, 0.5)):
        loc = np.lexsort((-(old + w * signal[r, c, k]), key))
        z = price.copy()
        z[r[loc], c[loc]] = old[order]
        scores.append(z)
    for j in range(3):
        z = price.copy()
        z[:, 128 * j : 128 * (j + 1)] = scores[0][:, 128 * j : 128 * (j + 1)]
        scores.append(z)
    return np.stack(scores)


def run(folder):
    start = perf_counter()
    bank, pin = issue(folder)
    exposures = {(system, role): exposure(system, role) for system in SETS for role in io.ROLES}
    # Every catalogue address projected once across systems and role-specific tables.
    all_sid = np.unique(np.concatenate([db.sid[db.sid >= 0] for db, _, _ in exposures.values()]))
    ctrl = src.observed_writer_control
    base = src.observed_writer_inventory.join(
        src.observed_sites.ordered(ctrl.mount.CATALOGUE / "graph", all_sid, ctrl.GRAPH)
    )
    ready = perf_counter()
    reports = {}
    generated = {}
    generated_table = []
    with ThreadPoolExecutor(grant()) as pool:
        first = np.arange(0, len(all_sid), 64)
        rest = np.setdiff1d(np.arange(len(all_sid)), first)
        db_score = np.empty((len(all_sid), 2))
        db_score[first] = read(base, first, bank, pool)
        profile = perf_counter() - ready
        print("profile", len(first), profile, "setup", ready - start, flush=True)
        require(profile < 24, "unexpected projection cost")
        db_score[rest] = read(base, rest, bank, pool)
        del base
        for (system, role), (db, x, p) in exposures.items():
            t = perf_counter()
            signal = np.zeros((*p.external.shape, 2))
            live = db.sid >= 0
            signal[:, :128][live] = db_score[np.searchsorted(all_sid, db.sid[live])]
            gx = x.index
            active = np.isfinite(p.external[:, 128:])
            keep, reverse = np.unique(gx[active], return_inverse=True)
            require((keep > 0).all(), "generated pad with finite price")
            raw = memoryview(x.raw)
            addresses = np.empty(len(keep), np.int32)
            current = len(generated)
            for k, i in enumerate(keep):
                word = bytes(raw[x.off[i] : x.off[i + 1]])
                addresses[k] = generated.setdefault(word, len(generated))
            fresh = addresses >= current
            require(
                np.array_equal(addresses[fresh], np.arange(current, len(generated))), "nonunique spelling"
            )
            c = columns(system, role)
            projected = read(c, keep[fresh].astype(np.int64) - 1, bank, pool)
            generated_table.append(projected)
            signal[:, 128:][active] = np.concatenate(generated_table)[addresses[reverse]]
            measured = perf_counter()
            scores = transfer(p.external, p.group, signal)
            key = system + "_" + role
            reports[key] = dict(
                owners=sha(db.owners),
                slots=sha(p.external),
                fresh=len(projected),
                known=int((~fresh).sum()),
                projection=measured - t,
                payload=io.save(folder / (key + ".npz"), scores=scores, signal=signal),
                time=perf_counter() - t,
            )
            print(key, reports[key], flush=True)
            del c, scores, signal
    return dict(
        binding=binding(),
        asset=pin,
        bytes=(folder / "chemistry.npz").stat().st_size,
        setup=ready - start,
        profile=profile,
        elapsed=perf_counter() - start,
        db=len(all_sid),
        novel=len(generated),
        reports=reports,
    )


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    with usage.Scope() as scope, TemporaryDirectory(dir=ROOT) as tmp:
        folder = Path(tmp) / "transfer"
        folder.mkdir()
        io.publish(folder / "receipt.json", scope, **run(folder))
        folder.rename(ROOT / "transfer")
