"""FIT only. Local open-bridge likelihood statistics, observed ions and menu evidence."""

from pathlib import Path
from time import perf_counter

import numpy as np
from numba import njit
from scipy.special import logsumexp

from casmi import usage
from casmi.chem import ELECTRON, ELEMENT_MASSES
from casmi.eval.transfer import checked
from casmi.structure import certify
from scripts.discovery import rel_ions
from scripts.discovery import valence_assembly_audit as audit
from scripts.discovery import valence_assembly_issue as issue
from scripts.discovery import valence_assembly_proof as proof
from scripts.discovery.refit_model_data import require
from scripts.discovery.rotation_grade_issue import read_receipt

io = proof.io
ROOT = Path("data/tmp/discovery_valence_junction_20261212")
ISSUE = "b33b8f9a7622445d06776dd3f9628013285231ef043ae5f4e04f62f20c83e6cd"
PROOF = "c8d0b6661417e114350f5af18400d78d3531a04dfae6b9068e47be274fb10079"
CONTEXTS = ((0, 0), (1, 1), (2, 2), (1, 0), (2, 1), (3, 0), (3, 1), (3, 2))
NATIVE = (
    "z",
    "margin",
    "relative",
    "mass",
    "catalogue_top",
    "catalogue_gap",
    "catalogue_mass",
    "log_rank",
    "log_menu",
    "assembled_top",
    "assembled_gap",
    "assembled_mass",
    "consensus",
)
CHEMISTRY = (
    "small",
    "balance",
    "frequency",
    "rarest",
    "popular",
    "recurrence",
    *(f"pair_{i}_{j}_{stat}" for i, j in CONTEXTS for stat in ("max", "min", "seen")),
)
PHYSICAL = tuple(f"{mode}_{k}" for mode in ("product", "loss") for k in ("max", "min", "count", "strong"))
NAMES = NATIVE + CHEMISTRY + PHYSICAL


def binding():
    return dict(
        source=io.digest(__file__),
        issue=ISSUE,
        proof=PROOF,
        ions=rel_ions.FIT,
        bank=audit.BANK,
        archive=audit.bank.ARCHIVE,
        catalogue=audit.pins.FIT,
        role="fit",
        names=list(NAMES),
        allow_evaluation=False,
        allow_promotion=False,
    )


@njit(cache=True)
def signatures(raw, off, keys):
    """WL features of the atom facing the cut. Hashes never represent identities."""
    out = np.zeros((len(off) - 1, 3), np.uint64)
    for k in keys:
        x = raw[off[k] : off[k + 1]]
        n = x[0]
        z = x[1 : n + 1].astype(np.uint64)
        root = -1
        for j in range(n):
            if z[j] >= io.PORT:
                if root >= 0 or z[j] >= 2 * io.PORT:
                    raise ValueError("multiple exposed sites")
                z[j] -= np.uint64(io.PORT)
                root = j
        if root < 0:
            raise ValueError("missing attachment")
        out[k, 0] = z[root]
        for r in range(1, 3):
            nxt = np.empty_like(z)
            for j in range(n):
                nxt[j] = certify._mix(z[j])
            for t in x[n + 1 :]:
                edge, bond = divmod(t, certify.BOND_LABELS)
                u, v = divmod(edge, n)
                nxt[u] += certify._mix(z[v] ^ (np.uint64(bond) << np.uint64(56)))
                nxt[v] += certify._mix(z[u] ^ (np.uint64(bond) << np.uint64(56)))
            z = nxt
            out[k, r] = z[root]
    return out


def encode(table):
    links = table["terminal"][:, :2]
    keys = np.unique(links)
    raw = signatures(table["data"], table["off"], keys)
    shape = np.zeros((len(raw), 4), np.int64)
    for j in range(3):
        shape[keys, j] = np.unique(raw[keys, j], return_inverse=True)[1]
    shape[:, 3] = np.arange(len(raw))
    return shape


def pair_features(shape, train, query):
    """Every bond contributes two possible orientations. Retain neither molecule IDs nor vocabulary ranks."""
    base = len(shape)
    a, b = train.T
    u, v = query.T
    out = np.empty((len(query), len(CONTEXTS), 3), np.float32)
    for k, (i, j) in enumerate(CONTEXTS):
        keys = np.concatenate((shape[a, i] * base + shape[b, j], shape[b, i] * base + shape[a, j]))
        alphabet, counts = np.unique(keys, return_counts=True)
        proposals = np.stack([shape[u, i] * base + shape[v, j], shape[v, i] * base + shape[u, j]])
        pos = np.minimum(alphabet.searchsorted(proposals), len(alphabet) - 1)
        observed = np.where(alphabet[pos] == proposals, counts[pos], 0)
        high, low = observed.max(0), observed.min(0)
        out[:, k, 0] = np.log1p(high)
        out[:, k, 1] = np.log1p(low)
        out[:, k, 2] = (observed > 0).mean(0)
    return out.reshape(len(query), -1)


@njit(cache=True)
def marks(ions, owners, target, h, electron):
    """Net H shifts of up to two on each exposed branch, independent of precursor ionization."""
    out = np.zeros((len(target), 8), np.float32)
    for i in range(len(target)):
        for j in range(2):
            a, b = target[i, 0], target[i, 1]
            left = right = count = strong = 0.0
            for peak in ions[owners[i]]:
                if peak[0] <= 0:
                    continue
                m = peak[0] + electron * peak[7] if j == 0 else peak[1]
                x, y = m - a, m - b
                hit_a = abs(x) < 2.1 and abs(x - h * round(x / h)) <= 0.01
                hit_b = abs(y) < 2.1 and abs(y - h * round(y / h)) <= 0.01
                if hit_a or hit_b:
                    w = np.sqrt(peak[3])
                    left += w * hit_a
                    right += w * hit_b
                    strong = max(strong, w)
                    count += 1.0
            out[i, 4 * j] = np.log1p(max(left, right))
            out[i, 4 * j + 1] = np.log1p(min(left, right))
            out[i, 4 * j + 2] = np.log1p(count)
            out[i, 4 * j + 3] = strong
    return out


def competition(z):
    top = np.partition(z, -2, axis=1)[:, -2:]
    high = top[:, 1]
    gap = np.where(np.isfinite(top[:, 0]), high - top[:, 0], 0.0)
    mass = logsumexp(z, axis=1) - high
    return high, gap, mass


def features(table, bank, tape, projected, menu, ions, shape, rows):
    who = tape["who"][rows]
    role = table["route"][who]
    refs = tape["refs"][rows]
    direct = refs[:, 0]
    valid = direct >= 0
    r, c = np.nonzero(valid)
    pairs = tape["recipe"][direct[valid], 1:3]
    sid = menu.sid[who]
    db = np.where(sid >= 0, menu.scores[who], -np.inf)
    price = tape["price"][rows, 0]
    tags = np.where(refs >= 0, projected["values"][refs, 0], 0)
    matched = proof.positions(projected["native"][rows], tags[:, 0], valid) >= 0
    consensus = proof.positions(tags[:, 1], tags[:, 0], valid) >= 0
    high, gap, mass = competition(db)
    top, width, volume = competition(price)
    z = price[valid]
    native = np.column_stack(
        (
            z,
            z - high[r],
            z - top[r],
            z - high[r] - mass[r],
            high[r],
            gap[r],
            mass[r],
            np.log1p(c),
            np.log((sid >= 0).sum(1)[r]),
            top[r],
            width[r],
            volume[r],
            consensus[valid],
        )
    )
    index = np.full(len(shape), -1, np.int32)
    index[bank["keys"]] = np.arange(len(bank["keys"]))
    parts = index[pairs]
    count = bank["counts"][role[r, None], parts]
    require((parts >= 0).all() and (count > 0).all(), "receiver-only terminal")
    size = table["data"][table["off"][pairs]]
    small = size.min(1)
    rep = np.sort(np.log(count), axis=1)
    individual = np.column_stack((small, small / size.sum(1), rep.sum(1), rep, (count > 1).sum(1)))
    local = np.empty((len(r), len(CONTEXTS) * 3), np.float32)
    donors = np.repeat(table["route"], np.diff(table["terminal_off"]))
    for half in (0, 1):
        accept = role[r] == half
        observed = table["terminal"][donors != half, :2]
        local[accept] = pair_features(shape, observed, pairs[accept])
    masses = bank["inventory"][:, :16].astype(float) @ ELEMENT_MASSES
    # Compute ion marks once per distinct query and unordered composition pair.
    values = np.sort(masses[parts], axis=1)
    key = np.rec.fromarrays((r, values[:, 0], values[:, 1]), names=("owner", "a", "b"))
    _, chosen, back = np.unique(key, return_index=True, return_inverse=True)
    physical = marks(ions.values, who[r[chosen]], values[chosen], ELEMENT_MASSES[1], ELECTRON)
    x = np.empty((len(r), len(NAMES)), np.float32)
    cursor = 0
    for segment in (native, individual, local, physical[back]):
        x[:, cursor : cursor + segment.shape[1]] = segment
        cursor += segment.shape[1]
    require(cursor == len(NAMES) and np.isfinite(x).all(), "invalid feature")
    return dict(x=x, rows=rows[r] * issue.K + c, duplicate=matched[valid]), len(chosen)


def run():
    start = perf_counter()
    tape = issue.load(ISSUE)
    projected = proof.load(PROOF, ISSUE)
    table = audit.va.load(audit.bank.ARCHIVE)
    bank = audit.bank.load(audit.BANK)
    menu = audit.fit_structure_issue.load_fit()
    ions = rel_ions.load_fit()
    require(
        np.array_equal(menu.owners, ions.owners) and np.array_equal(ions.owners, table["owners"]),
        "crossed owners",
    )
    shape = encode(table)
    ready = perf_counter()
    profile = issue.products.s.sample(issue.price.caps.load(issue.price.PLAN)[0])
    sample, n = features(table, bank, tape, projected, menu, ions, shape, profile)
    t = perf_counter()
    print(
        "Profile", len(profile), len(sample["x"]), n, "setup", ready - start, "compute", t - ready, flush=True
    )
    rest, k = features(
        table, bank, tape, projected, menu, ions, shape, np.setdiff1d(np.arange(len(tape["who"])), profile)
    )
    result = {name: np.concatenate((sample[name], rest[name])) for name in sample}
    require(
        np.array_equal(np.sort(result["rows"]), np.flatnonzero(tape["refs"][:, 0] >= 0)),
        "partial proposal coverage",
    )
    path = ROOT / "evidence.npz"
    with path.open("xb") as f:
        np.savez(f, **result, who=tape["who"], native=tape["price"][:, 0])
    return dict(
        binding=binding(),
        sha=io.digest(path),
        setup_s=ready - start,
        profile_s=t - ready,
        elapsed=perf_counter() - start,
        offers=len(result["x"]),
        duplicates=int(result["duplicate"].sum()),
        distinct_mass_pairs=n + k,
    )


def load(pin):
    report = read_receipt(ROOT / "evidence.json", pin)
    require(report["binding"] == binding(), "changed junction evidence")
    with np.load(checked(ROOT / "evidence.npz", report["sha"]), allow_pickle=False) as f:
        return dict(f)


if __name__ == "__main__":
    with usage.Scope() as scope:
        result = run()
    result.update(scope=scope.report(), process=usage.process())
    print({k: v for k, v in result.items() if k != "binding"})
    io.stamp(ROOT / "evidence.json", result)
