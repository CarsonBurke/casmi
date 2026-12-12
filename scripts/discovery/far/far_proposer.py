"""Mass-constrained bridge assembler for one isolated arm. No panel modules or global chemical lookup."""

from __future__ import annotations

import argparse
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit
from scipy import sparse

from casmi import receipt, usage
from casmi.chem import ELECTRON, ELEMENTS, MONOISOTOPIC, parse_adduct
from casmi.structure.certify import certificate, csr_of

if __package__:
    from .far_proposer_grammar import OWNER_SHA, SCAN_SHA, SITE, load_index, require, sha
else:
    # Invoked by absolute filename under python -I. Import the same audited grammar as tests.
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from scripts.discovery.far_proposer_grammar import OWNER_SHA, SCAN_SHA, SITE, load_index, require, sha

INDEX_SHA = "0164c5a046444a46438fd1707ab071ce7d86248e1060a22c0ee4c56243790f80"
HYDROGEN = MONOISOTOPIC["H"]
SIGNAL = ("measured.npz", "measured.json")
N_BIN = 250_000  # 0.02 Da bins, split by polarity and direct vs neutral loss


def centroids(scans):
    """Observed neutral masses only. Multiple distinct acquisitions are alternate constraints."""
    masses = []
    for adduct, precursor in scans.select("adduct", "precursor_mz").iter_rows():
        a = parse_adduct(adduct)
        if a is not None:
            masses.append(a.neutral_mass(precursor))
    return np.unique(masses)


def windows(centres):
    return np.maximum(0.005, centres * 15e-6)


def observations(scans):
    cols = ("precursor_mz", "adduct", "ms2_mzs", "ms2_normalized_intensities")
    for precursor, name, mzs, intensity in scans.select(*cols).iter_rows():
        a = parse_adduct(name)
        sign = -1 if a is not None and a.charge < 0 else 1
        mz = np.asarray(mzs)
        y = np.asarray(intensity)
        mask = (mz > 12) & (mz < precursor - 1.5) & (y > 0)
        yield precursor, sign, mz[mask], np.sqrt(y[mask])


def spectra(scans):
    """Square-root intensities. A scan and its neutral losses share unit norm."""
    cols, weights, starts = [], [], [0]
    for precursor, sign, mz, y in observations(scans):
        ids = np.rint(50 * np.r_[mz, precursor - mz]).astype(np.int32)
        keep = ids < N_BIN
        ids[len(mz) :] += 2 * N_BIN
        cols.append(ids[keep] + (sign < 0) * N_BIN)
        weights.append(np.tile(y, 2)[keep])
        starts.append(starts[-1] + int(keep.sum()))
    x = sparse.csr_matrix(
        (np.concatenate(weights).astype(np.float32), np.concatenate(cols), np.array(starts)),
        shape=(len(scans), 4 * N_BIN),
    )
    x.sum_duplicates()
    norm = np.sqrt(x.multiply(x).sum(axis=1).A1)
    x.data /= np.repeat(np.maximum(norm, 1e-12), np.diff(x.indptr))
    return x


def owner_index(scans):
    groups = scans["molecule_id"].unique(maintain_order=True)
    number = {name: i for i, name in enumerate(groups)}
    return groups, np.asarray([number[name] for name in scans["molecule_id"]], np.int32)


def prepare_spectra(fit, destination):
    """Cache only training features. No test-side transforms shared across the two issuers."""
    scans, labels = fit / "scans.parquet", fit / "owners.parquet"
    require(sha(scans) == SCAN_SHA and sha(labels) == OWNER_SHA, "unbound fit")
    raw = pl.read_parquet(scans)
    owners, owner = owner_index(raw)
    require(owners.equals(pl.read_parquet(labels, columns=["molecule_id"])["molecule_id"]), "owner order")
    x = spectra(raw)
    path, proof = (destination / f for f in SIGNAL)
    require(not path.exists() and not proof.exists(), "new signal destination required")
    np.savez(path, data=x.data, indices=x.indices, indptr=x.indptr, owner=owner)
    receipt.write(
        proof, {"scans": SCAN_SHA, "owners": OWNER_SHA, "signal": sha(path), "builder": sha(Path(__file__))}
    )
    return sha(proof)


def donor_cosines(raw, archive):
    """Best observed scan pair by owner. Sparse reduction precedes the dense owner matrix."""
    _, qi = owner_index(raw)
    with np.load(archive) as z:
        ti = z["owner"]
        train = sparse.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=(len(ti), 4 * N_BIN))
    match = (spectra(raw) @ train.T).tocoo()
    best = np.zeros((qi.max() + 1, ti.max() + 1), np.float32)
    np.maximum.at(best, (qi[match.row], ti[match.col]), match.data)
    return best


@njit(cache=True)
def _record(grid, candidate, intensity, weights):
    for k, x in enumerate(candidate):
        tolerance = max(0.006, x * 20e-6)
        lo = np.searchsorted(grid, x - tolerance)
        hi = np.searchsorted(grid, x + tolerance, side="right")
        for j in range(lo, hi):
            weights[j] = max(weights[j], intensity[k])


def support(scans, grid):
    """Ion from an open part R or hydrogen transfer, and neutral losses R+H or R-H."""
    direct = np.zeros(len(grid))
    loss = np.zeros(len(grid))
    for precursor, sign, mz, y in observations(scans):
        if not len(y):
            continue
        y = y / y.max()
        for displacement in (0.0, 2 * sign * HYDROGEN):
            _record(grid, mz + sign * ELECTRON - displacement, y, direct)
        for displacement in (-HYDROGEN, HYDROGEN):
            _record(grid, precursor - mz - displacement, y, loss)
    return 3 * direct + 2 * loss


@njit(cache=True)
def _pair_ranges(mass, centres):
    """One sorted union of all precursor windows. Enumerate each unordered pair once."""
    n = len(mass)
    rows = np.empty((len(centres) * n, 3), np.int64)
    num = 0
    total = 0
    for i in range(n):
        left = mass[i]
        last = i
        if 2 * left > centres[-1] + max(0.005, centres[-1] * 15e-6):
            break
        for centre in centres:
            tol = max(0.005, centre * 15e-6)
            lo = max(last, np.searchsorted(mass, centre - tol - left))
            hi = np.searchsorted(mass, centre + tol - left, side="right")
            if hi <= lo:
                continue
            rows[num, 0] = i
            rows[num, 1] = lo
            rows[num, 2] = hi
            num += 1
            total += hi - lo
            last = hi
    return rows[:num], total


@njit(cache=True)
def _score(ranges, size, mass, centres, atom, allowed, side, donor):
    """Keep a score per legal arc, with no molecule materialisation in the search."""
    score = np.empty(size)
    pair = np.empty(size, np.int64)
    k = 0
    for i, lo, hi in ranges:
        for j in range(lo, hi):
            total = mass[i] + mass[j]
            error = 1e20
            for centre in centres:
                error = min(error, abs(total - centre) / max(0.005, centre * 15e-6))
            # A side carries more of the donor's spectral information when it is large.
            analog = np.sqrt(mass[i] / total) * donor[i] + np.sqrt(mass[j] / total) * donor[j]
            observed = ((allowed[i] >> atom[j]) & 1) + ((allowed[j] >> atom[i]) & 1)
            bridge = 1.0 * observed - 2.0 * (atom[i] != 0 and atom[j] != 0)
            score[k] = side[i] + side[j] + 5 * analog + bridge - 2 * error**2
            pair[k] = i * len(mass) + j
            k += 1
    return score, pair


@lru_cache(maxsize=2048)
def decode(raw):
    """The grammar marks a single site in the rooted canonical certificate."""
    vec = np.frombuffer(raw, np.uint32).astype(np.int64)
    n = vec[0]
    label = vec[1 : n + 1]
    (root,) = np.flatnonzero(label & SITE)
    label[root] ^= SITE
    rows, kind = np.divmod(vec[n + 1 :], 8)
    ends = np.column_stack(np.divmod(rows, n))
    return int(root), label, ends, kind


def atom_text(v):
    element = ELEMENTS[v & 15]
    if v & (1 << 14):
        element = element.lower()
    h = (v >> 4) & 15
    q = ((v >> 8) & 63) - 16
    hydrogen = "" if not h else "H" if h == 1 else f"H{h}"
    charge = "" if q == 0 else "+" if q == 1 else "-" if q == -1 else f"{q:+d}"
    return f"[{element}{hydrogen}{charge}]"


@lru_cache(maxsize=8192)
def spelling(raw):
    """A complete rooted side. All branches close back at the open atom before joining."""
    root, label, ends, kind = decode(raw)
    edges = [[] for _ in label]
    for (a, b), bond in zip(ends.tolist(), kind.tolist(), strict=True):
        edges[a].append((b, bond))
        edges[b].append((a, bond))
    visited = {}
    tree = [[] for _ in label]
    rings = ["" for _ in label]
    symbols = ("", "-", "=", "#", ":")

    def visit(v, previous):
        visited[v] = len(visited)
        for w, bond in edges[v]:
            if w not in visited:
                tree[v].append((w, bond))
                visit(w, v)
            elif w != previous and visited[w] < visited[v]:
                links.append((v, w, bond))

    links = []
    visit(root, -1)
    require(len(visited) == len(label) and len(links) < 100, "unwritable drawing")
    for number, (a, b, bond) in enumerate(links, 1):
        token = str(number) if number < 10 else f"%{number}"
        rings[a] += token
        rings[b] += symbols[bond] + token

    def text(v):
        return (
            atom_text(int(label[v]))
            + rings[v]
            + "".join(f"({symbols[bond]}{text(w)})" for w, bond in tree[v])
        )

    return text(root)


def product(a, b):
    return spelling(a) + "-" + spelling(b)


def identity(a, b):
    """Merge attachment histories reaching the same drawn graph before consuming rank slots."""
    ai, al, ae, ak = decode(a)
    bi, bl, be, bk = decode(b)
    labels = np.concatenate((al, bl))
    ends = np.vstack((ae, be + len(al), [[ai, bi + len(al)]]))
    kind = np.concatenate((ak, bk, [1]))
    canon = certificate(labels, *csr_of(len(labels), ends, kind))
    require(len(canon), "uncertified product")
    return canon.tobytes()


def ordered(score, pairs, drawings, limit=25):
    """Partial sort with all cutoff ties included. Order equal scores by ascending route id."""
    take = limit * 2
    n = len(drawings)
    while True:
        if take >= len(score):
            subset = np.arange(len(score))
        else:
            cutoff = np.partition(score, -take)[-take]
            subset = np.flatnonzero(score >= cutoff)
        selected = {}
        for i in subset[np.lexsort((pairs[subset], -score[subset]))]:
            left, right = divmod(int(pairs[i]), n)
            a, b = drawings[left], drawings[right]
            selected.setdefault(identity(a, b), (left, right))
            if len(selected) == limit:
                break
        if len(selected) == limit or len(subset) == len(score):
            return list(selected.values())
        take *= 2


class Search:
    def __init__(self, table):
        self.mass = table["mass"].to_numpy()
        self.drawings = table["drawing"].to_list()
        self.atom = table["atom"].to_numpy()
        self.allowed = table["partners"].to_numpy()
        count = table["owners"].list.len().to_numpy()
        self.prior = 0.35 * np.minimum(5.0, np.log(count.astype(np.float64)))
        self.idx = table["owners"].explode(empty_as_null=False).to_numpy()
        self.off = np.cumsum(count, dtype=np.int64) - count
        self.grid, self.rep = np.unique(self.mass, return_inverse=True)

    def propose(self, scans, cosine):
        centres = centroids(scans)
        if not len(centres):
            return [], 0
        donor = np.maximum.reduceat(cosine[self.idx], self.off)
        side = self.prior + support(scans, self.grid)[self.rep]
        ranges, size = _pair_ranges(self.mass, centres)
        scores, pairs = _score(ranges, size, self.mass, centres, self.atom, self.allowed, side, donor)
        routes = ordered(scores, pairs, self.drawings)
        return [product(self.drawings[a], self.drawings[b]) for a, b in routes], size


def issue(root, destination, signal):
    """One isolated run. Only opaque IDs, physical scans and the signed training projection."""
    import json

    require(
        {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
        == {
            "fit/owners.parquet",
            "fit/scans.parquet",
            "fit/parts.parquet",
            "fit/index.json",
            "test.parquet",
            "fit/measured.npz",
            "fit/measured.json",
        }
        and not any(p.is_symlink() for p in root.rglob("*")),
        "unapproved input file",
    )
    fit = root / "fit"
    archive, proof = (fit / f for f in SIGNAL)
    require(sha(proof) == signal, "unknown measurements")
    require(
        json.loads(proof.read_bytes())
        == {
            "scans": SCAN_SHA,
            "owners": OWNER_SHA,
            "signal": sha(archive),
            "builder": sha(Path(__file__)),
        },
        "corrupt measured spectra",
    )
    require(
        sha(fit / "owners.parquet") == OWNER_SHA and sha(fit / "scans.parquet") == SCAN_SHA, "changed fit"
    )
    query = root / "test.parquet"
    metadata = {
        "casmi.raw": sha(query),
        "casmi.fit_scans": SCAN_SHA,
        "casmi.fit_owners": OWNER_SHA,
        "index": INDEX_SHA,
        "signal": signal,
        "issuer": sha(Path(__file__)),
    }
    raw = pl.read_parquet(query)
    names, _ = owner_index(raw)
    donors = donor_cosines(raw, archive)
    search = Search(load_index(fit, INDEX_SHA))
    responses, counts = [], []
    for scans, sim in zip(raw.partition_by("molecule_id", maintain_order=True), donors, strict=True):
        proposals, size = search.propose(scans, sim)
        responses.append(proposals)
        counts.append(size)
    answers = pl.DataFrame(
        {"molecule_id": names, "smiles": responses},
        schema={"molecule_id": pl.String, "smiles": pl.List(pl.String)},
    )
    require(answers.height == 739 and not destination.exists(), "response contract")
    answers.write_parquet(destination, metadata=metadata)
    output = {
        **metadata,
        "proposal": sha(destination),
        "routes": counts,
        "process": usage.process(),
    }
    receipt.write(destination.with_suffix(".json"), output)
    print(output["process"], "routes", sum(counts), np.quantile(counts, [0, 0.5, 1]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("signal")
    args = cli.parse_args()
    issue(args.root, args.output, args.signal)
