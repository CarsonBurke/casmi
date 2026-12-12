"""Estimate which measured donor products move, then apply to signed v13 alternatives."""

from collections import defaultdict
from functools import lru_cache
from time import perf_counter

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.special import expit
from threadpoolctl import threadpool_limits

from casmi import chem, fragments, usage
from scripts.discovery import inverse_edit_donors as d
from scripts.discovery import inverse_edit_pairs as training
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

PIN = "ead06091b706daf1ec25b069fa40f2d4b683992664dfd913467b9b646885dadf"
law = d.law
base = training.base
ROOT = d.ROOT
LIMIT = 128
H = chem.MONOISOTOPIC["H"]


def binding():
    return dict(
        contacts=PIN,
        public=base.PIN,
        unlisted=training.wide.g.donors.EDGES,
        issuer=d.binding(),
        measurement=digest(training.__file__),
        operator=digest(__file__),
        allow_promotion=False,
    )


def load():
    doc = read_receipt(ROOT / "contacts.json", PIN)
    require(doc["binding"] == d.binding(), "contact drift")
    with np.load(d.checked(ROOT / "contacts.npz", doc["file"]), allow_pickle=False) as f:
        return dict(f)


def supervised(lib):
    _, a = base.source.load(base.PIN)
    _, b = base.load(training.wide.g.donors.EDGES)
    bank, _, truth, y, _ = base.source.labels()
    r = np.unique(np.vstack([a["contacts"], b["contacts"]]), axis=0)
    order = np.argsort(truth)
    parent = order[np.searchsorted(truth[order], r[:, 1]).clip(max=len(order) - 1)]
    ok = truth[parent] == r[:, 1]
    r, parent = r[ok], parent[ok]
    # Only scans authorized under both FIT and the historical library view.
    fit = training.fit_projection.fit_rows()
    fit = fit[np.isin(fit[:, 1], bank.owners[np.unique(np.r_[r[:, 0], parent])])]
    _, i, j = np.intersect1d(fit[:, 0], lib.row, return_indices=True)
    lookup = defaultdict(list)
    for who, scan in zip(fit[i, 1], j, strict=True):
        lookup[who].append(scan)
    edges, pairs, selectors = [], [], []
    for rec, p in zip(r, parent, strict=True):
        c, sid, k, *site = rec
        for i in lookup[bank.owners[c]]:
            ion = carrier(lib.adduct[i])
            if ion is None:
                continue
            for j in lookup[bank.owners[p]]:
                if lib.adduct[i] != lib.adduct[j] or lib.negative[i] != lib.negative[j]:
                    continue
                if abs(float(lib.pmz[i]) - float(lib.pmz[j]) - law.MASS[k]) <= max(0.006, lib.pmz[i] * 3e-5):
                    pairs.append((len(edges), i, j))
        if pairs and pairs[-1][0] == len(edges):
            selectors.append((y.family[c], y.family[p]))
            edges.append((len(edges), len(edges), sid, k, *site))
    require(len(edges) > 5, "too few training links")
    ids = np.unique(selectors, return_inverse=True)[1].reshape(-1, 2)
    graph = coo_matrix((np.ones(len(ids)), tuple(ids.T)), shape=(ids.max() + 1,) * 2)
    n, groups = connected_components(graph, directed=False)
    print("pairs", len(r), len(edges), len(pairs), n, flush=True)
    return np.array(edges), np.array(pairs), groups[ids[:, 0]]


@lru_cache(maxsize=100)
def carrier(name):
    ion = chem.parse_adduct(name)
    return ion if ion is not None and ion.n_mol == 1 and abs(ion.charge) == 1 else None


def structures(fit, x, lib):
    fs = np.unique(fit[:, 2])
    names = d.physical.catalogue(fs)
    link, first = np.unique(x["pairs"][:, 0], return_index=True)
    sample = lib.row[x["pairs"][first, 2]]
    panel = d.ref.metadata.panel_spectra
    meta = d.ref.raw.source._bound(panel.LIBRARY / "meta.parquet", panel.LIBRARY_META)
    mol = pl.read_parquet(meta, columns=["mol_id"])["mol_id"].to_numpy()[sample]
    path = d.ref.raw.source._bound(panel.STRUCTURES, d.ref.metadata.panel_allowlist.STRUCTURES_SHA)
    t = (
        pl.scan_parquet(path)
        .filter(pl.col("mol_id").is_in(pl.Series(np.unique(mol)).implode()))
        .select("mol_id", "smiles")
        .collect()
    )
    names2 = pl.DataFrame(dict(mol_id=mol)).join(
        t, on="mol_id", how="left", maintain_order="left", validate="m:1"
    )["smiles"]
    idx = np.searchsorted(link, x["edges"][:, 1])
    gs = d.physical.addresses(d.physical.graph_cache(), names2)
    require(np.array_equal(gs[idx], x["edges"][:, 2]), "unaligned donor names")
    rows, select = np.unique(np.r_[fs, gs], return_index=True)
    cache = d.physical.mol_cache()
    addr = d.physical.addresses(cache, pl.concat([names, names2])[select])
    cols = cache.columns()
    native = d.physical.columns()
    valid = (addr >= 0) & (cols["status"][np.maximum(addr, 0)] < 2)
    print("cached", int(valid.sum()), len(rows), flush=True)
    return {
        s: fragment(native, s, cols, row if ok else -1) for s, row, ok in zip(rows, addr, valid, strict=True)
    }


def fragment(native, s, cols, row):
    atoms, bonds, _ = d.io.graph_arrays(native, s)
    require(len(atoms) <= LIMIT, "unsupported donor")
    if row >= 0:
        a, b = cols["frag_off"][row : row + 2]
        cuts = cols["frag_cuts"][a:b]
        b = a + int(np.searchsorted(cuts, 2, side="right"))
        lo, hi, cuts = [cols[key][a + 1 : b].copy() for key in ("frag_lo", "frag_hi", "frag_cuts")]
        mass = cols["formula_mass"][cols["formula_off"][row] + cols["frag_formula"][a + 1 : b]]
    else:
        lo, hi, cuts, _, overflow = fragments.enumerate_fragments(len(atoms), *bonds.T, 2, 32768)
        require(not overflow, "too many cuts")
        lo, hi, cuts = lo[1:].copy(), hi[1:].copy(), cuts[1:].copy()
        mass = fragments.fragment_formulas(lo, hi, atoms[:, 0], atoms[:, 2], 16, 1) @ chem.ELEMENT_MASSES
    order = np.argsort(mass)
    return mass[order], lo[order], hi[order], cuts[order]


def scans(raw, pmz):
    off, mz, power = raw

    @lru_cache(maxsize=4096)
    def extract(i):
        a, b = off[i : i + 2]
        m = mz[a:b].astype(float)
        y = power[a:b].astype(float)
        ok = (m > 0) & (m < pmz[i] - 1.5) & (y > 0)
        m, y = m[ok], y[ok]
        order = np.argsort(m)
        return m[order], np.sqrt(y[order] / max(y.sum(), 1e-20))

    return extract


def nearest(m, q, w):
    if not len(q):
        return np.zeros(len(m))
    upper = np.searchsorted(q, m)
    i = (upper - 1).clip(min=0)
    j = upper.clip(max=len(q) - 1)
    k = np.where(abs(m - q[i]) <= abs(m - q[j]), i, j)
    return np.where(abs(m - q[k]) <= np.maximum(0.003, m * 15e-6), w[k], 0)


def events(child, parent, delta):
    m, w = parent
    a = nearest(m, *child)
    b = nearest(m + delta, *child)
    keep = (a > 0) ^ (b > 0)
    # Count each parent product once. A peak with both outcomes carries no directional label.
    return m[keep], b[keep] > 0, (w * np.maximum(a, b))[keep], min(float(w @ np.maximum(a, b)), 1.0)


def site_features(m, inventory, ion, moves):
    mass, low, high, cuts = inventory
    shift = np.unique([ion.ion_mz(0), ion.charge * (H - chem.ELECTRON)])
    shifts = np.unique((shift[:, None] + H * np.arange(-3, 4)).round(8))
    pos = (m[:, None] - shifts).ravel()
    eps = np.repeat(np.maximum(0.004, 20e-6 * m), len(shifts))
    a, b = np.searchsorted(mass, pos - eps), np.searchsorted(mass, pos + eps, "right")
    # Expand only the actual sparse incidences.
    t = np.repeat(np.arange(len(a)), b - a)
    ix = np.arange(len(t)) + np.repeat(a - np.cumsum(b - a) + b - a, b - a)
    who = t // len(shifts)
    result = np.zeros((len(moves), len(m), 2))
    for k in (1, 2):
        use = cuts[ix] == k
        jj = ix[use]
        hit = who[use]
        den = np.bincount(hit, minlength=len(m)).clip(min=1)

        def inside(atom, jj=jj):
            word = low if atom < 64 else high
            return ((word[jj] >> np.uint64(atom & 63)) & np.uint64(1)).astype(float) - 0.5

        for r, (rule, u, v, _) in enumerate(moves):
            value = inside(u)
            if v >= 0 and law.RULES[rule, 0] not in (law.DROP, law.CONTRACT):
                value = (value + inside(v)) * 0.5
            result[r, :, k - 1] = np.bincount(hit, value, minlength=len(m)) / den
    return result


def blocks(edges, pairs, lib, child, parent, store):
    order = np.argsort(edges[:, 1], kind="stable")
    start = np.searchsorted(edges[order, 1], np.arange(pairs[:, 0].max() + 2))
    groups = np.argsort(pairs[:, 0], kind="stable")
    boundary = np.searchsorted(pairs[groups, 0], np.arange(len(start)))
    before = perf_counter()
    for count, link in enumerate(np.unique(pairs[:, 0])):
        if count == 32:
            print("first 32 links", perf_counter() - before, flush=True)
        e = edges[order[start[link] : start[link + 1]]]
        sid, k = e[0, 2:4]
        require(np.all(e[:, 2:4] == [sid, k]), "mixed link")
        best = -1
        chosen = None
        for _, i, j in pairs[groups[boundary[link] : boundary[link + 1]]]:
            ion = carrier(lib.adduct[j])
            if ion is None:
                continue
            m, y, w, strength = events(child(i), parent(j), law.MASS[k])
            if strength > best:
                best = strength
                chosen = m, y, w, ion, j
        if chosen is None:
            continue
        m, y, w, ion, j = chosen
        ratio = m / lib.pmz[j]
        common = np.column_stack(
            [
                np.ones(len(m)),
                ratio,
                ratio**2,
                np.full(len(m), ion.charge),
                np.full(len(m), np.sign(law.MASS[k])),
                np.full(len(m), abs(law.MASS[k]) / 20),
                np.tile(np.eye(9)[law.RULES[k, 0]], (len(m), 1)),
            ]
        )
        site = site_features(m, store[sid], ion, e[:, 3:]) if len(m) else np.zeros((len(e), 0, 2))
        yield link, e[:, 0], common, site, y, w, best


def fit(x, y, w):
    def obj(coef):
        z = x @ coef
        return float(w @ (np.logaddexp(z, 0) - y * z) + 0.05 * (coef @ coef)), x.T @ (
            w * (expit(z) - y)
        ) + 0.1 * coef

    m = minimize(obj, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
    require(m.success, m.message)
    return m.x


def learn(rows, groups):
    data = []
    for link, _, common, site, y, w, _ in rows:
        if w.sum() > 0:
            data.append(
                np.column_stack([common, site.mean(0), y, w / w.sum(), np.full(len(w), groups[link])])
            )
    table = np.vstack(data)
    x = table[:, :-3]
    y, w, g = table[:, -3:].T
    nll = np.empty((len(y), 3))
    for fold in range(5):
        test = g % 5 == fold
        z = []
        for inputs in (x[:, :-2], x):
            coef = fit(inputs[~test], y[~test], w[~test])
            z.append(inputs[test] @ coef)
        z.append(z[1] - 2 * x[test, -2:] @ coef[-2:])
        z = np.column_stack(z)
        nll[test] = np.logaddexp(z, 0) - y[test, None] * z
    learned = fit(x, y, w)
    summary = dict(
        links=len(data),
        events=len(y),
        components=len(np.unique(g)),
        nll=np.average(nll, weights=w, axis=0).tolist(),
        coef=learned.tolist(),
        assigned=float(np.average((x[:, -2:] != 0).any(1), weights=w)),
    )
    print(summary, flush=True)
    return learned, summary


def intervention(rows, n, coef):
    strength = np.zeros(n)
    best = np.full(n, -1.0)
    localization = np.zeros(n)
    for _, positions, common, sites, y, w, similarity in rows:
        ids, back = np.unique(positions, return_inverse=True)
        strength[ids] = np.maximum(strength[ids], similarity)
        if len(ids) < 2:
            continue
        base = common @ coef[:-2]
        z = base + sites @ coef[-2:]
        ll = (y * z - np.logaddexp(z, 0)) @ w
        pooled = np.bincount(back, ll) / np.bincount(back)
        take = similarity > best[ids]
        best[ids[take]] = similarity
        localization[ids[take]] = (pooled - pooled.mean())[take]
    return strength, localization, best >= 0


def issue():
    start = perf_counter()
    x = load()
    ids, q, lib = d.reference()
    fit_edges, fit_pairs, groups = supervised(lib)
    store = structures(fit_edges, x, lib)
    source = d.ref.raw.source
    peaks = source._arrays(d.ref.metadata.panel_spectra.LIBRARY, source.PHYSICAL)
    off = peaks.peak_off
    indices = np.unique(np.r_[fit_pairs[:, 1:].ravel(), x["pairs"][:, 2]])
    chosen = lib.row[indices]
    lo, hi = off[chosen], off[chosen + 1]
    ptr = np.r_[0, (hi - lo).cumsum()]
    pos = np.repeat(lo - ptr[:-1], hi - lo) + np.arange(ptr[-1])
    local = scans((ptr, peaks.mz[pos], peaks.intensity[pos]), lib.pmz[indices])

    def parent(j):
        return local(np.searchsorted(indices, j))

    print("loaded", perf_counter() - start, flush=True)
    coef, stats = learn(blocks(fit_edges, fit_pairs, lib, parent, parent, store), groups)
    rows = blocks(x["edges"], x["pairs"], lib, scans(q.native, q.pmz), parent, store)
    score = x["score"]
    strength, site, compete = intervention(rows, len(score), coef)
    present = np.isin(np.arange(len(score)), x["edges"][:, 0])
    adjustments = dict(
        base=np.zeros_like(score),
        presence=0.5 * present,
        spectral=2 * strength,
        site=4 * site,
        reverse=-4 * site,
        combined=2 * strength + 4 * site,
    )
    orders = {
        k: np.lexsort((np.arange(len(score)), -score - shift, x["owner"])) for k, shift in adjustments.items()
    }
    require(np.array_equal(orders["base"], np.arange(len(score))), "broken parity")
    path = ROOT / "movement.npz"
    with path.open("xb") as f:
        np.savez(f, **orders, compete=compete, site_delta=site, strength=strength, ids=ids)
    return dict(
        binding=binding(),
        orders=list(orders),
        file=digest(path),
        owners=sha(ids),
        fit=stats,
        active=int((abs(site) > 1e-7).sum()),
        seconds=perf_counter() - start,
    )


if __name__ == "__main__":
    with usage.Scope() as scope, threadpool_limits(limits=1):
        report = issue()
    report.update(process=usage.process(), scope=scope.report())
    print({k: v for k, v in report.items() if k != "binding"})
    d.io.stamp(ROOT / "movement.json", report)
