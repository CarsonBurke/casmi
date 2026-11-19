"""Write the bond between two rooted fragments independently retrieved from an unidentified spectrum."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from collections import defaultdict
from functools import cache
from pathlib import Path

import numpy as np
import polars as pl
from rdkit.Chem import GetPeriodicTable
from scipy.optimize import minimize

from casmi.chem import ELECTRON, ELEMENTS, MONOISOTOPIC, parse_formula
from casmi.generate.products import SeedGraphs, smiles_hash
from casmi.usage import Scope, process

AGENTS = Path("tmp/aligned_20261116/agents")
V3 = "0dd228c5a627d31e4a41eba951837e7188504938d6cd03b67b58c9f9d3d1f0c6"
FEATURES = [
    "weaker_donor",
    "stronger_donor",
    "weaker_count",
    "stronger_count",
    "small_fraction",
    "high_peak",
    "low_peak",
    "supported_sides",
]
# Ten bits per count prevent carries when joining pieces of <512 atoms each.
_PERIODIC = GetPeriodicTable()
ATOM_MASS = {_PERIODIC.GetElementSymbol(i): _PERIODIC.GetMostCommonIsotopeMass(i) for i in range(1, 119)}
ATOM_MASS.update(MONOISOTOPIC)
ATOMS = dict.fromkeys([*ELEMENTS, *ATOM_MASS])
SHIFTS = {e: 10 * i for i, e in enumerate(ATOMS)}
CHARGE_UNIT = 1 << (10 * len(SHIFTS))
ROOT_ATOM = re.compile(r"^\*(\[[^\]]+\]|Cl|Br|[BCNOFPSIcnopsb])")


def write_bond(a, b):
    """Write a single bond between the two marked atoms; internal ring labels can be reused after the dot."""

    def root(s, label):
        match = ROOT_ATOM.match(s)
        if match is None or s.count("*") != 1 or "%99" in s:
            raise ValueError(f"unsupported marked SMILES {s!r}")
        return match[1] + label + s[match.end() :]

    return root(a, "-%99") + "." + root(b, "%99")


@cache
def formula_code(formula):
    counts = parse_formula(formula)
    if any(n < 0 or n >= 512 for n in counts.values()):
        raise ValueError(formula)
    suffix = re.search(r"([+-])(\d*)$", formula)
    charge = (1 if suffix[1] == "+" else -1) * int(suffix[2] or "1") if suffix else 0
    return sum(n << SHIFTS[e] for e, n in counts.items()) + charge * CHARGE_UNIT


def mmap(path, name):
    return np.load(path / (name + ".npy"), mmap_mode="r")


class CutTable:
    def __init__(self, data, mol):
        self.graphs = SeedGraphs(data / "decoys/reach/splits/graphs")
        self.row = self.graphs.find_hashes(np.fromiter(map(smiles_hash, mol["smiles"]), np.uint64))
        self.off, self.core, self.core_names = self.graphs.coded["core"]
        self.fi, self.formulas = self.graphs.coded["formula"][1:]
        self.heavy = self.graphs.lists["atoms"][1]
        self.info = {}
        self.form_info = cache(self._form_info)
        self.pieces = cache(self._pieces)

    def _form_info(self, fid):
        f = self.formulas[fid].as_py()
        return formula_code(f), sum(ATOM_MASS[e] * n for e, n in parse_formula(f).items())

    def _pieces(self, mid):
        row = self.row[mid]
        if row < 0:
            return ()
        a, b = self.off[row : row + 2]
        ids, inds = np.unique(self.core[a:b], return_index=True)
        out = ids.tolist()
        # SeedGraphs stores certify.atom_label's exact atom charges. A neutral donor
        # may have oppositely charged pieces, so the whole-graph charge cannot stand in.
        atom_charge = ((self.graphs._get("label", row).astype(np.int32, copy=False) >> 8) & 31) - 16
        cut_charge = self.graphs.seed(row).keep @ atom_charge if atom_charge.any() else None
        for i, offset in zip(out, inds.tolist(), strict=True):
            if i not in self.info:
                fid = int(self.fi[a + offset])
                code, mass = self.form_info(fid)
                if cut_charge is not None:
                    code += int(cut_charge[offset]) * CHARGE_UNIT
                self.info[i] = code, mass, int(self.heavy[a + offset])
        return out

    def truth_seams(self, mid):
        row = self.row[mid]
        if row < 0:
            return set()
        a, b = self.off[row : row + 2]
        ids = self.core[a:b].tolist()
        local = {self.core_names[int(i)].as_py(): int(i) for i in set(ids)}
        subs = self.graphs._names("sub", a, b)
        return {tuple(sorted((i, local[s]))) for i, s in zip(ids, subs, strict=True) if s in local}


class Bag:
    def __init__(self, store, rows):
        self.peaks = []
        off, mz, w, pmz, charge = store
        for r in rows:
            sl = slice(off[r], off[r + 1])
            pos = np.argsort(mz[sl])
            x, y = mz[sl][pos], w[sl][pos]
            keep = x < pmz[r] - 1.6
            if keep.any():
                self.peaks.append((x[keep], y[keep] / max(1.0e-10, y[keep].max()), int(np.sign(charge[r]))))
        self.peak = cache(self._peak)

    def _peak(self, mass):
        result = 0.0
        for x, y, s in self.peaks:
            t = mass + (np.arange(-1, 2) + s) * MONOISOTOPIC["H"] - s * ELECTRON
            tol = np.maximum(0.003, t * 0.00003)
            lo, hi = np.searchsorted(x, t - tol), np.searchsorted(x, t + tol, side="right")
            result = max(result, *(float(y[a:b].max(initial=0)) for a, b in zip(lo, hi, strict=True)))
        return result


def products(table, target, donors, bag):
    """Index complementary piece formulas; both supporting donor identities must be different."""
    support = {}
    by_formula = defaultdict(list)
    for rank, m in enumerate(donors):
        for piece in table.pieces(m):
            if piece in support:
                support[piece].append(rank)
            else:
                support[piece] = [rank]
                by_formula[table.info[piece][0]].append(piece)
    f = formula_code(target)
    rows, feat, provenance = [], [], []
    for a, pa in support.items():
        ca, ma, na = table.info[a]
        for b in by_formula.get(f - ca, ()):
            if b < a:
                continue
            pb = support[b]
            ra, rb = pa[0], pb[0]
            if ra == rb:
                alt_a = pa[1] if len(pa) > 1 else 999
                alt_b = pb[1] if len(pb) > 1 else 999
                if min(alt_a, alt_b) == 999:
                    continue
                if alt_a < alt_b:
                    ra = alt_a
                else:
                    rb = alt_b
            _, mb, nb = table.info[b]
            wa, wb = 1 / np.log2(ra + 2), 1 / np.log2(rb + 2)
            fa, fb = bag.peak(ma), bag.peak(mb)
            rows.append((a, b))
            provenance.append((donors[ra], donors[rb]))
            feat.append(
                (
                    min(wa, wb),
                    max(wa, wb),
                    np.log1p(min(len(pa), len(pb))),
                    np.log1p(max(len(pa), len(pb))),
                    min(na, nb) / (na + nb),
                    max(fa, fb),
                    min(fa, fb),
                    (int(fa > 0) + int(fb > 0)) / 2,
                )
            )
    return rows, np.asarray(feat, dtype=float).reshape(-1, len(FEATURES)), provenance


def score_order(pairs, x, take, beta):
    """Sort descending by score, breaking ties by a stable hash of the unordered rooted pair."""
    z = x[take] @ beta
    order = sorted(
        range(len(take)),
        key=lambda k: (
            -z[k],
            hashlib.blake2b(np.asarray(pairs[take[k]], dtype="<i4").tobytes(), digest_size=8).digest(),
        ),
    )
    return z, order


def fit(queries):
    # Cross entropy against equal probability per observed true seam in each representable graph.
    selected = [(x, y) for x, y in queries if y.any()]
    if not selected:
        return np.zeros(len(FEATURES)), dict(positive=0, competitive=0, grad=0.0)
    lengths = [len(x) for x, _ in selected]
    x = np.concatenate([x for x, _ in selected])
    start = np.r_[0, np.cumsum(lengths)[:-1]]
    teacher = np.concatenate([y / y.sum() for _, y in selected])

    def obj(beta):
        logits = x @ beta
        mx = np.maximum.reduceat(logits, start)
        z = np.exp(logits - np.repeat(mx, lengths))
        denom = np.add.reduceat(z, start)
        p = z / np.repeat(denom, lengths)
        n = len(start)
        lam = 0.005
        return (mx.sum() + np.log(denom).sum() - teacher @ logits) / n + 0.5 * lam * beta @ beta, (
            p - teacher
        ) @ x / n + lam * beta

    result = minimize(
        obj, np.zeros(x.shape[1]), method="L-BFGS-B", jac=True, options={"ftol": 1e-13, "gtol": 1e-8}
    )
    assert result.success and np.max(abs(result.jac)) < 2.0e-6
    return result.x, dict(
        positive=len(selected),
        competitive=sum(not y.all() for _, y in selected),
        grad=float(np.max(abs(result.jac))),
        iters=result.nit,
    )


def read(data, old):
    h = data / "aligned/holdouts/novel_z.parquet"
    assert hashlib.sha256(h.read_bytes()).hexdigest() == V3
    held = set(pl.read_parquet(h).filter(pl.col("kind").is_in(["structure", "twin"]))["key"])
    pack = data / "aligned/wpack2"
    mol = pl.read_parquet(
        data / "corpus/structures.parquet",
        columns=["mol_id", "key", "smiles", "mass", "n_spectra", "formula"],
    )
    assert np.array_equal(mol["mol_id"].to_numpy(), np.arange(mol.height))
    meta = pl.read_parquet(pack / "molecules.parquet", columns=["mol_id", "train"])
    mid = meta["mol_id"].to_numpy()
    idx = {m: i for i, m in enumerate(mid)}
    allowed = set(int(m) for m in mid[meta["train"].to_numpy()] if mol["key"][int(m)] not in held)
    nb = mmap(data / "aligned/neighbours", "nb")
    picks = pl.read_parquet(old / "question_train.parquet").head(2048)
    q = pl.read_parquet(old / "question_queries.parquet").filter(pl.col("pool").str.starts_with("z_"))
    assert q.height == 685 and all(mol["key"][m] in held for m in q["qid"])
    assert all(m in allowed for m in picks["mol_id"])
    ref = pl.read_parquet(data / AGENTS / "objective/ref_analogs_k1.parquet").sort(
        ["qid", "sim", "mol_id"], descending=[False, True, False]
    )
    # The published search indexes library mol_ids. Assert the retained corpus-prefix identities.
    library = pl.read_parquet(data / "library/structures.parquet", columns=["mol_id", "key"])
    used = ref.select("mol_id").unique().filter(pl.col("mol_id").is_in(list(allowed)))
    mirror = used.join(library, on="mol_id", validate="1:1").join(
        mol.select("mol_id", "key"), on="mol_id", validate="1:1"
    )
    assert len(mirror) == len(used) and mirror["key"].equals(mirror["key_right"])
    analogs = defaultdict(list)
    for qid, m in ref.select("qid", "mol_id").iter_rows():
        if m in allowed:
            analogs[qid].append(m)
    spec = pl.read_parquet(pack / "spectra.parquet", columns=["spec_id"])["spec_id"].to_numpy()
    inputs = {}
    for m, bag in picks.select("mol_id", "pack_rows").iter_rows():
        donors = [int(mid[j]) for j in nb[idx[m]] if j >= 0 and int(mid[j]) in allowed][:25]
        inputs[m] = (bag, donors)
    for m, bag in q.select("qid", "spec_id").iter_rows():
        rows = np.searchsorted(spec, bag)
        assert np.array_equal(spec[rows], bag)
        inputs[m] = (rows, analogs[m][:25])
    assert all(len(donors) == len(set(donors)) and m not in donors for m, (_, donors) in inputs.items())
    return (
        mol,
        picks["mol_id"].to_list(),
        q,
        inputs,
        [mmap(pack, k) for k in ("peak_off", "p_mz", "p_w", "s_pmz", "s_charge")],
    )


def discover(data, out):
    old = out.parent
    mol, picks, q, inputs, spectra = read(data, old)
    table = CutTable(data, mol)
    bags = {m: Bag(spectra, rows) for m, (rows, _) in inputs.items()}
    formulas = mol["formula"].to_list()

    def blind(m, context, width=25):
        return products(table, formulas[m], inputs[context][1][:width], bags[context])

    dataset = []
    for ordinal, m in enumerate(picks, 1):
        pairs, x, _ = blind(m, m)
        true = table.truth_seams(m)
        y = np.array([p in true for p in pairs], bool)
        dataset.append((x, y))
        if ordinal % 512 == 0:
            print(f"indexed {ordinal} training bags", flush=True)
    fits = []
    for n in (256, 512, 1024, 2048):
        beta, diag = fit(dataset[:n])
        fits.append(dict(n=n, beta=beta.tolist(), **diag))
    beta_donors, donor_control = fit([(x[:, :5], y) for x, y in dataset])
    donor_beta = np.r_[beta_donors[:5], np.zeros(3)]
    swaps = {}
    masses = mol["mass"].to_numpy()
    for g in q.partition_by("source"):
        ids = g["qid"].to_list()
        ids.sort(key=lambda m: masses[m])
        for i in range(0, len(ids) - 1, 2):
            a, b = ids[i : i + 2]
            swaps[a] = b
            swaps[b] = a
    expected, rows, smiles = [], [], {}
    for index, (m, pool, source) in enumerate(q.select("qid", "pool", "source").iter_rows()):
        if index % 200 == 0:
            print(f"issuing representations for held-out bag {index + 1}/{q.height}", flush=True)
        true = table.truth_seams(m)
        table.pieces(m)  # retrospective oracle reads molecular sizes only after the search rule is frozen
        for mode, context in [("own", m), ("swapped", swaps.get(m))]:
            if context is None:
                continue
            for w, min_balance in ((4, 0.25), (8, 0), (25, 0)):
                pairs, x, provenance = blind(m, context, w)
                yes = np.array([p in true for p in pairs], bool)
                take = np.flatnonzero(x[:, 4] >= min_balance)
                visible = defaultdict(int)
                for donor_position, donor in enumerate(inputs[context][1][:w]):
                    for root in table.pieces(donor):
                        visible[root] |= 1 << donor_position
                eligible = [
                    (a, b)
                    for a, b in true
                    if min(table.info[a][2], table.info[b][2])
                    >= min_balance * (table.info[a][2] + table.info[b][2])
                ]
                expected.append(
                    dict(
                        qid=m,
                        pool=pool,
                        source=source,
                        context=mode,
                        donor=context,
                        width=w,
                        representations=len(take),
                        reachable=int(yes[take].any()),
                        truth_seams=int(yes[take].sum()),
                        truth_graph_stored=bool(table.row[m] >= 0),
                        donors=len(inputs[context][1][:w]),
                        indexed_donors=sum(int(table.row[d] >= 0) for d in inputs[context][1][:w]),
                        cuttable=bool(eligible),
                        one_root=any(a in visible or b in visible for a, b in eligible),
                        large_root=any(
                            (a in visible and table.info[a][2] >= table.info[b][2])
                            or (b in visible and table.info[b][2] >= table.info[a][2])
                            for a, b in eligible
                        ),
                        both_roots=any(a in visible and b in visible for a, b in eligible),
                        distinct_roots=any(
                            a in visible and b in visible and (visible[a] | visible[b]).bit_count() >= 2
                            for a, b in eligible
                        ),
                        library_spectra=int(mol["n_spectra"][m]),
                    )
                )
                for arm, beta in [
                    ("uniform", np.zeros(len(FEATURES))),
                    ("donors", donor_beta),
                    *[(str(f["n"]), np.asarray(f["beta"])) for f in fits],
                ]:
                    if arm != "2048" and (mode != "own" or w != 25):
                        continue
                    z, order = score_order(pairs, x, take, beta)
                    # Taking 50 representations allows key deduplication; shorter-than-25 collisions are audited.
                    limit = min(50, len(take))
                    for j in order[:limit]:
                        t = take[j]
                        a, b = pairs[t]
                        pid = (int(a) << 32) | int(b)
                        if pid not in smiles:
                            names = [table.core_names[k].as_py() for k in (a, b)]
                            smiles[pid] = write_bond(*names)
                        rows.append((m, w, mode, arm, pid, float(z[j]), bool(yes[t]), *provenance[t]))
    pl.DataFrame(expected).write_parquet(out / "panels.parquet")
    schema = dict(
        qid=pl.UInt32,
        width=pl.UInt8,
        context=pl.String,
        arm=pl.String,
        pair=pl.UInt64,
        score=pl.Float64,
        stored_truth_seam=pl.Boolean,
        donor_a=pl.UInt32,
        donor_b=pl.UInt32,
    )
    pl.DataFrame(rows, schema=schema, orient="row").write_parquet(out / "ranks.parquet")
    pl.DataFrame(
        {"pair": list(smiles), "smiles": list(smiles.values())},
        schema={"pair": pl.UInt64, "smiles": pl.String},
    ).write_parquet(out / "writes.parquet")
    return dict(
        fits=fits,
        donor_control=dict(beta=donor_beta.tolist(), **donor_control),
        distinct_writes=len(smiles),
        features=FEATURES,
        input_sha256={
            str(p.relative_to(data)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (
                old / "question_train.parquet",
                old / "question_queries.parquet",
                data / AGENTS / "objective/ref_analogs_k1.parquet",
                data / "aligned/neighbours/build.json",
                data / "decoys/reach/splits/graphs/manifest.json",
                data / "aligned/holdouts/novel_z.parquet",
            )
        },
        fit_queries=picks,
        training_reachable=sum(y.any().item() for _, y in dataset),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    t = time.perf_counter()
    with Scope(0.1, whole=True) as scope:
        r = discover(args.data, args.out)
    r.update(scope=scope.report(), process=process(), wall=time.perf_counter() - t)
    (args.out / "discovery.json").write_text(json.dumps(r, indent=1) + "\n")
    print({k: v for k, v in r.items() if k != "fit_queries"})


if __name__ == "__main__":
    main()
