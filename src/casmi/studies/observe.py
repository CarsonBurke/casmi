"""Observability of a structure against its same-formula rivals at replicate noise (toy T-A, docs/toys.md).

The question: when two distinct structures (distinct metric keys) of one formula are measured under one
condition (library, adduct, collision energy), can a spectrum of one be told from the other at the noise with
which the same structure's spectrum repeats? A query spectrum q of truth T is compared with templates: the other
spectra of T under the condition (replicates) and the spectra of each rival R under it. A scorer s(q, t) ranks the
templates' structures; T is separable from R on q when s(q, T's templates) > s(q, R's templates).

The template is a measured spectrum, i.e. a forward model as good as a replicate. A scorer with a noise-free
template (the expected spectrum) and the right noise model would do at least as well, so confusions counted here
are an upper bound on true indistinguishability for this statistic, with one bias the other way: replicates
measured in one run share run noise and look closer than a fresh acquisition (`replicate_kind`).

The statistic is learned, not fixed: `pair_features` describes (q, t) by the joint histogram of aligned peak
intensity classes (template class x query class, 35 cells; a linear score over it is a per-cell log-likelihood of a
peak-independent noise model), plus cosine and entropy similarity. `fit` learns weights from the margin between
the truth's and a rival's mean features, cross-fitted over formula folds, per spectral domain.

Structure side (`annotate`, `relation`): per-structure parts computed once into a keyed cache (sugar units,
aglycone, Murcko scaffold, substituent multiset, a substructure family), and the relation type of a same-formula
pair from them (glycoside position, substituent position, side-chain isomer, ...).
"""

from __future__ import annotations

import contextlib
import hashlib
import inspect
from functools import lru_cache

import numpy as np
from numba import njit, prange

from casmi.spectral import entropy_similarity

TOL_DA = 0.01
TOL_PPM = 10.0
# Relative-intensity class edges (fraction of the spectrum's base peak below the precursor window's upper edge).
EDGES = np.array([0.002, 0.01, 0.03, 0.1, 0.3])
NB = len(EDGES) + 1  # class 0 = absent
CELLS = [(a, b) for a in range(NB) for b in range(NB) if (a, b) != (0, 0)]  # (template class, query class)
FEATURES = [f"n_t{a}_q{b}" for a, b in CELLS] + ["cosine", "entropy"]
NF = len(FEATURES)


@njit(cache=True)
def _kept(mz, inten, prec):
    """Peaks at or below precursor + 0.5 with relative intensity >= EDGES[0], and their intensity class."""
    keep = mz <= prec + 0.5
    m, x = mz[keep], inten[keep].astype(np.float64)
    if len(m) == 0 or x.max() <= 0:
        return m[:0], x[:0], np.zeros(0, np.int64)
    x = x / x.max()
    k = x >= EDGES[0]
    m, x = m[k], x[k]
    o = np.argsort(m)
    m, x = m[o], x[o]
    cls = np.ones(len(x), np.int64)
    for e in range(1, len(EDGES)):
        cls += x >= EDGES[e]
    return m, x, cls


@njit(cache=True)
def _features(mq, xq, cq, mt, xt, ct, out):
    """Fill out[:NF] for one (query, template) pair: greedy two-pointer m/z alignment within tolerance."""
    hist = np.zeros((NB, NB))
    i = j = 0
    dot = nq = nt = 0.0
    while i < len(mq) or j < len(mt):
        if i < len(mq) and j < len(mt):
            tol = max(TOL_DA, TOL_PPM * mq[i] * 1e-6)
            d = mq[i] - mt[j]
            if abs(d) <= tol:
                hist[ct[j], cq[i]] += 1
                dot += np.sqrt(xq[i] * xt[j])
                nq += xq[i]
                nt += xt[j]
                i += 1
                j += 1
                continue
            if d < 0:
                hist[0, cq[i]] += 1
                nq += xq[i]
                i += 1
            else:
                hist[ct[j], 0] += 1
                nt += xt[j]
                j += 1
        elif i < len(mq):
            hist[0, cq[i]] += 1
            nq += xq[i]
            i += 1
        else:
            hist[ct[j], 0] += 1
            nt += xt[j]
            j += 1
    k = 0
    for a in range(NB):
        for b in range(NB):
            if a == 0 and b == 0:
                continue
            out[k] = hist[a, b]
            k += 1
    out[k] = dot / np.sqrt(nq * nt) if nq > 0 and nt > 0 else 0.0  # cosine of sqrt intensities
    out[k + 1] = entropy_similarity(mq, xq, mt, xt, TOL_DA, TOL_PPM, 1e9) if len(mq) and len(mt) else 0.0


@njit(parallel=True, cache=True)
def pair_features(qi, ti, mz, inten, off, prec):
    """(n, NF) float32 features of spectrum pairs (qi[k], ti[k]) of one store (`casmi.spectra.SpectrumStore`
    arrays). Both are cleaned the same way (`_kept`); the query's precursor m/z bounds both."""
    n = len(qi)
    out = np.zeros((n, NF), np.float32)
    for k in prange(n):
        a, b = qi[k], ti[k]
        mq, xq, cq = _kept(mz[off[a]:off[a + 1]], inten[off[a]:off[a + 1]], prec[a])
        mt, xt, ct = _kept(mz[off[b]:off[b + 1]], inten[off[b]:off[b + 1]], prec[a])
        row = np.zeros(NF)
        _features(mq, xq, cq, mt, xt, ct, row)
        out[k] = row.astype(np.float32)
    return out


# ---------------------------------------------------------------------------------------------------------------
# Structure side

# Substructure families, first match wins (searched on the aglycone, generic atoms where the family is a ring
# system). Names are descriptive; they are computed for every structure, labelled or not.
FAMILIES = (
    ("isoflavonoid", "O=c1c(-c2ccccc2)coc2ccccc12"),
    ("flavone/flavonol", "O=c1cc(-c2ccccc2)oc2ccccc12"),
    ("flavanone/flavanol", "C1(c2ccccc2)CC(~*)c2ccccc2O1"),
    ("chalcone/aurone", "O=C(C=Cc1ccccc1)c1ccccc1"),
    ("xanthone/anthraquinone", "O=C1c2ccccc2[O,C]c2ccccc12"),
    ("coumarin", "O=c1ccc2ccccc2o1"),
    ("steroid", "[#6]1~[#6]~[#6]~[#6]2~[#6](~[#6]1)~[#6]~[#6]~[#6]1~[#6]~2~[#6]~[#6]~[#6]2~[#6]~[#6]~[#6]~[#6]~1~2"),
    ("indole", "c1ccc2c(c1)cc[nX3]2"),
    ("quinoline", "c1ccc2ncccc2c1"),
    ("isoquinoline", "c1ccc2cnccc2c1"),
    ("peptide", "[NX3][CX4][CX3](=O)[NX3][CX4][CX3](=O)[NX3,OX2]"),
    ("phenylpropanoid", "c1ccccc1[CX3]=[CX3][CX3](=O)[OX2,NX3]"),
    ("benzopyran/benzofuran", "c1cccc2c1[#6]~[#6]~[#8]2"),
)
FAMILY_NAMES = [f for f, _ in FAMILIES] + ["glycerolipid", "fatty acyl", "acyclic"] + [
    f"other {r} ({h})" for r in ("aromatic", "alicyclic") for h in ("CHO", "N", "other")]


@lru_cache(maxsize=1)
def _patterns():
    from rdkit import Chem
    return [(name, Chem.MolFromSmarts(s)) for name, s in FAMILIES]


def _sugar_units(mol):
    """Atom sets of sugar units: non-fused 5/6-rings of sp3 carbons and exactly one ring O, carrying at least two
    exocyclic O, plus their exocyclic carbons (C6 of hexoses) and those carbons' and ring carbons' hydroxyl O that
    lead nowhere else. The glycosidic O (bonded to another non-sugar heavy atom) stays with its partner."""
    ri = mol.GetRingInfo()
    rings = [set(r) for r in ri.AtomRings()]
    units = []
    for r in rings:
        if len(r) not in (5, 6):
            continue
        if any(len(r & s) >= 2 for s in rings if s is not r):
            continue
        atoms = [mol.GetAtomWithIdx(i) for i in r]
        if sum(a.GetSymbol() == "O" for a in atoms) != 1 or any(
                a.GetSymbol() not in ("C", "O") or a.GetIsAromatic() for a in atoms):
            continue
        if any(a.GetSymbol() == "C" and a.GetHybridization().name != "SP3" for a in atoms):
            continue
        unit = set(r)
        exo_o = 0
        for i in r:
            for nb in mol.GetAtomWithIdx(i).GetNeighbors():
                j = nb.GetIdx()
                if j in r:
                    continue
                if nb.GetSymbol() == "O":
                    exo_o += 1
                    if nb.GetDegree() == 1:
                        unit.add(j)
                elif nb.GetSymbol() == "C" and nb.GetDegree() <= 2 and not nb.IsInRing():
                    # exocyclic CH2OH / CH3 / COOH carbon
                    others = [x for x in nb.GetNeighbors() if x.GetIdx() != i]
                    if all(x.GetSymbol() == "O" and x.GetDegree() == 1 for x in others):
                        unit.add(j)
                        unit.update(x.GetIdx() for x in others)
                        exo_o += len(others)
        if exo_o >= 2:
            units.append(unit)
    return units


def _decorations(mol, core):
    """Canonical SMILES multiset of the pieces left when every bond between `core` atoms and other atoms is cut."""
    from rdkit import Chem
    bonds = [b.GetIdx() for b in mol.GetBonds()
             if (b.GetBeginAtomIdx() in core) != (b.GetEndAtomIdx() in core)]
    if not bonds:
        return ()
    frag = Chem.FragmentOnBonds(mol, bonds, addDummies=True)
    for a in frag.GetAtoms():
        if a.GetAtomicNum() == 0:
            a.SetIsotope(0)  # attachment point kept (propyl and isopropyl differ), its core position dropped
    pieces = []
    for f, idx in zip(Chem.GetMolFrags(frag, asMols=True, sanitizeFrags=False),
                      Chem.GetMolFrags(frag, asMols=False, sanitizeFrags=False), strict=True):
        if idx and idx[0] not in core:
            pieces.append(Chem.MolToSmiles(f))
    return tuple(sorted(pieces))


def _formula(smiles: str) -> str:
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    m = Chem.MolFromSmiles(smiles, sanitize=False)
    m = Chem.DeleteSubstructs(m, Chem.MolFromSmarts("[#0]"))
    m.UpdatePropertyCache(strict=False)
    return CalcMolFormula(m)


def annotate_one(smiles: str) -> tuple:
    """(family, n_sugar, sugars, aglycone, scaffold, generic, decorations, decoration_formulas, n_rings, acyclic)
    of one structure; strings are canonical SMILES ('|'-joined for multisets). None fields when unparsable."""
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return (None,) * 10
    mol = Chem.RemoveHs(mol)
    Chem.RemoveStereochemistry(mol)
    units = _sugar_units(mol)
    sugar_atoms = set().union(*units) if units else set()
    sugars = sorted(Chem.MolFragmentToSmiles(mol, sorted(u)) for u in units)
    if sugar_atoms and len(sugar_atoms) < mol.GetNumAtoms():
        em = Chem.RWMol(mol)
        for i in sorted(sugar_atoms, reverse=True):
            em.RemoveAtom(i)
        agl = em.GetMol()
        with contextlib.suppress(Exception):  # a radical left by removal is fixed by explicit H below
            Chem.SanitizeMol(agl)
        for a in agl.GetAtoms():
            a.SetNoImplicit(False)
            a.SetNumRadicalElectrons(0)
        try:
            Chem.SanitizeMol(agl)
            frags = Chem.GetMolFrags(agl, asMols=True)
            agl = max(frags, key=lambda f: f.GetNumAtoms())
        except Exception:  # noqa: BLE001
            agl = mol
    else:
        agl = mol
    aglycone = Chem.MolToSmiles(agl)
    try:
        scaf = MurckoScaffold.GetScaffoldForMol(agl)
        scaffold = Chem.MolToSmiles(scaf)
        generic = Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(scaf)) if scaf.GetNumAtoms() else ""
        core = set(agl.GetSubstructMatch(scaf)) if scaf.GetNumAtoms() else set()
    except Exception:  # noqa: BLE001
        scaffold = generic = ""
        core = set()
    decorations = _decorations(agl, core) if core else ()
    dec_formulas = tuple(sorted(_formula(d) for d in decorations))
    n_rings = agl.GetRingInfo().NumRings()
    family = None
    for name, patt in _patterns():
        if agl.HasSubstructMatch(patt):
            family = name
            break
    if family is None:
        n_ar = sum(1 for r in agl.GetRingInfo().AtomRings() if all(agl.GetAtomWithIdx(i).GetIsAromatic() for i in r))
        if n_rings == 0:
            gl = Chem.MolFromSmarts("[CX4]([OX2][CX3]=O)[CX4][OX2,OX1]")
            chain = Chem.MolFromSmarts("[CH2][CH2][CH2][CH2][CH2][CH2]")
            family = ("glycerolipid" if agl.HasSubstructMatch(gl) and agl.HasSubstructMatch(chain)
                      else "fatty acyl" if agl.HasSubstructMatch(chain) else "acyclic")
        else:
            elems = {a.GetSymbol() for a in agl.GetAtoms()}
            het = "N" if "N" in elems else "CHO" if elems <= {"C", "O"} else "other"
            family = ("other aromatic" if n_ar else "other alicyclic") + f" ({het})"
    return (family, len(units), "|".join(sugars), aglycone, scaffold, generic, "|".join(decorations),
            "|".join(dec_formulas), n_rings, n_rings == 0)


ANNOTATION_SCHEMA = {
    "family": "str", "n_sugar": "i64", "sugars": "str", "aglycone": "str", "scaffold": "str", "generic": "str",
    "decorations": "str", "dec_formulas": "str", "n_rings": "i64", "acyclic": "bool",
}


def annotate_chunk(smiles: list[str]) -> list[tuple]:
    return [annotate_one(s) for s in smiles]


def annotation_cache_name() -> str:
    """Cache directory name: carries the code that defines the values."""
    src = "".join(inspect.getsource(f) for f in (_sugar_units, _decorations, _formula, annotate_one))
    src += repr(FAMILIES)
    return "observe_parts_" + hashlib.sha256(src.encode()).hexdigest()[:12]


def annotate(smiles: list[str], workers: int = 8):
    """Per distinct SMILES, the `annotate_one` fields, read from (and added to) the keyed cache."""
    import polars as pl

    from casmi.cache import CACHE, cached_values
    types = {"str": pl.String, "i64": pl.Int64, "bool": pl.Boolean}
    schema = {k: types[v] for k, v in ANNOTATION_SCHEMA.items()}
    return cached_values(CACHE / annotation_cache_name(), smiles, annotate_chunk, schema, workers=workers, chunk=256)


RELATIONS = ("glycoside position", "substituent position", "side-chain isomer", "substituent exchange",
             "chain isomer", "ring heteroatom/unsaturation", "skeletal")


def relation(a: dict, b: dict) -> str:
    """Relation type of two same-formula structures from their `annotate_one` fields (dicts), most specific first.

    - glycoside position: same aglycone and same sugar units, attached differently (or linked differently).
    - substituent position: same scaffold, same substituent multiset, attached at different positions.
    - side-chain isomer: same scaffold, substituents differ in topology but not in formula multiset (chain
      branching, unsaturation or functional-group position inside a side chain).
    - substituent exchange: same scaffold, different substituent formulas (e.g. OMe+OH vs Me+2 OH... at equal total).
    - chain isomer: both acyclic.
    - ring heteroatom/unsaturation: same generic scaffold, different exact scaffold.
    - skeletal: different ring framework.
    """
    if a["n_sugar"] and b["n_sugar"] and a["aglycone"] == b["aglycone"] and a["sugars"] == b["sugars"]:
        return "glycoside position"
    if a["acyclic"] and b["acyclic"]:
        return "chain isomer"
    if a["scaffold"] == b["scaffold"] and a["sugars"] == b["sugars"]:
        if a["decorations"] == b["decorations"]:
            return "substituent position"
        if a["dec_formulas"] == b["dec_formulas"]:
            return "side-chain isomer"
        return "substituent exchange"
    if a["scaffold"] == b["scaffold"]:
        return "substituent exchange"
    if a["generic"] == b["generic"]:
        return "ring heteroatom/unsaturation"
    return "skeletal"


# ---------------------------------------------------------------------------------------------------------------
# Tasks: (query, template) spectrum pairs under one condition

MAX_QUERIES = 3     # query spectra per (truth, condition)
MAX_TEMPLATES = 4   # template spectra per (structure, condition)


def conditions(store, structures):
    """One row per usable spectrum: store row, key, formula, condition (lib, instrument domain, adduct, ce).
    Usable: high resolution, a collision energy recorded, at least 3 peaks."""
    import polars as pl
    ce = store.ce
    ce_s = [",".join(f"{v:g}" for v in x[~np.isnan(x)]) for x in ce]
    m = (store.meta.with_row_index("row").select("row", "mol_id", "lib", "domain", "adduct", "high_res", "n_peaks")
         .with_columns(ce=pl.Series(ce_s, dtype=pl.String))
         .filter(pl.col("high_res") & (pl.col("ce") != "") & (pl.col("n_peaks") >= 3))
         .join(structures.select("mol_id", "key", "formula"), on="mol_id"))
    return m.with_columns(cond=pl.concat_str("lib", "domain", "adduct", "ce", "formula", separator="|"))


def tasks(spec):
    """(q, t, qkey, tkey, cond) pairs: for every (key, cond) with two or more spectra, up to MAX_QUERIES query
    spectra, each against the key's other spectra (up to MAX_TEMPLATES) and every other key's spectra under the
    cond (up to MAX_TEMPLATES each). Rows are taken in store order (deterministic)."""
    import polars as pl
    g = (spec.sort("row").group_by("cond", "key", maintain_order=True)
         .agg(pl.col("row").head(MAX_TEMPLATES + 1).alias("rows"), pl.len().alias("n")))
    nkeys = g.group_by("cond").agg(pl.len().alias("nk"))
    g = g.join(nkeys, on="cond").filter(pl.col("nk") >= 2)
    q = (g.filter(pl.col("n") >= 2).select("cond", pl.col("key").alias("qkey"), pl.col("rows").list.head(MAX_QUERIES)
                                          .alias("q")).explode("q"))
    t = g.select("cond", pl.col("key").alias("tkey"), pl.col("rows").alias("t")).explode("t")
    p = q.join(t, on="cond").filter(pl.col("q") != pl.col("t"))
    # a truth template list excludes the query itself, so it may hold MAX_TEMPLATES (the +1 above); rivals keep
    # MAX_TEMPLATES
    p = p.with_columns(rank=pl.col("t").rank("ordinal").over("q", "tkey")).filter(pl.col("rank") <= MAX_TEMPLATES)
    return p.drop("rank")


IDENTICAL = 0.9999  # cosine above which two spectra are copies of one record, not two acquisitions


def margins(p, feats):
    """Per (query spectrum, rival key): the truth's and the rival's mean template features.

    Copies are dropped first: a truth template identical to the query (a duplicated record, not a replicate) and a
    rival template identical to it (one record filed under two structures; counted by the caller)."""
    import polars as pl
    cos = feats[:, FEATURES.index("cosine")]
    keep = cos <= IDENTICAL
    p = p.with_row_index("i").filter(pl.Series(keep))
    idx = p["i"].to_numpy()
    cols = {f"f{j}": feats[idx, j] for j in range(NF)}
    p = p.with_columns(**{k: pl.Series(v) for k, v in cols.items()})
    fcols = [f"f{j}" for j in range(NF)]
    mean = p.group_by("q", "qkey", "tkey", "cond").agg(pl.col(fcols).mean(), pl.len().alias("nt"))
    truth = mean.filter(pl.col("qkey") == pl.col("tkey")).drop("tkey").rename({c: "T" + c for c in fcols + ["nt"]})
    rival = mean.filter(pl.col("qkey") != pl.col("tkey")).rename({c: "R" + c for c in fcols + ["nt"]})
    return truth.join(rival, on=["q", "qkey", "cond"])


FOLDS = 5


def fold_of(formula):
    """Fold of a formula group (stable across runs): every query and rival of one formula share a fold."""
    import polars as pl
    return (formula.hash(seed=0) % FOLDS).cast(pl.Int8)


def cross_fit(m, family):
    """Margins s(q, truth) - s(q, rival) of a learned scorer, cross-fitted over formula folds within each spectral
    domain. `family`: "linear" (logistic regression on the difference of mean features, so s is linear in the
    peak-class histogram: a learned per-cell log-likelihood) or "pairwise" (gradient-boosted comparator on both
    feature vectors, antisymmetrised: margin = logit g(T, R) - logit g(R, T), not a per-candidate score)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    fcols = [f"f{j}" for j in range(NF)]
    T = m.select([("T" + c) for c in fcols]).to_numpy().astype(np.float32)
    R = m.select([("R" + c) for c in fcols]).to_numpy().astype(np.float32)
    dom = m["domain"].to_numpy()
    fold = m["fold"].to_numpy()
    out = np.zeros(len(m))
    for d in np.unique(dom):
        for k in range(FOLDS):
            tr = (dom == d) & (fold != k)
            te = (dom == d) & (fold == k)
            if te.sum() == 0:
                continue
            if family == "linear":
                X = np.concatenate([T[tr] - R[tr], R[tr] - T[tr]])
                y = np.r_[np.ones(tr.sum()), np.zeros(tr.sum())]
                sc = StandardScaler(with_mean=False).fit(X)
                lr = LogisticRegression(C=1.0, fit_intercept=False, max_iter=2000).fit(sc.transform(X), y)
                out[te] = sc.transform(T[te] - R[te]) @ lr.coef_[0]
            else:
                X = np.concatenate([np.hstack([T[tr], R[tr]]), np.hstack([R[tr], T[tr]])])
                y = np.r_[np.ones(tr.sum()), np.zeros(tr.sum())]
                gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, max_leaf_nodes=63,
                                                    random_state=0).fit(X, y)
                a = gb.decision_function(np.hstack([T[te], R[te]]))
                b = gb.decision_function(np.hstack([R[te], T[te]]))
                out[te] = a - b
    return out
