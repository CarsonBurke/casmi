"""Part-keyed coupling candidates: two known parts joined by one amide, ester or glycosidic (acetal) bond.

Enveda-180 behaves like a combinatorial library: most of its molecules out of every structure database are one
hydrolysable coupling of two parts that other enveda-180 molecules also carry (ABLATIONS 2026-11-09, "part-coupling
reachability"). The edit generators (`casmi.generate.pipeline`, `casmi.generate.guided`) cannot reach them, since
their seeds are whole database structures one small edit away from the query. This generator instead:

1. **Index** (`PartsIndex.build`, once, cached): every amide, ester and acetal bond of each source molecule
   (enveda-180 training structures, COCONUT/LOTUS structures) that is not in a ring is hydrolysed into two parts.
   Each part is typed by its reaction role at the cut (`acid` C(=O)OH, `amine` N-H, `alcohol` O-H on carbon,
   `glycosyl` hemiacetal carbon) and its reactive site (the atom's symmetry class in the part). Part-roles
   (`rp`: part x role) and sites (`unit`: part x role x site) keep their contributing source molecules, so a
   query's own truth can be withheld exactly (`Withheld`). A part-role's other sites of the same reactivity
   (`ROLE_SITES`) become unattested units: a part with several reactive groups is coupled at each.
2. **Join** (`query_pairs`, per query): for each target formula T (the pipeline's top stage-1 formulas), every
   pair of compatible part-roles (`COUPLINGS`) with formula(A) + formula(B) - H2O = T, at least one of which has
   an ion or a neutral loss among the query's peaks (`peak_evidence`). Formulas are packed into int64 keys, so a
   target's join is a sorted-array lookup.
3. **Recouple** (`couple`): join the two parts at their sites to a SMILES; deduplicated per query by ik14.

    python -m casmi.generate.couple index --out data/tmp/parts_20261109/index
"""

from __future__ import annotations

import argparse
import hashlib
import multiprocessing as mp
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import Chem, RDLogger
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi import chem
from casmi.cache import CACHE, cached_values
from casmi.chem import ELEMENTS, MONOISOTOPIC, formula_vector, parse_formula

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[4]
DB = ROOT / "data/db/structures.parquet"
CORPUS_STRUCTURES = ROOT / "data/corpus/structures.parquet"

ROLES = ("acid", "amine", "alcohol", "glycosyl")
ROLE = {r: i for i, r in enumerate(ROLES)}
ORIGINS = ("e180", "np")  # enveda-180 training structures; COCONUT/LOTUS database structures
ORIGIN = {o: i for i, o in enumerate(ORIGINS)}
M_H2O = 2 * MONOISOTOPIC["H"] + MONOISOTOPIC["O"]
PROTON = 1.007276467
H2O = formula_vector({"H": 2, "O": 1})


@dataclass(frozen=True)
class Disconnection:
    """A hydrolysable bond: `smarts` atom `e` (the electrophile carbon, which gets the OH) bonded to atom `n`
    (the heteroatom, which gets the H); the parts take roles `e_role` and `n_role`."""

    name: str
    smarts: str
    e: int
    n: int
    e_role: str
    n_role: str

    @property
    def pattern(self) -> Chem.Mol:
        return _pattern(self.smarts)


DISCONNECTIONS = (
    Disconnection("amide", "[CX3](=[OX1])-[#7X3]", 0, 2, "acid", "amine"),
    Disconnection("ester", "[CX3](=[OX1])-[OX2]-[#6]", 0, 2, "acid", "alcohol"),
    # A glycoside or other acetal: the anomeric carbon keeps its other oxygen; the leaving oxygen's carbon is no
    # carbonyl (an acyl glycoside is the ester's cut).
    Disconnection("acetal", "[CX4](-[OX2])-[OX2]-[#6;!$([#6]=[O,S,N])]", 0, 2, "glycosyl", "alcohol"),
)
KINDS = tuple(d.name for d in DISCONNECTIONS)
# (electrophile role, nucleophile role) -> the bond the coupling makes
COUPLINGS = {("acid", "amine"): "amide", ("acid", "alcohol"): "ester", ("glycosyl", "alcohol"): "acetal"}
# Every atom of a part that can take its role (first SMARTS atom): the sites a coupling may use.
ROLE_SITES = {
    "acid": "[CX3;+0](=[OX1])-[OX2H1]",
    "amine": "[#7;+0;!H0;!$([#7]~[#6,#16,#15]=[#8,#16,#7]);!$([#7]=*);!$([#7]#*);!$([#7]-[#7,#8])]",
    "alcohol": "[OX2H1;+0]-[#6;!$([#6]=[#8,#16,#7])]",
    "glycosyl": "[CX4;+0](-[OX2H1])-[OX2]-[#6]",
}


_PATTERNS: dict[str, Chem.Mol] = {}


def _pattern(smarts: str) -> Chem.Mol:
    if smarts not in _PATTERNS:
        _PATTERNS[smarts] = Chem.MolFromSmarts(smarts)
    return _PATTERNS[smarts]


# ------------------------------------------------------------------------------------------------ chemistry
def _canonical(frag: Chem.Mol, site: int) -> tuple[str, int]:
    """Canonical SMILES of `frag` and its atom `site`'s symmetry class there (`CanonicalRankAtoms` without tie
    breaking, on the molecule parsed back from that SMILES, so the class is a property of the SMILES alone)."""
    smiles = Chem.MolToSmiles(frag)
    order = list(frag.GetPropsAsDict(True, True)["_smilesAtomOutputOrder"])
    back = Chem.MolFromSmiles(smiles)
    ranks = Chem.CanonicalRankAtoms(back, breakTies=False)
    return smiles, int(ranks[order.index(site)])


def _clean(smiles: str) -> Chem.Mol | None:
    """The largest fragment of `smiles`, without stereochemistry."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    frags = Chem.GetMolFrags(mol, asMols=True)
    mol = max(frags, key=lambda m: m.GetNumHeavyAtoms()) if len(frags) > 1 else mol
    Chem.RemoveStereochemistry(mol)
    return mol


def hydrolyse(smiles: str) -> list[tuple[str, str, int, str, int]]:
    """Every acyclic amide, ester and acetal hydrolysis of `smiles` (largest fragment, stereo removed):
    (kind, electrophile part, its site class, nucleophile part, its site class), sorted and unique."""
    mol = _clean(smiles)
    if mol is None:
        return []
    out = set()
    for d in DISCONNECTIONS:
        seen = set()
        for match in mol.GetSubstructMatches(d.pattern, uniquify=False):
            c, x = match[d.e], match[d.n]
            if (c, x) in seen:
                continue
            seen.add((c, x))
            bond = mol.GetBondBetweenAtoms(c, x)
            if bond is None or bond.IsInRing():  # a ring-opening hydrolysis gives one product, not two parts
                continue
            if mol.GetAtomWithIdx(c).GetFormalCharge() or mol.GetAtomWithIdx(x).GetFormalCharge():
                continue
            rw = Chem.RWMol(mol)
            rw.RemoveBond(c, x)
            o = rw.AddAtom(Chem.Atom(8))
            rw.AddBond(c, o, Chem.BondType.SINGLE)
            xa = rw.GetAtomWithIdx(x)
            if xa.GetIsAromatic() or xa.GetNoImplicit():  # an aromatic [n] or bracket atom takes the H explicitly
                xa.SetNumExplicitHs(xa.GetNumExplicitHs() + 1)
            try:
                Chem.SanitizeMol(rw)
                mapping: list[tuple[int, ...]] = []
                frags = Chem.GetMolFrags(rw, asMols=True, fragsMolAtomMapping=mapping, sanitizeFrags=True)
            except (ValueError, RuntimeError):
                continue
            if len(frags) != 2:
                continue
            ce = 0 if c in mapping[0] else 1
            e_smi, e_site = _canonical(frags[ce], mapping[ce].index(c))
            n_smi, n_site = _canonical(frags[1 - ce], mapping[1 - ce].index(x))
            out.add((d.name, e_smi, e_site, n_smi, n_site))
    return sorted(out)


def role_sites(smiles: str, role: str) -> list[int]:
    """The symmetry classes of `smiles`' atoms that can take `role` (`ROLE_SITES`), sorted."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []
    ranks = Chem.CanonicalRankAtoms(mol, breakTies=False)
    return sorted({int(ranks[m[0]]) for m in mol.GetSubstructMatches(_pattern(ROLE_SITES[role]))})


def _site_atom(mol: Chem.Mol, site: int) -> int | None:
    ranks = Chem.CanonicalRankAtoms(mol, breakTies=False)
    return next((i for i, r in enumerate(ranks) if r == site), None)


def couple(e_smiles: str, e_site: int, n_smiles: str, n_site: int) -> str | None:
    """The product of the electrophile part (acid or glycosyl, site: the carbon bearing the leaving OH) and the
    nucleophile part (amine or alcohol, site: the N or O that loses an H), or None if the sites cannot react."""
    e, n = Chem.MolFromSmiles(e_smiles), Chem.MolFromSmiles(n_smiles)
    if e is None or n is None:
        return None
    ci, xi = _site_atom(e, e_site), _site_atom(n, n_site)
    if ci is None or xi is None or n.GetAtomWithIdx(xi).GetTotalNumHs() == 0:
        return None
    leaving = [a.GetIdx() for a in e.GetAtomWithIdx(ci).GetNeighbors()
               if a.GetAtomicNum() == 8 and a.GetDegree() == 1 and a.GetTotalNumHs() == 1 and a.GetFormalCharge() == 0
               and e.GetBondBetweenAtoms(ci, a.GetIdx()).GetBondType() == Chem.BondType.SINGLE]
    if not leaving:
        return None
    rw = Chem.RWMol(Chem.CombineMols(e, n))
    x = e.GetNumAtoms() + xi
    rw.AddBond(ci, x, Chem.BondType.SINGLE)
    xa = rw.GetAtomWithIdx(x)
    if xa.GetNumExplicitHs():
        xa.SetNumExplicitHs(xa.GetNumExplicitHs() - 1)
    rw.RemoveAtom(leaving[0])
    try:
        Chem.SanitizeMol(rw)
    except (ValueError, RuntimeError):
        return None
    return Chem.MolToSmiles(rw)


# ------------------------------------------------------------------------------------------------ caches
# Values depend on this module's chemistry and the helpers it uses: any change to either starts new caches.
_CODE = hashlib.sha1(b"".join(Path(m.__file__).read_bytes() for m in (chem,))
                     + Path(__file__).read_bytes()).hexdigest()[:12]
HYDROLYSIS_CACHE = CACHE / f"hydrolysis_{_CODE}"
SITES_CACHE = CACHE / f"role_sites_{_CODE}"
COUPLE_CACHE = CACHE / f"couplings_{_CODE}"
PART_CACHE = CACHE / "part_identities"


def _hydrolyse_chunk(smiles: list[str]) -> list[tuple]:
    out = []
    for s in smiles:
        cuts = hydrolyse(s)
        out.append(tuple(list(c) for c in zip(*cuts, strict=True)) if cuts else ([], [], [], [], []))
    return out


def _sites_chunk(tasks: list[str]) -> list[tuple]:
    out = []
    for t in tasks:
        role, smiles = t.split("\t", 1)
        out.append((role_sites(smiles, role),))
    return out


def _couple_chunk(tasks: list[str]) -> list[tuple]:
    out = []
    for t in tasks:
        e, es, n, ns = t.split("\t")
        out.append((couple(e, int(es), n, int(ns)),))
    return out


def _part_identity_chunk(smiles: list[str]) -> list[tuple]:
    out = []
    for s in smiles:
        mol = Chem.MolFromSmiles(s)
        out.append((None, None) if mol is None else (CalcMolFormula(mol), ExactMolWt(mol)))
    return out


def hydrolyses(smiles: list[str], workers: int) -> pl.DataFrame:
    """(smiles, kind, e_smiles, e_site, n_smiles, n_site), one row per cut of each of `smiles`, cached."""
    schema = {"kind": pl.List(pl.String), "e_smiles": pl.List(pl.String), "e_site": pl.List(pl.Int32),
              "n_smiles": pl.List(pl.String), "n_site": pl.List(pl.Int32)}
    t = cached_values(HYDROLYSIS_CACHE, smiles, _hydrolyse_chunk, schema, workers, chunk=256)
    return t.explode(list(schema), empty_as_null=False).drop_nulls("kind")


def coupled_smiles(tasks: pl.DataFrame, workers: int) -> pl.DataFrame:
    """`tasks` (e_smiles, e_site, n_smiles, n_site) with their product `smiles` (null where the sites cannot
    react), cached."""
    t = tasks.with_columns(task=pl.concat_str("e_smiles", pl.col("e_site").cast(pl.String), "n_smiles",
                                              pl.col("n_site").cast(pl.String), separator="\t"))
    done = cached_values(COUPLE_CACHE, t["task"].unique().to_list(), _couple_chunk, {"smiles": pl.String}, workers,
                         chunk=256, key="task")
    return t.join(done, on="task", how="left").drop("task")


# ------------------------------------------------------------------------------------------------ formulas
def formula_vectors(formulas: list[str]) -> np.ndarray:
    """(n, len(ELEMENTS)) int16 element counts; a row of -1 where a formula has a charge or an unknown element."""
    out = np.full((len(formulas), len(ELEMENTS)), -1, np.int16)
    for i, f in enumerate(formulas):
        if f is None or f[-1] in "+-":
            continue
        try:
            out[i] = formula_vector(parse_formula(f))
        except (ValueError, KeyError):
            continue
    return out


@dataclass(frozen=True)
class Packing:
    """Mixed-radix int64 keys of formula vectors whose counts are below `radix` per element."""

    radix: np.ndarray

    @classmethod
    def fit(cls, vecs: np.ndarray) -> Packing:
        radix = vecs.max(0).astype(np.int64) + 1
        assert float(np.log2(radix.astype(np.float64)).sum()) < 63, "formula counts do not fit an int64 key"
        return cls(radix)

    def pack(self, vecs: np.ndarray) -> np.ndarray:
        """Keys of `vecs` ((n, E) ints); -1 where a count is negative or reaches the radix (no part has it)."""
        ok = ((vecs >= 0) & (vecs < self.radix)).all(1)
        mult = np.concatenate([[1], np.cumprod(self.radix[:-1])]).astype(np.int64)
        return np.where(ok, (vecs.astype(np.int64) * mult).sum(1), -1)


# ------------------------------------------------------------------------------------------------ the index
def _csr(owner: np.ndarray, value: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """CSR (offsets, values) of `value` grouped by `owner` in [0, n)."""
    order = np.argsort(owner, kind="stable")
    off = np.zeros(n + 1, np.int64)
    np.cumsum(np.bincount(owner, minlength=n), out=off[1:])
    return off, value[order]


@dataclass
class PartsIndex:
    """Parts, part-roles and sites with their contributing source molecules.

    sources  src, smiles, key (metric key where known), formula, origin
    parts    part, smiles, formula, mono                      (+ `part_vec`, `part_key`)
    rps      rp, part, role, n_src, n_e180, n_np              (contributors: `rp_off`, `rp_src`)
    units    unit, rp, part, role, site, attested, n_src      (contributors: `unit_off`, `unit_src`)
    """

    sources: pl.DataFrame
    parts: pl.DataFrame
    rps: pl.DataFrame
    units: pl.DataFrame
    arrays: dict[str, np.ndarray]

    FRAMES = ("sources", "parts", "rps", "units")

    def save(self, out: Path) -> None:
        out.mkdir(parents=True, exist_ok=True)
        for name in self.FRAMES:
            getattr(self, name).write_parquet(out / f"{name}.parquet")
        np.savez(out / "arrays.npz", **self.arrays)

    @classmethod
    def load(cls, path: Path) -> PartsIndex:
        frames = {name: pl.read_parquet(path / f"{name}.parquet") for name in cls.FRAMES}
        with np.load(path / "arrays.npz") as z:
            arrays = {k: z[k] for k in z.files}
        return cls(**frames, arrays=arrays)

    @property
    def packing(self) -> Packing:
        return Packing(self.arrays["radix"])

    @classmethod
    def build(cls, sources: pl.DataFrame, workers: int) -> PartsIndex:
        """Index of `sources` (smiles, key, formula, origin), deduplicated by SMILES."""
        sources = (sources.unique(["smiles", "origin"], keep="first", maintain_order=True)
                   .with_row_index("src").with_columns(pl.col("src").cast(pl.Int64)))
        cuts = hydrolyses(sources["smiles"].to_list(), workers).join(sources.select("smiles", "src"), on="smiles")
        print(f"hydrolysis: {cuts.height} cuts of {cuts['src'].n_unique()} of {sources.height} sources", flush=True)
        role = {d.name: (d.e_role, d.n_role) for d in DISCONNECTIONS}
        contrib = pl.concat([
            cuts.select("src", pl.col("e_smiles").alias("smiles"), pl.col("e_site").alias("site"),
                        pl.col("kind").replace_strict({k: r[0] for k, r in role.items()}).alias("role")),
            cuts.select("src", pl.col("n_smiles").alias("smiles"), pl.col("n_site").alias("site"),
                        pl.col("kind").replace_strict({k: r[1] for k, r in role.items()}).alias("role")),
        ]).unique()
        ident = cached_values(PART_CACHE, contrib["smiles"].unique().to_list(), _part_identity_chunk,
                              {"formula": pl.String, "mono": pl.Float64}, workers, chunk=1024)
        parts = ident.drop_nulls("formula").sort("smiles")
        vec = formula_vectors(parts["formula"].to_list())
        keep = (vec >= 0).all(1)  # charged parts and unknown elements are left out
        parts, vec = parts.filter(pl.Series(keep)), vec[keep]
        parts = parts.with_row_index("part").select(pl.col("part").cast(pl.Int64), "smiles", "formula", "mono")
        contrib = contrib.join(parts.select("smiles", "part"), on="smiles").with_columns(
            pl.col("role").replace_strict(ROLE, return_dtype=pl.Int8))
        # Part-roles and their contributors.
        rp_contrib = contrib.select("part", "role", "src").unique()
        rps = (rp_contrib.join(sources.select("src", "origin"), on="src").group_by("part", "role").agg(
            pl.len().alias("n_src"), (pl.col("origin") == "e180").sum().alias("n_e180"),
            (pl.col("origin") == "np").sum().alias("n_np")).sort("part", "role")
            .with_row_index("rp").with_columns(pl.col("rp").cast(pl.Int64)))
        rp_contrib = rp_contrib.join(rps.select("part", "role", "rp"), on=["part", "role"])
        rp_off, rp_src = _csr(rp_contrib["rp"].to_numpy(), rp_contrib["src"].to_numpy(), rps.height)
        # Sites: attested ones (with contributors) and every other site of the part's role (none).
        tasks = rps.join(parts.select("part", "smiles"), on="part").with_columns(
            task=pl.concat_str(pl.col("role").replace_strict(dict(enumerate(ROLES)), return_dtype=pl.String),
                               "smiles", separator="\t"))
        sites = cached_values(SITES_CACHE, tasks["task"].unique().to_list(), _sites_chunk,
                              {"sites": pl.List(pl.Int32)}, workers, chunk=1024, key="task")
        enumerated = (tasks.join(sites, on="task").select("rp", "part", "role", pl.col("sites").alias("site"))
                      .explode("site", empty_as_null=False).drop_nulls("site"))
        unit_contrib = contrib.join(rps.select("part", "role", "rp"), on=["part", "role"]).select(
            "rp", "part", "role", "site", "src")
        attested = unit_contrib.group_by("rp", "part", "role", "site").agg(pl.len().alias("n_src"))
        units = (pl.concat([attested, enumerated.join(attested, on=["rp", "site"], how="anti")
                            .with_columns(n_src=pl.lit(0, pl.UInt32))], how="vertical_relaxed")
                 .join(enumerated.select("rp", "site", enumerated=pl.lit(True)), on=["rp", "site"], how="left")
                 .with_columns(attested=pl.col("n_src") > 0, enumerated=pl.col("enumerated").fill_null(False))
                 .sort("rp", "site")
                 .with_row_index("unit").with_columns(pl.col("unit").cast(pl.Int64)))
        unit_contrib = unit_contrib.join(units.select("rp", "site", "unit"), on=["rp", "site"])
        unit_off, unit_src = _csr(unit_contrib["unit"].to_numpy(), unit_contrib["src"].to_numpy(), units.height)
        packing = Packing.fit(vec)
        arrays = {"part_vec": vec, "part_key": packing.pack(vec), "radix": packing.radix,
                  "rp_off": rp_off, "rp_src": rp_src, "unit_off": unit_off, "unit_src": unit_src,
                  # source formulas and origins, for withholding (`withheld_sources`)
                  "src_vec": formula_vectors(sources["formula"].to_list()),
                  "src_origin": sources["origin"].replace_strict(ORIGIN, return_dtype=pl.Int8).to_numpy()}
        print(f"index: {parts.height} parts, {rps.height} part-roles, {units.height} sites "
              f"({int(units['attested'].sum())} attested)", flush=True)
        return cls(sources, parts, rps, units.select("unit", "rp", "part", "role", "site", "attested", "enumerated", "n_src"),
                   arrays)


def index_sources(e180_exclude: np.ndarray | None = None) -> pl.DataFrame:
    """Source molecules (smiles, key, formula, origin): enveda-180 training structures (corpus, metric key known)
    and COCONUT/LOTUS structures (database; their metric keys are computed where a withholding needs them)."""
    e180 = (pl.scan_parquet(CORPUS_STRUCTURES)
            .filter(pl.col("libs").cast(pl.List(pl.String)).list.contains("enveda-180"))
            .select("mol_id", "smiles", "key", "formula").collect())
    if e180_exclude is not None:
        e180 = e180.filter(~pl.col("mol_id").is_in(e180_exclude.tolist()))
    np_db = (pl.scan_parquet(DB).filter(pl.col("in_coconut") | pl.col("in_lotus"))
             .select("smiles", pl.lit(None, pl.String).alias("key"), "formula").collect())
    return pl.concat([e180.select("smiles", "key", "formula", origin=pl.lit("e180")),
                      np_db.with_columns(origin=pl.lit("np"))])


# ------------------------------------------------------------------------------------------------ withholding
@dataclass(frozen=True)
class Withheld:
    """What one eval query's simulation removes from the index: the sources that are records of its truth (by
    metric key; enveda-180 ones for C2/C3, database ones for C3) and, for C3, the database sources that contain the
    truth (its derivatives, which a novel compound does not have: `casmi.generate.pipeline.c3_seed_exclusions`)."""

    key: str
    smiles: str
    formula: str
    cls: str


def record_candidates(index: PartsIndex, w: Withheld) -> np.ndarray:
    """The src ids that may be records of `w`'s truth under the eval's class rule: same formula, enveda-180 ones
    for C2/C3, database ones for C3. Which of them are depends on their metric keys (`withheld_sources`)."""
    vec, origin = index.arrays["src_vec"], index.arrays["src_origin"]
    truth = formula_vectors([w.formula])[0]
    if (truth < 0).any() or w.cls not in ("C2", "C3"):
        return np.zeros(0, np.int64)
    same = np.flatnonzero((vec == truth).all(1))
    return same[(origin[same] == ORIGIN["e180"]) | (origin[same] == ORIGIN["np"]) & (w.cls == "C3")]


def withheld_sources(index: PartsIndex, w: Withheld, keys: dict[str, str | None]) -> np.ndarray:
    """The src ids `w` removes: its truth's records (`record_candidates` whose metric key, stored or from `keys`
    by SMILES, is the truth's) and, for C3, the database sources that contain the truth among those contributing
    one of its own parts (a novel compound has no derivatives: `casmi.generate.pipeline.c3_seed_exclusions`). A
    derivative contributing none of the truth's parts cannot help rebuild it; leaving it costs decoys a little
    support at most."""
    smiles, stored = index.sources["smiles"], index.sources["key"]
    cand = record_candidates(index, w)
    rec = [s for s in cand if (stored[int(s)] if stored[int(s)] is not None else keys.get(smiles[int(s)])) == w.key]
    out = [np.asarray(rec, np.int64)]
    truth = formula_vectors([w.formula])[0]
    pattern = _clean(w.smiles)
    if w.cls == "C3" and not (truth < 0).any() and pattern is not None:
        own = {x for _, e, _, n, _ in hydrolyse(w.smiles) for x in (e, n)}
        parts = index.parts.filter(pl.col("smiles").is_in(list(own)))["part"]
        rps = index.rps.filter(pl.col("part").is_in(parts.implode()))["rp"].to_numpy()
        off, src = index.arrays["rp_off"], index.arrays["rp_src"]
        contrib = np.unique(np.concatenate([src[off[r]:off[r + 1]] for r in rps])) if len(rps) else np.zeros(0, np.int64)
        vec, origin = index.arrays["src_vec"], index.arrays["src_origin"]
        contains = contrib[(origin[contrib] == ORIGIN["np"]) & (vec[contrib] >= truth).all(1) & (vec[contrib] != truth).any(1)]
        if contains.size:
            hit = [m is not None and m.HasSubstructMatch(pattern) for m in map(_clean, smiles.gather(contains).to_list())]
            out.append(contains[np.asarray(hit, bool)])
    return np.unique(np.concatenate(out))


# ------------------------------------------------------------------------------------------------ peaks
@dataclass(frozen=True)
class QuerySpectra:
    """A query's spectra: per spectrum sorted peak m/z, relative intensities, precursor m/z, charge sign and
    m/z tolerance."""

    mz: list[np.ndarray]
    rel: list[np.ndarray]
    precursor: np.ndarray
    sign: np.ndarray
    tol_ppm: np.ndarray
    tol_abs: np.ndarray


def peak_evidence(masses: np.ndarray, spectra: QuerySpectra) -> tuple[np.ndarray, np.ndarray]:
    """Per part mass: how many of its four diagnostic m/z values are observed in some spectrum (its ion [P+-H],
    its dehydrated ion [P-H2O+-H] (an acylium for an acid), and the precursor minus P or minus P-H2O, which
    for [M+H]+ are the partner's ions) and the largest relative intensity among them. A diagnostic must be a
    fragment: between 40 and the precursor m/z less 1.5."""
    n = np.zeros(len(masses), np.int8)
    best = np.zeros(len(masses), np.float32)
    seen = np.zeros((len(masses), 4), bool)
    for mz, rel, p, z, tp, ta in zip(spectra.mz, spectra.rel, spectra.precursor, spectra.sign, spectra.tol_ppm,
                                     spectra.tol_abs, strict=True):
        if len(mz) == 0:
            continue
        diag = np.stack([masses + z * PROTON, masses - M_H2O + z * PROTON, p - masses, p - masses + M_H2O], 1)
        valid = (diag >= 40) & (diag <= p - 1.5)
        i = np.clip(np.searchsorted(mz, diag), 1, len(mz) - 1)
        left, right = mz[i - 1], mz[i]
        near = np.where(np.abs(diag - left) <= np.abs(right - diag), i - 1, i)
        tol = np.maximum(tp * 1e-6 * diag, ta)
        hit = valid & (np.abs(mz[near] - diag) <= tol)
        seen |= hit
        best = np.maximum(best, np.where(hit, rel[near], 0).max(1))
    n[:] = seen.sum(1)
    return n, best


# ------------------------------------------------------------------------------------------------ the join
PAIR_SCHEMA = {"target": pl.Int8, "e_unit": pl.Int64, "n_unit": pl.Int64, "e_peaks": pl.Int8, "n_peaks": pl.Int8,
               "peak_rel": pl.Float32, "e_support": pl.Int32, "n_support": pl.Int32, "e_attested": pl.Boolean,
               "n_attested": pl.Boolean}


def _expand(lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(left index, right position) of every pair with right positions in [lo, hi) per left row."""
    cnt = hi - lo
    left = np.repeat(np.arange(len(lo)), cnt)
    start = np.repeat(lo - np.concatenate([[0], np.cumsum(cnt)[:-1]]), cnt)
    return left, start + np.arange(cnt.sum())


@dataclass
class Joiner:
    """The index's arrays, laid out for per-query joins: built once per process and read-only after, so one
    instance serves concurrent queries from threads."""

    index: PartsIndex

    def __post_init__(self) -> None:
        a, u, r = self.index.arrays, self.index.units, self.index.rps
        self.packing = self.index.packing
        self.part_vec, self.part_key = a["part_vec"], a["part_key"]
        self.part_mono = self.index.parts["mono"].to_numpy()
        self.unit_part = u["part"].to_numpy()
        self.unit_rp = u["rp"].to_numpy()
        self.unit_role = u["role"].to_numpy()
        self.unit_n = u["n_src"].to_numpy().astype(np.int32)
        self.unit_enumerated = u["enumerated"].to_numpy()
        self.rp_n = r["n_src"].to_numpy().astype(np.int32)
        self.rp_off, self.rp_src = a["rp_off"], a["rp_src"]
        self.unit_off, self.unit_src = a["unit_off"], a["unit_src"]
        n_src = self.index.sources.height
        # Inverse maps (source -> its part-roles and attested sites), for withholding.
        rp_owner = np.repeat(np.arange(len(self.rp_n)), np.diff(self.rp_off))
        self.src_rp_off, self.src_rp = _csr(self.rp_src, rp_owner, n_src)
        unit_owner = np.repeat(np.arange(len(self.unit_n)), np.diff(self.unit_off))
        self.src_unit_off, self.src_unit = _csr(self.unit_src, unit_owner, n_src)
        self.by_role = {ROLE[r]: np.flatnonzero(self.unit_role == ROLE[r]) for r in ROLES}
        # Per role, its sites ordered by their part's formula key: the join's lookup table, built once.
        self.keyed = {}
        for role, units in self.by_role.items():
            key = self.part_key[self.unit_part[units]]
            order = np.argsort(key, kind="stable")
            self.keyed[role] = (units[order], key[order])

    def _withheld_counts(self, withheld: np.ndarray) -> tuple[dict[int, int], dict[int, int]]:
        rp, unit = {}, {}
        for s in withheld:
            for x in self.src_rp[self.src_rp_off[s]:self.src_rp_off[s + 1]]:
                rp[int(x)] = rp.get(int(x), 0) + 1
            for x in self.src_unit[self.src_unit_off[s]:self.src_unit_off[s + 1]]:
                unit[int(x)] = unit.get(int(x), 0) + 1
        return rp, unit

    def counts(self, withheld: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
        """Contributors per part-role and per site once the sources `withheld` are removed."""
        if withheld is None or not len(withheld):
            return self.rp_n, self.unit_n
        rp_w, unit_w = self._withheld_counts(withheld)
        rp_n, unit_n = self.rp_n.copy(), self.unit_n.copy()
        rp_n[list(rp_w)] -= np.fromiter(rp_w.values(), np.int32)
        unit_n[list(unit_w)] -= np.fromiter(unit_w.values(), np.int32)
        return rp_n, unit_n

    def available(self, rp_n: np.ndarray, unit_n: np.ndarray) -> np.ndarray:
        """Per site, whether a pair may use it given these (withheld-corrected) contributor counts: its part-role
        has a contributor and the site is attested by one or is a site its role enumerates (`ROLE_SITES`); a site
        only withheld sources attested, which the role does not enumerate (an imide or urea N, say), is not."""
        return (rp_n[self.unit_rp] > 0) & ((unit_n > 0) | self.unit_enumerated)

    def query_pairs(self, targets: np.ndarray, spectra: QuerySpectra, withheld: np.ndarray | None = None,
                    require_peak: bool = True) -> pl.DataFrame:
        """Every compatible pair of available part-role sites coupling to one of `targets` ((k, E) formula
        vectors, best first), with peak evidence and (withheld-corrected) support (`PAIR_SCHEMA`). A part-role
        is available when some source not `withheld` contributes it; a site is attested when one contributes it
        there. With `require_peak`, at least one part's diagnostics must be observed."""
        rp_n, unit_n = self.counts(withheld)
        available = self.available(rp_n, unit_n)
        out = []
        for t, target in enumerate(targets):
            if (target < 0).any():
                continue
            total = target.astype(np.int64) + H2O
            fits = (self.part_vec <= total).all(1)
            parts = np.flatnonzero(fits)
            peaks_n = np.zeros(len(self.part_vec), np.int8)
            peaks_rel = np.zeros(len(self.part_vec), np.float32)
            peaks_n[parts], peaks_rel[parts] = peak_evidence(self.part_mono[parts], spectra)
            for (er, nr) in COUPLINGS:
                e = self.by_role[ROLE[er]]
                e = e[fits[self.unit_part[e]] & available[e]]
                if not len(e):
                    continue
                # The partner's formula is the remainder exactly, so it fits; only its availability is checked.
                want = self.packing.pack(total[None, :] - self.part_vec[self.unit_part[e]])
                n_units, n_keys = self.keyed[ROLE[nr]]
                lo, hi = np.searchsorted(n_keys, want, "left"), np.searchsorted(n_keys, want, "right")
                hi = np.where(want < 0, lo, hi)
                li, pos = _expand(lo, hi)
                eu, nu = e[li], n_units[pos]
                ok = available[nu]
                eu, nu = eu[ok], nu[ok]
                ep, np_ = peaks_n[self.unit_part[eu]], peaks_n[self.unit_part[nu]]
                if require_peak:
                    keep = (ep > 0) | (np_ > 0)
                    eu, nu, ep, np_ = eu[keep], nu[keep], ep[keep], np_[keep]
                out.append(pl.DataFrame({
                    "target": np.full(len(eu), t, np.int8), "e_unit": eu, "n_unit": nu, "e_peaks": ep, "n_peaks": np_,
                    "peak_rel": np.maximum(peaks_rel[self.unit_part[eu]], peaks_rel[self.unit_part[nu]]),
                    "e_support": rp_n[self.unit_rp[eu]], "n_support": rp_n[self.unit_rp[nu]],
                    "e_attested": unit_n[eu] > 0, "n_attested": unit_n[nu] > 0}, schema=PAIR_SCHEMA))
        return pl.concat(out) if out else pl.DataFrame(schema=PAIR_SCHEMA)


def products(index: PartsIndex, pairs: pl.DataFrame, workers: int) -> pl.DataFrame:
    """`pairs` (qid, e_unit, n_unit, ...) with each product's SMILES (`couple`), identity (ik14, formula, mono)
    and its kind; rows whose sites cannot react are dropped."""
    from casmi.generate import pipeline

    u = index.units.join(index.parts.select("part", "smiles"), on="part").select("unit", "smiles", "site", "role")
    t = (pairs.join(u.rename({"unit": "e_unit", "smiles": "e_smiles", "site": "e_site", "role": "e_role"}), on="e_unit")
         .join(u.rename({"unit": "n_unit", "smiles": "n_smiles", "site": "n_site", "role": "n_role"}), on="n_unit"))
    tasks = t.select("e_smiles", "e_site", "n_smiles", "n_site").unique()
    done = coupled_smiles(tasks, workers)
    t = t.join(done, on=["e_smiles", "e_site", "n_smiles", "n_site"], how="left").drop_nulls("smiles")
    ident = cached_values(pipeline.IDENTITY_CACHE, t["smiles"].unique().to_list(), pipeline._identities,
                          {"ik14": pl.String, "formula": pl.String, "mono": pl.Float64}, workers, chunk=256)
    kind = pl.DataFrame({"e_role": [ROLE[e] for e, _ in COUPLINGS], "n_role": [ROLE[n] for _, n in COUPLINGS],
                         "kind": list(COUPLINGS.values())}, schema={"e_role": pl.Int8, "n_role": pl.Int8, "kind": pl.String})
    return (t.join(ident, on="smiles").filter(pl.col("ik14").is_not_null()).join(kind, on=["e_role", "n_role"])
            .drop("e_smiles", "n_smiles"))


def per_structure(rows: pl.DataFrame) -> pl.DataFrame:
    """One row per (qid, ik14) of `products` output: the best route's SMILES and provenance (most peak evidence,
    then best-supported weaker part, attested sites), with the number of routes."""
    return (rows.with_columns(
        min_support=pl.min_horizontal("e_support", "n_support"), max_support=pl.max_horizontal("e_support", "n_support"),
        peaks=(pl.col("e_peaks") + pl.col("n_peaks")).cast(pl.Int8),
        attested=(pl.col("e_attested").cast(pl.Int8) + pl.col("n_attested").cast(pl.Int8)))
        .sort(["qid", "peaks", "min_support", "attested", "max_support", "target", "smiles"],
              descending=[False, True, True, True, True, False, False])
        .group_by("qid", "ik14", maintain_order=True).agg(
            pl.col("smiles", "formula", "mono", "kind", "target", "peaks", "peak_rel", "min_support", "max_support",
                   "attested", "e_unit", "n_unit").first(),
            pl.len().cast(pl.UInt32).alias("routes")))


# ------------------------------------------------------------------------------------------------ CLI
def main() -> None:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    ix = sp.add_parser("index", help="build the parts index")
    ix.add_argument("--out", type=Path, required=True)
    ix.add_argument("--exclude-mols", type=Path, default=None,
                    help="enveda-180 mol ids to leave out of the sources (none: every training structure)")
    ix.add_argument("--shard", type=str, default=None, help="I/N: only hydrolyse shard I of N into the cache")
    ix.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    if args.cmd == "index":
        excl = np.load(args.exclude_mols) if args.exclude_mols else None
        sources = index_sources(excl)
        if args.shard:
            i, n = map(int, args.shard.split("/"))
            smiles = sources["smiles"].unique().sort().to_list()
            part = smiles[i::n]
            print(f"shard {i}/{n}: {len(part)} of {len(smiles)} sources", flush=True)
            hydrolyses(part, args.workers)
            return
        PartsIndex.build(sources, args.workers).save(args.out)


if __name__ == "__main__":
    mp.set_start_method("forkserver", force=True)
    main()
