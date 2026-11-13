"""Mass-indexed terminal-substituent recombination on frozen C3 candidate lists.

Generation sees measured mass, candidate-predicted formulas and candidate/analog
structures. Truth structures and identities enter only the separate reach readout.
The two-site mechanism attaches only at anchors which already carried a substituent.
"""

from __future__ import annotations

import argparse
import bisect
import fcntl
import hashlib
import itertools
import json
import multiprocessing as mp
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi.chem import ELECTRON, formula_mass, hill, metric_key, mol_formula_and_mass, parse_formula
from casmi.generate.edits import _terminal_group_atoms
from casmi.generate.repair import _limit_heap
from casmi.queries import read_queries

ROOT = Path(__file__).resolve().parents[3]
SHORT = ROOT / "data/tmp/repair_top_20261025/gate/a3_short.parquet"
OUT = ROOT / "data/tmp/refactor_20261106/chimera"
MECHANISMS = ("1-site same-anchor", "1-site ring-walk", "2-site anchor-locked")
# Attachment is through atom zero. This is a rooted vocabulary, so connectivity
# distinguishes e.g. acetyl from acetate and phenyl from benzyl.
VOCAB = (
    "C", "CC", "CCC", "C(C)C", "CCCC", "CC(C)C", "C(C)CC", "C(C)(C)C",
    "CC=C", "CC=C(C)C", "C(C)=CC", "CC=C(C)CCC=C(C)C", "O", "OC", "OCC",
    "OCCC", "OC(C)C", "OC(C)=O", "OC(=O)CC", "OC(=O)c1ccccc1", "S", "SC",
    "N", "NC", "N(C)C", "NC(C)=O", "C=O", "C(C)=O", "C(=O)O", "C(=O)OC",
    "C(=O)OCC", "C(=O)N", "C#N", "[NH+](=O)[O-]", "CO", "COC", "CN",
    "C(F)(F)F", "F", "Cl", "Br", "I", "c1ccccc1", "Cc1ccccc1", "c1ccc(O)cc1",
    "c1ccc(OC)cc1", "c1cc(O)c(O)cc1", "C(=O)c1ccccc1", "C(=O)C=Cc1ccc(O)cc1",
    "C(=O)C=Cc1ccc(O)c(O)c1", "C(=O)C=Cc1ccc(O)c(OC)c1",
    "C(=O)C=Cc1cc(OC)c(O)c(OC)c1", "C(=O)c1cc(O)c(O)c(O)c1",
    "OC1OC(CO)C(O)C(O)C1O", "OC1OCC(O)C(O)C1O", "OC1OC(C)C(O)C(O)C1O",
    "OC1OC(C(=O)O)C(O)C(O)C1O", "C1OC(CO)C(O)C(O)C1O", "C1OCC(O)C(O)C1O",
    "C1OC(C)C(O)C(O)C1O", "C1OC(C(=O)O)C(O)C(O)C1O",
)


def counts(mol: Chem.Mol) -> Counter:
    return Counter(parse_formula(CalcMolFormula(mol)))


def capped_submol(mol: Chem.Mol, keep: set[int], boundaries: tuple[int, ...]) -> tuple[Chem.Mol, dict[int, int]]:
    """Induced connected subgraph with severed valences restored by hydrogens."""
    rw = Chem.RWMol(mol)
    order = sorted(keep)
    mapping = {old: new for new, old in enumerate(order)}
    for i in reversed(range(mol.GetNumAtoms())):
        if i not in keep:
            rw.RemoveAtom(i)
    Chem.RemoveStereochemistry(rw)
    for i in boundaries:
        a = rw.GetAtomWithIdx(mapping[i])
        original = mol.GetAtomWithIdx(i)
        severed = sum(b.GetOtherAtomIdx(i) not in keep for b in original.GetBonds())
        a.SetNumExplicitHs(original.GetTotalNumHs() + severed)
        a.SetNoImplicit(True)
    result = rw.GetMol()
    Chem.SanitizeMol(result)
    return result, mapping


@dataclass(frozen=True)
class Substituent:
    smiles: str  # empty means hydrogen / no added heavy atom
    delta: tuple[tuple[str, int], ...]
    mass: float
    local: bool
    common: bool

    @classmethod
    def from_mol(cls, mol: Chem.Mol, root: int = 0, *, local=False, common=False):
        if mol.GetAtomWithIdx(root).GetTotalNumHs() < 1:
            raise ValueError("capped rooted substituent must have a replaceable H")
        delta = counts(mol)
        delta["H"] -= 2  # capped substituent loses H and replaces one host H
        s = Chem.MolToSmiles(mol, rootedAtAtom=root, canonical=False, isomericSmiles=False)
        return cls(s, tuple(sorted(delta.items())), formula_mass(delta) - Chem.GetFormalCharge(mol) * ELECTRON,
                   local, common)


@dataclass(frozen=True)
class Cut:
    root: int
    anchor: int
    atoms: frozenset[int]


def cuts(mol: Chem.Mol, max_atoms: int = 16) -> list[Cut]:
    result = []
    n = mol.GetNumHeavyAtoms()
    for b in mol.GetBonds():
        if b.IsInRing() or b.GetBondType() != Chem.BondType.SINGLE:
            continue
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        for root, anchor in ((i, j), (j, i)):
            side = _terminal_group_atoms(mol, root, anchor)
            if side is not None and 1 <= len(side) <= max_atoms and n - len(side) >= 1:
                result.append(Cut(root, anchor, frozenset(side)))
    return result


def vocabulary(smiles: list[str]) -> list[Substituent]:
    # Rooted canonical SMILES (dummy identifies the attachment) deduplicates local
    # and vocabulary groups without confusing attachment isomers.
    groups = {}

    def add(group):
        mol = Chem.MolFromSmiles(group.smiles)
        rw = Chem.RWMol(mol)
        k = rw.AddAtom(Chem.Atom(0))
        rw.AddBond(0, k, Chem.BondType.SINGLE)
        key = Chem.MolToSmiles(rw, isomericSmiles=False)
        if key in groups:
            old = groups[key]
            group = Substituent(old.smiles, old.delta, old.mass,
                                old.local or group.local, old.common or group.common)
        groups[key] = group

    for i, s in enumerate(VOCAB):
        add(Substituent.from_mol(Chem.MolFromSmiles(s), common=i < 25))
    for s in smiles:
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            continue
        for cut in cuts(mol):
            try:
                frag, mapping = capped_submol(mol, set(cut.atoms), (cut.root,))
                add(Substituent.from_mol(frag, mapping[cut.root], local=True))
            except (ValueError, RuntimeError):
                continue
    return [Substituent("", (), 0.0, False, True), *groups.values()]


class MassIndex:
    def __init__(self, groups: list[Substituent]):
        self.groups = groups
        self.single = sorted((g.mass, i) for i, g in enumerate(groups))
        self.pairs = sorted((a.mass + b.mass, i, j)
                            for i, a in enumerate(groups) for j, b in enumerate(groups)
                            if i <= j and (a.local or a.common or b.local or b.common))
        self.single_mass = [x[0] for x in self.single]
        self.pair_mass = [x[0] for x in self.pairs]

    def lookup(self, target: float, tolerance: float, n: int):
        values, masses = (self.single, self.single_mass) if n == 1 else (self.pairs, self.pair_mass)
        lo = bisect.bisect_left(masses, target - tolerance)
        hi = bisect.bisect_right(masses, target + tolerance)
        return (tuple(self.groups[i] for i in x[1:]) for x in values[lo:hi])


def combine(core: Chem.Mol, anchors: tuple[int, ...], groups: tuple[Substituent, ...]) -> Chem.Mol | None:
    rw = Chem.RWMol(core)
    for anchor, group in zip(anchors, groups, strict=True):
        if not group.smiles:
            continue
        frag = Chem.MolFromSmiles(group.smiles)
        anchor_h = rw.GetAtomWithIdx(anchor).GetTotalNumHs()
        root_h = frag.GetAtomWithIdx(0).GetTotalNumHs()
        if min(anchor_h, root_h) < 1:
            return None
        offset = rw.GetNumAtoms()
        rw = Chem.RWMol(Chem.CombineMols(rw, frag))
        for i, hydrogens in ((anchor, anchor_h), (offset, root_h)):
            a = rw.GetAtomWithIdx(i)
            a.SetNumExplicitHs(hydrogens - 1)
            a.SetNoImplicit(True)
        rw.AddBond(anchor, offset, Chem.BondType.SINGLE)
    try:
        mol = rw.GetMol()
        Chem.SanitizeMol(mol)
        return mol
    except (ValueError, RuntimeError):
        return None


def bridge_diol(core: Chem.Mol, anchors: tuple[int, int]) -> Chem.Mol | None:
    """Close a methylenedioxy bridge at the two existing adjacent ring sites."""
    a, b = anchors
    bond = core.GetBondBetweenAtoms(a, b)
    if bond is None or not bond.GetIsAromatic():
        return None
    bridge = Chem.MolFromSmiles("OCO")
    hydrogen_counts = [core.GetAtomWithIdx(i).GetTotalNumHs() for i in (a, b)] + [1, 1]
    rw = Chem.RWMol(Chem.CombineMols(core, bridge))
    off = core.GetNumAtoms()
    for i, hydrogens in zip((a, b, off, off + 2), hydrogen_counts, strict=True):
        atom = rw.GetAtomWithIdx(i)
        if hydrogens < 1:
            return None
        atom.SetNumExplicitHs(hydrogens - 1)
        atom.SetNoImplicit(True)
    rw.AddBond(a, off, Chem.BondType.SINGLE)
    rw.AddBond(b, off + 2, Chem.BondType.SINGLE)
    try:
        product = rw.GetMol()
        Chem.SanitizeMol(product)
        return product
    except (ValueError, RuntimeError):
        return None


def generate(seeds: list[str], local_smiles: list[str], mass: float, formulas: set[str], ppm=10.):
    """Unique products with earliest seed rank per mechanism; no truth input."""
    index = MassIndex(vocabulary(local_smiles))
    tolerance = mass * ppm * 1e-6
    products = {}
    seen_cores = set()
    matched = 0
    for seed_rank, s in enumerate(seeds, 1):
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            continue
        single_cuts = cuts(mol)
        combinations = ((c,) for c in single_cuts)
        double = (cs for cs in itertools.combinations(single_cuts, 2)
                  if not cs[0].atoms & cs[1].atoms
                  and cs[0].anchor not in cs[1].atoms and cs[1].anchor not in cs[0].atoms)
        for cs in itertools.chain(combinations, double):
            removed = frozenset().union(*(c.atoms for c in cs))
            if mol.GetNumAtoms() - len(removed) < 1:
                continue
            try:
                core, mapping = capped_submol(mol, set(range(mol.GetNumAtoms())) - removed,
                                              tuple(c.anchor for c in cs))
            except (ValueError, RuntimeError):
                continue
            anchors = tuple(mapping[c.anchor] for c in cs)
            routes = [(anchors, MECHANISMS[0 if len(cs) == 1 else 2])]
            if len(cs) == 1:
                atom = core.GetAtomWithIdx(anchors[0])
                if atom.GetIsAromatic():
                    for nb in atom.GetNeighbors():
                        bond = core.GetBondBetweenAtoms(atom.GetIdx(), nb.GetIdx())
                        if bond.GetIsAromatic() and nb.GetTotalNumHs() > 0:
                            routes.append(((nb.GetIdx(),), MECHANISMS[1]))
            base = counts(core)
            core_mass = mol_formula_and_mass(core)[1]
            bridge_eligible = (len(cs) == 2
                               and all(mol.GetAtomWithIdx(c.root).GetSymbol() == "O" for c in cs))
            for sites, mechanism in routes:
                # Atom maps make the rooted core cache independent of input order.
                marked = Chem.Mol(core)
                for k, site in enumerate(sites, 1):
                    marked.GetAtomWithIdx(site).SetAtomMapNum(k)
                # The same rooted core can come from removing alkyl groups or
                # oxygens; only the latter permits methylenedioxy closure.
                sig = (Chem.MolToSmiles(marked), mechanism, bridge_eligible)
                if sig in seen_cores:
                    continue
                seen_cores.add(sig)
                # A methylenedioxy bridge is a two-root group and cannot be
                # represented by independent single-root mass sums. Only bridge
                # two existing O-substituted, adjacent aromatic sites.
                if bridge_eligible:
                    delta = {"C": 1, "O": 2}
                    predicted = base.copy()
                    predicted.update(delta)
                    if (hill(predicted) in formulas
                            and abs(core_mass + formula_mass(delta) - mass) <= tolerance):
                        product = bridge_diol(core, sites)
                        if product is not None and hill(counts(product)) in formulas:
                            smiles = Chem.MolToSmiles(product, isomericSmiles=False)
                            products.setdefault(smiles, {}).setdefault(mechanism, seed_rank)
                for groups in index.lookup(mass - core_mass, tolerance, len(cs)):
                    predicted = base.copy()
                    for g in groups:
                        predicted.update(dict(g.delta))
                    if any(n < 0 for n in predicted.values()) or hill(predicted) not in formulas:
                        continue
                    orders = (groups, groups[::-1]) if len(groups) == 2 and groups[0] != groups[1] else (groups,)
                    for ordered in orders:
                        matched += 1
                        product = combine(core, sites, ordered)
                        if product is None or hill(counts(product)) not in formulas:
                            continue
                        # Confirm mass after sanitization as well: valence changes
                        # must not silently invalidate the pre-combination index.
                        if abs(mol_formula_and_mass(product)[1] - mass) > tolerance:
                            continue
                        smiles = Chem.MolToSmiles(product, isomericSmiles=False)
                        if smiles not in products:
                            products[smiles] = {}
                        products[smiles].setdefault(mechanism, seed_rank)
    return products, {"groups": len(index.groups), "cores": len(seen_cores), "mass_matches": matched}


def _worker(task):
    RDLogger.DisableLog("rdApp.*")
    started = time.monotonic()
    scope, qid, seeds, local, mass, formulas, existing = task
    products, diag = generate(seeds, local, mass, set(formulas))
    rows = []
    for s, routes in products.items():
        mol = Chem.MolFromSmiles(s)
        ik = Chem.MolToInchiKey(mol)[:14]
        if not ik or ik in existing:
            continue
        try:
            key = metric_key(s)
        except MemoryError:
            key = None
        rows.append({"scope": scope, "qid": qid, "smiles": s, "ik14": ik, "metric_key": key,
                     **{m: routes.get(m) for m in MECHANISMS}})
    return rows, {"scope": scope, "qid": qid, "seconds": time.monotonic() - started,
                  "metric_key_failures": sum(row["metric_key"] is None for row in rows), **diag}


def task_fingerprint(task) -> str:
    """Bind durable work to every generation input and its implementation."""
    code = b"".join(p.read_bytes() for p in (
        Path(__file__), ROOT / "src/casmi/chem.py", ROOT / "src/casmi/generate/edits.py"))
    scope, qid, seeds, local, mass, formulas, existing = task
    payload = json.dumps([scope, qid, seeds, local, mass, formulas, sorted(existing)], separators=(",", ":"))
    return hashlib.sha256(code + payload.encode()).hexdigest()


def prepare(args):
    short = pl.read_parquet(args.shortlist, columns=["qid", "ik14", "smiles", "formula", "rank_score", "is_true", "query_mass"])
    q = read_queries(args.queries)
    short_ids = short["qid"].unique()
    present = short.group_by("qid").agg(pl.col("is_true").any().alias("present"))
    a3q = (q.join(present, on="qid").filter((pl.col("cls") == "C3") & ~pl.col("present")))
    v12q = pl.read_parquet(args.v12 / "queries.parquet").filter(
        (pl.col("pool") == "pub") & (pl.col("cls") == "C3") & pl.col("rank").is_null())
    v12top = pl.read_parquet(args.v12 / "top20.parquet").sort("qid", "r")
    top = (short.sort(["qid", "rank_score", "ik14"], descending=[False, True, False])
           .group_by("qid", maintain_order=True).head(50))
    analogs = pl.read_parquet(args.analogs).filter(pl.col("sim") >= .35).sort(
        ["qid", "sim"], descending=[False, True]).group_by("qid", maintain_order=True).head(8)
    structures = (pl.scan_parquet(args.structures).filter(pl.col("mol_id").is_in(analogs["mol_id"].implode()))
                  .select("mol_id", "smiles").collect().cast({"mol_id": pl.Int64}))
    analogs = analogs.join(structures, on="mol_id")
    analog_map = {r["qid"]: r["smiles"] for r in analogs.group_by("qid").agg("smiles").to_dicts()}
    a3_masses = dict(short.group_by("qid").agg(pl.col("query_mass").first()).iter_rows())
    ex_a3 = {r["qid"]: set(r["ik14"]) for r in short.group_by("qid").agg("ik14").to_dicts()}
    old_pool = (pl.scan_parquet(args.v12_pool).filter(pl.col("qid").is_in(v12q["qid"].implode()))
                .select("qid", "ik14", "query_mass").collect())
    ex_v12 = {r["qid"]: set(r["ik14"]) for r in old_pool.group_by("qid").agg("ik14").to_dicts()}
    v12_masses = dict(old_pool.group_by("qid").agg(pl.col("query_mass").first()).iter_rows())
    tasks, truths = [], []
    for scope, target, seed_table in (("v12_absent_pub_C3", v12q, v12top), ("a3_absent_C3", a3q, top)):
        masses = v12_masses if scope == "v12_absent_pub_C3" else a3_masses
        seedmap = {r["qid"]: r["smiles"][:20] for r in seed_table.group_by("qid", maintain_order=True).agg("smiles").to_dicts()}
        localmap = {r["qid"]: r["smiles"] for r in seed_table.group_by("qid", maintain_order=True).agg("smiles").to_dicts()}
        # Formula ranking uses the source list's best score, never truth formula.
        predicted = (seed_table.group_by("qid", "formula").agg(pl.col("rank_score").max()).sort(
            ["qid", "rank_score", "formula"], descending=[False, True, False])
            .group_by("qid", maintain_order=True).head(2).group_by("qid").agg("formula"))
        pred = {r["qid"]: [hill(parse_formula(x)) for x in r["formula"]] for r in predicted.to_dicts()}
        for row in target.to_dicts():
            qid = row["qid"]
            if qid not in set(short_ids):
                raise ValueError(f"query {qid} not in frozen A3 shortlist")
            seeds = seedmap.get(qid, [])
            existing = ex_a3[qid] if scope == "a3_absent_C3" else ex_v12[qid]
            local = localmap.get(qid, []) + analog_map.get(qid, [])
            tasks.append((scope, qid, seeds, local, masses[qid], pred[qid], existing))
            truths.append({"scope": scope, "qid": qid, "pool": row["pool"], "cls": row["cls"],
                           "truth_ik14": Chem.MolToInchiKey(Chem.MolFromSmiles(row["smiles"]))[:14],
                           "truth_key": metric_key(row["smiles"]),
                           "truth_formula_predicted": hill(parse_formula(row["formula"])) in pred[qid]})
    return sorted(tasks, key=lambda x: (x[0], x[1])), sorted(truths, key=lambda x: (x["scope"], x["qid"]))


def readout(candidates: pl.DataFrame, truths: pl.DataFrame) -> list[dict]:
    result = []
    for scope in truths["scope"].unique().sort():
        for population in ("all", "pub"):
            target = truths.filter(pl.col("scope") == scope)
            if population == "pub":
                target = target.filter(pl.col("pool") == "pub")
            if not target.height:
                continue
            for k in (5, 10, 20):
                for mechanism in (*MECHANISMS, "any"):
                    use = candidates.filter(pl.col("scope") == scope)
                    rank = pl.min_horizontal(*MECHANISMS) if mechanism == "any" else pl.col(mechanism)
                    use = use.filter(rank <= k)
                    for budget in (0, 299):
                        bounded = use
                        if budget:
                            bounded = (use.with_columns(rank.alias("_seed_rank"))
                                       .sort("qid", "_seed_rank", "ik14").group_by("qid").head(budget))
                        joined = target.join(bounded, on=["scope", "qid"], how="left")
                        per = joined.group_by("qid").agg(
                            (pl.col("ik14") == pl.col("truth_ik14")).fill_null(False).any().alias("ik_reach"),
                            (pl.col("metric_key") == pl.col("truth_key")).fill_null(False).any().alias("key_reach"),
                            pl.col("ik14").n_unique().alias("n_raw"), pl.col("ik14").null_count().alias("nulls"))
                        n = per["n_raw"].to_numpy() - (per["nulls"].to_numpy() > 0)
                        result.append({"scope": scope, "population": population, "top_k": k,
                                       "mechanism": mechanism, "budget": budget, "queries": target.height,
                                       "ik_recovered": int(per["ik_reach"].sum()),
                                       "key_recovered": int(per["key_reach"].sum()),
                                       "ik_reach": float(per["ik_reach"].mean()),
                                       "key_reach": float(per["key_reach"].mean()),
                                       "mean_candidates": float(np.mean(n)), "median_candidates": float(np.median(n)),
                                       "max_candidates": int(np.max(n)),
                                       "fraction_queries_below_300": float(np.mean(n < 300))})
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shortlist", type=Path, default=SHORT)
    ap.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    ap.add_argument("--v12", type=Path, default=ROOT / "data/tmp/v12/reach")
    ap.add_argument("--v12-pool", type=Path, default=ROOT / "data/eval_v2g/pool.parquet")
    ap.add_argument("--analogs", type=Path, default=ROOT / "data/eval_v2/analogs_rows.parquet")
    ap.add_argument("--structures", type=Path, default=ROOT / "data/corpus/structures.parquet")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    tasks, truths = prepare(args)
    print(f"{len(tasks)} tasks: {Counter(x[0] for x in tasks)}", flush=True)
    if not 0 <= args.shard < args.shards:
        raise ValueError("shard must be in [0, shards)")
    parts = args.out / "parts"
    parts.mkdir(exist_ok=True)
    fingerprints = {(t[0], t[1]): task_fingerprint(t) for t in tasks}

    def valid(task):
        path = parts / f"{task[0]}_{task[1]}.json"
        return path.exists() and json.loads(path.read_text()).get("fingerprint") == fingerprints[(task[0], task[1])]

    pending = [t for i, t in enumerate(tasks) if i % args.shards == args.shard and not valid(t)]
    if not args.report_only and pending:
        with mp.get_context("forkserver").Pool(args.workers, initializer=_limit_heap, maxtasksperchild=5) as pool:
            for i, (rows, diagnostic) in enumerate(pool.imap_unordered(_worker, pending, chunksize=1), 1):
                path = parts / f"{diagnostic['scope']}_{diagnostic['qid']}.json"
                temporary = path.with_suffix(f".shard{args.shard}.tmp")
                temporary.write_text(json.dumps({"rows": rows, "diagnostic": diagnostic,
                                                 "fingerprint": fingerprints[(diagnostic['scope'], diagnostic['qid'])]}))
                temporary.replace(path)
                print(f"{i}/{len(pending)} shard tasks, qid={diagnostic['qid']}, products={len(rows)}, "
                      f"query={diagnostic['seconds']:.1f}s wall={time.monotonic()-started:.1f}s", flush=True)
    records = [json.loads((parts / f"{t[0]}_{t[1]}.json").read_text()) for t in tasks
               if valid(t)]
    if len(records) != len(tasks):
        print(f"Checkpointed {len(records)}/{len(tasks)} tasks; reach report waits for all shards.", flush=True)
        return
    # The final two shards can observe the complete union concurrently. Serialize
    # their artifact writes, rather than allowing overlapping parquet writers.
    report_lock = (args.out / ".report.lock").open("w")
    fcntl.flock(report_lock.fileno(), fcntl.LOCK_EX)
    all_rows = [row for r in records for row in r["rows"]]
    diagnostics = [r["diagnostic"] for r in records]
    schema = {"scope": pl.String, "qid": pl.UInt32, "smiles": pl.String, "ik14": pl.String,
              "metric_key": pl.String, **{m: pl.UInt32 for m in MECHANISMS}}
    candidates = pl.DataFrame(all_rows, schema=schema)
    # Collapse identities from multiple SMILES and keep earliest route per mechanism.
    candidates = candidates.group_by("scope", "qid", "ik14").agg(
        pl.col("smiles", "metric_key").first(), *(pl.col(m).min() for m in MECHANISMS))
    candidates.write_parquet(args.out / "candidates.parquet")
    truths = pl.DataFrame(truths)
    truths.write_parquet(args.out / "truths.parquet")
    pl.DataFrame(diagnostics).write_parquet(args.out / "diagnostics.parquet")
    result = readout(candidates, truths)
    pl.DataFrame(result).write_csv(args.out / "reach.csv")
    # Freeze the original 137-query v12 population and top-20 union as primary;
    # A3 and smaller K are sensitivity analyses, not alternative selection gates.
    gate_arms = {r["scope"]: r for r in result
                 if r["population"] == "pub" and r["mechanism"] == "any"
                 and r["budget"] == 299 and r["top_k"] == 20}

    def passes(row):
        return row["key_reach"] >= .05 and row["max_candidates"] < 300

    primary = gate_arms["v12_absent_pub_C3"]
    secondary = gate_arms.get("a3_absent_C3")
    hashes = {}
    for p in (args.shortlist, args.queries, args.v12 / "queries.parquet", args.v12 / "top20.parquet",
              args.v12_pool, args.analogs, args.structures, Path(__file__)):
        with p.open("rb") as f:
            hashes[str(p.relative_to(ROOT))] = hashlib.file_digest(f, "sha256").hexdigest()
    report = {"final_invocation_seconds": time.monotonic() - started,
              "total_query_worker_seconds": sum(d["seconds"] for d in diagnostics), "hashes": hashes,
              "metric_key_failures": sum(d["metric_key_failures"] for d in diagnostics),
              "decision": "pass-reach-gate" if passes(primary) else "stop-below-reach-cost-gate",
              "primary_gate": {**primary, "passed": passes(primary)},
              "secondary_a3_gate": {**secondary, "passed": passes(secondary)} if secondary else None,
              "results": result,
              "formula_prediction_coverage": truths.group_by("scope").agg(
                  pl.col("truth_formula_predicted").mean()).to_dicts(),
              "scope": "v12 donors/formulas from frozen top20, new relative to full v12 pool; A3 donors/formulas from top50, new relative to complete frozen shortlist; both add allowed leak-safe analogs"}
    (args.out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
