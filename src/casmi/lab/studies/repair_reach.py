"""How far, in graph edits, are the truths W1 never reaches from W1's best candidates?

A construction/repair search (mapped graph edits from the best candidates, guided by forward-model
feedback) can only recover a truth that is a few edits from where it starts. For the `np`/`pub` eval
queries whose truth is absent from the candidate pool (for C3 that means the generator missed it: the
truth is removed from every database by metric key), this measures the distance from the truth to the
query's top-ranked candidates three ways:

* Morgan Tanimoto (r2, 2048 bits) to the top 1/5/20, and whether the nearest shares the truth's formula;
* the `casmi.generate.edits` vocabulary: the fewest edits from any top-20 candidate to the truth
  (1, 2, 3, 4 or more), by meet-in-the-middle over one-edit neighbourhoods with formula pruning, identity
  by metric key (stereo-free, tautomer-canonical) confirmed on heavy-atom-skeleton matches;
* a generic mapped edit count from the maximum common substructure (rdFMCS, elements, any bond order,
  with a timeout): heavy atoms and bonds outside the MCS (raw graph edit distance proxy), and the
  number of mapped operations (an unmatched substituent component, a rewired bond, a bond order change).

The same is computed for C3 truths that are in the pool but ranked outside the top 25, for contrast.

    python -m casmi.studies.repair_reach extract
    python -m casmi.studies.repair_reach distances --workers 16
    python -m casmi.studies.repair_reach report
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import time
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator, rdFMCS

from casmi.chem import _TAUTOMER, metric_key, parse_formula
from casmi.eval.report import true_ranks
from casmi.generate.edits import EDITS, apply_edit
from casmi.metric import MAX_RANK
from casmi.queries import read_queries
from casmi.structure.skeleton import skeleton_of

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data/tmp/v12/reach"
TOP = 20
TOPS = (1, 5, 20)


def _hill(formula: str | None) -> str | None:
    try:
        counts = parse_formula(formula)
    except (ValueError, TypeError):
        return None
    order = sorted(counts, key=lambda e: (e != "C", e != "H", e)) if "C" in counts else sorted(counts)
    return "".join(f"{e}{counts[e] if counts[e] != 1 else ''}" for e in order if counts[e])


# ---------------------------------------------------------------------------------------------- extract

def extract(args: argparse.Namespace) -> None:
    """Per np/pub query: truth rank (or absent) and the top-20 non-true candidates with SMILES/formula."""
    q = read_queries(args.queries).filter(pl.col("pool").is_in(["np", "pub"])).select(
        "qid", "pool", "cls", "key", "smiles", "formula")
    qids = q["qid"].implode()
    ranked = (pl.scan_parquet(args.ranked).filter(pl.col("qid").is_in(qids))
              .select("qid", "ik14", "is_true", "rank_score").collect())
    print(f"ranked rows {ranked.height} over {ranked['qid'].n_unique()} queries", flush=True)
    ranks = true_ranks(ranked, "rank_score")
    top = (ranked.filter(~pl.col("is_true")).group_by("qid")
           .agg(pl.col("ik14", "rank_score").top_k_by("rank_score", TOP))
           .explode("ik14", "rank_score").sort(["qid", "rank_score"], descending=[False, True])
           .with_columns(r=pl.int_range(pl.len()).over("qid") + 1))
    n_cands = ranked.group_by("qid").len("n_cands")
    del ranked
    pool = (pl.scan_parquet(args.pool).filter(pl.col("qid").is_in(qids))
            .select("qid", "ik14", "smiles", "formula", "generated", "guided", "edit_name"))
    top = top.join(pool.collect().join(top.select("qid", "ik14"), on=["qid", "ik14"]), on=["qid", "ik14"], how="left")
    # Is the truth's formula anywhere in the pool?
    forms = q.select("qid", true_hill=pl.col("formula").map_elements(_hill, return_dtype=pl.String))
    pf = (pool.select("qid", "formula").unique().collect())
    pf = pf.with_columns(hill=pl.col("formula").map_elements(_hill, return_dtype=pl.String))
    formula_in_pool = pf.join(forms, on="qid").group_by("qid").agg(
        (pl.col("hill") == pl.col("true_hill")).any().alias("formula_in_pool"))
    qq = (q.join(ranks, on="qid", how="left").join(n_cands, on="qid", how="left")
          .join(formula_in_pool, on="qid", how="left").with_columns(pl.col("formula_in_pool").fill_null(False)))
    qq.write_parquet(OUT / "queries.parquet")
    top.write_parquet(OUT / "top20.parquet")
    print(qq.group_by("pool", "cls").agg(pl.len(), pl.col("rank").is_null().mean().alias("absent"))
          .sort("pool", "cls"), flush=True)


# ---------------------------------------------------------------------------------------------- edits

def _skel(mol: Chem.Mol) -> int:
    return skeleton_of(Chem.Mol(mol))  # `casmi.structure.skeleton`: the repository's one skeleton


def _formula_of(mol: Chem.Mol) -> str:
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    return _hill(CalcMolFormula(mol)) or ""


def _add(formula: str, delta: dict[str, int]) -> str | None:
    c = Counter(parse_formula(formula))
    for e, n in delta.items():
        c[e] += n
    if any(v < 0 for v in c.values()):
        return None
    return _hill("".join(f"{e}{n}" for e, n in c.items() if n)) if c else None


DELTAS = [e.delta_counts for e in EDITS]


class Layer:
    """A set of structures: smiles -> (skeleton hash, hill formula)."""

    def __init__(self) -> None:
        self.items: dict[str, tuple[int, str]] = {}

    def add(self, smiles: str) -> None:
        if smiles in self.items:
            return
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return
        self.items[smiles] = (_skel(mol), _formula_of(mol))

    def formulas(self) -> set[str]:
        return {f for _, f in self.items.values()}


def expand(layer: Layer, allowed: set[str] | None, budget: float, seen: set[str]) -> tuple[Layer, bool]:
    """Every one-edit product of `layer` whose formula is in `allowed` (None: any); False if the time
    budget ran out (the layer is then partial)."""
    out = Layer()
    t0 = time.monotonic()
    for smi, (_, f) in layer.items.items():
        for e, d in zip(EDITS, DELTAS, strict=True):
            if allowed is not None:
                g = _add(f, d)
                if g is None or g not in allowed:
                    continue
            for p in apply_edit(smi, e):
                if p not in seen:
                    out.add(p)
            if time.monotonic() - t0 > budget:
                return out, False
    return out, True


def plus(formulas: set[str]) -> set[str]:
    """Formulas one edit away from any of `formulas`."""
    out = set()
    for f in formulas:
        for d in DELTAS:
            g = _add(f, d)
            if g is not None:
                out.add(g)
    return out


def meets(a: Layer, b: Layer, keycache: dict[str, str | None]) -> bool:
    """Do layers share a structure (same metric key; checked on heavy-atom-skeleton matches only)?"""
    by_skel: dict[int, list[str]] = {}
    for s, (k, _) in b.items.items():
        by_skel.setdefault(k, []).append(s)
    for s, (k, _) in a.items.items():
        if k not in by_skel:
            continue
        ka = keycache.setdefault(s, metric_key(s))
        for t in by_skel[k]:
            if ka is not None and ka == keycache.setdefault(t, metric_key(t)):
                return True
    return False


def edit_distance(truths: list[str], cands: list[str], budget: float, deep_k: int) -> tuple[int | None, bool]:
    """Fewest EDITS steps from any candidate to `truth`: 1..4, or None if more (second value: complete,
    False if a time budget cut an expansion short, so None means "not within 4, as far as searched").

    Edits are applied forwards from both sides (the vocabulary holds each edit's inverse: attach/detach,
    the redox pairs, move), so a path c -> x -> truth is found as x in N1(c) and x in N1(truth); the
    distance is the symmetric one. Distances 1-2 use every candidate; 3-4 expand a second layer from the
    top `deep_k` candidates only, pruned to formulas that can still meet the truth's side.
    """
    keycache: dict[str, str | None] = {}
    t0 = Layer()
    for t in truths:
        t0.add(t)
    c0 = Layer()
    for c in cands:
        c0.add(c)
    if not t0.items or not c0.items:
        return None, True
    if meets(c0, t0, keycache):
        return 0, True
    complete = True
    c1, ok = expand(c0, None, budget, set())
    complete &= ok
    t1, ok = expand(t0, None, budget, set())
    complete &= ok
    if meets(c1, t0, keycache) or meets(c0, t1, keycache):
        return 1, complete
    if meets(c1, t1, keycache):
        return 2, complete
    deep = Layer()
    for c in cands[:deep_k]:
        deep.add(c)
    d1, ok = expand(deep, None, budget, set())
    complete &= ok
    t1f = t1.formulas()
    # Second layer from the candidates: formulas of N1(truth) (distance 3) or one edit from them (4).
    allowed = t1f | (plus(t1f) & plus(d1.formulas()))
    c2, ok = expand(d1, allowed, budget, set())
    complete &= ok
    if meets(c2, t1, keycache):
        return 3, complete
    t2, ok = expand(t1, c2.formulas(), budget, set())
    complete &= ok
    if meets(c2, t2, keycache):
        return 4, complete
    return None, complete


# ---------------------------------------------------------------------------------------------- MCS

def canonical(smiles: str) -> Chem.Mol | None:
    """Stereo-free RDKit canonical tautomer (as the metric key sees the structure); the parsed molecule if
    canonicalisation fails."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    try:
        return _TAUTOMER.Canonicalize(mol)
    except (ValueError, RuntimeError):
        return mol


def mcs_ops(a: Chem.Mol, b: Chem.Mol, timeout: int) -> dict | None:
    """Mapped edits between truth `a` and candidate `b`: the better (fewer ops) of two MCS mappings,
    elements with exact bond orders and elements with any bond order (rings may open in both)."""
    best, ged_min = None, None
    for typer in (rdFMCS.BondCompare.CompareOrder, rdFMCS.BondCompare.CompareAny):
        m = _mcs_ops(a, b, timeout, typer)
        if m is None or m.get("ops") is None:
            continue
        ged_min = m["ged"] if ged_min is None else min(ged_min, m["ged"])
        if best is None:
            best = m
        else:
            timed = best["timeout"] or m["timeout"]
            best = min(best, m, key=lambda x: (x["ops"], x["ged"]))
            best["timeout"] = timed
    if best is not None:
        best["ged_min"] = ged_min
    return best


def _mcs_ops(a: Chem.Mol, b: Chem.Mol, timeout: int, typer) -> dict | None:
    p = rdFMCS.MCSParameters()
    p.AtomTyper = rdFMCS.AtomCompare.CompareElements
    p.BondTyper = typer
    p.BondCompareParameters.RingMatchesRingOnly = False
    p.BondCompareParameters.CompleteRingsOnly = False
    p.Timeout = timeout
    res = rdFMCS.FindMCS([a, b], p)
    out = {"timeout": bool(res.canceled), "mcs_atoms": res.numAtoms, "mcs_bonds": res.numBonds,
           "atoms_t": a.GetNumAtoms(), "atoms_c": b.GetNumAtoms(), "bonds_t": a.GetNumBonds(), "bonds_c": b.GetNumBonds()}
    if res.numAtoms == 0:
        out.update(ged=out["atoms_t"] + out["atoms_c"] + out["bonds_t"] + out["bonds_c"], ops=99)
        return out
    q = Chem.MolFromSmarts(res.smartsString)
    ma = a.GetSubstructMatch(q, useChirality=False)
    mb = b.GetSubstructMatch(q, useChirality=False)
    if not ma or not mb:
        out.update(ged=None, ops=None)
        return out
    a2b = dict(zip(ma, mb, strict=True))
    b2a = {v: k for k, v in a2b.items()}
    # Bonds between mapped atoms: present in both (order may differ), or only in one (a rewiring).
    order_changes = rewired = shared = 0
    for bond in a.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if i in a2b and j in a2b:
            other = b.GetBondBetweenAtoms(a2b[i], a2b[j])
            if other is None:
                rewired += 1
            else:
                shared += 1
                order_changes += other.GetBondType() != bond.GetBondType()
    for bond in b.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if i in b2a and j in b2a and a.GetBondBetweenAtoms(b2a[i], b2a[j]) is None:
            rewired += 1
    # Charge/H changes on mapped atoms are not counted (bond orders absorb most).

    def components(mol: Chem.Mol, mapped: dict[int, int], to_t: dict[int, int] | None) -> list[tuple[frozenset, tuple]]:
        """Unmapped connected components: (the truth-indexed mapped atoms they attach to, element multiset)."""
        un = {x.GetIdx() for x in mol.GetAtoms()} - set(mapped)
        seen: set[int] = set()
        comps = []
        for s in sorted(un):
            if s in seen:
                continue
            comp, stack, anc = {s}, [s], set()
            while stack:
                u = stack.pop()
                for nb in mol.GetAtomWithIdx(u).GetNeighbors():
                    v = nb.GetIdx()
                    if v in un and v not in comp:
                        comp.add(v)
                        stack.append(v)
                    elif v in mapped:
                        anc.add(v if to_t is None else to_t[v])
            seen |= comp
            comps.append((frozenset(anc), tuple(sorted(mol.GetAtomWithIdx(i).GetSymbol() for i in comp))))
        return comps

    ca, cb = components(a, a2b, None), components(b, b2a, b2a)
    # A substituent removed and another attached at the same anchor is one replacement; the same
    # substituent removed at one anchor and attached at another is one move; any other is one op each.
    subst = moves = 0
    left_a, left_b = [], list(cb)
    for anc, comp in ca:
        j = next((i for i, (anc_b, _) in enumerate(left_b) if anc_b == anc), None)
        if j is None:
            left_a.append(comp)
        else:
            left_b.pop(j)
            subst += 1
    left_b = [comp for _, comp in left_b]
    for comp in left_a:
        if comp in left_b:
            left_b.remove(comp)
            moves += 1
        else:
            subst += 1
    subst += len(left_b)
    subst += moves
    # Bonds present in both under the atom mapping (whether or not the MCS kept them) are shared.
    unmatched = (out["atoms_t"] - res.numAtoms + out["atoms_c"] - res.numAtoms
                 + out["bonds_t"] - shared + out["bonds_c"] - shared)
    out.update(ged=unmatched + order_changes, ops=subst + (rewired + 1) // 2 + order_changes,
               subst=subst, moves=moves, rewired=rewired, order_changes=order_changes)
    return out


# ---------------------------------------------------------------------------------------------- driver

def _work(task: tuple) -> dict:
    RDLogger.DisableLog("rdApp.*")
    qid, truth, cands, edit_budget, deep_k, mcs_timeout, mcs_k = task
    t0 = time.monotonic()
    a = canonical(truth)
    if a is None:
        return {"qid": qid}
    cmols = [canonical(c) if c else None for c in cands]
    # Morgan Tanimoto on canonical tautomers.
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fa = gen.GetFingerprint(a)
    sims = [DataStructs.TanimotoSimilarity(fa, gen.GetFingerprint(m)) if m is not None else 0.0 for m in cmols]
    row = {"qid": qid, **{f"tan_top{k}": max(sims[:k]) for k in TOPS}, "nearest_r": int(np.argmax(sims)) + 1}
    starts = [truth] + ([Chem.MolToSmiles(a)] if a is not None else [])
    d, complete = edit_distance(starts, cands, edit_budget, deep_k)
    row.update(edit_dist=d, edit_complete=complete, t_edit=time.monotonic() - t0)
    best, ged_min = None, None
    n_timeout = 0
    for r, m in enumerate(cmols[:mcs_k], 1):
        if a is None or m is None:
            continue
        o = mcs_ops(a, m, mcs_timeout)
        if o is None:
            continue
        n_timeout += o["timeout"]
        ged_min = o["ged_min"] if ged_min is None else min(ged_min, o["ged_min"])
        if best is None or (o["ops"], o["ged"]) < (best["ops"], best["ged"]):
            best = {**o, "r": r}
    row.update(mcs_timeouts=n_timeout, mcs_ged_min=ged_min, t_total=time.monotonic() - t0)
    if best is not None:
        row.update({f"mcs_{k}": v for k, v in best.items() if k in ("ops", "ged", "subst", "moves", "rewired", "order_changes",
                                                                     "mcs_atoms", "atoms_t", "atoms_c", "r", "timeout")})
    return row


def distances(args: argparse.Namespace) -> None:
    qq = pl.read_parquet(OUT / "queries.parquet")
    top = pl.read_parquet(OUT / "top20.parquet")
    lost = (pl.col("rank").is_null()) | ((pl.col("cls") == "C3") & (pl.col("rank") > MAX_RANK))
    target = qq.filter(lost)
    if args.limit:
        target = target.sample(args.limit, seed=0)
    cands = top.sort("qid", "r").group_by("qid", maintain_order=True).agg("smiles")
    tasks = target.join(cands, on="qid").select("qid", "smiles", pl.col("smiles_right").alias("cands"))
    print(f"{tasks.height} target queries", flush=True)
    work = [(q, s, c, args.edit_budget, args.deep_k, args.mcs_timeout, args.mcs_k) for q, s, c in tasks.iter_rows()]
    rows = []
    t0 = time.monotonic()
    with mp.get_context("forkserver").Pool(args.workers, maxtasksperchild=20) as pool:
        for i, row in enumerate(pool.imap_unordered(_work, work, chunksize=1), 1):
            rows.append(row)
            if i % 50 == 0:
                print(f"{i}/{len(work)} {time.monotonic() - t0:.0f}s", flush=True)
    res = pl.DataFrame(rows, infer_schema_length=None)
    # Formula of the truth against the top candidates' (each in the query's precursor mass window).
    sub = top.filter(pl.col("qid").is_in(tasks["qid"].implode())).sort("qid", "r")
    hill_t = dict(zip(qq["qid"].to_list(), [_hill(f) for f in qq["formula"].to_list()], strict=True))
    near = dict(zip(res["qid"].to_list(), res["nearest_r"].to_list(), strict=True))
    sims = []
    s_qid, s_r = sub["qid"].to_numpy(), sub["r"].to_numpy()
    s_hill = [_hill(f) for f in sub["formula"].to_list()]
    for q in tasks["qid"].to_list():
        idx = np.flatnonzero(s_qid == q)
        same = np.array([s_hill[x] == hill_t[q] for x in idx])
        row = {"qid": q, "nearest_same_formula": bool(same[s_r[idx] == near[q]].any()),
               "top1_same_formula": bool(same[0])}
        for k in (5, 20):
            row[f"top{k}_any_same_formula"] = bool(same[s_r[idx] <= k].any())
        sims.append(row)
    res = res.join(pl.DataFrame(sims), on="qid").join(target.select("qid", "pool", "cls", "rank", "formula_in_pool"), on="qid")
    res.write_parquet(args.out)
    print(f"wrote {args.out}", flush=True)


# ---------------------------------------------------------------------------------------------- report

def bucket(col: str) -> pl.Expr:
    c = pl.col(col)
    return (pl.when(c.is_null()).then(pl.lit(">4/none")).when(c == 0).then(pl.lit("0")).when(c <= 1).then(pl.lit("1")).when(c == 2).then(pl.lit("2"))
            .when(c <= 4).then(pl.lit("3-4")).otherwise(pl.lit(">4/none")))


def report(args: argparse.Namespace) -> None:
    qq = pl.read_parquet(OUT / "queries.parquet")
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=250):
        print("== population (np/pub) ==")
        print(qq.group_by("pool", "cls").agg(
            pl.len().alias("n"), pl.col("rank").is_null().mean().round(3).alias("absent"),
            (pl.col("rank") <= 1).mean().round(3).alias("top1"),
            ((pl.col("rank") > 1) & (pl.col("rank") <= 5)).mean().round(3).alias("r2_5"),
            ((pl.col("rank") > 5) & (pl.col("rank") <= MAX_RANK)).mean().round(3).alias("r6_25"),
            (pl.col("rank") > MAX_RANK).mean().round(3).alias("r_gt25"),
            pl.when(pl.col("rank") <= MAX_RANK).then(1 / pl.col("rank")).otherwise(0).mean().round(3).alias("mrr"),
            pl.col("formula_in_pool").mean().round(3).alias("formula_in_pool")).sort("pool", "cls"))
        res = pl.read_parquet(args.out).with_columns(
            grp=pl.when(pl.col("rank").is_null()).then(pl.lit("absent")).otherwise(pl.lit("lost>25")))
        print(f"MCS timeouts: {res['mcs_timeouts'].sum()} pairs over {(res['mcs_timeouts'] > 0).sum()} queries "
              f"(best pair timed out in {res['mcs_timeout'].sum()}); edit search incomplete in "
              f"{(~res['edit_complete']).sum()} of {res.height}")
        keys = ["grp", "pool", "cls"]
        print("== similarity / formula ==")
        print(res.group_by(keys).agg(
            pl.len().alias("n"), *(pl.col(f"tan_top{k}").median().round(2).alias(f"tan{k}_med") for k in TOPS),
            (pl.col("tan_top20") >= 0.7).mean().round(2).alias("tan20>=.7"),
            pl.col("nearest_same_formula").mean().round(2).alias("near_same_f"),
            pl.col("top1_same_formula").mean().round(2).alias("top1_same_f"),
            pl.col("top20_any_same_formula").mean().round(2).alias("top20_any_same_f"),
            pl.col("formula_in_pool").mean().round(2).alias("f_in_pool")).sort(keys))
        for col in ("edit_dist", "mcs_ops", "mcs_ged_min"):
            print(f"== {col} buckets (share of group) ==")
            b = res.with_columns(b=bucket(col)).group_by(*keys, "b").len().with_columns(
                share=(pl.col("len") / pl.col("len").sum().over(keys)).round(3))
            print(b.pivot("b", index=keys, values="share").fill_null(0).sort(keys))
        print("== mcs_ged quantiles ==")
        print(res.group_by(keys).agg(*(pl.col("mcs_ged_min").quantile(x).alias(f"q{int(x*100)}") for x in (0.1, 0.25, 0.5, 0.75)),
                                     pl.col("atoms_t" if "atoms_t" in res.columns else "mcs_atoms_t").median().alias("atoms_t_med"))
              .sort(keys))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["extract", "distances", "report"])
    ap.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    ap.add_argument("--pool", type=Path, default=ROOT / "data/eval_v2g/pool.parquet")
    ap.add_argument("--ranked", type=Path, default=ROOT / "data/eval_v2g/ranked_v3_frag_s2_readout_bag8.parquet")
    ap.add_argument("--out", type=Path, default=OUT / "distances.parquet")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--edit-budget", type=float, default=60.0, help="seconds per expansion layer")
    ap.add_argument("--deep-k", type=int, default=5, help="candidates expanded two edits deep")
    ap.add_argument("--mcs-timeout", type=int, default=10)
    ap.add_argument("--mcs-k", type=int, default=TOP)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    {"extract": extract, "distances": distances, "report": report}[args.stage](args)


if __name__ == "__main__":
    main()
