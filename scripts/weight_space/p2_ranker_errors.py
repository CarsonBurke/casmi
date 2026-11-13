"""Error anatomy of A3 stage 2 (fit 0, as-is lists): what beats the truth, and how many errors are near-duplicates.

For each query: its stage-2 top 25 and its true rows (from the A3 shortlist with fit 0's OOF scores). RDKit per
structure: the competition metric key (`casmi.chem.metric_key`), a neutral-parent key (largest fragment, uncharged,
then metric key), a skeleton key (heavy-atom graph with every bond single, no charges/H/aromatic flags: equal
skeletons differ only in bond orders / H placement / charges), Murcko scaffold and its generic form, Morgan-2 bits.

Per failure (truth in shortlist, beaten as-is), the top competitor vs the truth is put in the first matching class:
mislabel (same metric key), neutral-parent duplicate, same skeleton (same formula: tautomer / double-bond position
the canonicaliser did not merge), same formula + same Murcko scaffold (substituent/positional isomer on the core),
same formula other scaffold, different formula. Also: submission-style RR (metric-key dedupe of the ranked list,
`casmi.metric.dedupe_by_key`) vs the offline midrank RR. Output OUT/errors/.
"""

from __future__ import annotations

import json
from multiprocessing import Pool

import numpy as np
import polars as pl
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

from casmi.chem import metric_key
from scripts.weight_space.p2_ranker_common import OUT, SHORT, STAGE2

RDLogger.DisableLog("rdApp.*")


def describe(smi: str) -> tuple:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return (smi, None, None, None, None, None, None)
    key = metric_key(smi)
    try:
        parent = rdMolStandardize.Uncharger().uncharge(rdMolStandardize.LargestFragmentChooser().choose(mol))
        pkey = metric_key(Chem.MolToSmiles(parent))
    except Exception:  # noqa: BLE001 - RDKit raises several types
        pkey = None
    sk = Chem.RWMol(Chem.RemoveHs(mol))
    for a in sk.GetAtoms():
        a.SetFormalCharge(0)
        a.SetNumExplicitHs(0)
        a.SetNoImplicit(False)
        a.SetIsAromatic(False)
        a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    for b in sk.GetBonds():
        b.SetBondType(Chem.BondType.SINGLE)
        b.SetIsAromatic(False)
        b.SetStereo(Chem.BondStereo.STEREONONE)
    try:
        skel = Chem.MolToSmiles(sk, canonical=True)
    except Exception:  # noqa: BLE001
        skel = None
    try:
        scaf = MurckoScaffold.GetScaffoldForMol(mol)
        murcko = Chem.MolToSmiles(scaf)
        generic = Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(scaf))
    except Exception:  # noqa: BLE001
        murcko = generic = None
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, 2048)
    return (smi, key, pkey, skel, murcko, generic, DataStructs.BitVectToText(fp))


def main() -> None:
    out = OUT / "errors"
    out.mkdir(parents=True, exist_ok=True)
    cols = ["qid", "ik14", "smiles", "formula", "is_true", "in_pubchem", "in_coconut", "in_lotus", "in_library",
            "generated", "guided", "guided_kind", "edit_kind", "guided_routes", "n_routes", "pc_synonyms"]
    t = pl.read_parquet(SHORT, columns=cols)
    fit = (pl.scan_parquet(STAGE2).select("qid", "ik14", "rank_score")
           .join(t.lazy().select("qid", "ik14"), on=["qid", "ik14"], how="semi").collect())
    t = t.join(fit, on=["qid", "ik14"], how="left").with_columns(
        r=pl.col("rank_score").rank("ordinal", descending=True).over("qid"))
    keep = t.filter((pl.col("r") <= 25) | pl.col("is_true")).sort("qid", "r")
    smiles = keep["smiles"].unique().to_list()
    with Pool(10) as p:
        desc = p.map(describe, smiles, chunksize=200)
    d = pl.DataFrame(desc, schema=["smiles", "key", "pkey", "skel", "murcko", "generic", "fp"], orient="row")
    keep = keep.join(d, on="smiles", how="left")
    keep.write_parquet(out / "top25_truth.parquet")
    q = pl.read_parquet(OUT / "queries.parquet").select("qid", "pool", "cls", "wh", "nbin", "rr_s2", "s2_rank")

    def tanimoto(a: str | None, b: str | None) -> float | None:
        if a is None or b is None:
            return None
        return DataStructs.TanimotoSimilarity(DataStructs.CreateFromBitString(a), DataStructs.CreateFromBitString(b))

    def prov(r: dict) -> str:
        db = any(bool(r[c]) for c in ("in_pubchem", "in_coconut", "in_lotus"))
        lib = bool(r["in_library"])
        if db:
            return "db+lib" if lib else ("db_np" if (r["in_coconut"] or r["in_lotus"]) else "db_pubchem_only")
        if lib:
            return "lib_only"
        return "guided_only" if r["guided"] else ("generated_only" if r["generated"] else "other")

    rows, sub = [], []
    for (qid,), g in keep.group_by("qid", maintain_order=True):
        g = g.sort("r")
        tr = g.filter(pl.col("is_true"))
        tkeys = set(tr["key"].drop_nulls().to_list())
        best_t = tr.sort("r").row(0, named=True) if tr.height else None
        top = g.filter(pl.col("r") <= 25)
        # Submission: dedupe the top-25 list by metric key, first match of the truth's key.
        seen, rank_sub = [], None
        for k, it in zip(top["key"].to_list(), top["is_true"].to_list(), strict=True):
            if k is None or k in seen:
                continue
            seen.append(k)
            if it or k in tkeys:
                rank_sub = len(seen)
                break
        neg = top.filter(~pl.col("is_true"))
        mislabel_above = int(neg.filter(pl.col("key").is_in(list(tkeys)) & (pl.col("r") < (best_t["r"] if best_t else 99))).height) if tkeys else 0
        sub.append({"qid": qid, "rank_sub": rank_sub, "mislabel_above": mislabel_above,
                    "truth_r": best_t["r"] if best_t else None,
                    "dup_keys_above": int(len(top.filter(pl.col("r") < (best_t["r"] if best_t else 26))["key"]) -
                                          top.filter(pl.col("r") < (best_t["r"] if best_t else 26))["key"].n_unique())})
        if best_t is None or best_t["r"] == 1:
            continue
        above = neg.filter(pl.col("r") < best_t["r"])
        for c in above.iter_rows(named=True):
            if c["key"] is not None and c["key"] in tkeys:
                kind = "mislabel_same_metric_key"
            elif c["pkey"] is not None and c["pkey"] == best_t["pkey"]:
                kind = "neutral_parent_duplicate"
            elif c["formula"] == best_t["formula"] and c["skel"] is not None and c["skel"] == best_t["skel"]:
                kind = "same_skeleton_bond_order_or_H"
            elif c["formula"] == best_t["formula"] and c["murcko"] is not None and c["murcko"] == best_t["murcko"] and c["murcko"] != "":
                kind = "same_formula_same_scaffold"
            elif c["formula"] == best_t["formula"]:
                kind = "same_formula_other_scaffold"
            else:
                kind = "different_formula"
            rows.append({"qid": qid, "comp_r": c["r"], "truth_r": best_t["r"], "kind": kind,
                         "tanimoto": tanimoto(c["fp"], best_t["fp"]), "same_formula": c["formula"] == best_t["formula"],
                         "same_generic": c["generic"] == best_t["generic"], "same_skel": c["skel"] == best_t["skel"],
                         "comp_prov": prov(c), "truth_prov": prov(best_t), "comp_smiles": c["smiles"],
                         "truth_smiles": best_t["smiles"], "comp_kind": c["guided_kind"] or c["edit_kind"],
                         "comp_routes": c["guided_routes"], "comp_syn": c["pc_synonyms"], "truth_syn": best_t["pc_synonyms"]})
    comp = pl.DataFrame(rows).join(q, on="qid")
    comp.write_parquet(out / "competitors_above_truth.parquet")
    sub = pl.DataFrame(sub).join(q, on="qid", how="right")
    sub.write_parquet(out / "submission_rr.parquet")

    res = {}
    first = comp.filter(pl.col("comp_r") == 1)
    for name, f in (("headline", pl.col("pool") != "e180"), ("e180", pl.col("pool") == "e180")):
        for cl in ("all", "C1", "C2", "C3"):
            g = first.filter(f & ((pl.col("cls") == cl) if cl != "all" else pl.lit(True)))
            if not g.height:
                continue
            w = g["wh"] if name == "headline" else pl.Series(np.ones(g.height))
            W = float(w.sum())

            def share(expr):
                return float((g.select(expr.cast(pl.Float64))[:, 0] * w).sum() / W)
            res[f"{name}/{cl}"] = {
                "n": g.height, "mass": W,
                "kind": {k: share(pl.col("kind") == k) for k in ["mislabel_same_metric_key", "neutral_parent_duplicate",
                         "same_skeleton_bond_order_or_H", "same_formula_same_scaffold", "same_formula_other_scaffold", "different_formula"]},
                "same_formula": share(pl.col("same_formula")), "same_generic_scaffold": share(pl.col("same_generic")),
                "tanimoto_mean": share(pl.col("tanimoto").fill_null(0)),
                "tanimoto_ge_0.7": share(pl.col("tanimoto").fill_null(0) >= 0.7),
                "tanimoto_median_unw": float(g["tanimoto"].median()),
                "comp_prov": {k: share(pl.col("comp_prov") == k) for k in first["comp_prov"].unique().sort().to_list()},
                "truth_prov": {k: share(pl.col("truth_prov") == k) for k in first["truth_prov"].unique().sort().to_list()}}
    # All competitors above the truth (truth within the top 25 or deeper; only the top 25 listed).
    allc = comp.filter(pl.col("pool") != "e180")
    res["above_truth_all_kinds_wh"] = (allc.group_by("kind").agg(pl.col("wh").sum()).with_columns(pl.col("wh") / pl.col("wh").sum())
                                       .sort("wh", descending=True).rows())
    hs = sub.filter(pl.col("pool") != "e180")
    rr_sub = hs.select(pl.when(pl.col("rank_sub").is_not_null()).then(1 / pl.col("rank_sub")).otherwise(0.0))[:, 0].to_numpy()
    # Offline as-is midrank RR (rr_s2 is as-is).
    w = hs["wh"].to_numpy()
    res["submission_dedupe"] = {"offline_asis_mrr": float(w @ hs["rr_s2"].to_numpy()), "submission_asis_mrr_top25": float(w @ rr_sub),
                                "queries_mislabel_above": float(w @ (hs["mislabel_above"].fill_null(0).to_numpy() > 0)),
                                "queries_dupkeys_above": float(w @ (hs["dup_keys_above"].fill_null(0).to_numpy() > 0))}
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
