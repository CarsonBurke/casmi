"""Fixed W1 distinct-owner and ion-localization A/B on signed measured donors."""

from __future__ import annotations

import argparse
from functools import cache
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import Chem

from casmi import receipt, usage
from casmi.analog_ctx.alignment import FragmentIndex, align_peaks, exclusive_pairs
from casmi.analog_ctx.diffspec import AtomSites, mcs_sites
from casmi.analogs import TOL_DA, _clean
from casmi.chem import ELEMENT_MASSES, formula_vector, parse_formula
from casmi.compile_cache import grant
from casmi.e2s.kpack import PackedStore
from casmi.metric import grouped_rr
from casmi.molstore import MolStore, atom_features, bond_features, mol_cache
from casmi.spectra import SpectrumStore
from scripts.iso_rag.v4_preflight import read, signed_table, verified
from scripts.iso_unified.evaluate import paired

RAG = Path("tmp/iso_rag_20261125")
W1 = Path("tmp/w1_autopsy_20261125")
POSNEG = ("[M+H]+", "[M-H]-")
KEY = ("bag_id", "row")
IDENTITY = ("bag_id", "qid", "ik14")
WEIGHT = 0.5


def word_bits(values: tuple[int, int]) -> np.ndarray:
    return np.asarray(values, dtype=np.int64).view(np.uint64)


def scrambled(sites: AtomSites, mol: Chem.Mol, rng: np.random.Generator) -> AtomSites:
    """Shuffle site roles among atoms with the same element and charge."""
    part = [0, 0]
    types: dict[tuple[int, int], list[int]] = {}
    for atom in mol.GetAtoms():
        kind = atom.GetAtomicNum(), atom.GetFormalCharge()
        types.setdefault(kind, []).append(atom.GetIdx())
    for old_atoms in types.values():
        for old, new in zip(old_atoms, rng.permutation(old_atoms).tolist(), strict=True):
            for j, words in enumerate(sites):
                part[j] |= ((words[old // 64] >> (old % 64)) & 1) << new
    out = np.asarray([(bits & ((1 << 64) - 1), bits >> 64) for bits in part], dtype=np.uint64).view(np.int64)
    return AtomSites(tuple(out[0].tolist()), tuple(out[1].tolist()))


def formula_events(index: FragmentIndex, sites: AtomSites) -> np.ndarray:
    """Counts by formula of nonempty core-only and edit-touching fragment masks."""
    fragments = np.stack((index.low[index.frag_order], index.high[index.frag_order]), -1)
    formula = np.repeat(np.arange(len(index.masses)), np.diff(index.offsets))
    core = ((fragments & ~word_bits(sites.core)) == 0).all(-1) & (fragments != 0).any(-1)
    edit = ((fragments & word_bits(sites.modified)) != 0).any(-1)
    return np.stack([np.bincount(formula, weights=hit, minlength=len(index.masses)) for hit in (core, edit)], -1)


def ion_pairs(q: np.ndarray, d: np.ndarray, delta: float) -> tuple[np.ndarray, ...]:
    if abs(delta) > 2 * TOL_DA:
        return exclusive_pairs(q[:, 0], d[:, 0], delta)
    qr = align_peaks(q[:, 0], d[:, 0], None, None).donor[:, 0]
    rq = align_peaks(d[:, 0], q[:, 0], None, None).donor[:, 0]
    qi = np.flatnonzero(qr >= 0)
    qi = qi[rq[qr[qi]] == qi]
    return qi, qr[qi], np.zeros(len(qi), dtype=bool)


def read_pair(row, query, library, clean, donor_row, idx, mol, stats) -> tuple:
    qid, did = row["query_row"], row["lib_row"]
    q_type, d_type = query.adduct_id[qid], library.adduct_id[did]
    if q_type < 0 or d_type < 0:
        return False, False, False, 0, 0, 0., 0., 0.
    qcharge, rcharge = query.adducts.names[q_type], library.adducts.names[d_type]
    if qcharge != rcharge or qcharge not in POSNEG:
        return False, False, False, 0, 0, 0., 0., 0.
    cv, dv = (formula_vector(parse_formula(row[k])).astype(np.int16) for k in ("formula", "donor_formula"))
    diff = cv - dv
    qmass, dmass = float(cv @ ELEMENT_MASSES), float(dv @ ELEMENT_MASSES)
    delta = qmass - dmass
    if abs(query.precursor_mz[qid] - library.precursor_mz[did] - delta) > 2 * TOL_DA:
        return True, False, False, 0, 0, 0., 0., 0.
    q, d = clean(True, qid), clean(False, did)
    qi, ri, shifted = ion_pairs(q, d, delta)
    if not len(qi):
        return True, False, False, 0, 0, 0., 0., 0.
    co, do = row["row"], donor_row[row["ref_draw"]]
    cf, df = idx(True, co), idx(False, do)
    q_neutral = q[qi, 0] + (qmass - query.precursor_mz[qid])
    d_neutral = d[ri, 0] + (dmass - library.precursor_mz[did])
    weights = np.sqrt(q[qi, 1] * d[ri, 1])
    hits = []
    for qm, dm, shift, weight in zip(q_neutral, d_neutral, shifted, weights, strict=True):
        qf, rf = cf.formulas_near(qm), df.formulas_near(dm)
        ia, ib = np.nonzero((cf.vectors[qf, None] - df.vectors[rf] == (diff if shift else 0)).all(-1))
        if len(ia):
            hits.append((qf[ia], rf[ib], int(shift), float(weight)))
    if not hits or not weights.sum():
        return True, False, False, len(qi), int(shifted.sum()), 0., 0., 0.
    denom = float(weights.sum())
    compatible = sum(weight for _, _, _, weight in hits) / denom
    ca, da = mol(True, co, row["draw"]), mol(False, do, row["ref_draw"])
    sites = stats(row["draw"], row["ref_draw"], ca, da)
    if sites is None:
        return True, True, False, len(qi), int(shifted.sum()), 0., 0., 0.
    rng = np.random.default_rng(0)
    shuffled = tuple(scrambled(s, m, rng) for s, m in zip(sites, (ca, da), strict=True))
    count_c, count_d = np.diff(cf.offsets), np.diff(df.offsets)
    result = []
    for cs, ds in (sites, shuffled):
        c, r = formula_events(cf, cs), formula_events(df, ds)
        value = 0.
        for q_formula, d_formula, shift, weight in hits:
            count = count_c[q_formula] @ count_d[d_formula]
            if count:
                value += weight * float(c[q_formula, shift] @ r[d_formula, shift]) / count
        result.append(value / denom)
    return True, True, True, len(qi), int(shifted.sum()), compatible, *result


def rank(bags: pl.DataFrame, rows: pl.DataFrame, arms: tuple[str, ...]) -> pl.DataFrame:
    with_truth = rows.join(bags.select("bag_id", "truth_key"), on="bag_id", validate="m:1").sort(*KEY)
    bag_ids = with_truth["bag_id"].to_numpy()
    starts = np.flatnonzero(np.r_[True, np.diff(bag_ids) != 0])
    if not np.array_equal(bag_ids[starts], bags["bag_id"].to_numpy()):
        raise ValueError("ranking rows do not retain the frozen 97 bags")
    truth = (with_truth["key"] == with_truth["truth_key"]).to_numpy()
    keys = with_truth["key"].to_numpy()
    return bags.select("bag_id", "qid", "family").with_columns(
        *[pl.Series(arm, np.nan_to_num(grouped_rr(starts, truth, with_truth[arm].to_numpy(), keys))) for arm in arms])


def run(data: Path, out: Path) -> dict:
    old = data / W1 / "donor-edit-alignment"
    proof_path = old / "read.json"
    proof = read(proof_path)
    origin = verified(data / RAG / "wide-donors/w1-input/input.json", proof["inputs"]["r25_origin"])
    sidecar = verified(data / RAG / "v4-flash-sidecars/w1-r25/manifest.json", proof["inputs"]["r25_sidecar"])
    stage = verified(data / W1 / "stage-v3/read.json", proof["inputs"]["w1_stage"])
    qpath = verified(stage.with_name("queries.parquet"), read(stage)["outputs"]["queries.parquet"])
    q = (pl.read_parquet(qpath).filter(pl.col("guarded") & (pl.col("pool") == "np") & ~pl.col("member")).sort("bag_id"))
    paths = {name: verified(old / f"{name}.parquet", proof["outputs"][f"{name}.parquet"])
             for name in ("candidates", "witnesses")}
    candidates, witnesses = (pl.read_parquet(paths[name]) for name in ("candidates", "witnesses"))
    owners = (witnesses.select(*KEY, "rank", "lib_row", "donor_key", "flash").unique()
              .sort(*KEY, "flash", "rank", descending=[False, False, True, False]))
    counts = owners.group_by(*KEY).len(name="owners")
    joined = (candidates.join(counts, on=KEY, how="left", validate="1:1").with_columns(pl.col("owners").fill_null(0)))
    if (q.height != 97 or joined.height != 12416 or owners.select(*KEY, "donor_key").is_duplicated().any()
            or not joined["owners"].equals(joined["edit_owner_count"], check_names=False)):
        raise ValueError("the witness roster changed its physical candidates or distinct donor owners")
    selected = owners.join(counts.filter(pl.col("owners") >= 2), on=KEY, how="semi").group_by(
        *KEY, maintain_order=True).head(2)
    if len(selected) != 132:
        raise ValueError("expected two physical donors for each of 66 confirmed candidates")
    refs = pl.read_parquet(signed_table(origin, "reference_structures"), columns=["mol_id", "metric_key", "formula", "smiles"])
    donors = pl.read_parquet(signed_table(origin, "donors"), columns=["bag_id", "rank", "lib_row", "key", "formula", "query_row"])
    donors = donors.rename({"key": "donor_key", "formula": "donor_formula"})
    drawings = pl.read_parquet(signed_table(origin, "drawings"), columns=["row", "smiles"]).rename({"smiles": "draw"})

    spec = read(origin)
    stores = {name: origin.parent / location["path"] for name, location in spec["stores"].items()}
    verified(stores["graph"] / "packed.json", spec["stores"]["graph"]["files"]["packed.json"])
    manifests = read(sidecar)["inputs"]
    for name in ("query_store", "reference_store"):
        for file in ("adducts.txt", "meta.parquet", "mz.npy", "intensity.npy", "peak_off.npy"):
            digest = manifests[f"{name}/{file}"]
            verified(stores[name] / file, digest)
    query, library = (SpectrumStore(stores[name]) for name in ("query_store", "reference_store"))
    selected = (selected.join(donors, on=("bag_id", "rank", "lib_row", "donor_key"), validate="m:1")
                .join(candidates.select(*KEY, "formula", "key"), on=KEY, validate="m:1")
                .join(drawings, on="row", validate="m:1"))
    # Resolve physical owners after all joins in the actual order they produced.
    selected = (selected.with_columns(mol_id=pl.Series(library.mol_id[selected["lib_row"].to_numpy()]).cast(refs.schema["mol_id"]))
                .join(refs.rename({"smiles": "ref_draw"}), left_on=("mol_id", "donor_formula", "donor_key"),
                      right_on=("mol_id", "formula", "metric_key"), validate="m:1"))
    if selected.height != 132 or selected.filter(pl.col("key") == pl.col("donor_key")).height:
        raise ValueError("candidate-local and physical donor withholding failed")
    cm = PackedStore(stores["graph"])
    mc = mol_cache()
    draws = selected["ref_draw"].unique().sort()
    donor_row = dict(zip(draws, map(int, mc.rows(draws, workers=min(grant(), 4))), strict=True))
    dm = MolStore(mc)

    @cache
    def clean(is_query, ix):
        spectra = query if is_query else library
        return _clean(*spectra.peaks(ix), spectra.precursor_mz[ix])

    @cache
    def frag(is_candidate, row):
        return FragmentIndex.from_store(cm if is_candidate else dm, row)

    @cache
    def drawn(is_candidate, row, smiles):
        molecule = Chem.MolFromSmiles(smiles)
        store = cm if is_candidate else dm
        bonds, bond_values = bond_features(molecule)
        native_bonds, native_values = store.bond_arrays(row)
        if (not np.array_equal(store.atoms(row), atom_features(molecule))
                or not np.array_equal(bonds, native_bonds) or not np.array_equal(bond_values, native_values)):
            raise ValueError("the signed drawing and packed fragments use different atom order")
        return molecule

    @cache
    def sites(_candidate_smiles, _reference_smiles, candidate, reference):
        return mcs_sites(candidate, reference)

    measurements = [
        read_pair(row, query, library, clean, donor_row, frag, drawn, sites)
        for row in selected.iter_rows(named=True)
    ]
    cols = ("comparable", "annotated", "mapped", "ions", "shifted", "compatible", "localized", "scrambled")
    selected = selected.hstack(pl.DataFrame(measurements, schema=list(cols), orient="row"))
    agg = selected.group_by(*KEY).agg(
        pl.col("flash").min().alias("second_flash"),
        *[(pl.col(name) * pl.col("flash")).mean().alias(name) for name in cols[-3:]])
    score_file = data / RAG / "v4-flash-flagship/w1.parquet"
    score_proof = score_file.with_suffix(".receipt.json")
    stage_scores = read(score_proof)
    if stage_scores["inputs"]["default/library"] != receipt.file_digest(sidecar):
        raise ValueError("flagship scores use a different R25 input")
    stage_score = pl.read_parquet(verified(score_file, stage_scores["output"]), columns=[*IDENTITY, "score"])
    rows = joined.join(agg, on=KEY, how="left", validate="1:1").join(
        stage_score, on=IDENTITY, validate="1:1").with_columns(
        pl.col("second_flash", *cols[-3:]).fill_null(0.))
    if len(rows) != len(candidates):
        raise ValueError("flagship and witness candidates disagree")
    rows = rows.with_columns((pl.col("morgan_mean") + WEIGHT * pl.col("second_flash")).alias("confirmed"),
                            pl.col("score").fill_nan(None).rank().over("bag_id").truediv(128).alias("v4_quantile"))
    rows = rows.with_columns(
        *[(pl.col("confirmed") + WEIGHT * pl.col(name)).alias(name + "_arm") for name in cols[-3:]],
        (pl.col("v4_quantile") + WEIGHT * pl.col("second_flash")).alias("v4_confirmed"))
    arms = ("morgan_mean", "confirmed", *(name + "_arm" for name in cols[-3:]), "v4_quantile", "v4_confirmed")
    per = rank(q, rows, arms)
    out.mkdir(parents=True, exist_ok=False)
    per.write_parquet(out / "per-query.parquet")
    selected.select(*KEY, "rank", "lib_row", "donor_key", *cols).write_parquet(out / "localization.parquet")
    return receipt.receipt({"witnesses": paths["witnesses"], "candidates": paths["candidates"],
                            "measured_read": proof_path, "w1_queries": qpath, "origin": origin,
                            "sidecar": sidecar, "v4_scores": score_proof,
                            "localization": out / "localization.parquet", "query_scores": out / "per-query.parquet"},
                           {"queries": len(q), "pairs": len(selected),
                            "coverage": {k: int(selected[k].sum()) for k in cols[:5]},
                            "mrr25": {k: float(per[k].mean()) for k in arms},
                            "paired": {f"{a}-vs-{b}": paired((per[a] - per[b]).to_numpy(), per["family"].to_numpy())
                                       for a, b in (("confirmed", "morgan_mean"), ("v4_confirmed", "v4_quantile"),
                                                    ("localized_arm", "compatible_arm"), ("localized_arm", "scrambled_arm"),
                                                    ("localized_arm", "confirmed"))}})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with usage.Scope() as scope:
        result = run(args.data.resolve(), args.out.resolve())
    result["config"]["usage"] = scope.report()
    receipt.write(args.out / "read.json", result)
    print(result["config"], flush=True)


if __name__ == "__main__":
    main()
