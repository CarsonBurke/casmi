"""Read fragment-localization signal on fixed truth/same-formula blocker pairs."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.analog_ctx.alignment import FragmentIndex, exclusive_pairs, fragment_support
from casmi.analogs import _clean
from casmi.chem import formula_vector, morgan_cache, pack_morgan, parse_formula, tanimoto
from casmi.compile_cache import grant
from casmi.e2s.isomers import IsomerStore
from casmi.forward.rag_relations import atom_mapping
from casmi.forward.reference import molecule_hashes
from casmi.molstore import MolStore, mol_cache
from casmi.spectra import SpectrumStore
from scripts.analog_ctx.coverage import H1, NP500, PANELS_INPUT, SIMDATA, checked, exact_mass, panel_inputs

RIVALS = 5
DONORS = 8
MIN_MAPPED = 0.5
CLEAN_CANDIDATES = Path("aligned/cands_holdout/table.parquet")
CLEAN_SCORES = Path("runs/aligned/ab/novel-z/holdout_bucket/scores/writer_pmi.parquet")
KEY = ["qid", "ik14"]


def fixed_candidates(data: Path, name: str, queries: pl.DataFrame, inputs: dict, workers: int) -> pl.DataFrame:
    directory = data / SIMDATA / PANELS_INPUT[name][0]
    if name == "np500":
        score_path = data / NP500 / "table/scores/kin2_channels.parquet"
        scores = pl.read_parquet(score_path, columns=[*KEY, "score"])
        rows = pl.read_parquet(directory / "panel.parquet").join(scores, on=KEY, validate="1:1")
    elif name == "h1":
        score_path = data / H1 / "run/stage2/3308800-0.parquet"
        scores = pl.read_parquet(score_path, columns=[*KEY, "formula", "omni_total"]).rename({"omni_total": "score"})
        formulas = queries.select("qid", query_formula="formula")
        rows = (pl.read_parquet(directory / "panel.parquet").join(scores, on=KEY, validate="1:1")
                .join(formulas, on="qid", validate="m:1").filter(pl.col("formula") == pl.col("query_formula")))
    else:
        score_path = data.parent / CLEAN_SCORES
        scores = pl.read_parquet(score_path, columns=[*KEY, "score"]).with_columns(pl.col("qid").cast(queries.schema["qid"]))
        bucket_path = data / CLEAN_CANDIDATES
        truth = queries.select("qid", mkey="mkey", smiles="smiles")
        roster = pl.scan_parquet(bucket_path).with_columns(pl.col("qid").cast(queries.schema["qid"]))
        candidates = (roster.join(queries.select("qid").lazy(), on="qid", how="semi")
                      .filter(~pl.col("is_true") & (pl.col("row") >= 0)).select(*KEY, "row")
                      .join(scores.lazy(), on=KEY, validate="1:1").filter(pl.col("score").is_finite())
                      .sort(["qid", "score", "ik14"], descending=[False, True, False])
                      .group_by("qid", maintain_order=True).head(2 * RIVALS).collect())
        store = IsomerStore.open(data / "e2s/isomers", unmasked=True)
        idx = candidates["row"].to_numpy()
        if not np.array_equal(store.ik14[idx], np.asarray(candidates["ik14"], "S14")):
            raise ValueError("clean-z candidates index a different catalogue release")
        drawings = store.smiles(idx)
        mkeys = np.char.decode(store.metric_keys(idx, workers), "ascii")
        truth_scores = (roster.filter(pl.col("is_true")).select(*KEY).join(scores.lazy(), on=KEY, validate="1:1")
                        .join(truth.lazy(), on="qid", validate="m:1").collect())
        rows = pl.concat([
            truth_scores.select(*KEY, "mkey", "smiles", "score", is_true=pl.lit(True)),
            candidates.select(*KEY, mkey=pl.Series(mkeys), smiles=pl.Series(drawings), score=pl.col("score"),
                              is_true=pl.lit(False)),
        ], how="vertical_relaxed")
        inputs["candidates"] = receipt.file_digest(bucket_path)
    inputs["baseline"] = receipt.file_digest(score_path)
    rows = rows.join(queries.select("qid", actual="mkey"), on="qid", validate="m:1")
    rows = rows.filter(pl.col("score").is_finite() & (pl.col("mkey").str.len_bytes() == 14)).with_columns(
        is_true=pl.col("mkey") == pl.col("actual"),
    ).drop("actual").sort(["qid", "score", "ik14"], descending=[False, True, False])
    rows = rows.unique(["qid", "mkey"], keep="first", maintain_order=True)
    true = rows.filter("is_true").select("qid", truth_mkey="mkey", truth_smiles="smiles", truth_score="score")
    rivals = (rows.filter(~pl.col("is_true")).group_by("qid", maintain_order=True).head(RIVALS)
              .with_columns(rival_rank=pl.col("qid").cum_count().over("qid"))
              .select("qid", "rival_rank", rival_mkey="mkey", rival_smiles="smiles", rival_score="score"))
    return true.join(rivals, on="qid", validate="1:m").sort(["qid", "rival_rank"])


@dataclass(frozen=True)
class ScanPair:
    donor_row: int
    donor_key: str
    score: float
    ref_peaks: np.ndarray
    query_peaks: np.ndarray
    shifted: np.ndarray
    weight: np.ndarray
    delta: np.ndarray


@dataclass(frozen=True)
class QueryWork:
    truth_row: int
    rivals: list[tuple[int, str]]
    donors: list[ScanPair]


_STORE: MolStore | None = None


def _init() -> None:
    global _STORE
    _STORE = MolStore(mol_cache())


@lru_cache(maxsize=1024)
def index(row: int) -> FragmentIndex:
    return FragmentIndex.from_store(_STORE, row)


@lru_cache(maxsize=1024)
def hashes(row: int) -> np.ndarray:
    return molecule_hashes(_STORE, row)


def read_pair(candidate: int, donor: ScanPair) -> tuple[float, np.ndarray, np.ndarray]:
    cand, ref = index(candidate), index(donor.donor_row)
    if not len(cand.masses) or not len(ref.masses):
        return 0.0, np.empty(0, bool), np.empty(0, bool)
    mapping = atom_mapping(_STORE, candidate, _STORE, donor.donor_row, hashes(candidate), hashes(donor.donor_row))
    mapped = float(np.count_nonzero(mapping >= 0) / max(len(mapping), len(hashes(donor.donor_row))))
    if mapped < MIN_MAPPED:
        return mapped, np.empty(0, bool), np.empty(0, bool)
    zero = np.zeros_like(donor.delta)
    supports = np.empty((len(donor.weight), 2), dtype=bool)
    for j, (query_mass, ref_mass, shifted) in enumerate(
            zip(donor.query_peaks, donor.ref_peaks, donor.shifted, strict=True)):
        supports[j] = fragment_support(cand, ref, query_mass, ref_mass, donor.delta if shifted else zero, mapping)
    return mapped, supports[:, 0], supports[:, 1]


def _query(work: QueryWork) -> list[tuple]:
    result = [[] for _ in work.rivals]
    for donor in work.donors:
        truth_map, truth_formula, truth_atoms = read_pair(work.truth_row, donor)
        if truth_map < MIN_MAPPED:
            continue
        for r, (rival, key) in enumerate(work.rivals):
            if key == donor.donor_key:
                continue
            rival_map, rival_formula, rival_atoms = read_pair(rival, donor)
            if rival_map < MIN_MAPPED:
                continue
            w = donor.weight * donor.score
            result[r].append((
                float(w @ truth_formula), float(w @ rival_formula),
                float(w @ truth_atoms), float(w @ rival_atoms),
                float(w.sum()), int(donor.shifted.sum()), int((~donor.shifted).sum()),
            ))
    output = []
    for observations in result:
        if not observations:
            output.append((0, 0, 0, None, None, None, None))
            continue
        t_f, r_f, t_a, r_a, weight, shift, direct = np.asarray(observations).sum(axis=0)
        output.append((len(observations), int(shift), int(direct),
                       t_f / weight, r_f / weight, t_a / weight, r_a / weight))
    return output


def stage(data: Path, queries: pl.DataFrame, path: Path, hits: pl.DataFrame,
          rows: pl.DataFrame, workers: int) -> tuple[pl.DataFrame, list[QueryWork], dict]:
    hits = (hits.filter(pl.col("shift_usable") & ((pl.col("shift_only") + pl.col("direct_only")) > 0))
            .sort(["qid", "sim", "mol_id"], descending=[False, True, False])
            .group_by("qid", maintain_order=True).head(DONORS))
    forms = queries.select("qid", "formula")
    rows = rows.join(forms, on="qid", validate="m:1", maintain_order="left")
    smiles = pl.concat([rows["truth_smiles"], rows["rival_smiles"], hits["ref_smiles"]]).unique().sort()
    fingerprints = morgan_cache()
    fps = fingerprints.rows(smiles, workers=workers)
    idx, _, off = fingerprints.arrays()
    fp_map = dict(zip(smiles, pack_morgan(idx, off, fps), strict=True))
    rival_tanimoto = [float(tanimoto(fp_map[t][None, :], fp_map[r][None, :])[0, 0])
                      for t, r in rows.select("truth_smiles", "rival_smiles").iter_rows()]
    rows = rows.with_columns(rival_tanimoto=pl.Series(rival_tanimoto))
    cache = mol_cache()
    mol_rows = cache.rows(smiles, workers=workers)
    mol_map = dict(zip(smiles, mol_rows, strict=True))

    library, query = SpectrumStore(data / "library/spectra_store"), SpectrumStore(path)

    @lru_cache(maxsize=1024)
    def cleaned(source: bool, row: int) -> np.ndarray:
        store = query if source else library
        return _clean(*store.peaks(row), store.precursor_mz[row])

    prepared = []
    donors_by_qid = hits.partition_by("qid", as_dict=True, include_key=False)
    for candidates in rows.partition_by("qid", maintain_order=True):
        qid, formula, truth_smiles = candidates.select("qid", "formula", "truth_smiles").row(0)
        donors = []
        source = donors_by_qid.get((qid,))
        mass = exact_mass(formula)
        qvec = formula_vector(parse_formula(formula))
        if source is not None:
            for hit in source.iter_rows(named=True):
                qr, dr = hit["query_row"], hit["lib_row"]
                qpk, dpk = cleaned(True, qr), cleaned(False, dr)
                qi, di, shifted = exclusive_pairs(qpk[:, 0], dpk[:, 0], hit["formula_delta"])
                if not len(qi):
                    continue
                qloss = query.precursor_mz[qr] - qpk[qi, 0].astype(np.float64)
                dloss = library.precursor_mz[dr] - dpk[di, 0].astype(np.float64)
                ref_formula = hit["ref_formula"]
                delta = qvec - formula_vector(parse_formula(ref_formula))
                weight = np.sqrt(qpk[qi, 1] * dpk[di, 1]).astype(np.float64)
                donors.append(ScanPair(int(mol_map[hit["ref_smiles"]]), hit["metric_key"], hit["sim"],
                                       exact_mass(ref_formula) - dloss, mass - qloss, shifted, weight, delta))
        prepared.append(QueryWork(int(mol_map[truth_smiles]),
                                  [(int(mol_map[s]), k) for s, k in
                                   candidates.select("rival_smiles", "rival_mkey").iter_rows()], donors))
    return rows, prepared, {"distinct_drawings": len(smiles), "cache_generation": cache.generation(),
                            "query_donor_pairs": sum(len(job.donors) for job in prepared)}


def summary(out: pl.DataFrame, all_queries: int) -> dict:
    result = {"queries": all_queries, "queries_with_rival": out["qid"].n_unique()}
    for threshold in (0.0, 0.6, 0.8):
        rows = out.filter(pl.col("rival_tanimoto") >= threshold).group_by("qid", maintain_order=True).head(1)
        for missed in (False, True):
            sub = rows.filter(pl.col("rival_score") >= pl.col("truth_score")) if missed else rows
            valid = sub.filter(pl.col("shared_donors") > 0)
            vals = {"queries": len(sub), "supported": len(valid),
                    "both_shift_and_direct": valid.filter((pl.col("shifted") > 0) & (pl.col("direct") > 0)).height}
            for label in ("formula", "mapped"):
                margin = valid[f"truth_{label}"] - valid[f"rival_{label}"]
                vals[label] = {"win": int((margin > 1e-7).sum()), "loss": int((margin < -1e-7).sum()),
                               "tie": int((margin.abs() <= 1e-7).sum()),
                               "mean_margin": float(margin.mean()) if len(margin) else None}
            tag = f"tan_ge_{threshold}" + ("_incumbent_blocked" if missed else "")
            result[tag] = vals
    return result


def build(data: Path, coverage_dir: Path, out: Path, workers: int) -> dict:
    prior_path = coverage_dir / "coverage.json"
    prior = json.loads(prior_path.read_text())
    output = {"receipt": receipt.file_digest(prior_path), "panels": {}}
    for name in PANELS_INPUT:
        inputs: dict = {}
        queries, path = panel_inputs(data, name, inputs)
        if any(inputs[name].get(k) != v for k, v in prior["inputs"][name].items()):
            raise ValueError("the coverage output addresses a different evaluation population")
        file = f"{name}-donors.parquet"
        hits = pl.read_parquet(checked(coverage_dir / file, prior["outputs"][file]))
        candidates = fixed_candidates(data, name, queries, inputs[name], workers)
        rows, jobs, staging = stage(data, queries, path, hits, candidates, workers)
        print(f"{name}: {len(rows):,} rivals, {staging['query_donor_pairs']:,} usable donor pairs", flush=True)
        ctx = get_context("forkserver")
        with ProcessPoolExecutor(workers, mp_context=ctx, initializer=_init) as pool:
            values = [row for result in pool.map(_query, jobs, chunksize=1) for row in result]
        scored = rows.hstack(pl.DataFrame(values, orient="row", schema={
            "shared_donors": pl.Int64, "shifted": pl.Int64, "direct": pl.Int64,
            "truth_formula": pl.Float64, "rival_formula": pl.Float64,
            "truth_mapped": pl.Float64, "rival_mapped": pl.Float64,
        }))
        path = out / f"{name}-pairs.parquet"
        scored.write_parquet(path)
        result = summary(scored, len(queries))
        output["panels"][name] = result | {"input": inputs[name], "staging": staging, "pairs": receipt.file_digest(path)}
        if name == "clean-z":
            z_np = queries.filter(pl.col("pool") == "z_np")
            output["panels"]["z_np"] = summary(scored.join(z_np.select("qid"), on="qid", how="semi"), len(z_np))
        print(json.dumps({name: result}, sort_keys=True), flush=True)
    return output | {"sources": receipt.source_digests()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--coverage", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent, prefix=".localization-") as scratch:
        stage_dir = Path(scratch) / "result"
        stage_dir.mkdir()
        with usage.Scope() as scope:
            result = build(args.data.resolve(), args.coverage, stage_dir, grant())
        result["usage"] = scope.report()
        receipt.write(stage_dir / "localization.json", result)
        stage_dir.rename(args.out)


if __name__ == "__main__":
    main()
