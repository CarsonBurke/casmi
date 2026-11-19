"""Read independent spectra and actual frozen-writer emissions on held-out peptide sequences."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit, prange
from panel_coverage import library_counts, standardize
from question_data import HOLDOUT

from casmi import usage
from casmi.metric import expected_rr
from casmi.spectral import entropy_similarity


@njit(parallel=True, cache=True)
def similarities(q, r, row_off, mz, intensity):
    scores = np.empty(len(q))
    for i in prange(len(q)):
        a, b = q[i], r[i]
        ib, ie = row_off[a], row_off[a + 1]
        jb, je = row_off[b], row_off[b + 1]
        scores[i] = entropy_similarity(mz[ib:ie], intensity[ib:ie], mz[jb:je], intensity[jb:je], 0.01, 10.0)
    return scores


def metrics(scores, truth, atol=0.0):
    s = np.array(scores, dtype=float)
    assert np.isfinite(s).all()
    tied = np.isclose(s, s[truth], rtol=0.0, atol=atol)
    better, eq = ((s > s[truth]) & ~tied).sum(), tied.sum()
    return float(better == 0) / eq, float(expected_rr(better, eq - 1)), int(eq - 1)


def reference_contests(data, bags, labels, scored):
    """Per-reference maxima allow mirror rejection against *every* spectrum of the query bag."""
    store = data / "library/spectra_store"
    meta = pl.read_parquet(store / "meta.parquet", columns=["mol_id", "lib_id", "adduct", "high_res"])
    src = meta["lib_id"].to_numpy()
    ref = (
        meta.with_row_index("ref_id")
        .filter(pl.col("high_res") & (pl.col("adduct") == "[M+H]+"))
        .join(labels.select(candidate_key="key", ref_mol="mol_id"), left_on="mol_id", right_on="ref_mol")
        .select("candidate_key", ref_id=pl.col("ref_id").cast(pl.Int64))
    )
    qs = (
        bags.select("mol_id", "spec_ids")
        .explode("spec_ids", empty_as_null=False)
        .rename({"spec_ids": "qrow"})
        .cast({"qrow": pl.Int64})
    )
    assert np.array_equal(meta["mol_id"].to_numpy()[qs["qrow"]], qs["mol_id"].to_numpy())
    assert meta[qs["qrow"].to_numpy()].select((pl.col("adduct") == "[M+H]+").all()).item()
    pairs = scored.select("mol_id", "candidate_key").join(qs, on="mol_id").join(ref, on="candidate_key")
    # Drop own rows from the whole bag before taking a maximum over its acquisitions.
    used = qs.rename({"qrow": "ref_id"})
    pairs = pairs.join(used, on=["mol_id", "ref_id"], how="anti").sort("mol_id", "candidate_key", "ref_id")
    arrays = [np.load(store / (name + ".npy"), mmap_mode="r") for name in ("peak_off", "mz", "intensity")]
    sim = similarities(pairs["qrow"].to_numpy(), pairs["ref_id"].to_numpy(), *arrays)
    truth = bags.select("mol_id", truth="key")
    representatives = (
        pairs.with_columns(sim=pl.Series(sim))
        .group_by("mol_id", "candidate_key", "ref_id")
        .agg(pl.col("sim").max())
        .join(truth, on="mol_id")
    )
    representatives = representatives.filter(
        (pl.col("candidate_key") != pl.col("truth")) | (pl.col("sim") < 0.95)
    )
    sources = qs.with_columns(lib=pl.Series(src[qs["qrow"].to_numpy()])).select("mol_id", "lib").unique()
    representatives = representatives.with_columns(lib=pl.Series(src[representatives["ref_id"].to_numpy()]))
    own = np.load(data / "e2s/isomers/anchors/own.npy", mmap_mode="r")
    group = np.load(data / "e2s/isomers/anchors/group.npy", mmap_mode="r")
    label_ids = dict(labels.select("key", "mol_id").iter_rows())
    rows = []
    availability = {}
    for name, block in [
        ("separate", representatives),
        ("other_source", representatives.join(sources, on=["mol_id", "lib"], how="anti")),
    ]:
        contests = (
            block.group_by("mol_id", "candidate_key", "truth")
            .agg(pl.col("sim").max())
            .join(scored, on=["mol_id", "candidate_key"], validate="1:1")
            .sort("mol_id", "candidate_key")
        )
        counts = contests.group_by("mol_id").agg(
            has_truth=(pl.col("candidate_key") == pl.col("truth")).any(),
            has_rival=(pl.col("candidate_key") != pl.col("truth")).any(),
        )
        availability[name] = {
            "truth_reference": int(counts["has_truth"].sum()),
            "rival_reference": int(counts["has_rival"].sum()),
            "both": int((counts["has_truth"] & counts["has_rival"]).sum()),
        }
        for (mol,), opts in contests.group_by("mol_id", maintain_order=True):
            pos = np.flatnonzero((opts["truth"] == opts["candidate_key"]).to_numpy())
            if len(pos) != 1 or len(opts) < 2:
                continue
            target = int(pos[0])
            cand = np.array([label_ids[k] for k in opts["candidate_key"]])
            rivals = np.delete(cand, target)
            db = own[rivals]
            in_bucket = db[(db >= 0) & (group[rivals] == group[mol]) & (db != own[mol])]
            rr, mr = metrics(opts["sim"], target), metrics(opts["score"], target, atol=1e-9)
            rows.append((mol, name, len(rivals), len(np.unique(in_bucket)), *rr, *mr))
    result = pl.DataFrame(
        rows,
        schema={
            "mol_id": pl.Int64,
            "ref_set": pl.String,
            "compared": pl.Int64,
            "compared_db": pl.Int64,
            "ref_top1": pl.Float64,
            "ref_rr": pl.Float64,
            "ref_tied_rivals": pl.Int64,
            "ladder_top1": pl.Float64,
            "ladder_rr": pl.Float64,
            "ladder_tied_rivals": pl.Int64,
        },
        orient="row",
    )
    return result, pairs.height, availability


def frozen_writers(data, runs, bags):
    """Scores of the actual draws only. Distinguish absent qid, absent hit and different input bag."""
    keys = ["mol_id", "writer", "rank", "top1", "rr", "reach25", "same_bag", "writer_spec_ids"]
    dtype = [pl.Int64, pl.String, pl.Int64, pl.Float64, pl.Float64, pl.Float64, pl.Boolean, pl.List(pl.Int64)]
    held = pl.read_parquet(data / "aligned/holdouts/novel_z.parquet").filter(
        (pl.col("kind") == "structure")
        & pl.col("absent")
        & ~pl.col("series_train")
        & (pl.col("db_skel") == 0)
    )
    held_ids = set(held["mol_id"].drop_nulls())
    spectra = pl.read_parquet(data / "tmp/aligned_20261116/agents/forward/k1/queries.parquet")
    stored = dict(spectra.select("qid", "spec_id").iter_rows())
    q = dict(bags.select("mol_id", "spec_ids").iter_rows())
    path = runs / "aligned/ab/novel-z/holdout_reach"
    receipt = json.loads((path / "report.json").read_text())
    assert receipt["trained_holdout"] == receipt["holdout_sha256"] == HOLDOUT
    assert receipt["step"] == 15000 and receipt["draws"] == 512
    models = [
        ("SMILES_v3", pl.read_parquet(path / "rows.parquet", columns=["qid", "rank"]), held_ids, stored)
    ]
    graph = runs / "one/writer/w0/holdout_reach_screen"
    settings = json.loads((graph / "settings.json").read_text())
    assert Path(settings["holdout"]).name == "novel_z.parquet"
    models.append(
        (
            "graph_w0_screen",
            pl.read_parquet(graph / "parts/*.parquet", columns=["qid", "rank"]),
            held_ids,
            stored,
        )
    )
    # Extra series-distance check on the actual standard-evaluation c2 emissions (different split).
    c2 = runs / "aligned/c2/reach"
    meta = json.loads((c2 / "report.json").read_text())
    assert (meta["step"], meta["draws"], meta["set"]) == (3000, 512, "eval") and not meta["formula_only"]
    novel = pl.read_parquet(data / "aligned/novelty.parquet").filter(
        (pl.col("set") == "eval")
        & (pl.col("cls") == "C3")
        & (pl.col("prior_nn") < 0.9)
        & (pl.col("train_nn") < 0.9)
    )
    pack = data / "aligned/wpack2"
    spectra = pl.read_parquet(pack / "spectra.parquet", columns=["spec_id"])["spec_id"].to_numpy()
    ev = pl.read_parquet(pack / "queries.parquet").filter(
        (pl.col("set") == "eval") & pl.col("qid").is_in(novel["qid"].implode())
    )
    c2_rows = {
        qid: spectra[np.asarray(ids[:9], dtype=int)].tolist()
        for qid, ids in ev.select("qid", "spectra").iter_rows()
    }
    models.append(
        ("c2_C3_nn", pl.read_parquet(c2 / "rows.parquet", columns=["qid", "rank"]), set(c2_rows), c2_rows)
    )
    result = []
    for model, draws, eligible, spec in models:
        assert draws["qid"].n_unique() == len(draws)
        for mol, rank in draws.iter_rows():
            if mol not in q or mol not in eligible:
                continue
            rows = spec[mol]
            hit = rank is not None and rank <= 25
            result.append(
                (
                    mol,
                    model,
                    rank,
                    float(rank == 1),
                    1 / rank if hit else 0.0,
                    float(hit),
                    sorted(rows) == sorted(q[mol]),
                    list(rows),
                )
            )
    return pl.DataFrame(result, schema=dict(zip(keys, dtype, strict=True)), orient="row")


def run(data, runs, astra, panel_dir="peptide"):
    path = astra / panel_dir
    labels = pl.read_parquet(path / "labels.parquet", columns=["mol_id", "key", "formula", "sequence"]).cast(
        {"mol_id": pl.Int64}
    )
    assert labels["mol_id"].n_unique() == labels["key"].n_unique() == len(labels)
    bags = (
        pl.read_parquet(path / "bags.parquet")
        .filter(pl.col("split") == "test")
        .select("mol_id", "spec_ids")
        .cast({"mol_id": pl.Int64})
        .join(labels, on="mol_id", validate="1:1")
    )
    assert bags.filter(pl.col("spec_ids").list.len() != pl.col("spec_ids").list.n_unique()).is_empty()
    scored = (
        pl.read_parquet(path / "measured_scores.parquet")
        .select("mol_id", "candidate_key", "score")
        .cast({"mol_id": pl.Int64})
    )
    assert scored.select("mol_id", "candidate_key").unique().height == len(scored)
    assert set(scored["mol_id"]) == set(bags["mol_id"])
    rivals = scored.join(
        labels.select(candidate_key="key", candidate_formula="formula"), on="candidate_key", validate="m:1"
    )
    rivals = rivals.join(bags.select("mol_id", "formula", "key"), on="mol_id", validate="m:1")
    assert rivals.height == len(scored) and (rivals["formula"] == rivals["candidate_formula"]).all()
    assert (rivals["candidate_key"] == rivals["key"]).sum() == len(bags)
    reference, n_comparisons, availability = reference_contests(data, bags, labels, scored)
    frozen = frozen_writers(data, runs, bags)
    lib = pl.read_parquet(
        data / "library/structures.parquet", columns=["mol_id", "key", "train_ik14s", "n_spectra"]
    )
    support = (
        library_counts(data, bags["mol_id"].to_numpy(), lib)
        .join(lib.select("mol_id", "n_spectra"), on="mol_id", validate="1:1")
        .with_columns(
            pop_bin=pl.col("n_spectra")
            .cut([1, 5, 20, 100], labels=["1", "2–5", "6–20", "21–100", "101+"])
            .cast(pl.String)
        )
    )
    primary = (
        pl.read_parquet(path / "ranks.parquet")
        .filter((pl.col("arm") == "ladder") & (pl.col("fraction") == 1))
        .select("mol_id", "top1", "rr", "reach25", "n_options")
        .cast({"mol_id": pl.Int64})
    )
    assert set(primary["mol_id"]) == set(bags["mol_id"]) and len(primary) == len(bags)
    support = support.join(primary, on="mol_id", validate="1:1")
    reference = reference.join(
        support.select("mol_id", "rivals", "measured", "pop_bin", "n_options"), on="mol_id"
    )
    assert reference.filter(pl.col("compared_db") > pl.col("measured")).is_empty()
    target = (
        pl.read_parquet(astra / "panel_support.parquet")
        .filter((pl.col("toy") == "questions") & (pl.col("pool") == "z_np"))
        .group_by("pop_bin")
        .len()
        .select("pop_bin", mass=pl.col("len") / pl.col("len").sum())
    )
    summaries = []

    def add(name, sample):
        summaries.append(dict(name=name, **standardize(sample, target)))

    add("ladder_all", support)
    for name in ("separate", "other_source"):
        block = reference.filter(pl.col("ref_set") == name)
        for method in ("ref", "ladder"):
            add(f"{name}_{method}", block.select("pop_bin", top1=f"{method}_top1", rr=f"{method}_rr"))
    for writer in ("SMILES_v3", "graph_w0_screen", "c2_C3_nn"):
        block = frozen.filter(pl.col("writer") == writer).join(
            support.select("mol_id", "pop_bin"), on="mol_id"
        )
        for only_exact in (False, True):
            sub = block.filter("same_bag") if only_exact else block
            add(writer + ("_same_bag" if only_exact else "_all_common"), sub)
    support.write_parquet(path / "read_support.parquet")
    reference.write_parquet(path / "read_reference.parquet")
    frozen.write_parquet(path / "read_frozen.parquet")
    return dict(
        n=len(bags),
        spectral_comparisons=n_comparisons,
        reference_availability=availability,
        target=target.to_dicts(),
        standardized=summaries,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--astra", type=Path, required=True)
    parser.add_argument(
        "--panel-dir", default="peptide", help="Peptide input and output directory under --astra"
    )
    args = parser.parse_args()
    with usage.Scope(whole=True) as scope:
        result = run(args.data, args.runs, args.astra, args.panel_dir)
    result.update(scope=scope.report(), main=usage.process())
    (args.astra / args.panel_dir / "read.json").write_text(json.dumps(result, indent=2) + "\n")
