"""Issue key-deduplicated bond-writer lists and compare actual writes with the v3 holdout writer."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import polars as pl
from astra_bond import V3, Bag, CutTable, products, read, score_order, write_bond
from panel_coverage import standardize

from casmi import usage
from casmi.cache import cached_values
from casmi.chem import metric_key


def missing_keys(smiles):
    rows = [(metric_key(s),) for s in smiles]
    reading = usage.process()
    # Separate files per worker avoid inter-process writes. Its last reading includes earlier tasks.
    path = Path(os.environ["ASTRA_BOND_WORKER_USAGE"]) / f"worker_{reading['pid']}.json"
    path.write_text(json.dumps(reading))
    return rows


def normalize(data, written):
    import rdkit

    if written.is_empty():
        return written.with_columns(key=pl.lit(None, dtype=pl.String))
    result = cached_values(
        data / "cache" / f"rdkit-{rdkit.__version__}" / "metric_keys_nostereo",
        written["smiles"].to_list(),
        missing_keys,
        {"key": pl.String},
        2,
        chunk=16,
    )
    output = written.join(result, on="smiles", validate="1:1")
    assert output.height == written.height
    return output


def distinct_keys(ranks, output, ids):
    return (
        ranks.join(output, on="pair", maintain_order="left", validate="m:1")
        .drop_nulls("key")
        .unique(ids + ["key"], keep="first", maintain_order=True)
        .with_columns(rank=pl.int_range(1, pl.len() + 1).over(ids))
    )


def finish_short_lists(data, out, short, ranks, output):
    """Complete only lists whose first fifty representations collapsed below 25 distinct metric keys."""
    state = json.loads((out / "discovery.json").read_text())
    weights = {str(f["n"]): np.asarray(f["beta"]) for f in state["fits"]}
    weights.update(uniform=np.zeros_like(weights["2048"]), donors=np.asarray(state["donor_control"]["beta"]))
    mol, _, _, inputs, spectra = read(data, out.parent)
    table = CutTable(data, mol)
    old_pairs = set(output["pair"])
    extra, spells = [], {}
    for q, width, mode, context, arm, expected in short.select(
        "qid", "width", "context", "donor", "arm", "representations"
    ).iter_rows():
        bag, all_donors = inputs[context]
        pairs, x, donors = products(table, mol["formula"][q], all_donors[:width], Bag(spectra, bag))
        true = table.truth_seams(q)
        take = np.flatnonzero(x[:, 4] >= (0.25 if width == 4 else 0))
        z, order = score_order(pairs, x, take, weights[arm])
        assert len(order) == expected
        for j in order[50:]:
            t = take[j]
            a, b = pairs[t]
            pid = (int(a) << 32) | int(b)
            if pid not in old_pairs and pid not in spells:
                spells[pid] = write_bond(table.core_names[a].as_py(), table.core_names[b].as_py())
            extra.append((q, width, mode, arm, pid, float(z[j]), pairs[t] in true, *donors[t]))
    new_rows = pl.DataFrame(extra, schema=ranks.schema, orient="row")
    new_writes = pl.DataFrame(
        {"pair": list(spells), "smiles": list(spells.values())}, schema=output.drop("key").schema
    )
    return pl.concat([ranks, new_rows]), pl.concat([output, normalize(data, new_writes)])


def issue(data, runs, out):
    output = normalize(data, pl.read_parquet(out / "writes.parquet"))
    qinfo = pl.read_parquet(out / "panels.parquet")
    ranks = pl.read_parquet(out / "ranks.parquet")
    ids = ["qid", "width", "context", "arm"]
    distinct = distinct_keys(ranks, output, ids)
    emitted_counts = distinct.group_by(ids).len()
    short = (
        ranks.select(ids)
        .unique()
        .join(qinfo, on=ids[:3])
        .join(emitted_counts, on=ids, how="left")
        .filter((pl.col("representations") > 50) & (pl.col("len").fill_null(0) < 25))
    )
    if len(short):
        ranks, output = finish_short_lists(data, out, short, ranks, output)
        distinct = distinct_keys(ranks, output, ids)
    assert not (
        ranks.group_by(ids)
        .len()
        .join(short.select(*ids, "representations"), on=ids)
        .filter(pl.col("len") != pl.col("representations"))
        .height
    )
    binding = json.loads((runs / "aligned/ab/novel-z/holdout_reach/report.json").read_text())
    assert binding["trained_holdout"] == binding["holdout_sha256"] == V3
    assert binding["step"] == 15000 and binding["draws"] == 512 and not binding["formula_only"]
    # Match the actual frozen writer's input order (holdout.queries and reach.run).
    packed = data / "aligned/wpack2"
    sid = pl.read_parquet(packed / "spectra.parquet", columns=["spec_id"])["spec_id"].to_numpy()
    mids = pl.read_parquet(packed / "molecules.parquet", columns=["mol_id"])["mol_id"].to_numpy()
    per_spectrum = np.load(packed / "s_mol.npy", mmap_mode="r")
    domains = np.load(packed / "s_domain.npy", mmap_mode="r")
    order = np.argsort(per_spectrum, kind="stable")
    bins = np.searchsorted(per_spectrum[order], np.arange(len(mids) + 1))
    ix = dict(zip(mids.tolist(), range(len(mids)), strict=True))
    queries = pl.read_parquet(out.parent / "question_queries.parquet").filter(
        pl.col("pool").str.starts_with("z_")
    )
    for m, spectrum_ids in queries.select("qid", "spec_id").iter_rows():
        row = ix[m]
        r = order[bins[row] : bins[row + 1]]
        source_ids, freq = np.unique(domains[r], return_counts=True)
        used = r[domains[r] == source_ids[np.argmax(freq)]][:9]
        assert np.array_equal(sid[used], spectrum_ids), f"writer bag mismatch {m}"
    w = pl.read_parquet(
        runs / "aligned/ab/novel-z/holdout_reach/rows.parquet", columns=["qid", "rank"]
    ).select(pl.col("qid").cast(pl.UInt32), writer_rank="rank")
    truth = pl.read_parquet(data / "corpus/structures.parquet", columns=["mol_id", "key"]).select(
        pl.col("mol_id").alias("qid"), truth="key"
    )
    distinct = distinct.join(truth, on="qid")
    assert not distinct.filter(pl.col("stored_truth_seam") & (pl.col("key") != pl.col("truth"))).height, (
        "seam/key disagreement"
    )
    arms = pl.DataFrame({"arm": ["uniform", "donors", "256", "512", "1024", "2048"]})
    panel = qinfo.join(arms, how="cross").filter(
        (pl.col("arm") == "2048") | ((pl.col("width") == 25) & (pl.col("context") == "own"))
    )
    summary = distinct.group_by(ids).agg(
        materialized_keys=pl.len(),
        rank=pl.col("rank").filter(pl.col("key") == pl.col("truth")).min(),
        key_hits_outside_seam=pl.col("stored_truth_seam")
        .filter(pl.col("key") == pl.col("truth"))
        .not_()
        .any(),
    )
    panel = (
        panel.join(summary, on=ids, how="left")
        .with_columns(pl.col("materialized_keys").fill_null(0))
        .join(w, on="qid", validate="m:1")
    )
    panel = panel.with_columns(
        rr=pl.when(pl.col("rank") <= 25).then(1.0 / pl.col("rank")).otherwise(0.0),
        hit=(pl.col("rank") <= 25).fill_null(False),
        writer_rr=pl.when(pl.col("writer_rank") <= 25).then(1.0 / pl.col("writer_rank")).otherwise(0.0),
    )
    emitted = distinct.filter(pl.col("rank") <= 25).select(
        *ids, "rank", "key", "smiles", "score", "stored_truth_seam", "donor_a", "donor_b", "pair"
    )
    emitted.write_parquet(out / "emitted.parquet")
    panel.write_parquet(out / "read.parquet")
    common = panel.filter((pl.col("context") == "own") & (pl.col("width") == 25) & (pl.col("arm") == "2048"))
    graph_path = runs / "one/writer/w0/holdout_reach_screen"
    graph_receipt = json.loads((graph_path / "settings.json").read_text())
    assert Path(graph_receipt["holdout"]).name == "novel_z.parquet" and graph_receipt["draws"] == "512"
    graph_rows = pl.read_parquet(graph_path / "parts/*.parquet", columns=["qid", "rank"]).select(
        "qid", graph_rank="rank"
    )
    joint = common.join(graph_rows, on="qid", validate="1:1").with_columns(
        graph_hit=(pl.col("graph_rank") <= 25).fill_null(False),
        graph_rr=pl.when(pl.col("graph_rank") <= 25).then(1.0 / pl.col("graph_rank")).otherwise(0.0),
    )
    graph_summary = joint.select(
        n=pl.len(),
        graph_hit=pl.col("graph_hit").sum(),
        graph_rr=pl.col("graph_rr").mean(),
        bond_hit=pl.col("hit").sum(),
        bond_rr=pl.col("rr").mean(),
        bond_only=(pl.col("hit") & ~pl.col("graph_hit")).sum(),
        graph_only=(pl.col("graph_hit") & ~pl.col("hit")).sum(),
        smiles_hit=(pl.col("writer_rr") > 0).sum(),
        smiles_rr=pl.col("writer_rr").mean(),
    ).row(0, named=True)
    pop = (
        pl.read_parquet(out.parent / "panel_support.parquet")
        .filter(pl.col("toy") == "questions")
        .select("qid", "pop_bin", "rivals", "measured", "compared", "compared_db", "reference_top1")
    )
    d = common.join(pop, on="qid", validate="1:1")
    narrow = panel.filter(
        (pl.col("context") == "own") & (pl.col("width") == 4) & (pl.col("representations") == 1)
    )
    ceiling_sets = {
        "all": d,
        "z_np": d.filter(pl.col("pool") == "z_np"),
        "unique_balanced": narrow.join(pop, on="qid"),
    }
    ceilings = {}
    for name, subset in ceiling_sets.items():
        ceilings[name] = subset.select(
            n=pl.len(),
            median_rivals=pl.col("rivals").median(),
            median_measured=pl.col("measured").median(),
            total_database_rivals=pl.col("rivals").sum(),
            reference_db_rivals=pl.col("compared_db").sum(),
            missing_rival_fraction=(1 - pl.col("measured") / pl.col("rivals").clip(lower_bound=1)).mean(),
            eligible_reference_cases=pl.col("reference_top1").count(),
            reference_top1=pl.col("reference_top1").mean(),
        ).row(0, named=True)
    target = (
        d.filter(pl.col("pool") == "z_np")
        .group_by("pop_bin")
        .len()
        .select("pop_bin", mass=pl.col("len") / pl.col("len").sum())
    )
    weights = []
    for name, k, rr in [("bond", "rank", "rr"), ("writer", "writer_rank", "writer_rr")]:
        metrics = d.select("pop_bin", top1=(pl.col(k) == 1).fill_null(False).cast(pl.Float64), rr=pl.col(rr))
        weighted = standardize(metrics, target)
        reach = standardize(metrics.with_columns(top1=(pl.col("rr") > 0).cast(pl.Float64)), target)
        weights.append(dict(model=name, **weighted, reach25=reach["top1"]))
    hold = (
        pl.read_parquet(data / "aligned/holdouts/novel_z.parquet")
        .filter(pl.col("kind") == "structure")
        .select(
            qid="mol_id", absent="absent", db_skel="db_skel", series_train="series_train", nn_train="nn_train"
        )
    )
    v = common.join(hold, on="qid", validate="1:1")
    assert v.height == 685 and v["absent"].all() and v["db_skel"].max() == 0 and not v["series_train"].any()
    coverage = pl.read_parquet(data / "splits/queries.parquet", columns=["mol_id"]).join(
        common.select(pl.col("qid").alias("mol_id")), on="mol_id"
    )
    assert coverage.is_empty()
    clean = pl.read_parquet(
        data / "tmp/aligned_20261116/agents/novel-read/join/truths.parquet", columns=["qid", "rank"]
    )
    assert clean.height == 688
    unscored = clean.join(common.select("qid"), on="qid", how="anti")
    return dict(
        weighted=weights,
        measured_reference_support=ceilings,
        identical_saved_bags=queries.height,
        graph_screen=graph_summary,
        original_clean=clean.height,
        missing_cached_bags=unscored.to_dicts(),
        w1_query_identities_in_common=coverage.height,
        confirmed_own_formula_absent=v.height,
        max_train_tanimoto=v["nn_train"].max(),
        keys=output["key"].drop_nulls().n_unique(),
        failed_metric_keys=output["key"].null_count(),
        spellings=output.height,
        emitted_rows=emitted.height,
        expanded_short_prefixes=short.height,
        all_panels_filled=True,
        normalized_key_only_hits=panel["key_hits_outside_seam"].sum(),
        writer=binding,
        panels=panel.filter((pl.col("context") == "own") & (pl.col("arm") == "2048"))
        .group_by("width")
        .agg(
            pl.len().alias("queries"),
            pl.col("hit").sum(),
            pl.col("reachable").sum(),
            pl.col("rr").mean(),
            (pl.col("rank") == 1).sum().alias("top1"),
            pl.col("representations").median().alias("median_reps"),
            (pl.col("representations") > 0).sum().alias("nonempty"),
            pl.col("writer_rr").mean(),
            (pl.col("writer_rr") > 0).sum().alias("writer_hits"),
            (pl.col("hit") & (pl.col("writer_rr") == 0)).sum().alias("extra"),
        )
        .sort("width")
        .to_dicts(),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("data", "runs", "out"):
        p.add_argument("--" + arg, required=True, type=Path)
    args = p.parse_args()
    tmp = args.out / "key_workers"
    tmp.mkdir(exist_ok=True)
    os.environ["ASTRA_BOND_WORKER_USAGE"] = str(tmp)
    t = time.perf_counter()
    with usage.Scope(0.1, whole=True) as scope:
        r = issue(args.data, args.runs, args.out)
    workers = usage.Workers()
    for f in tmp.glob("worker_*.json"):
        workers.add(json.loads(f.read_text()))
        f.unlink()
    tmp.rmdir()
    r.update(
        scope=scope.report(), process=usage.process(), workers=workers.report(), wall=time.perf_counter() - t
    )
    (args.out / "issued.json").write_text(json.dumps(r, indent=1) + "\n")
    print({k: v for k, v in r.items() if k != "writer"})


if __name__ == "__main__":
    main()
