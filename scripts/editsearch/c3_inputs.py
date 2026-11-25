"""Bind the clean-z and np500 C3 query bags and build guarded seed pools.

Run the independent panels, analogs, db and writer stages through cpujob, then
seal. The search consumes queries.parquet and seeds.parquet. Only evaluation
reads truths.parquet. Spectra index the corpus for clean_z and the frozen
np-series input store for np500.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.chem import hill, metric_keys, parse_formula
from casmi.compile_cache import grant

ROOT = Path(__file__).resolve().parents[2]
PANELS = ("clean_z", "np500")
SIZES = {"z_np": 204, "z_other": 534, "np500": 500}
# Physical corpus scans with direct measured copies in the switch and writer
# training streams. Keep every affected query in the evaluation denominator.
TRAINING_COPIES = {
    22450: (1314853, 1314856),
    44238: (1356451, 1356454),
    208118: (2171022,),
    219757: (1693813,),
}
SEED_FIELDS = {
    "qid": pl.Int64, "panel": pl.String, "source": pl.String, "rank": pl.Int64,
    "smiles": pl.String, "mkey": pl.String, "formula": pl.String, "score": pl.Float64, "seed_ok": pl.Boolean,
    "mol_id": pl.Int64, "lib_row": pl.Int64, "query_row": pl.Int64,
}


def paths(data: Path) -> SimpleNamespace:
    lossless = data / "tmp/writer_lossless_20261123"
    return SimpleNamespace(
        data=data, corpus=data / "corpus", library=data / "library", bench=data / "bench",
        pack=lossless / "wpack2_p128", writer=lossless / "eval/lossless_s0",
        guide=data / "tmp/writer_analog_20261124/stage1/lossless_s0",
        np500=data / "tmp/verifier_20261122/np500", holdout=data / "aligned/holdouts/novel_z.parquet",
        writer_holdout=lossless / "holdout_z_np500.parquet",
        held_bucket=data / "aligned/cands_holdout/table.parquet", isomers=data / "e2s/isomers",
        legacy=data / "tmp/writer_20261120/reach_novel/truths.parquet",
        index=data / "eval/analog_index",
    )


def spectra_path(p: SimpleNamespace, panel: str) -> Path:
    return (p.corpus / "spectra_store" if panel == "clean_z"
            else p.bench / "np-series/input-v1/input/spectra_store")


def _seed_frame(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.select(*(pl.col(k).cast(t) if k in frame.columns else pl.lit(None, t).alias(k)
                          for k, t in SEED_FIELDS.items()))


def _rank(frame: pl.DataFrame, source: str, limit: int) -> pl.DataFrame:
    rows = (frame.sort(["qid", "score", "mkey", "smiles"], descending=[False, True, False, False])
            .unique(["qid", "mkey"], keep="first", maintain_order=True)
            .group_by("qid", maintain_order=True).head(limit)
            .with_columns(rank=pl.int_range(1, pl.len() + 1).over("qid"), source=pl.lit(source)))
    return _seed_frame(rows)


def _tag(frame: pl.DataFrame, panel: str) -> pl.DataFrame:
    return frame.with_columns(pl.col("qid").cast(pl.Int64), pl.lit(panel).alias("panel"))


def _clean_z(p: SimpleNamespace) -> pl.DataFrame:
    from casmi.aligned.holdout import queries as holdout_queries

    # holdout.queries only needs these read-only columns; leave the 8M-row prior and peak payload unopened.
    pack = SimpleNamespace(
        molecules=pl.read_parquet(p.pack / "molecules.parquet", columns=["mol_id", "spellings"]),
        s_mol=np.load(p.pack / "s_mol.npy", mmap_mode="r"),
        s_domain=np.load(p.pack / "s_domain.npy", mmap_mode="r"),
    )
    query = holdout_queries(pack, p.holdout).filter(pl.col("pool").is_in(["z_np", "z_other"]))
    physical = pl.read_parquet(p.pack / "spectra.parquet", columns=["spec_id", "mol"])
    # WriterPack's spec_id is the physical corpus store row, not the raw spec_id at that row.
    lookup = physical["spec_id"].to_numpy()
    pack_owners = physical["mol"].to_numpy()
    owners = pl.read_parquet(spectra_path(p, "clean_z") / "meta.parquet", columns=["mol_id"])["mol_id"].to_numpy()
    bags = []
    for mol_id, mol, rows in query.select("mol_id", "mol", "spectra").iter_rows():
        rows = np.asarray(rows, dtype=np.int64)
        mapped = lookup[rows]
        if (len(mapped) == 0 or mapped.min() < 0 or mapped.max() >= len(owners)
                or (pack_owners[rows] != mol).any() or (owners[mapped] != mol_id).any()):
            raise ValueError(f"invalid pack/corpus acquisition binding for clean_z qid {mol_id}")
        bags.append(mapped.tolist())
    corpus = (pl.read_parquet(p.corpus / "structures.parquet", columns=["mol_id", "key", "smiles", "formula"])
              .with_columns(pl.col("mol_id").cast(pl.Int64)))
    return _tag(query.select("qid", "mol_id", "pool").with_columns(spectra=pl.Series(bags, dtype=pl.List(pl.Int64)))
                .join(corpus, on="mol_id", how="left", validate="1:1"), "clean_z")


def _np500(p: SimpleNamespace) -> pl.DataFrame:
    roster = pl.read_parquet(p.np500 / "query_list.parquet")
    bags = pl.read_parquet(p.np500 / "queries.parquet").rename({"spectra": "physical"})
    roster = roster.join(bags, on="qid", how="left", validate="1:1")
    sc = roster["spectra"].cast(pl.List(pl.Int64))
    if roster["physical"].null_count() or not sc.equals(roster["physical"]):
        raise ValueError("np500 queries differ from the signed roster's bags")
    meta = pl.read_parquet(spectra_path(p, "np500") / "meta.parquet", columns=["mol_id"])["mol_id"].to_numpy()
    for qid, rows in roster.select("qid", "physical").iter_rows():
        if not rows or min(rows) < 0 or max(rows) >= len(meta) or (meta[rows] != qid).any():
            raise ValueError(f"invalid external acquisition binding for np500 qid {qid}")
    return _tag(roster.select("qid", "key", "smiles", "formula", "stratum", spectra="physical")
                .with_columns(pool=pl.lit("np500")), "np500")


def _guard(p: SimpleNamespace, truths: pl.DataFrame, workers: int) -> tuple[pl.DataFrame, np.ndarray, dict]:
    from casmi.data.held_panels import exclusion
    from casmi.data.library import reference_structures
    from casmi.forward.refit import selection_copy_mask

    series = exclusion(corpus=p.corpus, bench=p.bench)
    novel = pl.read_parquet(p.holdout, columns=["key", "kind"]).filter(pl.col("kind") != "synth_near")
    # The earlier writer study also identified alternate labelled drawings. Withhold both label identities
    # where its archive and the current measured roster disagree.
    legacy = (pl.read_parquet(p.legacy, columns=["qid", "smiles", "key"])
              .with_columns(pl.col("qid").cast(pl.Int64))
              .join(truths.filter(panel="clean_z").select("qid"), on="qid", how="semi"))
    legacy = legacy.with_columns(mkey=pl.Series(metric_keys(legacy["smiles"], workers).astype(str)))
    keys = pl.concat([series.keys, novel["key"], truths["key"], truths["mkey"], legacy["key"], legacy["mkey"]])
    keys = keys.drop_nulls()
    keys = keys.filter(keys != "").unique().sort().rename("mkey")

    lib = reference_structures(["mol_id", "key"], p.library)
    held_mols = lib.filter(pl.col("key").is_in(keys.implode()))["mol_id"].to_numpy()
    lib_meta = pl.read_parquet(p.library / "spectra_store/meta.parquet", columns=["spec_id", "mol_id"])
    corpus_meta = pl.read_parquet(p.corpus / "spectra_store/meta.parquet", columns=["spec_id", "mol_id"])
    if not lib_meta.head(corpus_meta.height).equals(corpus_meta) or len(series.spectra) != corpus_meta.height:
        raise ValueError("series guard and library do not share the corpus's physical spectrum prefix")
    blocked = lib_meta["mol_id"].is_in(pl.Series(held_mols).implode()).to_numpy().copy()
    blocked[:len(series.spectra)] |= series.spectra
    # The strongest already registered copy rule is n >= 1. Passing the full
    # reference metadata retains the closure for newly added reference rows too.
    mirrored, mirror = selection_copy_mask(p.data, lib_meta, np.flatnonzero(blocked))
    rows = np.flatnonzero(mirrored)
    series_inputs = [p.bench / rel for rel in (
        "series-guard/v2/manifest.json", "series-guard/v2/held-corpus.parquet", "series-guard/v2/held-scaffolds.parquet",
        "series-guard/v2/held-reference-scans.parquet", "series-guard/weights-v3/held-owners.parquet",
        "series-guard/weights-v3/held-reference-scans.parquet",
        "np-series/processed-guard-v2/extra-reference-scans.parquet",
        "enveda-series/processed-guard-v2/extra-reference-scans.parquet",
    )] + [p.data / "tmp/e2s_20261109/scaffolds_487733202f37cf89.parquet"]
    info = {"series_keys": len(series.keys), "novel_keys": novel["key"].n_unique(), "withheld_keys": len(keys),
            "held_reference_owners": len(held_mols), "held_reference_rows": len(rows),
            "held_reference_rows_before_mirrors": int(blocked.sum()),
            "mirror": mirror,
            "series_inputs": series_inputs,
            "legacy_label_disagreements": legacy.join(truths.filter(panel="clean_z").select("qid", "mkey"), on="qid")
            .filter(pl.col("mkey") != pl.col("mkey_right")).height}
    return keys.to_frame(), rows, info


def _key_and_check_truth(p: SimpleNamespace, bound: pl.DataFrame, workers: int) -> pl.DataFrame:
    if any(bound.select("qid", "key", "smiles", "formula", "spectra").null_count().row(0)):
        raise ValueError("incomplete benchmark roster")
    measured = Counter(bound["pool"].to_list())
    if measured != SIZES or bound.select("panel", "qid").is_duplicated().any():
        raise ValueError(f"unexpected benchmark roster {measured}")
    keyed = bound.with_columns(mkey=pl.Series(metric_keys(bound["smiles"], workers).astype(str)))
    if (keyed["mkey"] == "").any():
        raise ValueError("metric_key failed for a measured truth")
    for panel in PANELS:
        archive = (pl.read_parquet(p.guide / f"{panel}_meta.parquet", columns=["qid", "formula", "smiles", "pool", "key"])
                   .with_columns(pl.col("qid").cast(pl.Int64)).sort("qid"))
        registered = keyed.filter(panel=panel).select(archive.columns).sort("qid")
        if not archive.equals(registered):
            raise ValueError(f"{panel} measured roster differs from the writer decode archive")
    return keyed


def _without_copy_leaks(queries: pl.DataFrame) -> pl.DataFrame:
    veto = (pl.DataFrame({"qid": list(TRAINING_COPIES), "copies": [list(x) for x in TRAINING_COPIES.values()]})
            .with_columns(panel=pl.lit("clean_z")))
    joined = queries.join(veto, on=["panel", "qid"], how="left", validate="1:1", maintain_order="left")
    copied = joined.filter(pl.col("copies").is_not_null())
    if copied.height != len(TRAINING_COPIES) or copied.select(
        pl.col("copies").list.set_difference("spectra").list.len().sum()
    ).item():
        raise ValueError("registered training copy no longer binds its corpus query")
    # A list set difference may reorder values. These are the writer's
    # acquisition sequence, so filter in the original order.
    keep = [[i for i in rows if i not in (copies or ())] for rows, copies in joined.select("spectra", "copies").iter_rows()]
    return joined.drop("copies").with_columns(spectra=pl.Series(keep, dtype=pl.List(pl.Int64)))


def _write_table(path: Path, frame: pl.DataFrame) -> None:
    tmp = path.with_name(path.name + ".tmp")
    frame.write_parquet(tmp)
    tmp.replace(path)


def _write_rows(path: Path, rows: np.ndarray) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as out:
        np.save(out, rows)
    tmp.replace(path)


def _bind_output(path: Path) -> dict:
    return {"path": str(path.resolve()), **receipt.file_digest(path)}


def _stage_receipt(out: Path, stage: str, outputs: list[Path], inputs: list[Path], config: dict,
                   process: dict, stats: dict | None = None) -> None:
    body = receipt.receipt({str(x.resolve()): x for x in inputs}, config)
    body.update(outputs={path.name: _bind_output(path) for path in outputs}, usage=process, stats=stats or {})
    receipt.write(out / f"{stage}.json", body)
    print(json.dumps({"stage": stage, "usage": process, "stats": stats or {}}, indent=1), flush=True)


def _read_stage(out: Path, stage: str) -> dict:
    manifest = json.loads((out / f"{stage}.json").read_text())
    for name, saved in manifest["outputs"].items():
        if _bind_output(out / name) != saved:
            raise ValueError(f"{stage}: unbound output {name}. Rebuild the stage.")
    return manifest


def _panels(p: SimpleNamespace, out: Path, workers: int) -> None:
    with usage.Scope() as scope:
        bound = pl.concat([_clean_z(p), _np500(p)], how="diagonal")
        truths = _key_and_check_truth(p, bound, workers)
        held, rows, stats = _guard(p, truths, workers)
        qpath, tpath = out / "queries.parquet", out / "truths.parquet"
        gpath, rpath = out / "guard_keys.parquet", out / "guard_rows.npy"
        queries = _without_copy_leaks(truths.select("qid", "panel", "pool", "formula", "spectra", "stratum"))
        _write_table(qpath, queries.sort("panel", "qid"))
        _write_table(tpath, truths.select("qid", "panel", "pool", "formula", "smiles", "mkey").sort("panel", "qid"))
        _write_table(gpath, held)
        _write_rows(rpath, rows)
        series_inputs = stats.pop("series_inputs")
        inputs = [
            p.holdout, p.legacy, p.corpus / "structures.parquet", p.library / "structures.parquet",
            *(spectra_path(p, panel) / "meta.parquet" for panel in PANELS), p.library / "spectra_store/meta.parquet",
            *(p.pack / file for file in ("molecules.parquet", "spectra.parquet", "s_mol.npy", "s_domain.npy")),
            *(p.np500 / file for file in ("query_list.parquet", "queries.parquet")),
            *(p.guide / f"{panel}_meta.parquet" for panel in PANELS), *series_inputs,
        ]
        stats["panel_sizes"] = SIZES
        stats["current_label_disagreements"] = truths.filter(pl.col("key") != pl.col("mkey")).height
        stats["quarantined_acquisitions"] = {str(qid): list(rows) for qid, rows in TRAINING_COPIES.items()}
        stats["empty_after_quarantine"] = queries.filter(pl.col("spectra").list.len() == 0).select("panel", "qid").to_dicts()
        _stage_receipt(out, "panels", [qpath, tpath, gpath, rpath], inputs,
                       {"spectra": {panel: str(spectra_path(p, panel).resolve()) for panel in PANELS}},
                       scope.report(), stats)


def _group_formulas(lib: pl.DataFrame) -> tuple[dict[str, int], np.ndarray]:
    formulae = sorted(lib["formula"].drop_nulls().unique().to_list())
    groups = pl.DataFrame({"formula": formulae}).with_row_index("formula_group")
    by_formula = dict(groups.select("formula", "formula_group").iter_rows())
    group_column = lib.join(groups, on="formula", how="left", maintain_order="left")["formula_group"]
    values = np.full(int(lib["mol_id"].max()) + 1, -1, dtype=np.int32)
    values[lib["mol_id"].to_numpy()] = group_column.cast(pl.Int32).fill_null(-1).to_numpy()
    return by_formula, values


def _analogs(p: SimpleNamespace, out: Path, workers: int, k: int) -> None:
    from casmi.analogs import AnalogIndex, search_analogs
    from casmi.data.library import reference_store, reference_structures
    from casmi.generate.delta import source_formulas
    from casmi.spectra import SpectrumStore

    _read_stage(out, "panels")
    qpath, rpath, gpath = out / "queries.parquet", out / "guard_rows.npy", out / "guard_keys.parquet"
    queries = pl.read_parquet(qpath)
    blocked = np.load(rpath)
    held = pl.read_parquet(gpath)["mkey"]
    store = reference_store(p.library)
    lib = reference_structures(["mol_id", "key", "smiles", "formula"], p.library).rename({"key": "mkey"})
    lib = lib.with_columns(pl.col("mol_id").cast(pl.Int64))
    index_path = p.index / "index.json"
    index = AnalogIndex.published(p.index)
    definition = json.loads(index_path.read_text())["definition"]
    # The published index contains immutable row IDs for this specific library.
    if len(store) != definition["spectra"] or receipt.file_digest(store.path / "meta.parquet") != definition["inputs"]["meta.parquet"]:
        raise ValueError("published analog index binds another reference library")
    group_by_formula, molecule_groups = _group_formulas(lib)

    parts = []
    coverage = []
    with usage.Scope() as scope:
        for panel in PANELS:
            q = queries.filter((pl.col("panel") == panel) & (pl.col("spectra").list.len() > 0))
            preferred_groups = {}
            for qid, formula in q.select("qid", "formula").iter_rows():
                eligible = source_formulas(formula) - {hill(parse_formula(formula))}
                preferred_groups[qid] = np.array(sorted(group_by_formula[f] for f in eligible if f in group_by_formula),
                                                  dtype=np.int32)
            if not any(len(groups) for groups in preferred_groups.values()):
                raise ValueError(f"{panel}: no formula groups can produce any query formula")
            qstore = store if panel == "clean_z" else SpectrumStore(spectra_path(p, panel))
            hits = search_analogs(q, qstore, index, workers, k_analogs=k, rows=True, query_rows=True,
                                  exclude_index_rows=blocked, molecule_groups=molecule_groups,
                                  preferred_groups=preferred_groups)
            hits = (_tag(hits, panel).join(lib, on="mol_id", how="left", validate="m:1")
                    .with_columns(score=pl.col("sim"), seed_ok=pl.lit(True)))
            if (hits["mkey"].null_count() or hits["mkey"].is_in(held.implode()).any()
                    or np.isin(hits["lib_row"].to_numpy(), blocked).any()):
                raise ValueError(f"{panel}: reference holdout crossed by an analog")
            # The reference structures file is published one owner per metric key.
            for prefer, source in ((False, "analog_any"), (True, "analog_delta")):
                ranked = _rank(hits.filter(pl.col("preferred") == prefer), source, k)
                parts.append(ranked)
                compatible = {
                    qid for qid, mol in ranked.select("qid", "mol_id").iter_rows()
                    if molecule_groups[mol] in preferred_groups[qid]
                }
                best = ranked.filter(pl.col("rank") == 1).select("qid", "score")
                stats = (queries.filter(panel=panel).select("qid", "pool").join(best, on="qid", how="left")
                         .group_by("pool").agg(pl.len().alias("queries"),
                                               pl.col("score").is_not_null().sum().alias("queries_with_donor"),
                                               pl.col("qid").is_in(list(compatible)).sum().alias("compatible_queries"),
                                               pl.col("score").mean().alias("mean_best_similarity"))
                         .with_columns(panel=pl.lit(panel), source=pl.lit(source)))
                coverage.extend(stats.sort("pool").to_dicts())
        dest = out / "analogs.parquet"
        rows = pl.concat(parts).sort("panel", "qid", "source", "rank")
        _write_table(dest, rows)
        _stage_receipt(out, "analogs", [dest], [qpath, rpath, gpath, index_path, p.library / "structures.parquet",
                                                spectra_path(p, "np500") / "meta.parquet"],
                       {"top_k": k, "delta_depth": 2, "index_generation": str(index.path.resolve())},
                       scope.report(), {"rows": rows.group_by("panel", "source").len().to_dicts(), "coverage": coverage})


def _scored_catalogue(p: SimpleNamespace, panel: str) -> pl.DataFrame:
    score_path = p.writer / ("clean_z.parquet" if panel == "clean_z" else "np500_db.parquet")
    scores = (pl.scan_parquet(score_path).filter(~pl.col("is_true") & pl.col("writer_pmi").is_finite())
              .select("qid", "ik14", score="writer_pmi"))
    if panel == "clean_z":
        rows = (pl.scan_parquet(p.held_bucket).filter(pl.col("bucket") & ~pl.col("is_true") & (pl.col("row") >= 0))
                .select("qid", "ik14", "row"))
    else:
        rows = (pl.scan_parquet(p.np500 / "rows.parquet").filter((pl.col("pool") == "db") & ~pl.col("is_true"))
                .select("qid", "ik14", row="isomer_row").filter(pl.col("row") >= 0))
    return scores.join(rows, on=["qid", "ik14"], how="inner", validate="1:1").collect()


def _best_allowed(
    rows: pl.DataFrame, key_batch, k: int, held: pl.Series | None = None,
) -> pl.DataFrame:
    """Key only the score-ordered prefix needed to fill K distinct identities."""
    rows = (rows.sort(["qid", "score"], descending=[False, True], maintain_order=True)
            .with_columns(order=pl.int_range(pl.len()).over("qid")))
    kept = rows.clear().with_columns(pl.lit(None, pl.String).alias("mkey"))
    start = 0
    batch_size = min(k, 16)
    while rows.height:
        stop = start + batch_size
        part = rows.filter((pl.col("order") >= start) & (pl.col("order") < stop))
        if part.is_empty():
            break
        part = key_batch(part).filter(pl.col("mkey") != "")
        if held is not None:
            part = part.filter(~pl.col("mkey").is_in(held.implode()))
        kept = (pl.concat([kept, part.select(kept.columns)])
                .unique(["qid", "mkey"], keep="first", maintain_order=True)
                .group_by("qid", maintain_order=True).head(k))
        full = kept.group_by("qid").len().filter(pl.col("len") == k)
        rows = rows.join(full.select("qid"), on="qid", how="anti", maintain_order="left")
        start = stop
    return kept.drop("order")


def _db(p: SimpleNamespace, out: Path, workers: int, k: int) -> None:
    from casmi.e2s.isomers import IsomerStore

    _read_stage(out, "panels")
    qpath, gpath = out / "queries.parquet", out / "guard_keys.parquet"
    queries = pl.read_parquet(qpath, columns=["panel", "qid", "formula"])
    held = pl.read_parquet(gpath)["mkey"]
    with usage.Scope() as scope:
        store = IsomerStore.open(p.isomers, unmasked=True)

        def key_batch(batch: pl.DataFrame) -> pl.DataFrame:
            idx = batch["row"].to_numpy()
            sorted_ids, back = np.unique(idx, return_inverse=True)
            s = store.smiles(sorted_ids)
            keys = store.metric_keys(sorted_ids, workers).astype(str)
            if not np.array_equal(store.ik14[idx].astype(str), batch["ik14"].to_numpy()):
                raise ValueError("catalogue candidate rows refer to another isomer store")
            return batch.with_columns(mkey=pl.Series(keys[back]), smiles=pl.Series(np.asarray(s, dtype=object)[back].tolist()))

        parts = []
        for panel in PANELS:
            ordered = _scored_catalogue(p, panel)
            if panel == "clean_z":
                ordered = ordered.filter(~pl.col("qid").is_in(list(TRAINING_COPIES)))
            ordered = ordered.sort("qid", "row")
            seeds = _best_allowed(ordered.with_columns(smiles=pl.lit(None, pl.String)), key_batch, k, held)
            seeds = _tag(seeds, panel).join(queries, on=["panel", "qid"], how="inner", validate="m:1")
            parts.append(_rank(seeds.with_columns(seed_ok=pl.lit(True)), "db", k))
        dest = out / "db.parquet"
        rows = pl.concat(parts).sort("panel", "qid", "rank")
        _write_table(dest, rows)
        _stage_receipt(out, "db", [dest], [qpath, gpath, p.held_bucket, p.np500 / "rows.parquet",
                                           p.isomers / "meta.json", p.writer / "clean_z.parquet",
                                           p.writer / "np500_db.parquet", p.writer / "summary.json", p.writer_holdout],
                       {"top_k": k, "order": "lossless_s0 writer PMI over catalogue rows"},
                       scope.report(), {"rows": rows.group_by("panel").len().to_dicts()})


def _init_decode(tokens: tuple[str, ...]) -> None:
    from rdkit import RDLogger

    from casmi.denovo.tokens import Vocab

    global _VOCAB, _EOS
    RDLogger.DisableLog("rdApp.*")
    _VOCAB = Vocab(tokens)
    _EOS = _VOCAB.eos


def _decode_query(task: tuple) -> list[tuple[int, str, float]]:
    from casmi.denovo.chemistry import _canonical_formula

    qid, expected, ids, scores, done = task
    spellings = {}
    for token_ids, score in zip(ids[done], scores[done].tolist(), strict=True):
        eos = np.flatnonzero(token_ids == _EOS)
        if not len(eos) or not np.isfinite(score):
            continue
        token_ids = token_ids[:eos[0] + 1]
        key = token_ids.tobytes()
        spellings[key] = max(score, spellings.get(key, -np.inf))
    drawings = {}
    for raw, score in spellings.items():
        drawing = _canonical_formula(_VOCAB.decode(np.frombuffer(raw, dtype=np.uint8)))
        if drawing is not None and drawing[1] == expected:
            name = drawing[0]
            drawings[name] = float(np.logaddexp(score, drawings.get(name, -np.inf)))
    return [(qid, name, score) for name, score in drawings.items()]


def _decode_archive(path: Path, queries: pl.DataFrame, tokens: tuple[str, ...], workers: int) -> pl.DataFrame:
    with np.load(path) as archive:
        qids, ids, scores, done = (archive[key] for key in ("qids", "ids", "score_cond", "done"))
    if not np.array_equal(np.sort(qids), queries["qid"].sort().to_numpy()):
        raise ValueError(f"{path}: draws bind another query roster")
    counts = {qid: tuple(sorted(parse_formula(f).items())) for qid, f in queries.select("qid", "formula").iter_rows()}
    tasks = ((int(qid), counts[int(qid)], ids[i], scores[i], done[i]) for i, qid in enumerate(qids))
    with mp.get_context("forkserver").Pool(workers, _init_decode, (tokens,)) as pool:
        rows = [row for part in pool.imap_unordered(_decode_query, tasks, chunksize=1) for row in part]
    return pl.DataFrame(rows, orient="row", schema={"qid": pl.Int64, "smiles": pl.String, "score": pl.Float64})


def _writer(p: SimpleNamespace, out: Path, workers: int, k: int, only: str | None = None) -> None:
    _read_stage(out, "panels")
    qpath, gpath = out / "queries.parquet", out / "guard_keys.parquet"
    queries = pl.read_parquet(qpath, columns=["panel", "qid", "formula"])
    held = pl.read_parquet(gpath)["mkey"]
    vocab = p.pack / "vocab.json"
    tokens = tuple(json.loads(vocab.read_text())["tokens"])
    checkpoints = out / "writer_parts"
    checkpoints.mkdir(exist_ok=True)
    config = {"top_k": k, "score": "logsumexp of conditional scores over distinct spellings",
              "guidance": [0.0, 0.6], "raw_draws_per_query_and_arm": 512,
              "archive_spectra_cap": 9, "omit_clean_z": list(TRAINING_COPIES)}
    artifacts = []
    with usage.Scope() as scope:
        parts = []
        for panel in PANELS:
            q = queries.filter(panel=panel)
            for label, source in (("w0p00", "writer"), ("w0p60", "writer_guided")):
                archive = p.guide / f"{panel}_{label}.npz"
                artifacts.append(archive)
                name = f"{panel}_{source}"
                if only is not None and name != only:
                    continue
                path = checkpoints / f"{name}.parquet"
                deps = [qpath, gpath, archive, vocab, p.writer_holdout]
                if (checkpoints / f"{name}.json").exists():
                    manifest = _read_stage(checkpoints, name)
                    if manifest["config"] != config:
                        raise ValueError(f"{name}: existing writer part has different options")
                    for dep in deps:
                        if manifest["inputs"][str(dep.resolve())] != receipt.file_digest(dep):
                            raise ValueError(f"{name}: existing writer part has different input {dep}")
                    parts.append(pl.read_parquet(path))
                    continue
                proposals = _decode_archive(archive, q, tokens, workers).sort("qid", "smiles")
                if panel == "clean_z":
                    proposals = proposals.filter(~pl.col("qid").is_in(list(TRAINING_COPIES)))

                def key_batch(batch: pl.DataFrame) -> pl.DataFrame:
                    return batch.with_columns(mkey=pl.Series(metric_keys(batch["smiles"], workers).astype(str)))

                exact = _best_allowed(proposals, key_batch, k).with_columns(seed_ok=~pl.col("mkey").is_in(held.implode()))
                exact = _tag(exact, panel).join(q, on=["panel", "qid"], how="inner", validate="m:1")
                kept = _rank(exact, source, k)
                _write_table(path, kept)
                _stage_receipt(checkpoints, name, [path], deps, config, scope.report(), {"rows": kept.height})
                parts.append(kept)
        if only is not None:
            return
        dest = out / "writer.parquet"
        rows = pl.concat(parts).sort("panel", "qid", "source", "rank")
        _write_table(dest, rows)
        _stage_receipt(out, "writer", [dest], [qpath, gpath, *artifacts, vocab, p.writer_holdout],
                       config, scope.report(), {"rows": rows.group_by("panel", "source").len().to_dicts()})


def _seal(out: Path) -> None:
    with usage.Scope() as scope:
        manifests = {stage: _read_stage(out, stage) for stage in ("panels", "analogs", "db", "writer")}
        rows = pl.concat([pl.read_parquet(out / f"{stage}.parquet") for stage in ("analogs", "db", "writer")])
        queries = pl.read_parquet(out / "queries.parquet", columns=["panel", "qid", "formula"])
        allowed = rows.join(queries, on=["panel", "qid"], how="left", validate="m:1", suffix="_query")
        held = pl.read_parquet(out / "guard_keys.parquet")["mkey"]
        same_formula = allowed["source"].is_in(["db", "writer", "writer_guided"])
        if (allowed["formula_query"].null_count()
                or (allowed.filter(same_formula)["formula"] != allowed.filter(same_formula)["formula_query"]).any()
                or (allowed.filter(pl.col("source") == "analog_delta")["formula"]
                    == allowed.filter(pl.col("source") == "analog_delta")["formula_query"]).any()
                or (rows["seed_ok"] & rows["mkey"].is_in(held.implode())).any()
                or rows.select("panel", "qid", "source", "mkey").is_duplicated().any()):
            raise ValueError("seed roster, formula, metric holdout or duplicate check failed")
        for stage in ("analogs", "db", "writer"):
            for upstream in ("queries.parquet", "guard_keys.parquet"):
                entry = manifests["panels"]["outputs"][upstream]
                path = entry["path"]
                if manifests[stage]["inputs"][path] != {k: v for k, v in entry.items() if k != "path"}:
                    raise ValueError(f"{stage} inputs differ from current {upstream}")
        dest = out / "seeds.parquet"
        _write_table(dest, rows.sort("panel", "qid", "source", "rank"))
        _stage_receipt(out, "manifest", [dest, out / "queries.parquet", out / "truths.parquet"],
                       [out / f"{stage}.json" for stage in manifests], manifests["panels"]["config"],
                       scope.report(), {"rows": rows.group_by("panel", "source").len().to_dicts()})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--stage", choices=("panels", "analogs", "db", "writer", "seal", "all"), default="all")
    parser.add_argument("--analog-k", type=int, default=16)
    parser.add_argument("--db-k", type=int, default=24)
    parser.add_argument("--writer-k", type=int, default=40)
    parser.add_argument("--writer-part", choices=tuple(f"{panel}_{source}" for panel in PANELS
                                                       for source in ("writer", "writer_guided")))
    args = parser.parse_args()
    if args.writer_part is not None and args.stage != "writer":
        parser.error("--writer-part requires --stage writer")
    if min(args.analog_k, args.db_k, args.writer_k) <= 0:
        parser.error("seed limits must be positive")
    out, data = args.out.resolve(), args.data.resolve()
    if not data.is_dir():
        parser.error("--data must point to the shared data directory")
    if not os.environ.get("CASMI_CACHE_ROOT") and (ROOT / "data").resolve() != data:
        parser.error("point CASMI_CACHE_ROOT at the shared data/cache when using a separate --data")
    out.mkdir(parents=True, exist_ok=True)
    p, workers = paths(data), min(grant(), 4)
    stages = {
        "panels": lambda: _panels(p, out, workers),
        "analogs": lambda: _analogs(p, out, workers, args.analog_k),
        "db": lambda: _db(p, out, workers, args.db_k),
        "writer": lambda: _writer(p, out, workers, args.writer_k, args.writer_part),
        "seal": lambda: _seal(out),
    }
    for name in stages if args.stage == "all" else [args.stage]:
        stages[name]()


if __name__ == "__main__":
    main()
