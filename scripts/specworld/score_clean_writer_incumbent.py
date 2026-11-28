"""Teacher-force the clean Writer V5 on exact issued K16 drawings."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.chem import parse_formula
from casmi.compile_cache import grant
from casmi.specworld.data import check_unsealed
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.frag_physics.roster import Inputs
from scripts.kaggle.stage_clean_v5 import CONTEXT_FILES, CONTEXT_SHA256
from scripts.specworld.evaluate_clean_writer import (
    DECODE_FORMAT,
    ISSUE_FORMAT,
    OFFER_SCHEMA,
    PANEL_SIZE,
    ROUTE_DRAWS,
    _acquire,
    _bound,
    _freeze,
    _open_fit,
    _open_json,
    _physical,
)

RUN = Path("data/tmp/writer_v5_v4_20261128")
ISSUE_SHA = "dca095f63af61418210e2f49c63ad867376c172dd541397fe47a67d2b7243255"
IDENTITY_PROOF = Path("data/tmp/ranker_union_20261128/latent-formula-joint-ranker/v4-identity-rebind.json")
IDENTITY_PROOF_SHA = "20bf4073597e5e33cf62be7a5af2d786c5e5d43d3b7f97ab53a1aeabbc038ddf"
FORMAT = "casmi-clean-writer-incumbent-canonical-v1"
CAP = 16
PANEL = "w1"
BANK_ARRAYS = ("adduct_carrier.npy", "cc_off.npy", "cc_mz.npy", "cc_w.npy", "clean_lib.npy", "m_mass.npy")
CHANNELS = ("writer_canon", "writer_prior", "writer_pmi")


def issued_prefix(offers: pl.DataFrame, roster: pl.DataFrame) -> pl.DataFrame:
    """Return the signed complete K16 prefix in query and issuance order."""
    if (offers.schema != OFFER_SCHEMA or roster["qid"].null_count()
            or roster["qid"].n_unique() != len(roster)):
        raise ValueError("unexpected Writer offer or query schema")
    rows = offers.filter(pl.col("source_rank") <= CAP).sort("qid", "source_rank")
    expected = roster.select("qid", pl.col("offered").clip(upper_bound=CAP).alias("rows"))
    counts = rows.group_by("qid").len(name="rows")
    actual = (roster.select("qid").join(counts, on="qid", how="left", validate="1:1", maintain_order="left")
              .with_columns(pl.col("rows").fill_null(0).cast(expected.schema["rows"])))
    if (not actual.equals(expected)
            or rows.join(roster.select("qid"), on="qid", how="anti").height
            or rows.select("qid", "metric_key").is_duplicated().any()
            or rows.null_count().select(pl.sum_horizontal(pl.all())).item()
            or rows.filter(
                ~pl.col("metric_key").str.contains(r"^[A-Z]{14}$")
                | (pl.col("smiles").str.len_bytes() == 0)
                | (pl.col("formula").str.len_bytes() == 0)
                | ~pl.col("gen_score").is_finite()
                | (pl.col("source_rank") != pl.col("source_rank").cum_count().over("qid"))
            ).height):
        raise ValueError("Writer evidence differs from the complete signed K16 offer prefix")
    return rows


def _issued_inputs(source: Path, inputs: Inputs, panel: str):
    issue_dir, decode_dir = source / "outer-issue", source / "outer-decode"
    issue = _open_json(inputs, issue_dir / "issue.json", ISSUE_SHA)
    decode = _open_json(inputs, decode_dir / "decode.json", issue["decode"])
    if (issue["format"] != ISSUE_FORMAT or decode["format"] != DECODE_FORMAT
            or (issue["fit"], issue["checkpoint"]) != (decode["fit"], decode["checkpoint"])):
        raise ValueError("Writer issue and acquisition-context receipts disagree")
    files = (
        _bound(inputs, home / f"{panel}/{name}.parquet", manifest["outputs"][f"{panel}/{name}.parquet"])
        for home, manifest, name in (
            (issue_dir, issue, "offers"), (issue_dir, issue, "queries"),
            (decode_dir, decode, "queries"), (decode_dir, decode, "donors"),
            (decode_dir, decode, "prompts"),
        )
    )
    offers, roster, prompt_owners, donors, prompts = map(pl.read_parquet, files)
    order = roster.select("qid", "bag_id").sort("qid")
    if (len(order) != PANEL_SIZE[panel] or not prompt_owners.equals(order)
            or not donors.select("qid").equals(order.select("qid"))
            or prompts.select("qid", "route").is_duplicated().any()
            or donors.select(pl.any_horizontal(pl.all().is_null()).any()).item()):
        raise ValueError("Writer donor context and issued owner coordinates differ")
    rows = issued_prefix(offers, roster)
    route = np.searchsorted(np.cumsum(ROUTE_DRAWS), rows["draw"].to_numpy(), side="right")
    route_map = {(qid, lane): value for qid, lane, value in prompts.select("qid", "route", "formula").iter_rows()}
    composition = {f: parse_formula(f) for f in set(prompts["formula"]) | set(rows["formula"])}
    if any(composition[formula] != composition.get(route_map.get((qid, lane)))
           for qid, formula, lane in zip(rows["qid"], rows["formula"], route, strict=True)):
        raise ValueError("Writer offer is outside its actual signed decode formula routes")
    return issue, decode, rows, order, donors


def _score(source: Path, output: Path, inputs: Inputs, scope: usage.Scope, panel: str) -> dict:
    import torch

    from casmi.aligned.analog_store import AnalogStore
    from casmi.aligned.pack import WriterPack, adduct_deltas
    from casmi.aligned.score import Candidates, ListReader, _cuda, plan, write_candidates
    from casmi.cuda_graph import use_blocking_sync
    from casmi.inverse.annotate import formula_counts
    from casmi.spectra import AdductVocab

    issue, decode, rows, roster, donors = _issued_inputs(source, inputs, panel)
    run, guard = source / "fit", source / "roles-fit"
    analog_dir, pack_dir = guard / "analog", guard / "pack"
    fit, checkpoint, fit_inputs = _open_fit(inputs, run)
    _bound(inputs, fit, issue["fit"])
    _bound(inputs, checkpoint, issue["checkpoint"])
    bank_meta = _open_json(inputs, analog_dir / "meta.json", fit_inputs["analog"])
    roles = _open_json(inputs, guard / "roles.json", fit_inputs["roles"])
    _bound(inputs, pack_dir / "fit_guard.json", fit_inputs["writer_pack"])
    for name in BANK_ARRAYS:
        _bound(inputs, analog_dir / name, bank_meta["outputs"][name])
    metadata_only = []
    evaluated_vocab = _bound(inputs, Path(decode["vocab"]), decode["inputs"][decode["vocab"]])
    for name in CONTEXT_FILES:
        path = check_unsealed(pack_dir / name)
        saved, actual = roles["pack"][name], receipt.file_identity(path)
        if actual[:4] != saved[:4]:
            raise ValueError(f"Writer reference pack changed: {name}")
        if actual != saved:
            metadata_only.append(name)
        expected = CONTEXT_SHA256.get(name) or decode["inputs"][str(evaluated_vocab.with_name(name))]
        _bound(inputs, path, expected)

    owners, physical, raw = _physical(inputs, panel)
    if not owners.equals(roster):
        raise ValueError("Writer rescore owners differ from the signed held acquisitions")
    for name in ("ce.npy", "adducts.txt"):
        path = check_unsealed(raw / name)
        _bound(inputs, path, decode["inputs"][str(path)])
    adduct_path = check_unsealed(Path("data/corpus/spectra_store/adducts.txt"))
    names = _bound(inputs, adduct_path, decode["inputs"][str(adduct_path)]).read_text().split("\n")
    use_blocking_sync()
    model, state, device = _cuda(run)
    cfg = model.config
    ref_pack = WriterPack(pack_dir)
    if (not cfg.context_v2 or not cfg.lossless or cfg.context != 4 or not cfg.formula_head
            or ref_pack.guard["cohort_sha256"] != state["holdout"] or tuple(state["vocab"]) != ref_pack.vocab.tokens
            or len(names) != cfg.adducts or not np.array_equal(
                ref_pack.adduct_deltas, adduct_deltas(AdductVocab(names)), equal_nan=True,
            )):
        raise ValueError("selected Writer model and acquisition ABI differ from signed decode")
    acquired, spectra, _ = _acquire(raw, physical, names, ref_pack.adduct_deltas, ref_pack.vocab, cfg)

    bank = AnalogStore(analog_dir)
    contexts = {}
    for qid, ids, similarities in donors.iter_rows():
        m = np.asarray(ids, np.int64)
        s = np.asarray(similarities, np.float32)
        active = m >= 0
        if (m.ndim != 1 or s.shape != (len(m), 2) or (m < -1).any()
                or (m[active] >= len(bank.clean_lib)).any() or not bank.clean_lib[m[active]].all()
                or not np.isfinite(s[active]).all()):
            raise ValueError("rescore requires the exact copy-closed analog donor slots")
        contexts[qid] = (m, s)
    acquired_by_owner = dict(zip(owners["qid"], spectra, strict=True))

    # The issue tape contains canonical stereo-free SMILES. Deduplicate only
    # identical spellings for tokenization; a metric key can have several drawings.
    literals = rows.select("smiles").unique(maintain_order=True)
    keys = literals.with_row_index("ik14").with_columns(pl.col("ik14").cast(pl.String))
    reader_workers = min(4, grant())
    with _sealed_directory(output) as stage:
        with TemporaryDirectory(prefix=".writer-spellings-", dir=output.parent) as scratch:
            directory = Path(scratch)
            spelling = write_candidates(directory, keys, ref_pack.vocab.tokens, random=0,
                                        workers=reader_workers, spelled=True)
            store = Candidates(directory)
            candidate = store.rows(rows.join(keys, on="smiles", validate="m:1", maintain_order="left")["ik14"])
            ids = rows["qid"].to_numpy()
            bounds = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1], True])
            order = ids[bounds[:-1]]
            formula = formula_counts(rows["formula"].to_list())
            if not formula.sum(axis=1).all():
                raise ValueError("an issued literal lacks formula counts in the Writer vocabulary")
            pool = torch.cuda.graph_pool_handle()
            reader = ListReader(model, device, lambda: pool, prior=True, overlap=reader_workers > 1)
            planned = plan(acquired, cfg, store, candidate, bounds, [acquired_by_owner[q] for q in order],
                           formula, random=False, analogs=(bank, [contexts[q] for q in order], ref_pack))
            started = perf_counter()
            with torch.inference_mode():
                scores = reader.read(planned, log=lambda msg: print(f"writer: {msg}", flush=True))
            read_wall = perf_counter() - started
        canon, prior, pmi = (scores[name] for name in CHANNELS)
        finite = np.isfinite(canon)
        if (np.isinf(canon).any() or np.isinf(prior).any() or np.isinf(pmi).any()
                or not np.array_equal(finite, np.isfinite(prior)) or not np.array_equal(finite, np.isfinite(pmi))
                or not np.array_equal(pmi[finite], canon[finite] - prior[finite])):
            raise ValueError("clean Writer canonical/prior scores disagree on coverage or PMI")
        tape = stage / "scores.parquet"
        rows.with_columns(*(pl.Series(name, scores[name]).fill_nan(None) for name in CHANNELS)).write_parquet(tape)
        report = _freeze(
            inputs, stage, FORMAT, [tape], panel=panel, budget=CAP, issue_sha=ISSUE_SHA,
            source=receipt.file_digest(Path(__file__)),
            checkpoint=issue["checkpoint"], candidates=len(rows), owners=len(owners),
            candidate_owners=len(order), scored=int(finite.sum()),
            owned_candidate_formulas=rows.select("qid", "formula").n_unique(),
            physical_candidate_scan_terms=int(sum(
                (end - start) * len(acquired_by_owner[q])
                for q, start, end in zip(order, bounds[:-1], bounds[1:], strict=True)
            )),
            spelling=spelling, read_wall_s=read_wall, read_seconds_including_sync=reader.gpu_s,
            batches=reader.batches, precision=str(reader.steps[0].dtype).removeprefix("torch."),
            peak_vram_gib=torch.cuda.max_memory_reserved() / 2**30,
            pack_metadata_changed=metadata_only, usage=scope.report(), scores=list(CHANNELS),
        )
        receipt.write(stage / "manifest.json", report)
    return report


def score(source: Path, out: Path, panel: str = PANEL) -> dict:
    if panel not in PANEL_SIZE:
        raise ValueError(f"unknown clean Writer scoring panel: {panel}")
    if not os.environ.get("MLQ_JOB_ID"):
        raise ValueError("clean Writer canonical scoring needs mlq and gpuscope admission")
    source, out = map(check_unsealed, (source, out))
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    inputs = Inputs()
    os.environ[receipt.IDENTITY_REBIND] = str(_bound(inputs, IDENTITY_PROOF, IDENTITY_PROOF_SHA))
    with usage.Scope() as scope:
        return _score(source, out, inputs, scope, panel)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=RUN)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--panel", choices=PANEL_SIZE, default=PANEL)
    result = score(**vars(parser.parse_args()))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
