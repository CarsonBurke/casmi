"""Score the signed clean-z K5 formula hypotheses with the measured 3k EMA retriever."""
from __future__ import annotations

import argparse
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.aligned.feedback_contract import read_json, require_digest
from casmi.aligned.pack import PEAKS_LOSSLESS, ROLE_TRAIN, Acquired
from casmi.aligned.retriever_fit import admit_recipe, binding, checked_guard
from casmi.aligned.wdata import hypothesis_rows
from casmi.aligned.writer import WriterConfig, config_of, evidence_fields
from casmi.compile_cache import grant
from casmi.denovo.tokens import Vocab
from casmi.inverse.annotate import formula_counts
from casmi.omni.startup import file_identity
from casmi.spectra import SpectrumStore
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.editsearch.c3_mixed_pack import CATALOGUE, ISOMERS, LIB_META, WIDTH, copy_guard
from scripts.editsearch.c3_mixed_pack import FORMAT as RECIPIENT_FORMAT
from scripts.editsearch.c3_parent_pmi_fit import owner_copy_components
from scripts.editsearch.c3_parent_pmi_score import (
    _digest_only,
    _encode_catalogue,
    _native_batches,
    _physical_catalogue,
    _product,
    pair_candidates,
    rank_top,
)
from scripts.editsearch.c3_preference_pack import ATLAS, c3_key_scan_inputs, read_admission
from scripts.editsearch.c3_site_benchmark import C3, POOLS, _corrected_keys, _formulas

PREP_FORMAT = "c3-k5-pmi-prepared-v1"
RANK_FORMAT = "c3-k5-pmi-ranks-v1"
RETRIEVER = Path("tmp/c3_parent_pmi_20261125/full-copy")
PORTFOLIO = Path("tmp/c3_formula_portfolio_20261125/slate")
CONTEXT = Path("tmp/c3_iterate_20261124/measured-context/context.json")
TRAIN_SPECTRA = Path("aligned/wpack2/spectra.parquet")
STEP, SCHEDULE = 3000, 9000


def _checked_checkpoint(state: dict, status: dict, guard: dict, path: Path) -> None:
    """Admit a partial EMA for this one read without creating a production release."""
    admit_recipe(state["recipe"])
    cfg = state["config"]
    if (status["step"] != STEP or status["steps"] != SCHEDULE
            or status["done"] is not False or status["culled"] is not False
            or state["step"] != STEP or state["recipe"]["steps"] != SCHEDULE
            or state["culled"] is not False
            or state.get("pmi_retriever") != binding(path, guard, SCHEDULE)
            or state.get("holdout") != guard["cohort_sha256"]
            or cfg.get("lossless") is not True or cfg.get("sources") != 1
            or any(cfg.get(name) for name in ("parent_context", "context", "board"))
            or not state.get("ema", {}).get("avg")
            or int(state["ema"]["n"]) != STEP):
        raise ValueError("Expected the unculled 25994 measured-only EMA at the fixed 3,000-update boundary")


def _portfolio_inputs(data: Path, portfolio: Path):
    root = data / C3
    c3, panel = root / "manifest.json", root / "panels.json"
    stamp = read_json(c3)
    require_digest(panel, stamp["inputs"][str(panel)])
    panel_stamp = read_json(panel)
    physical_q = require_digest(root / "queries.parquet", _digest_only(panel_stamp["outputs"]["queries.parquet"]))
    if stamp["outputs"][physical_q.name] != panel_stamp["outputs"][physical_q.name]:
        raise ValueError("The held acquisition receipts disagree")
    manifest = portfolio / "proposals.json"
    meta = read_json(manifest)
    if (meta["inputs"]["panel"] != receipt.file_digest(c3)
            or meta["config"]["format"] != "c3-formula-site-portfolio-v1"):
        raise ValueError("The replay must use the registered clean-z portfolio")
    expected = (pl.scan_parquet(physical_q).filter(panel="clean_z").select("qid", "pool", "spectra")
                .sort("qid").collect())
    queries = pl.read_parquet(_product(portfolio, meta, "queries.parquet"), columns=expected.columns).sort("qid")
    if (not queries.equals(expected) or queries["qid"].is_duplicated().any()
            or dict(queries.group_by("pool").len().iter_rows()) != POOLS):
        raise ValueError("The replay changed the sealed clean-z acquisition roster")
    menu = _product(portfolio, meta, "formulas.parquet")
    formulas = pl.read_parquet(menu).sort("qid", "rank")
    posterior, bindings = _formulas(data, queries, receipt.file_digest(c3))
    parent = meta["config"]["parents"]["site_admission"]
    if any(parent[k] != v for k, v in bindings.items()) or not posterior.equals(formulas):
        raise ValueError("The replay changed the fitted 20-ppm K5 formula posterior")
    return queries, formulas, {
        "c3": c3, "panels": panel, "physical_queries": physical_q, "formulas": menu, "portfolio": manifest,
    }


def _admit_candidates(data: Path, fit: Path, guard: dict, mixed: dict, paths: dict[str, Path]) -> tuple[pl.Series, np.ndarray]:
    panel = paths["panels"]
    if mixed["format"] != RECIPIENT_FORMAT or mixed["config"]["db_source"] != "catalogue-order":
        raise ValueError("Expected the guarded physical recipient catalogue")
    joint, rag, veto, _, owners_denied, _, inputs = read_admission(data, panel, c3_key_scan_inputs(panel))
    if (guard["inputs"]["c3"] != receipt.file_digest(panel)
            or mixed["inputs"]["c3"] != receipt.file_digest(panel)
            or guard["inputs"]["fit_recipients"] != receipt.file_digest(paths["recipients"])
            or any(guard["inputs"][k] != v or mixed["inputs"][k] != v for k, v in inputs.items())):
        raise ValueError("Fit and candidate universe must bind the same key, copy, and series guards")
    copies, roots, closure = copy_guard(data, panel)
    if guard["inputs"]["copy_closure"] != closure or mixed["inputs"]["copy_closure"] != closure:
        raise ValueError("Replay differs from the full V3 physical copy closure")
    library = require_digest(data / LIB_META, guard["inputs"]["library"])
    require_digest(library, rag["stores"]["reference_store"]["files"]["meta.parquet"])
    physical_owners = pl.read_parquet(library, columns=["mol_id"])["mol_id"].to_numpy()
    atlas = require_digest(data / ATLAS, guard["inputs"]["atlas"])
    require_digest(atlas, joint["inputs"][str(ATLAS)])
    canonical = pl.read_parquet(atlas, columns=["mol_id", "key", "metric_key"])
    blocked = canonical.filter(pl.col("metric_key").is_in(veto.implode()) | pl.col("key").is_in(veto.implode()))
    bad = np.union1d(blocked["mol_id"].to_numpy(), owners_denied)
    components = owner_copy_components(physical_owners, copies)
    marked = np.isin(copies, roots, kind="table") | np.isin(physical_owners, bad, kind="table")
    denied = np.isin(components, np.unique(components[marked]), kind="table")

    # Confirm the retained fit roles on the same original physical library ordinals.
    spectra = require_digest(data / TRAIN_SPECTRA, mixed["inputs"]["pack_spectra"])
    roles = np.load(fit / "s_role.npy", mmap_mode="r", allow_pickle=False)
    scans = pl.read_parquet(spectra, columns=["spec_id"])["spec_id"].to_numpy()
    if (len(scans) != len(roles) or scans.min() < 0 or scans.max() >= len(denied)
            or denied[scans[(roles & ROLE_TRAIN) != 0]].any()):
        raise ValueError("Fit checkpoint crosses the held owner and acquisition-copy embargo")

    structure = data / "library/structures.parquet"
    analog_path = paths["c3"].with_name("analogs.json")
    analog = read_json(require_digest(analog_path, read_json(paths["c3"])["inputs"][str(analog_path)]))
    require_digest(structure, analog["inputs"][str(structure)])
    denied_owners = np.union1d(np.unique(physical_owners[denied]), bad)
    forbidden = (pl.scan_parquet(structure).filter(pl.col("mol_id").is_in(pl.Series(denied_owners).implode()))
                 .select("mol_id", "smiles", "formula", mkey="key").collect())
    resolved = _corrected_keys(forbidden, atlas)
    recipients = pl.read_parquet(_product(paths["recipients"].parent, mixed, "queries.parquet"),
                                 columns=["fit_dev", "metric_key"])
    paths.update(library=library, atlas=atlas, library_structures=structure, train_spectra=spectra)
    blocked_keys = pl.concat([veto, resolved["metric_key"], resolved["mkey"],
                              recipients.filter("fit_dev")["metric_key"]]).unique().sort()
    return blocked_keys, scans


def _check_adducts(raw_ids, fit_ids, raw_deltas, fit_deltas) -> None:
    # A missing second carrier is encoded as NaN in both native tables.
    if not np.array_equal(raw_ids, fit_ids) or not np.array_equal(raw_deltas, fit_deltas, equal_nan=True):
        raise ValueError("Held adduct ordinals differ from the fitted writer vocabulary")


def _held_acquisitions(data: Path, queries: pl.DataFrame, paths: dict[str, Path],
                       config: WriterConfig, vocab: Vocab, fit: Path, training_scans: np.ndarray):
    context = data / CONTEXT
    signed = read_json(context)
    if (signed["inputs"]["c3"] != receipt.file_digest(paths["c3"])
            or signed["inputs"]["queries"] != receipt.file_digest(paths["physical_queries"])
            or signed["inputs"]["vocab"] != receipt.file_digest(fit / "vocab.json")):
        raise ValueError("The raw acquisition store is bound to another clean-z read")
    physical = data / "corpus/spectra_store"
    identities = {name: file_identity(require_digest(physical / name, stamp))
                  for name, stamp in signed["config"]["query_store"].items()}
    raw = SpectrumStore(physical)
    held = [np.asarray(s, dtype=np.int64) for s in queries["spectra"]]
    if any(np.any((s < 0) | (s >= len(raw))) or not np.all(raw.mol_id[s] == qid)
           for qid, s in zip(queries["qid"], held, strict=True)):
        raise ValueError("Held spectrum ordinals do not resolve to their signed query owners")
    held = [x[raw.adduct_id[x] >= 0] for x in (s[:config.spectra] for s in held)]
    unique = np.unique(np.concatenate(held))
    acquired = Acquired.of(raw, unique, vocab, peaks=PEAKS_LOSSLESS)
    fit_deltas, fit_ids = (np.load(fit / f"{name}.npy", mmap_mode="r", allow_pickle=False)
                           for name in ("adduct_deltas", "s_adduct"))
    if training_scans.max() >= len(raw):
        raise ValueError("The raw store does not contain the original fit scan ordinals")
    _check_adducts(raw.adduct_id[training_scans], fit_ids, acquired.adduct_deltas, fit_deltas)
    if any(file_identity(physical / name) != identity for name, identity in identities.items()):
        raise ValueError("Raw acquisitions changed during projection")
    paths["acquisition_context_receipt"] = context
    return acquired, [np.searchsorted(unique, scan) for scan in held]


def prepare(data: Path, portfolio: Path, out: Path) -> None:
    import torch

    run = data / RETRIEVER
    fit = run / "fit"
    out.parent.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope, _sealed_directory(out) as dest:
        queries, formulas, paths = _portfolio_inputs(data, portfolio)
        paths.update(fit_guard=fit / "fit_guard.json", recipients=run / "recipients/meta.json",
                     checkpoint=run / "run/last.pt", status=run / "run/status.json")
        guard = checked_guard(paths["fit_guard"])
        state = torch.load(paths["checkpoint"], map_location="cpu", mmap=True, weights_only=False)
        _checked_checkpoint(state, read_json(paths["status"]), guard, paths["fit_guard"])
        config = config_of(state["config"])
        vocab = Vocab(tuple(state["vocab"]))
        if tuple(read_json(fit / "vocab.json")["tokens"]) != vocab.tokens:
            raise ValueError("Checkpoint vocabulary differs from the fitted writer pack")
        del state
        mixed = read_json(paths["recipients"])
        veto, training_scans = _admit_candidates(data, fit, guard, mixed, paths)
        acquired, physical = _held_acquisitions(data, queries, paths, config, vocab, fit, training_scans)
        indices = np.searchsorted(queries["qid"].to_numpy(), formulas["qid"].to_numpy())
        read_scans = [physical[i] for i in indices]
        q = formulas.rename({"rank": "formula_rank"}).with_columns(
            pl.lit("clean_z").alias("panel"), pl.lit(None, dtype=pl.String).alias("own_key"),
            pl.Series("readable", [bool(len(x)) for x in read_scans]),
        )
        catalogue = _physical_catalogue(data, mixed["inputs"]["db"], q, veto)
        catalogue, tok, off, reused = _encode_catalogue(catalogue, paths["recipients"].parent, mixed, vocab,
                                                        config.max_len, min(grant(), 4))
        candidate, bounds = pair_candidates(q, catalogue)
        if not len(candidate):
            raise ValueError("No held formula has an eligible spellable founder")
        counts = formula_counts(q["formula"].to_list())
        # Only the nonempty formula hypotheses need a physical encoder row.
        active = np.flatnonzero(np.diff(bounds) > 0)
        q = q[active]
        counts = counts[active]
        bounds = np.r_[0, np.cumsum(np.diff(bounds)[active], dtype=np.int64)]
        evidence = hypothesis_rows(acquired, config, [read_scans[i] for i in active], counts)
        paths.update(catalogue=data / CATALOGUE, physical_catalogue=data / CATALOGUE.parent / "np-catalogue.parquet",
                     isomer_store=data / ISOMERS / "meta.json")

        arrays = dict(formula=counts, bounds=bounds, candidates=candidate, tokens=tok, token_off=off, **evidence)
        for name, array in arrays.items():
            np.save(dest / (name + ".npy"), array, allow_pickle=False)
        q.drop("own_key", "readable").write_parquet(dest / "queries.parquet")
        catalogue.write_parquet(dest / "catalogue.parquet")
        meta = receipt.receipt(paths, {"format": PREP_FORMAT, "writer": asdict(config),
                                       "vocab": vocab.tokens, "checkpoint_step": STEP,
                                       "formula_hypotheses": len(formulas), "nonempty_hypotheses": len(q),
                                       "physical_queries": len(queries), "candidate_pairs": len(candidate),
                                       "candidate_tokens": int(np.diff(off)[candidate].sum()),
                                       "spellings_reused": reused, "veto_keys": len(veto), "scope": scope.report()})
        meta.update(format=PREP_FORMAT, paths={k: str(p.resolve(strict=True)) for k, p in paths.items()},
                    outputs={p.name: receipt.file_digest(p) for p in dest.iterdir()})
        receipt.write(dest / "meta.json", meta)
    print(f"{len(candidate):,} physical candidates across {len(q):,}/{len(formulas):,} fitted formula hypotheses", flush=True)


def _ranks(q: pl.DataFrame, catalogue: pl.DataFrame, bounds: np.ndarray,
           candidate: np.ndarray, scores: np.ndarray) -> pl.DataFrame:
    return (rank_top(q, catalogue, bounds, candidate, scores)
            .select("qid", "formula", mkey="metric_key", smiles="smiles",
                    rank=pl.col("slot").cast(pl.Int64) + 1, score="score").sort("qid", "formula", "rank"))


def score(prepared: Path, out: Path) -> None:
    import torch

    from casmi.aligned.score import ListReader, Plan
    from casmi.aligned.writer import Writer
    from casmi.cuda_graph import use_expandable_segments

    if not os.environ.get("MLQ_JOB_ID") or not torch.cuda.is_available():
        raise RuntimeError("Held PMI requires a queued CUDA scoring lease")
    seal = prepared / "meta.json"
    meta = read_json(seal)
    if meta["format"] != PREP_FORMAT or meta["config"]["checkpoint_step"] != STEP:
        raise ValueError("Unexpected fitted-K5 prepared score geometry")
    paths = {k: require_digest(Path(meta["paths"][k]), meta["inputs"][k])
             for k in ("checkpoint", "status", "fit_guard", "c3", "formulas")}
    state = torch.load(paths["checkpoint"], map_location="cpu", mmap=True, weights_only=False)
    guard = read_json(paths["fit_guard"])
    _checked_checkpoint(state, read_json(paths["status"]), guard, paths["fit_guard"])
    config = config_of(state["config"])
    vocab = Vocab(tuple(state["vocab"]))
    if asdict(config) != meta["config"]["writer"] or tuple(meta["config"]["vocab"]) != vocab.tokens:
        raise ValueError("The native scorer differs from the prepared checkpoint")
    q = pl.read_parquet(_product(prepared, meta, "queries.parquet"))
    catalogue = pl.read_parquet(_product(prepared, meta, "catalogue.parquet"))

    def load(name):
        return np.load(_product(prepared, meta, name + ".npy"), mmap_mode="r", allow_pickle=False)

    formulas, bounds, candidate, tok, off = (load(name) for name in ("formula", "bounds", "candidates", "tokens", "token_off"))
    arrays = {k: load(k) for k in evidence_fields(config)}
    out.parent.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope, _sealed_directory(out) as dest, torch.inference_mode():
        device = torch.device("cuda")
        use_expandable_segments()
        torch.set_float32_matmul_precision("high")
        model = Writer(config, vocab).to(device).eval()
        params = dict(model.named_parameters())
        average = state["ema"]["avg"]
        if len(params) != len(average) or any(p.shape != a.shape for p, a in zip(params.values(), average, strict=True)):
            raise ValueError("EMA tensor geometry differs from the writer")
        # Copy fitted buffers and the EMA parameters once, without uploading optimizer or live weights.
        model.load_state_dict(state["model"] | dict(zip(params, average, strict=True)))
        pool = torch.cuda.graph_pool_handle()
        reader = ListReader(model, device, pool=lambda: pool, prior=True, overlap=True)
        size = len(candidate)
        batches = _native_batches(config, formulas, arrays, bounds, candidate, off, tok)
        plan = Plan(size, np.arange(size, dtype=np.int64), np.ones(size, bool), batches, candidate)
        scores = reader.read(plan, log=lambda msg: print(msg, flush=True))["writer_pmi"]
        ranks = _ranks(q, catalogue, bounds, candidate, scores)
        output = dest / "ranks.parquet"
        ranks.write_parquet(output)
        eligible = dest / "eligible-catalogue.parquet"
        catalogue.select("formula", mkey="metric_key", smiles="smiles", isomer_row="isomer_row").write_parquet(eligible)
        info = receipt.receipt(paths | {"prepared": seal}, {
            "format": RANK_FORMAT, "experimental_partial_ema": True, "checkpoint_step": STEP, "width": WIDTH,
            "panels": ["clean_z"], "physical_queries": meta["config"]["physical_queries"],
            "raw_pairs": size, "finite_pairs": int(np.isfinite(scores).sum()), "ranks": len(ranks),
            "score_batches": reader.batches, "scorer_wall_s": reader.gpu_s,
            "gpu_peak_bytes": torch.cuda.max_memory_allocated(device), "scope": scope.report(),
        })
        info.update(format=RANK_FORMAT, outputs={p.name: receipt.file_digest(p) for p in (output, eligible)})
        receipt.write(dest / "meta.json", info)
    print(f"{len(ranks):,} signed founder ranks from {size:,} held formula/candidate pairs", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--data", type=Path, default=Path("data"))
    prep.add_argument("--portfolio", type=Path)
    prep.add_argument("--out", type=Path, required=True)
    read = sub.add_parser("score")
    read.add_argument("--prepared", type=Path, required=True)
    read.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        data = args.data.resolve()
        prepare(data, args.portfolio.resolve() if args.portfolio else data / PORTFOLIO, args.out.resolve())
    else:
        score(args.prepared.resolve(), args.out.resolve())


if __name__ == "__main__":
    main()
