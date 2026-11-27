"""Produce the widened C3 lane's physical K16 from eight guarded writer waves."""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import polars as pl

from casmi import receipt, usage

if __package__:
    from .c3_analog import META, AnalogBank, acquired_bags
    from .c3_infer import inputs
else:
    from c3_analog import META, AnalogBank, acquired_bags
    from c3_infer import inputs

WAVES = ("lib", "lib", "db1", "db2", "db_all4", "lib", "db3", "db4")
WAVE_WIDTH, BATCH, K = 64, 32, 16
SYNTH_RELEASE = "writer_synth_release.json"
FEATURES = {
    "qid": pl.UInt32, "key": pl.String, "smiles": pl.String, "formula": pl.String,
    "writer_rank": pl.UInt32, "writer": pl.Float64, "draw_count": pl.UInt32, "p_absent": pl.Float64,
}


def seed_plan(query: pl.DataFrame, formulas: pl.DataFrame, seed_path: Path) -> tuple[pl.DataFrame, pl.DataFrame, list[list[int]]]:
    """Bind top-formula seed slots to real counted nominees in incumbent order."""
    labels = formulas.filter(pl.col("formula_order") == 1).select("qid", "formula")
    seeds = (pl.scan_parquet(seed_path)
             .select(pl.col("qid").cast(pl.UInt32), "ik14", "smiles", "formula", pl.col("score").cast(pl.Float64))
             .join(query.select("qid").lazy(), on="qid", how="semi").filter(pl.col("score").is_finite())
             .collect().sort("qid", "score", "formula", "ik14", descending=[False, True, False, False]))
    if (seeds.select("qid", "ik14").is_duplicated().any()
            or seeds.select("ik14", "smiles", "formula").null_count().sum_horizontal().item()
            or not seeds["ik14"].str.contains(r"^[A-Z]{14}$").all()):
        raise ValueError("C3 seed slate has ambiguous or incomplete drawings")
    first = seeds.join(labels.select("qid"), on="qid", how="semi", maintain_order="left").unique(
        "qid", keep="first", maintain_order=True
    )
    if not first.select("qid", "formula").sort("qid").equals(labels.sort("qid")):
        raise ValueError("wide C3 formula does not match its first counted seed")
    seeds = seeds.join(labels, on=["qid", "formula"], how="semi", maintain_order="left")
    seeds = seeds.group_by("qid", maintain_order=True).head(4)
    # Only the exact drawing and formula identify its spectral geometry. The
    # same key may be represented by a different valid spelling on another query.
    fields = ["ik14", "smiles", "formula"]
    unique = seeds.select(fields).unique().sort(fields).with_row_index("seed")
    per_query = (seeds.join(unique, on=fields, how="left", validate="m:1", maintain_order="left")
                 .group_by("qid").agg("seed"))
    plan = (query.join(labels, on="qid", how="inner", validate="1:1")
            .join(per_query, on="qid", how="left", validate="1:1")
            .sort("p_absent", "qid", descending=[True, False]))
    return plan.drop("seed"), unique, plan["seed"].to_list()


def validate_teacher(teacher: Path, writer_run: Path) -> tuple[Path, Path, Path, dict]:
    """Bind the portable teacher to the completed v4 writer's release, not a fit-tree pathname."""
    from casmi.aligned.writer_synth import RELEASE, TEACHER_ZERO

    lineage_path = writer_run.parent / "lineage.json"
    lineage = json.loads(lineage_path.read_text())
    names = lineage["inputs"]
    ckpt = teacher / "ema_16477.pt" if teacher.is_dir() else teacher
    ancestry_path = ckpt.with_name("likelihood-ancestry.json")
    vocab_path = ckpt.with_name("adducts.txt")
    synth_path = ckpt.with_name(SYNTH_RELEASE)
    if (lineage["format"] != "c3-writer-v4-24k-release-v1"
            or names["checkpoint"] != receipt.file_digest(writer_run / "best.pt")
            or names["shared_synth_release"] != receipt.file_digest(synth_path)):
        raise ValueError("wide C3 decoder requires the signed v4 writer and its shared synthesis release")
    synth = json.loads(synth_path.read_text())
    witness = synth["inputs"]
    if (synth["format"] != RELEASE or synth["config"]["cohort_sha256"] != lineage["config"]["cohort_sha256"]
            or names["shared_synth_manifest"] != witness["synth_manifest"]
            or any(names[role] != witness[role] for role in ("fit_guard", "analog_guard", "synth_build"))
            or witness["synth_teacher_checkpoint"] != receipt.file_digest(ckpt)
            or witness["synth_teacher_ancestry"] != receipt.file_digest(ancestry_path)):
        raise ValueError("portable seed teacher is outside the writer's shared synthesis release")
    proof = json.loads(ancestry_path.read_text())
    if (proof["format"] != "omni-v4-mle-v1" or proof["checkpoint"] != witness["synth_teacher_checkpoint"]
            or proof["checkpoint_name"] != ckpt.name
            or not proof["stage_complete"] or proof["initializer"] is not None or proof["step"] != proof["schedule"]
            or proof["copy_closure"]["sha256"] != synth["config"]["teacher_copy_closure_sha256"]
            or any(proof["audit"]["overlap"].get(k) != 0 for k in TEACHER_ZERO)):
        raise ValueError("portable seed teacher lacks its guarded terminal receipt")
    return ckpt, ancestry_path, vocab_path, lineage


def seed_bank(seeds, formulas, ckpt, adduct_path, device, workers):
    """Port the offline stepped CE simulator to the shared live graph-record cache."""
    from casmi.aligned.analog_store import N_CARRIERS
    from casmi.aligned.synth import (
        AS_DOMAIN,
        AS_LIB,
        OK,
        TOP_ITEMS,
        TRUNCATED,
        Conditions,
        Gathered,
        adduct_lines,
        fit_shape,
    )
    from casmi.aligned.synth import precursor_mz as ion_precursor
    from casmi.chem import ELEMENT_MASSES
    from casmi.data.domains import DOMAIN_INDEX
    from casmi.e2s.kgroups import records
    from casmi.forward.train import TrainConfig, make_collator
    from casmi.molstore import MolStore, mol_cache
    from casmi.spectra import LIB_INDEX, MAX_CE_VALUES, AdductVocab
    from scripts.aligned.build_synth_v4_clean import (
        KineticPackedRecords,
        KineticSimShape,
        KineticSimulation,
        load_v4_teacher,
    )

    masses = formulas.astype(np.float64) @ np.asarray(ELEMENT_MASSES, np.float64)
    mz_out = np.zeros((len(seeds), N_CARRIERS, 96), np.float32)
    w_out = np.zeros_like(mz_out)
    model_scans = 0
    selected = np.empty(0, dtype=np.int64)
    if len(seeds):
        located = seeds.join(records(seeds["smiles"], workers), on="smiles", how="left",
                             validate="m:1", maintain_order="left")
        if located["idx"].null_count():
            raise ValueError("a seed lost its exact graph-record row")
        store = MolStore(mol_cache())
        rows = located["idx"].to_numpy().astype(np.int64)
        eligible = []
        for i, row in enumerate(rows):
            if int(store.status[row]) != 2:
                f, m = store.formula_table(int(row))
                if len(m) and np.array_equal(f[np.argmax(m)], formulas[i]):
                    eligible.append(i)
        selected = np.array(eligible, np.int64)

    if len(selected):
        vocab = AdductVocab(adduct_path.read_text().splitlines())
        wrapper, _, _, _ = load_v4_teacher(ckpt, vocab, device, with_isotopes=False)
        condition_adduct = np.tile(np.array([vocab.index["[M+H]+"], vocab.index["[M-H]-"]], dtype=np.int16),
                                    (len(selected), 1))
        condition_pmz = ion_precursor(adduct_lines(vocab), condition_adduct, masses[selected, None])
        ce = np.full((1, MAX_CE_VALUES), np.nan, dtype=np.float32)
        ce[0, :3] = 20., 40., 60.
        n_states = len(selected) * 2
        conditions = Conditions(
            vocab, condition_adduct.ravel(), condition_pmz.ravel(),
            Gathered(ce, np.zeros(n_states, dtype=np.int64)),
            np.broadcast_to(np.int8(LIB_INDEX[AS_LIB]), n_states),
            np.broadcast_to(np.int8(DOMAIN_INDEX[AS_DOMAIN]), n_states),
        )

        def source(units):
            records = [store.record(int(row)) for row in rows[selected[units]]]
            return [(r, TRUNCATED if r.status == 1 else OK) for r in records]

        cfg = TrainConfig(pair_budget=600_000, workers=0)
        spec_n = np.full(len(selected), 2, dtype=np.int64)
        base = fit_shape(source, spec_n, cfg, cfg.pair_budget)
        shape = KineticSimShape(base)
        data = KineticPackedRecords(source, np.arange(len(selected)) * 2, spec_n,
                                    make_collator(conditions, base, cfg), shape, chunk=256)
        sim = KineticSimulation(wrapper, shape, data, workers=0, top_items=TOP_ITEMS, k=96, use_graph=False)
        for owners, _, mz, logp, _ in sim:
            intensity = np.where(mz > 0, np.exp(np.clip(logp.astype(np.float64), -40., 0.)), 0.)
            intensity = (intensity / np.maximum(intensity.max(axis=1, keepdims=True), 1e-12)).astype(np.float32)
            index = selected[owners // 2]
            carrier = np.where(owners % 2, 3, 0)
            mz_out[index, carrier] = mz
            w_out[index, carrier] = intensity
            model_scans += len(owners)

    mz, w = mz_out.reshape(-1, 96), w_out.reshape(-1, 96)
    keep = (mz > 0) & (w > 0)
    order = np.argsort(np.where(keep, mz, np.inf), axis=1, kind="stable")
    sorted_mz, sorted_w = np.take_along_axis(mz, order, axis=1), np.take_along_axis(w, order, axis=1)
    live = np.take_along_axis(keep, order, axis=1)
    return {"cand_rows": np.arange(len(seeds), dtype=np.int64), "formulas": formulas, "masses": masses,
            "cc_off": np.r_[0, np.cumsum(live.sum(axis=1), dtype=np.int64)],
            "cc_mz": sorted_mz[live], "cc_w": sorted_w[live]}, model_scans


def literal_draws(qids, ids, scores, valid, vocab):
    """Collapse repeated spellings before reading exact keys."""
    memo, result = {}, []
    for query, tokens, logits, done in zip(qids, ids, scores, valid, strict=True):
        for tok, value in zip(tokens[done], logits[done], strict=True):
            token_bytes = tok.tobytes()
            if token_bytes not in memo:
                memo[token_bytes] = vocab.decode(tok)
            if draw := memo[token_bytes]:
                result.append((int(query), draw, float(value)))
    schema = {"qid": pl.UInt32, "smiles": pl.String, "writer": pl.Float64}
    return (pl.DataFrame(result, schema=schema, orient="row").group_by("qid", "smiles")
            .agg(pl.col("writer").max(), draw_count=pl.len())
            .sort("qid", "writer", "smiles", descending=[False, True, False]))


def novel_k16(raw: pl.DataFrame, plan: pl.DataFrame, parent: pl.DataFrame, workers: int) -> pl.DataFrame:
    """Prove the top 16 exact-formula novel keys against every incumbent drawing."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    from casmi.chem import keys_sharing, metric_keys

    if not raw.height:
        return pl.DataFrame(schema=FEATURES)
    RDLogger.DisableLog("rdApp.*")
    if "mkey" in parent.columns:
        has_key = pl.col("mkey").cast(pl.String).str.contains(r"^[A-Z]{14}$").fill_null(False)
        known = parent.filter(has_key).select("qid", key=pl.col("mkey").cast(pl.String)).unique()
        unknown = parent.filter(~has_key).select("qid", "smiles").unique()
    else:
        known = pl.DataFrame(schema={"qid": pl.UInt32, "key": pl.String})
        unknown = parent.select("qid", "smiles").unique()

    pending = (raw.join(plan.select("qid", "formula").rename({"formula": "blind_formula"}),
                        on="qid", validate="m:1", maintain_order="left").with_row_index("draw_row"))
    result = pending.head(0).with_columns(key=pl.lit(None, pl.String), formula=pl.lit(None, pl.String))
    formulas = {}
    while pending.height:
        chunk = pending.group_by("qid", maintain_order=True).head(24)
        for s in chunk["smiles"].unique():
            if s not in formulas:
                mol = Chem.MolFromSmiles(s)
                formulas[s] = CalcMolFormula(mol) if mol is not None else None
        tested = (chunk.with_columns(formula=pl.col("smiles").replace_strict(formulas, return_dtype=pl.String))
                  .filter(pl.col("formula") == pl.col("blind_formula")))
        if tested.height:
            keys = metric_keys(tested["smiles"], workers).astype(str)
            tested = tested.with_columns(key=pl.Series(keys)).filter(pl.col("key") != "")
            subset = unknown.join(tested.select("qid").unique(), on="qid", how="semi")
            if subset.height and tested.height:
                resolved = keys_sharing(subset["smiles"], tested["smiles"], workers,
                                        groups=subset["qid"], target_groups=tested["qid"]).astype(str)
                known = pl.concat([known, subset.select("qid", key=pl.Series(resolved)).filter(pl.col("key") != "")]).unique()
            result = (pl.concat([result, tested.select(result.columns)])
                      .join(known, on=["qid", "key"], how="anti", maintain_order="left")
                      .sort("qid", "writer", "draw_row", descending=[False, True, False])
                      .unique(["qid", "key"], keep="first", maintain_order=True)
                      .group_by("qid", maintain_order=True).head(K))
        filled = result.group_by("qid").len().filter(pl.col("len") >= K).select("qid")
        pending = (pending.join(chunk.select("draw_row"), on="draw_row", how="anti", maintain_order="left")
                   .join(filled, on="qid", how="anti", maintain_order="left"))
    if not result.height:
        return pl.DataFrame(schema=FEATURES)

    resolved = keys_sharing(raw["smiles"], result["smiles"], workers, groups=raw["qid"], target_groups=result["qid"])
    counts = (raw.with_columns(key=pl.Series(resolved.astype(str))).filter(pl.col("key") != "")
              .join(result.select("qid", "key"), on=["qid", "key"], how="semi")
              .group_by("qid", "key").agg(pl.col("draw_count").sum()))
    return (result.drop("draw_count").join(counts, on=["qid", "key"], validate="1:1", maintain_order="left")
            .join(plan.select("qid", "p_absent"), on="qid", validate="m:1", maintain_order="left")
            .with_columns(writer_rank=pl.col("key").cum_count().over("qid"))
            .select(FEATURES.keys()).cast(FEATURES))


def reduce_draws(tape: Path, plan: pl.DataFrame, parent: pl.DataFrame, bank: Path, workers: int) -> pl.DataFrame:
    """Resolve guarded K16 on the CPU after the decoder process has exited."""
    from casmi.denovo.tokens import Vocab

    if plan.is_empty():
        return pl.DataFrame(schema=FEATURES)
    vocab = Vocab(tuple(json.loads((bank / "vocab.json").read_text())["tokens"]))
    with np.load(tape, allow_pickle=False) as raw:
        qids, ids, scores, done = (raw[key] for key in ("qids", "ids", "scores", "done"))
        if (not np.array_equal(qids, plan["qid"].to_numpy()) or scores.shape != done.shape
                or ids.shape[:2] != (plan.height, WAVE_WIDTH * len(WAVES)) or scores.shape != ids.shape[:2]):
            raise ValueError("widened C3 tape does not cover the signed prediction plan")
        qid = pl.col("qid").cast(plan.schema["qid"])
        incumbent = parent.with_columns(qid).join(plan.select("qid"), on="qid", how="semi")
        rows = literal_draws(qids, ids, scores, done & np.isfinite(scores), vocab)
        return novel_k16(rows, plan, incumbent, workers)


def infer(test: Path, route: Path, formulas: Path, seed_candidates: Path, ranked: Path, run: Path, bank: Path,
          teacher: Path, out: Path, workers: int, force_fp16: bool = False, allocator_gib: float = 13.5) -> None:
    import torch

    import casmi.device as precision
    from casmi.aligned.score import Candidates, _cuda, write_candidates
    from casmi.cuda_graph import use_expandable_segments
    from casmi.inverse.annotate import formula_counts
    from casmi.spectra import SpectrumStore
    from scripts.aligned.c3_portfolio_decode import _cast_decoder_bf16
    from scripts.aligned.w1_c3_rescue import _decode_slices

    if force_fp16:
        # Reproduce the writer decoder's T4 precision on the local qualification card.
        precision.amp_dtype = lambda _device: torch.float16
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
    if not torch.cuda.is_available():
        raise RuntimeError("the widened C3 writer requires CUDA")
    started = time.monotonic()
    out.mkdir(parents=True, exist_ok=False)
    ckpt, ancestry, adducts, lineage = validate_teacher(teacher, run)
    with usage.Scope() as scope, torch.inference_mode(), TemporaryDirectory(prefix="c3-seeds-", dir=out) as scratch:
        q, f, _ = inputs(test, route, formulas, ranked)
        plan, unique, per_query = seed_plan(q, f, seed_candidates)
        stats = {"queries": q.height, "with_formula": plan.height, "waves": list(WAVES),
                 "draws_per_query": len(WAVES) * WAVE_WIDTH, "temperature": 1., "pmi_guidance": 0.,
                 "context": "guarded_live_library_and_signed_v4_mle_seed_bank", "seed_drawings": unique.height,
                 "simulated_seed_acquisitions": 0, "draws": 0, "completed_draws": 0}
        if plan.height:
            use_expandable_segments()
            torch.set_float32_matmul_precision("high")
            actual = torch.cuda.get_device_properties(0).total_memory
            torch.cuda.set_per_process_memory_fraction(min(1., allocator_gib * 2**30 / actual))
            analog = AnalogBank(bank, lineage["config"]["cohort_sha256"])
            vocab = analog.vocab
            spectra = SpectrumStore(test / "spectra_store")
            acquired, own = acquired_bags(spectra, plan["spectra"].to_list(), vocab)
            if any(not len(scans) for scans in own):
                raise ValueError("widened C3 prompt has no readable native scan")
            ids, sims = analog.retrieve(acquired, own, spectra.adducts.names, threads=workers)

            # A synthetic slot carries the exact seed drawing's own token and
            # geometry even when another query chose a different alias.
            tokens = Path(scratch) / "tokens"
            write_candidates(tokens, unique.select(pl.col("seed").cast(pl.String).alias("ik14"), "smiles", "formula"),
                             vocab.tokens, 0, workers, formulas=True)
            candidates = Candidates(tokens)
            if candidates.ik14.to_list() != [str(i) for i in range(len(unique))]:
                raise ValueError("writer seed token row order changed")
            bank_started = time.monotonic()
            with torch.no_grad():
                peaks, simulated = seed_bank(unique, candidates.formula, ckpt, adducts, torch.device("cuda"), workers)
            stats.update(simulated_seed_acquisitions=simulated, simulation_s=time.monotonic() - bank_started,
                         analog_covered=int((ids >= 0).any(axis=1).sum()))
            gc.collect()
            torch.cuda.empty_cache()

            model, state, device = _cuda(run)
            if (state["holdout"] != lineage["config"]["cohort_sha256"] or state["step"] != lineage["config"]["selected_step"]
                    or not model.config.context_v2 or model.config.context != 4 or not model.config.lossless
                    or tuple(state["vocab"]) != vocab.tokens):
                raise ValueError("writer is outside the released guarded v4 context model")
            dtype = precision.inference_autocast_dtype(device, fp32=False)
            _cast_decoder_bf16(model, dtype)
            qids = plan["qid"].to_numpy()
            counts = formula_counts(plan["formula"].to_list())
            # _decode_slices needs query peak arrays and the independently signed
            # donor SRAM tables, not a separate copy of the offline writer pack.
            context = SimpleNamespace(vocab=vocab, **{k: getattr(acquired, k) for k in (
                "peak_off", "p_mz", "p_w", "s_adduct", "s_ce", "s_pmz", "adduct_deltas")}, **vars(analog.pack))
            draw_ids, scores, done, times = _decode_slices(
                model, vocab, context, qids, own, analog.context(spectra), list(zip(ids, sims, strict=True)),
                [counts] * len(WAVES), list(WAVES), [per_query] * len(WAVES), peaks, candidates,
                WAVE_WIDTH, BATCH, "widened_live_c3",
            )
            if draw_ids.shape[:2] != (plan.height, WAVE_WIDTH * len(WAVES)) or scores.shape != done.shape or scores.shape != draw_ids.shape[:2]:
                raise ValueError("writer output differs from the declared eight-wave trajectory budget")
            np.savez(out / "draws.npz", qids=qids, ids=draw_ids, scores=scores, done=done)
            del model, state, peaks
            torch.cuda.empty_cache()
            stats.update(draws=done.size, completed_draws=int((done & np.isfinite(scores)).sum()), decode=times,
                         allocator_peak_gib=torch.cuda.max_memory_reserved() / 2**30, dtype=str(dtype))
        plan.write_parquet(out / "requests.parquet")

    paths = {"route": route, "formulas": formulas, "seed_candidates": seed_candidates, "ranked": ranked,
             "checkpoint": run / "best.pt", "writer_release": run.parent / "lineage.json", "bank": bank / META,
             "teacher": ckpt, "teacher_ancestry": ancestry, "teacher_adducts": adducts,
             "teacher_synthesis_release": ckpt.with_name(SYNTH_RELEASE),
             "queries": test / "queries.parquet", "code": Path(__file__)}
    paths.update({f"store/{p.name}": p for p in (test / "spectra_store").iterdir() if p.is_file()})
    proof = receipt.receipt(paths, stats | {"wall_s": time.monotonic() - started, "usage": scope.report()})
    proof["outputs"] = {p.name: receipt.file_digest(p) for p in sorted(out.iterdir()) if p.is_file()}
    receipt.write(out / "writer-inference.json", proof)
    print(json.dumps(proof["config"], indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("test", "route", "formulas", "seed-candidates", "ranked", "run", "bank", "teacher", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--force-fp16", action="store_true")
    parser.add_argument("--allocator-gib", type=float, default=13.5)
    infer(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
