"""Decode the same guarded writer under two formula policies at equal attempt budget."""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import batched, pairwise
from multiprocessing import get_context
from pathlib import Path
from time import monotonic
from typing import NamedTuple

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.aligned.feedback_contract import read_json, require_digest, verify_writer_release
from casmi.compile_cache import grant
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.editsearch.c3_feedback_context import FIELDS
from scripts.editsearch.c3_feedback_loop import ATTEMPTS, _drawing_attempts, _init_decoder, _key_drawings
from scripts.editsearch.c3_neural_portfolio import (
    BUDGET,
    C3,
    DIRECT,
    FORMULA_CAP,
    WRITER_CAP,
    _late,
    open_stage,
)

FORMAT = "c3-neural-formula-writer-v1"
BASE = Path("tmp/c3_iterate_20261124/measured-context")
PARENTS = Path("tmp/c3_mixed_parent_20261125/held-catalogue-order-closed")
WIDTH = BUDGET // FORMULA_CAP
MENUS = ("precursor", "fitted")
ID = ("qid", "formula")
BLOCK_ROUNDS = 40
Q_BATCH = 64
KERNEL = "grouped-masked-resident-bf16-v1"
DRAW_FIELDS = ("ids", "score_cond", "done")
SNAPSHOT = Path(__file__).resolve().parents[2] / "WORKTREE.json"


class Wave(NamedTuple):
    prompts: tuple[int, ...]
    offsets: tuple[int, ...]
    repeats: int


def decode_blocks(requests: pl.DataFrame, q_batch: int) -> list[list[Wave]]:
    """Split the original waves at RNG boundaries without renumbering prompt rows."""
    if q_batch < 2:
        raise ValueError("the shared decode needs at least two prompt rows per device batch")
    if requests["offset"].to_list() != (requests["quanta"].cum_sum() - requests["quanta"]).to_list():
        raise ValueError("prompt requests must occupy contiguous quanta")
    blocks, block, rounds = [], [], 0
    for part in requests.with_row_index("prompt").partition_by("quanta", maintain_order=True):
        repeats = int(part["quanta"][0])
        if not 1 <= repeats <= FORMULA_CAP:
            raise ValueError("invalid decode repetition count")
        for wave in batched(part.select("prompt", "offset").iter_rows(), q_batch):
            indices, offsets = zip(*wave, strict=True)
            if rounds + repeats > BLOCK_ROUNDS:
                blocks.append(block)
                block, rounds = [], 0
            block.append(Wave(indices, offsets, repeats))
            rounds += repeats
    if block:
        blocks.append(block)
    spans = [_span(b) for b in blocks]
    if spans and (spans[0][0] != 0 or spans[-1][1] != requests["quanta"].sum()
                  or any(end != following for (_, end), (following, _) in pairwise(spans))):
        raise ValueError("decode blocks must occupy the original contiguous order")
    return blocks


def _span(block: list[Wave]) -> tuple[int, int]:
    stop = block[0].offsets[0]
    for wave in block:
        if wave.offsets != tuple(range(stop, stop + len(wave.offsets) * wave.repeats, wave.repeats)):
            raise ValueError("wave quanta are reordered or overlap")
        stop += len(wave.offsets) * wave.repeats
    return block[0].offsets[0], stop


def _checkpoint_path(parts: Path, block: int) -> Path:
    return parts / f"block-{block:04d}"


def _block_binding(meta: dict, number: int, block: list[Wave]) -> dict:
    return {"run": meta, "block": number, "span": list(_span(block))}


def _read_block(path: Path, binding: dict, length: int) -> tuple[np.ndarray, ...]:
    seal = read_json(path / "block.json")
    if seal["config"] != binding:
        raise ValueError(f"decode checkpoint belongs to a different schedule: {path}")
    start, stop = binding["span"]
    shape = (stop - start, WIDTH)
    require_digest(path / "draws.npz", seal["outputs"]["draws.npz"])
    with np.load(path / "draws.npz", allow_pickle=False) as payload:
        draws = tuple(payload[field] for field in DRAW_FIELDS)
    expected = ((shape + (length,), np.uint8), (shape, np.float32), (shape, np.bool_))
    if any(array.shape != dims or array.dtype != dtype for array, (dims, dtype) in zip(draws, expected, strict=True)):
        raise ValueError(f"invalid checkpoint arrays: {path}")
    return draws


def shared_requests(plan: pl.DataFrame) -> pl.DataFrame:
    counts = (plan.group_by(*ID).agg(**{
        arm: pl.col("quanta").filter(pl.col("menu") == arm).first().fill_null(0) for arm in MENUS
    }).with_columns(quanta=pl.max_horizontal(*MENUS))
              .sort("quanta", *ID, descending=[True, False, False]))
    return counts.with_columns(offset=pl.col("quanta").cum_sum() - pl.col("quanta"))


def reannotate(context: dict, source_rows: np.ndarray, formulas: list[str], deltas: np.ndarray) -> dict:
    from casmi.aligned.wdata import annotate
    from casmi.inverse.annotate import formula_counts

    dependent = ("p_n", "p_alt", "p_err", "p_kind")
    out = {name: array[source_rows] for name, array in context.items() if name not in (*dependent, "formula")}
    out.update({name: np.zeros((len(formulas), *context[name].shape[1:]), context[name].dtype)
                for name in dependent})
    out["formula"] = formula_counts(formulas)

    def work(i):
        annotate(out, i, out["formula"][i], deltas, isotopes=True)

    if len(formulas):
        work(0)  # Load the compiled annotation kernel before starting concurrent calls.
        with ThreadPoolExecutor(max_workers=min(grant(), 4)) as pool:
            for _ in pool.map(work, range(1, len(formulas))):
                pass
    return out


def stage(data: Path, portfolio: Path, out: Path) -> None:
    from casmi.aligned.pack import adduct_deltas
    from casmi.aligned.writer import WriterConfig, evidence_fields
    from casmi.spectra import SpectrumStore
    from scripts.editsearch.c3_mixed_held import open_context

    meta, tables = open_stage(portfolio, ("queries", "decode"))
    base, measured = data / BASE, data / PARENTS
    base_seal, parent_seal = base / "context.json", measured / "meta.json"
    source = read_json(base_seal)
    inputs = source["inputs"]
    parents = read_json(parent_seal)
    if (inputs["c3"] != meta["inputs"]["c3"] or inputs["queries"] != meta["inputs"]["queries"]
            or parents["inputs"]["c3"] != meta["inputs"]["c3"]
            or "v3_proof" not in parents["config"]["copy_closure"]):
        raise ValueError("writer peaks or copy-closed measured donors bind another clean-z roster")
    with usage.Scope() as scope:
        context = open_context(measured, base, "measured")
        queries = tables["queries"]
        if not np.array_equal(context["qids"], queries["qid"].to_numpy()) or context["source"].any():
            raise ValueError("writer prompts must read the signed measured acquisitions")
        for scans, held in zip(context["spectra"], queries["spectra"], strict=True):
            if [int(s) for s in scans if s >= 0] != [s for s in held[:9] if s in scans]:
                raise ValueError("writer input changed the registered physical scan order")
        active = queries.filter(pl.Series((context["spectra"] >= 0).any(-1))).select("qid")
        requests = shared_requests(tables["decode"].join(active, on="qid", how="semi"))
        pos = np.searchsorted(context["qids"], requests["qid"].to_numpy())
        cfg = source["config"]["config"]
        vocab = source["config"]["vocab"]
        config = WriterConfig(**cfg)
        if not config.lossless:
            raise ValueError("writer formula annotation needs the lossless pack")
        spectra_path = data / "corpus/spectra_store"
        adducts = require_digest(spectra_path / "adducts.txt", source["config"]["query_store"]["adducts.txt"])
        deltas = adduct_deltas(SpectrumStore(spectra_path).adducts)
        fields = (*evidence_fields(config), *FIELDS)
        prompt = reannotate({name: context[name] for name in fields}, pos, requests["formula"].to_list(), deltas)
        by_budget = dict(requests.group_by("quanta").len().iter_rows())
        census = {"prompts": len(requests), "quanta": requests["quanta"].sum(), "by_budget": by_budget,
                  "readable_queries": len(active), "shared_quanta": requests.select(pl.min_horizontal(*MENUS).sum()).item()}
    out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(out) as dest:
        np.savez(dest / "prompts.npz", **prompt)
        requests.write_parquet(dest / "requests.parquet")
        signed = receipt.receipt({"portfolio": portfolio / "portfolio.json", "context": base_seal,
                                  "parents": parent_seal, "adducts": adducts, "code": Path(__file__)},
                                 {"format": FORMAT, "context_config": cfg, "vocab": vocab, "width": WIDTH,
                                  "census": census, "c3": meta["inputs"]["c3"], "scope": scope.report()})
        signed["outputs"] = {p.name: receipt.file_digest(p) for p in sorted(dest.iterdir())}
        receipt.write(dest / "prompts.json", signed)
    print(census, flush=True)


def _signed(root: Path, receipt_name: str) -> dict:
    signed = read_json(root / receipt_name)
    if signed["config"]["format"] != FORMAT or signed["config"]["width"] != WIDTH:
        raise ValueError("unrecognized writer portfolio geometry")
    for name, digest in signed["outputs"].items():
        require_digest(root / name, digest)
    return signed


def cache_decoder_weights(model):
    """Reuse the native autocast weight values over every autoregressive token."""
    import torch

    from casmi.device import inference_autocast_dtype

    dtype = inference_autocast_dtype(next(model.parameters()).device, fp32=False)
    # Keep the tied token embedding in its original residual-stream precision.
    for stack in (model.remaining, model.decoder, model.ctx_attn, model.output):
        for layer in stack.modules():
            if isinstance(layer, torch.nn.Linear):
                for field in ("weight", "bias"):
                    param = getattr(layer, field)
                    if param is not None:
                        setattr(layer, field, torch.nn.Parameter(param.detach().to(dtype), requires_grad=False))
    return model


class DecodeSampler:
    """Keep one graph and the signed prompt tensors resident for the whole lease."""

    def __init__(self, model, vocab, prompts: dict, q_batch: int):
        import torch

        from casmi.aligned.preference import QueryEncoder
        from casmi.device import inference_autocast_dtype

        self.model, self.vocab = model, vocab
        self.q_batch = q_batch
        self.length = model.config.max_len
        self.device = next(model.parameters()).device
        self.amp = inference_autocast_dtype(self.device, fp32=False)
        self.encode = QueryEncoder(model)
        self.evidence = {name: torch.as_tensor(prompts[name], device=self.device)
                         for name in (*self.encode.fields, *FIELDS)}
        self.formula = torch.as_tensor(prompts["formula"], device=self.device)
        self.workspace = None

    def bind(self, indices: tuple[int, ...]):
        import torch

        from casmi.denovo.fast_decode import GuidedDecodeWorkspace
        from casmi.device import cuda_autocast

        padded = list(indices) + [indices[-1]] * (self.q_batch - len(indices))
        idx = torch.as_tensor(padded, device=self.device)
        counts = self.formula.index_select(0, idx)
        evidence = {field: array.index_select(0, idx) for field, array in self.evidence.items()}
        with cuda_autocast(self.device, self.amp):
            mem, mask, cmem, cmask = self.encode(counts, evidence)
        if self.workspace is None:
            self.workspace = GuidedDecodeWorkspace(
                self.model, self.vocab, mem, mask, None, None, self.model.token_atoms,
                width=WIDTH, length=self.length, graph_chunk=23, ctx_mem=cmem,
                ctx_mask=cmask, use_prior=False, compact_cross=True, grouped_cross=True,
            )
        else:
            self.workspace.update_memory(mem, mask, ctx_mem=cmem, ctx_mask=cmask)
        return self.model.heavy(counts)

    def draw(self, wave: Wave):
        heavy = self.bind(wave.prompts)
        self.workspace.rng.manual_seed(wave.prompts[0])
        ids, logp, _, done = self.workspace.sample_rounds(heavy, wave.repeats)
        return ids.numpy(), logp.numpy(), done.numpy()

    def close(self):
        if self.workspace is not None:
            self.workspace.close()
            self.workspace = None


def sample(sampler: DecodeSampler, blocks):
    for number, block in blocks:
        start, stop = _span(block)
        ids = np.empty((stop - start, WIDTH, sampler.length), dtype=np.uint8)
        scores = np.empty((stop - start, WIDTH), dtype=np.float32)
        done = np.empty((stop - start, WIDTH), dtype=bool)
        for wave in block:
            sequences, logp, completed = sampler.draw(wave)
            for j, offset in enumerate(wave.offsets):
                sl = slice(offset - start, offset - start + wave.repeats)
                ids[sl] = sequences[j].reshape(wave.repeats, WIDTH, sampler.length)
                scores[sl] = logp[j].reshape(wave.repeats, WIDTH)
                done[sl] = completed[j].reshape(wave.repeats, WIDTH)
        yield number, (ids, scores, done)


def decode_inputs(data: Path, prompts: Path, release: Path, synth_admission: Path | None = None,
                  context_projection: Path | None = None):
    import torch

    from casmi.aligned.writer import Writer, config_of
    from casmi.cuda_graph import use_expandable_segments
    from casmi.denovo.tokens import Vocab

    if not os.environ.get("MLQ_JOB_ID") or not torch.cuda.is_available():
        raise RuntimeError("decode requires CUDA in a scheduled project lease")
    meta = _signed(prompts, "prompts.json")
    if synth_admission is None:
        fit = verify_writer_release(release)
    else:
        from casmi.aligned.writer_synth import open_admitted_writer

        fit = open_admitted_writer(release, synth_admission)
    parents = require_digest(data / PARENTS / "meta.json", meta["inputs"]["parents"])
    copy = read_json(parents)["config"]["copy_closure"]
    guard = read_json(fit["fit_guard"])["inputs"].get("v3_copy_closure")
    carrier = read_json(fit["analog_guard"])
    if (meta["config"]["c3"] != receipt.file_digest(fit["c3"]) or copy != guard
            or carrier["v3_copy_closure_sha256"] != copy["v3_proof"]["sha256"]
            or any(carrier["audit"].get(field) != 0
                   for field in ("v3_copy_closed_scans_in_cc", "v3_copy_closed_owners_in_clean_lib"))):
        raise ValueError("writer release and measured prompts must use the same full physical copy closure")
    saved = torch.load(fit["checkpoint"], map_location="cpu", mmap=True, weights_only=False)
    cfg = config_of(saved["config"])
    if synth_admission is not None:
        registered = fit["manifest"]["config"]
        if (cfg.sources != registered["sources"] or saved["step"] != registered["selected_step"]
                or cfg.context_v2 != registered.get("context_v2", False)):
            raise ValueError("Loaded synthetic writer differs from its selected checkpoint receipt")
    old = meta["config"]["context_config"]
    shape = ("lossless", "spectra", "peaks", "energies", "alts", "max_len")
    if (cfg.context != 4 or cfg.sources not in (1, 2)
            or any(getattr(cfg, name) != old[name] for name in shape)
            or list(saved["vocab"]) != meta["config"]["vocab"]
            or saved["holdout"] != fit["manifest"]["config"]["cohort_sha256"]):
        raise ValueError("writer checkpoint cannot use the signed measured prompt")
    use_expandable_segments()
    torch.set_float32_matmul_precision("high")
    vocab = Vocab(tuple(saved["vocab"]))
    model = Writer(cfg, vocab).eval()
    model.load_state_dict(saved["model"])
    model = model.cuda()
    del saved
    requests = pl.read_parquet(prompts / "requests.parquet")
    with np.load(prompts / "prompts.npz", allow_pickle=False) as source:
        prompt = dict(source)
    if cfg.context_v2 != (context_projection is not None) or (cfg.context_v2 and synth_admission is None):
        raise ValueError("Context v2 requires a projection bound to the admitted writer")
    if context_projection is not None:
        from scripts.editsearch.c3_neural_context_v2 import project

        project(prompt, prompts, release, synth_admission, context_projection)
    return model, vocab, requests, prompt


def decode(data: Path, prompts: Path, release: Path, out: Path, profile: Path,
           synth_admission: Path | None = None, context_projection: Path | None = None) -> None:
    import torch

    started = monotonic()
    qualification = read_json(profile)
    bindings = {"prompts": prompts / "prompts.json", "release": release, "snapshot": SNAPSHOT}
    if synth_admission is not None:
        bindings["synth_admission"] = synth_admission
    if context_projection is not None:
        bindings["context_projection"] = context_projection
    if qualification["inputs"].keys() != bindings.keys():
        raise ValueError("Writer qualification used different ancestry admission")
    for field, path in bindings.items():
        require_digest(path, qualification["inputs"][field])
    measured = qualification["config"]
    if (not measured["pass"] or measured["width"] != WIDTH or measured["q_batch"] != Q_BATCH
            or measured["kernel"] != KERNEL):
        raise ValueError("the signed decoder geometry missed its performance or correctness gate")
    q_batch = measured["q_batch"]
    model, vocab, requests, prompt = decode_inputs(data, prompts, release, synth_admission, context_projection)
    cache_decoder_weights(model)
    blocks = decode_blocks(requests, q_batch)
    out.mkdir(parents=True, exist_ok=True)
    run = receipt.receipt(bindings | {"code": Path(__file__), "profile": profile},
                          {"format": FORMAT, "width": WIDTH, "vocab": vocab.tokens, "q_batch": q_batch,
                           "length": model.config.max_len, "device": torch.cuda.get_device_name(), "kernel": measured["kernel"],
                           "blocks": len(blocks)})
    # Each run uses the same frozen source snapshot. The explicit input fields
    # and runtime versions are stable across cold and warm compiler caches.
    run.pop("source")
    receipt.require(out / "run.json", run)
    todo = []
    for i in range(len(blocks)):
        path = _checkpoint_path(out, i)
        if path.exists():
            _read_block(path, _block_binding(run, i, blocks[i]), model.config.max_len)
        else:
            todo.append((i, blocks[i]))
    with torch.inference_mode():
        sampler = DecodeSampler(model, vocab, prompt, q_batch)
        try:
            for i, draws in sample(sampler, todo):
                with _sealed_directory(_checkpoint_path(out, i)) as dest:
                    payload = dest / "draws.npz"
                    np.savez(payload, **dict(zip(DRAW_FIELDS, draws, strict=True)))
                    receipt.write(dest / "block.json", {"config": _block_binding(run, i, blocks[i]),
                                                       "outputs": {payload.name: receipt.file_digest(payload)}})
                print(f"sealed block {i + 1}/{len(blocks)} quanta={_span(blocks[i])}", flush=True)
        finally:
            sampler.close()
    receipt.write(out / "done.json", {"blocks": len(blocks), "wall": monotonic() - started,
                                      "peak_vram": torch.cuda.max_memory_allocated()})


def assemble(prompts: Path, release: Path, parts: Path, out: Path) -> None:
    meta = _signed(prompts, "prompts.json")
    run = read_json(parts / "run.json")
    for field, path in (("prompts", prompts / "prompts.json"), ("release", release),
                        ("code", Path(__file__)), ("snapshot", SNAPSHOT)):
        require_digest(path, run["inputs"][field])
    cfg = run["config"]
    if (cfg["format"] != FORMAT or cfg["width"] != WIDTH or cfg["vocab"] != meta["config"]["vocab"]
            or cfg["length"] != meta["config"]["context_config"]["max_len"]):
        raise ValueError("decode runtime has a different signed prompt geometry")
    requests = pl.read_parquet(prompts / "requests.parquet")
    blocks = decode_blocks(requests, cfg["q_batch"])
    if len(blocks) != cfg["blocks"]:
        raise ValueError("decode checkpoints do not cover the requested tape")
    n = requests["quanta"].sum()
    shape = (n, WIDTH)
    arrays = (np.empty((*shape, cfg["length"]), dtype=np.uint8),
              np.empty(shape, dtype=np.float32), np.empty(shape, dtype=bool))
    for i, block in enumerate(blocks):
        binding = _block_binding(run, i, block)
        start, stop = binding["span"]
        for full, chunk in zip(arrays, _read_block(_checkpoint_path(parts, i), binding, cfg["length"]), strict=True):
            full[start:stop] = chunk
    out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(out) as dest:
        payload = dest / "draws.npz"
        np.savez(payload, **dict(zip(DRAW_FIELDS, arrays, strict=True)))
        peak = read_json(parts / "done.json")["peak_vram"]
        seal = receipt.receipt({"prompts": prompts / "prompts.json", "release": release,
                                "code": Path(__file__), "decode": parts / "run.json",
                                "blocks": [_checkpoint_path(parts, i) / "block.json" for i in range(len(blocks))]},
                               cfg | {"attempts": n * WIDTH, "peak_vram": peak})
        seal["outputs"] = {payload.name: receipt.file_digest(payload)}
        receipt.write(dest / "draws.json", seal)


def writer_candidates(attempts: pl.DataFrame, base: pl.DataFrame) -> pl.DataFrame:
    """Reserve slots by marginal sample frequency and preserve all direct rows."""
    existing = base.select("qid", "mkey").unique()
    unique = (attempts.drop_nulls("mkey")
              .join(existing, on=["qid", "mkey"], how="anti")
              .with_columns(draws=pl.len().over("qid", "lane", "mkey"))
              .sort("qid", "lane", "draws", "mkey", "smiles", descending=[False, False, True, False, False])
              .unique(["qid", "lane", "mkey"], keep="first", maintain_order=True)
              .group_by("qid", "lane", maintain_order=True).head(WRITER_CAP))
    return unique.select("qid", "mkey", "formula", "smiles", "ik14", "draws",
                         arm=pl.col("lane") + "_writer", source=pl.lit("writer"))


def ledger(portfolio: Path, prompts: Path, tape: Path, out: Path, reuse_drawing_keys: Path | None = None) -> None:
    p = _signed(prompts, "prompts.json")
    d = _signed(tape, "draws.json")
    if (p["inputs"]["portfolio"] != receipt.file_digest(portfolio / "portfolio.json")
            or d["inputs"]["prompts"] != receipt.file_digest(prompts / "prompts.json")
            or p["config"]["vocab"] != d["config"]["vocab"]):
        raise ValueError("draws have a different signed formula slate, prompt or vocabulary")
    bindings = {"portfolio": portfolio / "portfolio.json", "prompts": prompts / "prompts.json", "draws": tape / "draws.json"}
    inherited = pl.DataFrame(schema=ATTEMPTS)
    if reuse_drawing_keys is not None:
        old_path = reuse_drawing_keys / "ledger.json"
        old = read_json(old_path)
        if (old["config"]["format"] != FORMAT
                or any(old["inputs"][key] != receipt.file_digest(bindings[key]) for key in ("portfolio", "prompts"))):
            raise ValueError("Cached drawing identities come from another writer roster")
        old_attempts = require_digest(reuse_drawing_keys / "attempts.parquet", old["outputs"]["attempts.parquet"])
        inherited = pl.read_parquet(old_attempts, columns=["smiles", "mkey"])
        bindings["drawing_key_ledger"] = old_path
    with usage.Scope() as scope:
        _, tables = open_stage(portfolio, ("slates",))
        base = tables["slates"].filter(arm="fitted_msg")
        requests = pl.read_parquet(prompts / "requests.parquet")
        n = requests["quanta"].sum()
        with np.load(tape / "draws.npz", allow_pickle=False) as saved:
            ids, logp, done = (saved[field] for field in ("ids", "score_cond", "done"))
        if ids.shape[:2] != (n, WIDTH) or logp.shape != (n, WIDTH) or done.shape != (n, WIDTH):
            raise ValueError("raw tape differs from the signed shared attempt budget")
        tasks = (
            (qid, "shared", formula, ids[a:a + q].reshape(q * WIDTH, -1),
             logp[a:a + q].ravel(), done[a:a + q].ravel())
            for qid, formula, q, a in requests.select(*ID, "quanta", "offset").iter_rows()
        )
        tokens = tuple(d["config"]["vocab"])
        parse = partial(_drawing_attempts, keyed=False)
        if grant() == 1:
            _init_decoder(tokens)
            parsed = [row for block in map(parse, tasks) for row in block]
        else:
            with get_context("forkserver").Pool(min(grant(), 4), _init_decoder, (tokens,)) as workers:
                parsed = [row for block in workers.imap(parse, tasks, chunksize=8) for row in block]
        staged = pl.DataFrame(parsed, schema=ATTEMPTS, orient="row")
        del parsed, done, logp, ids
        shared = _key_drawings(staged, inherited).with_columns(
            request=pl.Series(np.repeat(np.arange(len(requests)), requests["quanta"] * WIDTH)))
        # Keep the requested formula for failed attempts as well as chemically certified drawings.
        schedule = requests.with_row_index("request").with_columns(pl.col("request").cast(pl.Int64))
        shared = shared.join(schedule.select("request", *MENUS, formula_request="formula"),
                             on="request", validate="m:1", maintain_order="left")
        if shared.filter((pl.col("formula") != pl.col("formula_request")).fill_null(False)).height:
            raise ValueError("certified proposal conflicts with its exact formula hypothesis")
        attempts = pl.concat([shared.filter(pl.col("draw") < pl.col(arm) * WIDTH)
                             .with_columns(lane=pl.lit(arm)).drop(*MENUS) for arm in MENUS])
        observed = attempts.group_by("qid", "lane").len().sort("qid", "lane")
        scheduled = pl.concat([requests.filter(pl.col(arm) > 0).select("qid").unique()
                               .with_columns(lane=pl.lit(arm), len=pl.lit(BUDGET, pl.UInt32))
                               for arm in MENUS]).sort("qid", "lane")
        if not observed.equals(scheduled):
            raise ValueError("both formula policies must use every scheduled attempt")
        additions = writer_candidates(attempts, base)
        arms = []
        for menu in MENUS:
            arm = f"{menu}_writer"
            prefixed = base.with_columns(arm=pl.lit(arm))
            appended = additions.filter(arm=arm).drop("draws")
            arms.append(pl.concat([prefixed.drop("rank"), appended.select(prefixed.drop("rank").columns)])
                        .with_columns(rank=pl.col("mkey").cum_count().over("qid")))
        slate = pl.concat(arms).select(base.columns).sort("arm", "qid", "rank")

    out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(out) as dest:
        for name, table in (("attempts", attempts), ("slates", slate)):
            table.write_parquet(dest / f"{name}.parquet")
        meta = receipt.receipt(bindings,
                               {"format": FORMAT, "width": WIDTH, "attempts": len(attempts),
                                "issued": len(additions), "scope": scope.report()})
        meta["outputs"] = {path.name: receipt.file_digest(path) for path in sorted(dest.iterdir())}
        receipt.write(dest / "ledger.json", meta)


def read(data: Path, portfolio: Path, ledger: Path, out: Path) -> None:
    meta, tables = open_stage(portfolio, ("queries", "slates"))
    require_digest(data / C3 / "manifest.json", meta["inputs"]["c3"])
    sign = _signed(ledger, "ledger.json")
    if sign["inputs"]["portfolio"] != receipt.file_digest(portfolio / "portfolio.json"):
        raise ValueError("attempts belong to another label-free portfolio")
    direct_seal = require_digest(data / DIRECT / "nomination.json", meta["inputs"]["direct"])
    direct = require_digest(direct_seal.with_name("direct.parquet"), meta["inputs"]["direct_rows"])
    with usage.Scope() as scope:
        queries = tables["queries"]
        truth, labels = _late(data, queries)
        ident = ("qid", "mkey", "formula")
        join = ("qid", "truth_key", "truth_formula")
        admitted = pl.concat([tables["slates"].select(*ident), pl.read_parquet(direct, columns=list(ident))]).unique()
        outside = truth.join(admitted, left_on=list(join), right_on=list(ident), how="anti").select("qid")
        attempts = pl.scan_parquet(ledger / "attempts.parquet")
        hits = (attempts.join(truth.select(*join).lazy(), left_on=list(ident), right_on=list(join), how="semi")
                .select("qid", "lane", "mkey").unique().collect())
        issued = (pl.read_parquet(ledger / "slates.parquet").filter(source="writer")
                  .join(truth.select(*join), left_on=list(ident), right_on=list(join), how="semi")
                  .select("qid", "arm").with_columns(lane=pl.col("arm").str.strip_suffix("_writer")).drop("arm"))
        spent = (attempts.group_by("qid", "lane")
                 .agg(attempts=pl.len(), valid=pl.col("mkey").count(), unique=pl.col("mkey").drop_nulls().n_unique())
                 .collect())
        population = (queries.select("qid", "pool", "guard_formula")
                      .join(truth.select("qid", "truth_formula"), on="qid", validate="1:1")
                      .with_columns(precursor_right=(pl.col("guard_formula") == pl.col("truth_formula")).fill_null(False),
                                    outside_direct=pl.col("qid").is_in(outside["qid"].implode()))
                      .select("qid", "pool", "precursor_right", "outside_direct"))
        for arm in MENUS:
            control = spent.filter(lane=arm).drop("lane")
            flag = hits.filter(lane=arm).select("qid", raw=pl.lit(True))
            nominated = issued.filter(lane=arm).select("qid", issued=pl.lit(True))
            controls = control.join(flag, on="qid", how="left", validate="1:1").join(
                nominated, on="qid", how="left", validate="1:1")
            population = population.join(controls.rename({k: f"{arm}_{k}" for k in controls.columns if k != "qid"}),
                                         on="qid", how="left", validate="1:1")
        per = population.with_columns(pl.col(f"{a}_{k}").fill_null(default)
                                      for a in MENUS for k, default in (
                                          ("attempts", 0), ("valid", 0), ("unique", 0), ("raw", False), ("issued", False)
                                      )).with_columns(paired=(pl.col("precursor_attempts") == BUDGET) &
                                                             (pl.col("fitted_attempts") == BUDGET)).sort("qid")
        stats = []
        for scope_name, split in (("full", per), ("paired", per.filter("paired"))):
            f, b = (pl.col(f"{arm}_raw") for arm in ("fitted", "precursor"))
            stats.extend(split.group_by("pool").agg(
                queries=pl.len(), fitted_raw=f.sum(), precursor_raw=b.sum(),
                fitted_issued=pl.col("fitted_issued").sum(), precursor_issued=pl.col("precursor_issued").sum(),
                fitted_novel=(f & pl.col("outside_direct")).sum(),
                precursor_novel=(b & pl.col("outside_direct")).sum(),
                wrong_precursor_novel=(f & pl.col("outside_direct") & ~pl.col("precursor_right")).sum(),
                raw_gains=(f & ~b).sum(), raw_losses=(b & ~f).sum()
            ).with_columns(subset=pl.lit(scope_name)).to_dicts())

    out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(out) as dest:
        per.write_parquet(dest / "per-query.parquet")
        signed = receipt.receipt({"ledger": ledger / "ledger.json", "portfolio": portfolio / "portfolio.json",
                                  "labels": labels, "raw_direct": direct},
                                 {"format": FORMAT, "stats": stats, "scope": scope.report()})
        signed["outputs"] = {"per-query.parquet": receipt.file_digest(dest / "per-query.parquet")}
        receipt.write(dest / "read.json", signed)
    print(stats, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action, paths in (("stage", ("data", "portfolio")), ("decode", ("data", "prompts", "release")),
                          ("assemble", ("prompts", "release", "parts")), ("ledger", ("portfolio", "prompts", "tape")),
                          ("read", ("data", "portfolio", "ledger"))):
        child = sub.add_parser(action)
        for name in (*paths, "out"):
            child.add_argument(f"--{name}", type=Path, required=True)
        if action == "decode":
            child.add_argument("--profile", type=Path, required=True)
            child.add_argument("--synth-admission", type=Path)
            child.add_argument("--context-projection", type=Path)
        if action == "ledger":
            child.add_argument("--reuse-drawing-keys", type=Path)
    args = parser.parse_args()
    action = args.action
    del args.action
    {"stage": stage, "decode": decode, "assemble": assemble, "ledger": ledger, "read": read}[action](**vars(args))


if __name__ == "__main__":
    main()
