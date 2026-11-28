"""Fresh blind issuance and late exact-key scoring for the V4 Writer V5 refit."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.specworld.data import check_unsealed
from scripts.frag_physics.roster import Inputs

ROOT = Path("data/tmp/ranker_union_20261128")
ROLES = ROOT / "formula-picker-panels"
SCORE_SHA = "db0ca1451566ebff55b4de50a588442232125cb5dae781102bd206ea0b4b393e"
PANEL_SIZE = {"w1": 1713, "h1-k128": 154, "np500-k128": 500}
ROUTE_DRAWS = (320, 128, 64)
ROUTE_NAMES = tuple(f"formula-{i + 1}" for i in range(len(ROUTE_DRAWS)))
BUDGETS = (16, 48)
TOTAL_DRAWS = sum(ROUTE_DRAWS)
QUERY = ("panel", "qid", "bag_id")
KEY = ("qid", "metric_key")
FIT_FORMAT = "casmi-writer-v5-v4-fit-v1"
DECODE_FORMAT = "casmi-writer-v5-v4-blind-decode-v1"
ISSUE_FORMAT = "casmi-writer-v5-v4-blind-issue-v1"
ISSUE_BEFORE_QID_NORMALIZATION = {
    "bytes": 38346, "sha256": "d3d3ad1f0cbc0a54409c4889fb177b345f2883e778adce7044c59dd654499e00",
}
NP_V7 = Path("data/tmp/specworld_substructure_v7_20261127/eval/queries.parquet")
NP_V7_SHA = "2814ec5ae1026023beb0617b750f2dec888b6f648813c4521bbf9aa318344cb5"
W1_PREP_SHA = "b4fccbbd93b8b9f72ab9168f347c8eb484fb795e250b6826007cd4b7ac609a2d"
NOMINATION = {
    "w1": ("w1-archive-union", "03e451764f756e043a85c433b7479f75ab24712a43a0652a1933767a9b991a60"),
    "h1-k128": ("h1-nomination", "159fc700684622f70e300e6d3fb6d7f1ad55d154e3c3a7af451abd8f7bd78b0c"),
}
BASELINE_HITS = {"w1": 1236, "h1-k128": 147, "np500-k128": 496}
OFFER_SCHEMA = {
    "qid": pl.Int64, "metric_key": pl.String, "smiles": pl.String, "formula": pl.String,
    "gen_score": pl.Float32, "source_rank": pl.UInt16, "draw": pl.UInt16, "checked_draw_count": pl.UInt16,
}
QUERY_SCHEMA = {
    "qid": pl.Int64, "complete": pl.UInt16, "eligible": pl.UInt16, "chemistry_checked": pl.UInt16,
    "formula_valid_checked": pl.UInt16, "unique_valid_checked": pl.UInt16, "offered": pl.UInt16,
}


def _bound(inputs: Inputs, path: Path, proof: str | dict | None = None) -> Path:
    return inputs.bind(check_unsealed(path), proof)


def _open_json(inputs: Inputs, path: Path, proof: str | dict | None = None) -> dict:
    return json.loads(_bound(inputs, path, proof).read_text())


def _freeze(inputs: Inputs, out: Path, fmt: str, outputs: list[Path], **extra) -> dict:
    return {
        "format": fmt, "inputs": inputs.digests,
        "outputs": {str(path.relative_to(out)): receipt.file_digest(path) for path in outputs},
        "source": receipt.file_digest(Path(__file__)), **extra,
    }


def _open_fit(inputs: Inputs, run: Path) -> tuple[Path, Path, dict]:
    path = _bound(inputs, run / "fit.json")
    signed = json.loads(path.read_text())
    checkpoint = signed.get("outputs", {}).get("generator_checkpoint")
    if signed.get("format") != FIT_FORMAT or signed.get("plateau_reached") is not True or not checkpoint:
        raise ValueError("blind issuance requires the selected checkpoint from the signed V4 plateau fit")
    return path, _bound(inputs, run / "best.pt", checkpoint), signed["inputs"]


def _physical(inputs: Inputs, panel: str) -> tuple[pl.DataFrame, list[np.ndarray], Path]:
    from scripts.specworld.formula_picker_panels import open_score_panel

    score = ROLES / "score"
    signed = _open_json(inputs, score / "manifest.json", SCORE_SHA)["panels"][panel]
    path, raw = open_score_panel(score, panel)
    queries = pl.read_parquet(_bound(inputs, path, signed["outputs"]["queries.parquet"]), columns=["qid", "bag_id"])
    scans = pl.read_parquet(
        _bound(inputs, path.with_name("scans.parquet"), signed["outputs"]["scans.parquet"]),
        columns=["qid", "bag_id", "spectrum_row"],
    )
    if (len(queries) != PANEL_SIZE[panel] or queries["qid"].n_unique() != len(queries)
            or len(scans) != signed["counts"]["scans"] or scans["spectrum_row"].n_unique() != len(scans)
            or scans.join(queries, on=("qid", "bag_id"), how="anti").height):
        raise ValueError("physical Writer prompts differ from the registered evaluation roster")
    rows = dict(scans.group_by("qid", maintain_order=True).agg("spectrum_row").iter_rows())
    queries = queries.sort("qid")
    return queries, [np.asarray(rows.get(q, []), np.int64) for q in queries["qid"]], check_unsealed(raw)


def _acquire(raw: Path, physical: list[np.ndarray], names, deltas, vocab, config):
    from casmi.aligned.analog_store import carrier_of_adduct
    from casmi.aligned.pack import Acquired
    from casmi.spectra import SpectrumStore

    sp = SpectrumStore(raw)
    names_to_id = {name: i for i, name in enumerate(names)}
    remap = np.array([names_to_id.get(token, -1) for token in sp.adducts.names], dtype=np.int16)
    rows = np.unique(np.concatenate(physical))
    if np.any(rows < 0) or np.any(rows >= len(sp)):
        raise ValueError("Writer physical scan row is out of range")
    admitted = np.zeros(len(sp), dtype=bool)
    native = sp.adduct_id[rows]
    good = (native >= 0) & (remap[np.maximum(native, 0)] >= 0)
    # Invalid precursor information cannot be used to get a formula menu or build a donor route.
    good &= np.isfinite(sp.precursor_mz[rows]) & (sp.precursor_mz[rows] > 0)
    admitted[rows[good]] = True
    local = rows[good]
    acquired = Acquired.of(sp, local, vocab, peaks=config.peaks)
    acquired = replace(acquired, s_adduct=remap[acquired.s_adduct], adduct_deltas=deltas)
    retained = [q[admitted[q]] for q in physical]
    mapped = [np.searchsorted(local, q[:config.spectra]) for q in retained]
    carriers = [carrier_of_adduct(name) for name in names]
    scans = []
    for i, (a, b) in enumerate(zip(acquired.peak_off[:-1], acquired.peak_off[1:], strict=True)):
        scans.append((carriers[acquired.s_adduct[i]], acquired.p_mz[a:b], acquired.p_w[a:b], acquired.s_pmz[i]))
    return acquired, mapped, [[scans[i] for i in q] for q in mapped]


def _mass_candidates(masses: np.ndarray, mass: float, *, maximum: int = 512) -> np.ndarray:
    if not np.isfinite(mass) or mass <= 0:
        return np.empty(0, np.int64)
    tol = max(mass * 15e-6, 0.005)
    low = np.searchsorted(masses, mass - tol)
    high = np.searchsorted(masses, mass + tol, side="right")
    rows = np.arange(low, high)
    if rows.size > maximum:
        rows = rows[np.argsort(np.abs(masses[rows] - mass), kind="stable")[:maximum]]
    return rows


def _nearest_formula(masses: np.ndarray, mass: float) -> tuple[int, float] | None:
    if not np.isfinite(mass) or mass <= 0 or not len(masses):
        return None
    upper = int(np.searchsorted(masses, mass))
    lower = max(0, upper - 1)
    upper = min(upper, len(masses) - 1)
    row = min((lower, upper), key=lambda i: (abs(masses[i] - mass), i))
    return row, float(abs(masses[row] - mass))


def _formulas(model, source, pack, spectra, mass_table, formula_table, bank, donors):
    import torch

    from casmi.aligned.wdata import fill_analog_slots, hypothesis_rows
    from casmi.aligned.writer import FORMULA_COUNT_CAP, N_ELEMENTS, evidence_fields
    from casmi.chem import ELEMENTS, hill
    from casmi.device import cuda_autocast, inference_autocast_dtype
    from scripts.aligned.stage1_guided_decode import _fill_context_chunk

    dev = next(model.parameters()).device
    dtype = inference_autocast_dtype(dev, fp32=False)
    cfg = model.config
    result, fallback = [], []

    def text(row: int) -> str:
        return hill(dict(zip(ELEMENTS, map(int, formula_table[row]), strict=True)))

    for start in range(0, len(spectra), 16):
        end = min(start + 16, len(spectra))
        rows = hypothesis_rows(source, cfg, spectra[start:end], None)
        ev = {k: torch.as_tensor(rows[k], device=dev) for k in evidence_fields(cfg)}
        observed = model.neutral_mass_from_pmz(ev["s_adduct"], ev["s_pmz"])
        masses = observed.cpu().numpy()
        # The contexts' delta-mass features use measured neutral mass in FormulaHead.
        # Reuse the array allocator of the guided decoder alongside the native fill routine.
        context = _fill_context_chunk(rows, cfg, np.zeros((end - start, N_ELEMENTS), np.int16), None, None, pack)
        if bank is not None:
            merged = rows | context
            for i, mass in enumerate(masses):
                ids, sim = donors[start + i]
                fill_analog_slots(merged, i, i, float(mass), ids, sim, pack.m_sp, pack.sp_off,
                                  pack.sp_tok, pack.m_formula, bank)
        ev |= {name: torch.as_tensor(value, device=dev) for name, value in context.items()}
        dummy = torch.zeros((end - start, N_ELEMENTS), dtype=torch.long, device=dev)
        with cuda_autocast(dev, dtype):
            mem, mask = model.encode_blind_for_formula(dummy, ev, blind_mass=observed)
            for i, mass in enumerate(masses):
                cand = _mass_candidates(mass_table, mass)
                if not len(cand):
                    nearest = _nearest_formula(mass_table, mass)
                    if nearest is None:
                        result.append([])
                        fallback.append(None)
                    else:
                        row, distance = nearest
                        result.append([text(row)])
                        fallback.append(distance)
                    continue
                counts = torch.as_tensor(formula_table[cand], device=dev)
                logits = model.formula_head(counts, mem[i:i + 1].expand(len(cand), -1, -1),
                                            mask[i:i + 1].expand(len(cand), -1))
                lp = -torch.nn.functional.cross_entropy(
                    logits.float().reshape(-1, FORMULA_COUNT_CAP),
                    counts.long().clamp(0, FORMULA_COUNT_CAP - 1).reshape(-1), reduction="none",
                ).view(len(cand), N_ELEMENTS).sum(-1).cpu().numpy()
                rank = np.lexsort((cand, -lp))
                top = []
                for j in rank[np.isfinite(lp[rank])]:
                    formula = text(cand[j])
                    if formula not in top:
                        top.append(formula)
                    if len(top) == len(ROUTE_DRAWS):
                        break
                result.append(top)
                fallback.append(None)
    return result, fallback


def _prompt_routes(queries: pl.DataFrame, forms: list[list[str]], fallback: list[float | None]) -> pl.DataFrame:
    if len(queries) != len(forms) or len(forms) != len(fallback):
        raise ValueError("each label-free query must have one possibly empty formula menu")
    rows = []
    for qid, candidates, distance in zip(queries["qid"], forms, fallback, strict=True):
        if candidates:
            for i, draws in enumerate(ROUTE_DRAWS):
                rows.append((qid, i, candidates[min(i, len(candidates) - 1)], len(candidates), draws, distance))
    schema = {"qid": pl.Int64, "route": pl.UInt8, "formula": pl.String,
              "formula_choices": pl.UInt8, "planned_draws": pl.UInt16, "fallback_delta_da": pl.Float64}
    return pl.DataFrame(rows, schema=schema, orient="row").sort("route", "qid")


def decode(args, scope: usage.Scope) -> None:
    import torch

    from casmi.aligned.analog_store import AnalogStore
    from casmi.aligned.pack import WriterPack, adduct_deltas
    from casmi.aligned.score import _cuda
    from casmi.device import inference_autocast_dtype
    from casmi.inverse.annotate import formula_counts
    from casmi.spectra import AdductVocab
    from scripts.aligned.c3_portfolio_decode import _cast_decoder_bf16
    from scripts.aligned.stage1_guided_decode import decode_panel
    from scripts.aligned.writer_v5_v4_analogs import load_analog_index

    start = perf_counter()
    inputs = Inputs()
    fit, checkpoint, fit_inputs = _open_fit(inputs, args.run)
    analog_dir = args.guard / "analog"
    _bound(inputs, analog_dir / "meta.json", fit_inputs["analog"])
    _bound(inputs, args.guard / "roles.json", fit_inputs["roles"])
    model, state, device = _cuda(args.run)
    cfg = model.config
    pack = WriterPack(args.pack)
    if (not cfg.context_v2 or not cfg.lossless or cfg.context != 4 or not cfg.formula_head
            or pack.vocab.tokens != tuple(state["vocab"])):
        raise ValueError("checkpoint has no Writer V5 lossless-context and FormulaHead ABI")
    mass_table, formula_table = (
        np.load(_bound(inputs, args.formulas / f"{name}.npy"), mmap_mode="r", allow_pickle=False)
        for name in ("f_mass", "f_formula")
    )
    if (mass_table.ndim != 1 or formula_table.ndim != 2 or not len(mass_table)
            or formula_table.shape[0] != len(mass_table) or not np.isfinite(mass_table).all()
            or np.any(mass_table[1:] < mass_table[:-1])):
        raise ValueError("the neutral formula mass and count indexes disagree")
    names_file = _bound(inputs, Path("data/corpus/spectra_store/adducts.txt"))
    names = names_file.read_text().split("\n")
    if len(names) != cfg.adducts or not np.array_equal(
        pack.adduct_deltas, adduct_deltas(AdductVocab(names)), equal_nan=True,
    ):
        raise ValueError("physical query adduct names do not match the clean writer's training ABI")
    vocab_file = _bound(inputs, args.pack / "vocab.json")
    _bound(inputs, args.pack / "fit_guard.json", fit_inputs["writer_pack"])
    if state["holdout"] != pack.guard["cohort_sha256"]:
        raise ValueError("fit checkpoint and decoding pack use different guarded roles")
    index = load_analog_index(args.guard)
    bank = AnalogStore(analog_dir)
    dtype = inference_autocast_dtype(device, fp32=False)
    if dtype is not None:
        _cast_decoder_bf16(model, dtype)
    outputs = []
    workspace = {}
    panels = {}
    try:
        with torch.inference_mode():
            for p, panel in enumerate(PANEL_SIZE):
                panel_start = perf_counter()
                queries, physical, raw = _physical(inputs, panel)
                _bound(inputs, raw / "ce.npy")
                _bound(inputs, raw / "adducts.txt")
                source, spectra, raw_scans = _acquire(raw, physical, names, pack.adduct_deltas, pack.vocab, cfg)
                s = perf_counter()
                mols, sim = index.retrieve(raw_scans, owners=None)
                donors = list(zip(mols, sim, strict=True))
                retrieved_s = perf_counter() - s
                s = perf_counter()
                forms, fallback = _formulas(model, source, pack, spectra, mass_table, formula_table, bank, donors)
                plans = _prompt_routes(queries, forms, fallback)
                formula_s = perf_counter() - s
                folder = args.out / panel
                folder.mkdir()
                queries.write_parquet(folder / "queries.parquet")
                plans.write_parquet(folder / "prompts.parquet")
                pl.DataFrame({"qid": queries["qid"], "donor_owner": mols.tolist(), "scores": sim.tolist()}).write_parquet(
                    folder / "donors.parquet",
                )
                positions = {qid: i for i, qid in enumerate(queries["qid"])}
                stats = []
                for i, (route, draws) in enumerate(zip(ROUTE_NAMES, ROUTE_DRAWS, strict=True)):
                    part = plans.filter(pl.col("route") == i)
                    if part.is_empty():
                        continue
                    take = [positions[q] for q in part["qid"]]
                    stats.append(decode_panel(
                        model, pack.vocab, source, pack, part["qid"].to_numpy(),
                        formula_counts(part["formula"].to_list()), [spectra[j] for j in take], [0.0],
                        draws, args.width, args.query_batch, folder, route, workspace,
                        an_store=bank, an_list=[donors[j] for j in take], seed=173 + 3 * p + i,
                        grouped_cross=True,
                    ))
                outputs.extend(sorted(folder.iterdir()))
                elapsed = perf_counter() - panel_start
                panels[panel] = {
                    "queries": len(queries), "covered_queries": plans["qid"].n_unique(),
                    "with_donor": int((mols >= 0).any(axis=1).sum()), "planned_draws": TOTAL_DRAWS * len(queries),
                    "attempts": int(plans["planned_draws"].sum()), "stages": stats,
                    "wall_s": elapsed, "retrieval_s": retrieved_s, "formula_s": formula_s,
                    "wall_ms_per_query": 1000 * elapsed / len(queries),
                }
                print(json.dumps({panel: panels[panel]}), flush=True)
    finally:
        for key in [k for k in workspace if isinstance(k, tuple) and k[0] == "gws"]:
            workspace.pop(key).close()
    manifest = _freeze(
        inputs, args.out, DECODE_FORMAT, outputs, fit=receipt.file_digest(fit),
        checkpoint=receipt.file_digest(checkpoint), vocab=str(vocab_file), panels=panels, width=args.width,
        route_draws=ROUTE_DRAWS, scope=scope.report(), vram_gib=torch.cuda.max_memory_reserved() / 2**30,
        wall_s=perf_counter() - start,
        formula_policy="clean FormulaHead over measured 15 ppm/5 mDa public formula window with nearest-mass fallback",
        analog_policy="fresh copy-closed measured V4 donor search",
    )
    receipt.write(args.out / "decode.json", manifest)


class DrawResolver:
    """Share exact token/literal deduplication and one chemistry pool across the issued panels."""

    def __init__(self, vocab, pool):
        from casmi.chem import MetricKeys

        self.vocab, self.pool = vocab, pool
        self.store = MetricKeys()
        self.spellings = {}
        self.records = {}
        self.new_keys = {}

    def __call__(self, tokens):
        from casmi.aligned.specrefine.eval import _describe_draws

        literals = []
        for row in tokens:
            raw = row.tobytes()
            if raw not in self.spellings:
                self.spellings[raw] = self.vocab.decode(row)
            literals.append(self.spellings[raw])
        pending = dict.fromkeys(s for s in literals if s not in self.records)
        if pending:
            cached = dict(self.store.held(pl.Series("smiles", list(pending), dtype=pl.String)).iter_rows())
            jobs = [(s, cached.get(s)) for s in pending]
            chunks = [jobs[i:i + 32] for i in range(0, len(jobs), 32)]
            records = self.pool.map(_describe_draws, chunks) if self.pool and len(chunks) > 1 else map(
                _describe_draws, chunks,
            )
            values = [item for batch in records for item in batch]
            self.records.update(zip(pending, values, strict=True))
            self.new_keys.update(
                (literal, record[0]) for literal, record in zip(pending, values, strict=True)
                if literal not in cached and record[1]
            )
        return [self.records[literal] for literal in literals]

    def publish_cache(self):
        from casmi.chem import KEY

        if self.new_keys:
            self.store.add(list(self.new_keys), {"key": np.asarray(list(self.new_keys.values()), dtype=KEY)})


def _rank_queries(qids, ids, done, scores, predicted, resolve):
    from collections import Counter

    from casmi.chem import parse_formula

    # Sort eligible raw draws once. Stable draw-index ties reproduce the exhaustive unique-key rank.
    eligible = done & np.isfinite(scores)
    orders = []
    for good, score in zip(eligible, scores, strict=True):
        draw = np.flatnonzero(good)
        orders.append(draw[np.argsort(-score[draw], kind="stable")])
    routes = np.repeat(np.arange(len(ROUTE_DRAWS)), ROUTE_DRAWS)
    offsets = np.r_[0, np.cumsum(ROUTE_DRAWS)[:-1]]
    local_draw = np.arange(TOTAL_DRAWS) - offsets[routes]
    native_mask = {k: local_draw < np.asarray(ROUTE_DRAWS)[routes] * k // TOTAL_DRAWS for k in BUDGETS}
    native_checked = eligible & native_mask[max(BUDGETS)]
    matched = [{} for _ in qids]
    seen = [set() for _ in qids]
    ranked = [[] for _ in qids]
    checked = np.zeros_like(eligible)
    cursor = np.zeros(len(qids), np.int16)
    active = list(range(len(qids)))
    parsed = {}
    while active:
        rank_work, new_q, new_draw = [], [], []
        for q in active:
            # Overfetch at most seven score-frontier rows in the last wave per query.
            need = max(BUDGETS) - len(ranked[q])
            part = orders[q][cursor[q]:int(cursor[q]) + max(need, 8)]
            work = part
            if cursor[q] == 0:
                work = np.union1d(part, np.flatnonzero(native_checked[q]))
            work = work[~checked[q, work]]
            new_q.extend([q] * len(work))
            new_draw.extend(work.tolist())
            rank_work.append(part)
        if new_draw:
            for q, draw, record in zip(new_q, new_draw, resolve(ids[new_q, new_draw]), strict=True):
                checked[q, draw] = True
                key, _, formula = record
                if not key:
                    continue
                target = predicted[q][routes[draw]]
                for f in (formula, target):
                    if f not in parsed:
                        try:
                            parsed[f] = parse_formula(f)
                        except ValueError:
                            parsed[f] = None
                if parsed[formula] and parsed[formula] == parsed[target]:
                    matched[q][draw] = record
        unfinished = []
        for q, part in zip(active, rank_work, strict=True):
            cursor[q] += len(part)
            for draw in part:
                item = matched[q].get(draw)
                if item is None or item[0] in seen[q]:
                    continue
                ranked[q].append((draw, item))
                seen[q].add(item[0])
                if len(ranked[q]) == max(BUDGETS):
                    break
            if len(ranked[q]) < max(BUDGETS) and cursor[q] < len(orders[q]):
                unfinished.append(q)
        active = unfinished

    offers, stats, native = [], [], []
    for i, qid in enumerate(qids):
        certified = matched[i]
        counts = Counter(item[0] for item in certified.values())
        for rank, (draw, (key, smiles, formula)) in enumerate(ranked[i], 1):
            offers.append((qid, key, smiles, formula, float(scores[i, draw]), rank, draw, counts[key]))
        for budget, mask in native_mask.items():
            keys = sorted({item[0] for draw, item in certified.items() if mask[draw]})
            native.extend((qid, key, budget) for key in keys)
        stats.append((qid, int(done[i].sum()), int(eligible[i].sum()), int(checked[i].sum()),
                      len(certified), len(counts), len(ranked[i])))
    return (pl.DataFrame(offers, schema=OFFER_SCHEMA, orient="row"),
            pl.DataFrame(stats, schema=QUERY_SCHEMA, orient="row"),
            pl.DataFrame(native, schema={"qid": pl.Int64, "metric_key": pl.String,
                                         "budget": pl.UInt8}, orient="row"))


def _stage(inputs: Inputs, root: Path, filename: str, fmt: str) -> dict:
    meta = _open_json(inputs, root / filename)
    source = meta.get("source")
    known_issuance = fmt == ISSUE_FORMAT and source == ISSUE_BEFORE_QID_NORMALIZATION
    if meta.get("format") != fmt or not (known_issuance or source == receipt.file_digest(Path(__file__))):
        raise ValueError(f"{filename} uses another writer evaluator")
    return meta


def _read_frame(inputs: Inputs, root: Path, meta: dict, name: str, *, columns=None) -> pl.DataFrame:
    return pl.read_parquet(_bound(inputs, root / name, meta["outputs"][name]), columns=columns)


def _issue_panel(inputs: Inputs, raw: Path, decode_meta: dict, panel: str, resolve):
    roster = _read_frame(inputs, raw, decode_meta, f"{panel}/queries.parquet")
    prompts = _read_frame(inputs, raw, decode_meta, f"{panel}/prompts.parquet")
    menu = prompts.group_by("qid", maintain_order=True).agg(
        formulas=pl.col("formula").unique(maintain_order=True), fallback_delta_da=pl.col("fallback_delta_da").first(),
    )
    roster = roster.join(menu, on="qid", how="left", validate="1:1")
    qids = prompts.filter(route=0)["qid"].to_numpy()
    if not len(qids):
        shape = (0, TOTAL_DRAWS)
        return roster, _rank_queries(qids, None, np.empty(shape, bool), np.empty(shape), [], resolve)
    ids = None
    done = np.empty((len(qids), TOTAL_DRAWS), bool)
    scores = np.empty((len(qids), TOTAL_DRAWS), np.float32)
    formulas = []
    off = 0
    for i, (name, draws) in enumerate(zip(ROUTE_NAMES, ROUTE_DRAWS, strict=True)):
        table = prompts.filter(route=i)
        branch = f"{panel}/{name}_w0p00.npz"
        with np.load(_bound(inputs, raw / branch, decode_meta["outputs"][branch]), allow_pickle=False) as tape:
            if not (np.array_equal(tape["qids"], qids) and np.array_equal(table["qid"].to_numpy(), qids)):
                raise ValueError("decoded formulas changed the signed query order")
            tokens, complete, score = tape["ids"], tape["done"], tape["score_cond"]
        if complete.shape != (len(qids), draws) or score.shape != complete.shape or tokens.shape[:2] != complete.shape:
            raise ValueError("invalid attempt dimensions in the signed token tape")
        if ids is None:
            ids = np.empty((len(qids), TOTAL_DRAWS, tokens.shape[-1]), tokens.dtype)
        part = slice(off, off + draws)
        ids[:, part] = tokens
        done[:, part] = complete
        scores[:, part] = score
        off += draws
        formulas.append(table["formula"].to_list())
    return roster, _rank_queries(qids, ids, done, scores, list(zip(*formulas, strict=True)), resolve)


def issue(args, scope: usage.Scope) -> None:
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    from contextlib import nullcontext

    from casmi.compile_cache import grant
    from casmi.denovo.tokens import Vocab

    start = perf_counter()
    inputs = Inputs()
    meta = _stage(inputs, args.decode, "decode.json", DECODE_FORMAT)
    if tuple(meta["route_draws"]) != ROUTE_DRAWS or set(meta["panels"]) != set(PANEL_SIZE):
        raise ValueError("the issued checkpoint did not receive the registered attempt and query budgets")
    path = Path(meta["vocab"])
    vocab = Vocab(tuple(_open_json(inputs, path, meta["inputs"][str(path)])["tokens"]))
    outputs, summary = [], {}
    workers = grant()
    chemistry_pool = ProcessPoolExecutor(workers, mp_context=mp.get_context("forkserver")) if workers > 1 else nullcontext()
    with chemistry_pool as pool:
        resolve = DrawResolver(vocab, pool)
        for panel in PANEL_SIZE:
            panel_start = perf_counter()
            tokens, literals = len(resolve.spellings), len(resolve.records)
            roster, (offers, chemistry, native) = _issue_panel(inputs, args.decode, meta, panel, resolve)
            full = roster.join(chemistry, on="qid", how="left", validate="1:1")
            full = full.with_columns(pl.col([c for c in QUERY_SCHEMA if c != "qid"]).fill_null(0))
            folder = args.out / panel
            folder.mkdir()
            offers.write_parquet(folder / "offers.parquet")
            full.write_parquet(folder / "queries.parquet")
            native.write_parquet(folder / "native-prefix.parquet")
            outputs.extend(sorted(folder.iterdir()))
            elapsed = perf_counter() - panel_start
            eligible = int(full["eligible"].sum())
            checked = int(full["chemistry_checked"].sum())
            valid = int(full["formula_valid_checked"].sum())
            summary[panel] = {
                **meta["panels"][panel], "chemistry_wall_s": elapsed,
                "full_wall_ms_per_query": meta["panels"][panel]["wall_ms_per_query"] + 1000 * elapsed / len(full),
                "complete_draws": int(full["complete"].sum()), "eligible_draws": eligible,
                "chemistry_checked_draws": checked, "formula_valid_checked_draws": valid,
                "chemistry_checked_share_of_eligible": checked / eligible if eligible else None,
                "formula_valid_share_checked": valid / checked if checked else None,
                "unique_valid_checked_mean": float(full["unique_valid_checked"].mean()),
                "new_token_spellings": len(resolve.spellings) - tokens, "new_chemistry_literals": len(resolve.records) - literals,
                "coverage": {str(k): int((full["offered"] >= k).sum()) for k in BUDGETS},
            }
    cache_start = perf_counter()
    resolve.publish_cache()
    cache_wall = perf_counter() - cache_start
    wall = perf_counter() - start
    decode_wall = meta["wall_s"]
    manifest = _freeze(
        inputs, args.out, ISSUE_FORMAT, outputs, checkpoint=meta["checkpoint"], fit=meta["fit"],
        panels=summary, scope=scope.report(), selection="ranked unique exact metric key, max conditional draw score",
        chemistry="exact score frontier through 48 unique keys and the native prefixes; counts only checked draws",
        issue_wall_s=wall, cache_publication_wall_s=cache_wall,
        aggregate_wall_ms_per_query=1000 * (decode_wall + wall) / sum(PANEL_SIZE.values()),
        decode=receipt.file_digest(args.decode / "decode.json"),
    )
    receipt.write(args.out / "issue.json", manifest)
    print(json.dumps(summary), flush=True)


def _baseline(inputs: Inputs, panel: str, truth: pl.DataFrame) -> tuple[pl.DataFrame, str]:
    from scripts.specworld.substructure_nominate_w1 import truth_rows

    if panel == "np500-k128":
        native = (pl.read_parquet(_bound(inputs, NP_V7, NP_V7_SHA), columns=[*QUERY, "r128", "legacy_retained"])
                  .filter(pl.col("panel") == panel).with_columns(pl.col("qid", "bag_id").cast(pl.Int64)))
        if (len(native) != len(truth) or native.select(QUERY).is_duplicated().any()
                or native.join(truth.select(QUERY), on=QUERY, how="anti").height
                or native.filter(~pl.col("r128").is_in([0., 1.])).height):
            raise ValueError("NP500 fixed V7 oracle-formula recall support changed")
        hits = native.filter(pl.col("legacy_retained") | (pl.col("r128") == 1))
        rows = hits.join(truth.select(*QUERY, "truth_key"), on=QUERY, validate="1:1")
        scope = "archived legacy K128 + source-adjusted full-slice V7 K128 on supplied formula"
        return rows.select("qid", metric_key=pl.col("truth_key"), rank=pl.lit(1, pl.UInt32)), scope
    directory, stamp = NOMINATION[panel]
    root = ROOT / directory
    signed = _open_json(inputs, root / "score/nomination.json", stamp)
    v7 = pl.read_parquet(_bound(inputs, root / "score/nominations.parquet", signed["nominations"])).with_columns(
        pl.col("qid", "bag_id").cast(pl.Int64),
    )
    if (signed["limit"] != 512 or signed["queries"] != len(truth)
            or v7.join(truth.select(QUERY), on=QUERY, how="anti").height):
        raise ValueError("fixed V7 K512 roster changed")
    if panel == "w1":
        prepared = _open_json(inputs, root / "inputs.json", W1_PREP_SHA)
        legacy = pl.read_parquet(_bound(inputs, root / "legacy.parquet", prepared["outputs"]["legacy.parquet"]))
    else:
        from scripts.specworld.substructure_nominate_h1 import archive

        roles, legacy = archive(inputs)
        native_roles = roles.select(QUERY).with_columns(pl.col("qid", "bag_id").cast(pl.Int64)).sort("qid")
        if not native_roles.equals(truth.select(QUERY).sort("qid")):
            raise ValueError("legacy H1 archived query roster changed")
        legacy = legacy.rename({"key": "metric_key"})
    left = truth_rows(legacy.filter("ok").with_columns(pl.col("qid").cast(pl.Int64)), truth, pl.col("rank") + 1)
    right = truth_rows(v7, truth, pl.col("source_rank") + 128)
    scope = "archived legacy K128 + masked V7 K512" if panel == "w1" else "archived legacy K128 + V7 K512"
    return pl.concat((left, right.join(left, on=KEY, how="anti"))), scope


def read(args, scope: usage.Scope) -> None:
    from casmi.chem import parse_formula
    from casmi.specworld.union_metrics import paired_report
    from scripts.specworld.formula_picker_panels import archived_roles

    inputs = Inputs()
    issued = _stage(inputs, args.issue, "issue.json", ISSUE_FORMAT)
    _bound(inputs, ROLES / "score/manifest.json", SCORE_SHA)
    summary, outputs = {}, []
    for panel, size in PANEL_SIZE.items():
        labels, _, _ = archived_roles(Path("data").resolve(), panel, inputs)
        labels = labels.select(pl.lit(panel).alias("panel"), pl.col("qid", "bag_id").cast(pl.Int64),
                              "truth_key", "truth_formula", "family", "cls")
        offers = _read_frame(inputs, args.issue, issued, f"{panel}/offers.parquet")
        native = _read_frame(inputs, args.issue, issued, f"{panel}/native-prefix.parquet")
        roster = _read_frame(inputs, args.issue, issued, f"{panel}/queries.parquet")
        if (len(labels) != size or len(roster) != size
                or not labels.select("qid", "bag_id").sort("qid").equals(roster.select("qid", "bag_id").sort("qid"))
                or offers.select(KEY).is_duplicated().any()
                or offers.join(roster, on="qid", how="anti").height or native.join(roster, on="qid", how="anti").height):
            raise ValueError("late labels, issued queries and ranked offers do not match")
        baseline, scope_name = _baseline(inputs, panel, labels)
        if len(baseline) != BASELINE_HITS[panel]:
            raise ValueError(f"{panel}: the frozen legacy+V7 baseline recall changed")
        formulas = labels.select("qid", "truth_formula").join(
            roster.select("qid", "formulas", "fallback_delta_da"), on="qid", validate="1:1",
        )
        formulas = formulas.with_columns(formula_match=pl.Series([
            any(parse_formula(predicted) == parse_formula(reference) for predicted in menu or [])
            for reference, menu in formulas.select("truth_formula", "formulas").iter_rows()
        ]))
        fallback = formulas.filter(pl.col("fallback_delta_da").is_not_null())
        distance = fallback["fallback_delta_da"].to_numpy()
        fallback_qids = fallback.select("qid")
        report = {"queries": size, "baseline": scope_name, "baseline_hits": len(baseline), "budgets": {},
                  "blind_formula_matches": int(formulas["formula_match"].sum()), "timing": issued["panels"][panel],
                  "nearest_formula_fallback": {
                      "queries": len(fallback), "formula_matches": int(fallback["formula_match"].sum()),
                      "delta_da_q0_q50_q95_q100": np.quantile(distance, [0, .5, .95, 1]).tolist()
                      if len(distance) else [],
                  }}
        owner_rows = labels.select("qid", "bag_id", "cls").with_columns(
            baseline=pl.col("qid").is_in(baseline["qid"].implode()),
        ).join(formulas.select("qid", "fallback_delta_da", "formula_match"), on="qid", validate="1:1")
        for budget in BUDGETS:
            writer = offers.filter(pl.col("source_rank") <= budget).select(*KEY, rank=pl.col("source_rank").cast(pl.UInt32))
            # The baseline only contains its exact hits. Drop nonexact Writer rows for the recall-only paired arithmetic.
            writer = writer.join(labels.select("qid", metric_key=pl.col("truth_key")), on=KEY, how="semi")
            union = pl.concat((baseline, writer.join(baseline, on=KEY, how="anti").with_columns(pl.col("rank") + 640)))
            paired = paired_report(
                labels, union, {"legacy_v7": baseline, "writer": writer},
                rank_columns={"candidate": "rank", "legacy_v7": "rank", "writer": "rank"}, draws=5000,
            )["plain"]["metrics"]
            native_hits = native.filter(pl.col("budget") == budget).join(
                labels.select("qid", metric_key=pl.col("truth_key")), on=KEY, how="semi",
            )["qid"].n_unique()
            fallback_hits = writer.join(fallback_qids, on="qid", how="semi").height
            fallback_union_hits = union.join(fallback_qids, on="qid", how="semi").height
            report["budgets"][str(budget)] = {
                "writer_hits": len(writer), "union_hits": len(union), "native_draw_prefix_hits": native_hits,
                "added_hits": len(union) - len(baseline), "union_recall": paired["candidate_recall"],
                "recall_gain": paired["legacy_v7_delta_recall"],
                "fallback_writer_hits": fallback_hits, "fallback_union_hits": fallback_union_hits,
                "fallback_writer_recall": fallback_hits / len(fallback) if len(fallback) else None,
            }
            owner_rows = owner_rows.with_columns(**{f"writer_hit_{budget}": pl.col("qid").is_in(writer["qid"].implode())})
        path = args.out / f"{panel}-paired.parquet"
        owner_rows.write_parquet(path)
        outputs.append(path)
        summary[panel] = report
    manifest = _freeze(
        inputs, args.out, "casmi-writer-v5-v4-blind-read-v1", outputs, panels=summary,
        checkpoint=issued["checkpoint"], scope=scope.report(),
        aggregate_wall_ms_per_query=issued["aggregate_wall_ms_per_query"],
        cache_publication_wall_s=issued["cache_publication_wall_s"],
    )
    receipt.write(args.out / "report.json", manifest)
    print(json.dumps(summary), flush=True)


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    stages = cli.add_subparsers(dest="stage", required=True)
    gpu, chemistry, score = [stages.add_parser(name) for name in ("decode", "issue", "read")]
    for parser in (gpu, chemistry, score):
        parser.add_argument("--out", type=check_unsealed_path, required=True)
    for arg in ("run", "pack", "guard", "formulas"):
        gpu.add_argument(f"--{arg}", type=check_unsealed_path, required=True)
    gpu.add_argument("--query-batch", type=int, default=32)
    gpu.add_argument("--width", type=int, default=64)
    chemistry.add_argument("--decode", type=check_unsealed_path, required=True)
    score.add_argument("--issue", type=check_unsealed_path, required=True)
    args = cli.parse_args()
    if not os.getenv("MLQ_JOB_ID"):
        cli.error("run the registered Writer stage through its admitted job")
    if args.stage == "decode" and (args.query_batch < 1 or args.width < 1
                                   or any(d % args.width for d in ROUTE_DRAWS)):
        cli.error("draw width must divide every route budget and batch size must be positive")
    args.out.mkdir(parents=True, exist_ok=False)
    with usage.Scope(whole=True) as scope:
        {"decode": decode, "issue": issue, "read": read}[args.stage](args, scope)


def check_unsealed_path(value: str) -> Path:
    return check_unsealed(Path(value))


if __name__ == "__main__":
    main()
