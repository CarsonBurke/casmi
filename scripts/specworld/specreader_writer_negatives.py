"""Issue same-formula clean Writer V5 negatives for signed V4 training owners."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from functools import cache
from itertools import batched
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.compile_cache import grant
from casmi.specworld.data import check_unsealed
from scripts.frag_physics.roster import Inputs
from scripts.specworld.evaluate_clean_writer import DrawResolver, _open_fit
from scripts.specworld.union_family_routes import FORMAT as ROUTE_FORMAT

ROUTES = Path("tmp/ranker_union_20261128/family-routes")
MODEL = Path("tmp/writer_v5_v4_20261128")
V4 = Path("tmp/omni_np_v4_20261125/corpus")
ROUTES_SHA256 = "166df7f11aea7267e1d4d0eb927dbddfc3524ae36c2f94b8212c30a55d12828e"
CHECKPOINT_SHA256 = "8bed6d3381a0c9372ab2792330ca34e14d4ce29db7ae7096719aef08c4cf108b"
DRAW_FORMAT = "casmi-specreader-v4-writer-draws-v1"
OFFER_FORMAT = "casmi-specreader-v4-writer-negatives-v1"
DRAWS = 16
CAP = 8
PIECES_PER_RESOLVE = 4
OFFER_SCHEMA = {
    "qid": pl.Int64, "metric_key": pl.String, "smiles": pl.String, "formula": pl.String,
    "source_rank": pl.UInt16, "gen_score": pl.Float32,
}


def open_json(inputs, path, expected=None):
    return json.loads(inputs.bind(check_unsealed(path), expected).read_text())


def open_sources(data, inputs):
    role_root = data / MODEL / "roles-fit"
    fit, checkpoint, binding = _open_fit(inputs, data / MODEL / "fit")
    inputs.bind(checkpoint, CHECKPOINT_SHA256)
    roles = open_json(inputs, role_root / "roles.json", binding["roles"])
    analog = open_json(inputs, role_root / "analog/meta.json", binding["analog"])
    corpus = open_json(inputs, data / V4 / "manifest.json",
                       roles["inputs"][f"data/{V4}/manifest.json"])
    blocked = inputs.bind(data / V4 / "blocked-keys.parquet", corpus["outputs"]["blocked-keys.parquet"])
    pack = role_root / "pack"
    guard = open_json(inputs, pack / "fit_guard.json", binding["writer_pack"])
    if (roles["zero_exposure"] is not True or analog["roles"] != binding["roles"]
            or roles["cohort_sha256"] != analog["pack_cohort_sha256"]
            or roles["cohort_sha256"] != guard["cohort_sha256"]):
        raise ValueError("Writer V5 fit, pack, and donor roles differ")
    inputs.bind(pack / "molecules.parquet", guard["overlays"]["molecules.parquet"])
    inputs.bind(pack / "spectra.parquet", roles["spectra"])
    return role_root, fit, checkpoint, analog, blocked


def owner_roster(data, fold, pack, inputs):
    route_root = data / ROUTES
    route = open_json(inputs, route_root / "manifest.json", ROUTES_SHA256)
    if route["format"] != ROUTE_FORMAT or any(route["overlap"].values()) or any(route["inherited_v4_overlap"].values()):
        raise ValueError("Writer negatives require the signed V4 owner roster")
    keyfile = inputs.bind(route_root / "keys.parquet", route["outputs"]["keys.parquet"])
    routefile = inputs.bind(route_root / "routes.parquet", route["outputs"]["routes.parquet"])
    owners = (
        pl.scan_parquet(keyfile).filter(pl.col("fold") == fold)
        .select("qid", "fold", truth_key="metric_key").sort("qid").collect()
    )
    molecules = (
        pl.scan_parquet(pack / "molecules.parquet").with_row_index("writer_owner")
        .select(pl.col("mol_id").cast(pl.Int64).alias("qid"), "writer_owner", "formula")
    )
    scans = (
        pl.scan_parquet(pack / "spectra.parquet").with_row_index("pack_row")
        .select(pl.col("spec_id").alias("scan"), "pack_row", "mol")
    )
    routed = (
        pl.scan_parquet(routefile).filter(pl.col("fold") == fold)
        .select(pl.col("mol_id").alias("qid"), "scan", truth_key="metric_key").collect()
    )
    if (owners.height != route["folds"][fold]["owners"] or routed.height != route["folds"][fold]["scans"]
            or owners["qid"].n_unique() != owners.height or routed["scan"].n_unique() != routed.height
            or routed.join(owners, on=["qid", "truth_key"], how="anti").height):
        raise ValueError("signed V4 owner and scan counts disagree")
    owners = owners.join(molecules.collect(), on="qid", how="left", validate="1:1", maintain_order="left")
    physical = (
        routed.select("qid", "scan").join(scans.collect(), on="scan", how="inner", validate="1:1")
        .join(owners.select("qid", "writer_owner"), on="qid", validate="m:1")
    )
    if physical.filter(pl.col("mol") != pl.col("writer_owner")).height or physical["writer_owner"].null_count():
        raise ValueError("physical Writer scan addresses another V4 owner")
    physical = physical.group_by("qid").agg(pl.col("pack_row").sort().cast(pl.Int64).alias("spectra"))
    return owners.join(physical, on="qid", how="left", validate="1:1", maintain_order="left")


def decode(data, fold, out, profile_size, chunk, query_batch):
    import torch
    from numba import config, set_num_threads

    from casmi.aligned.analog_store import AnalogStore
    from casmi.aligned.pack import WriterPack
    from casmi.aligned.score import _cuda
    from casmi.device import inference_autocast_dtype
    from scripts.aligned.c3_portfolio_decode import _cast_decoder_bf16
    from scripts.aligned.stage1_guided_decode import decode_panel

    started = perf_counter()
    with usage.Scope() as scope:
        inputs = Inputs()
        roles, fit, checkpoint, analog, _ = open_sources(data, inputs)
        roster = owner_roster(data, fold, roles / "pack", inputs)
        if profile_size:
            indices = np.linspace(0, roster.height - 1, min(profile_size, roster.height), dtype=int)
            roster = roster[indices]
        pack = WriterPack(roles / "pack")
        bank_root = roles / "analog"
        context = {}
        for name in ("train_nb", "train_sim", "cc_off", "cc_mz", "cc_w", "lib_off", "lib_mz", "lib_qw",
                     "lib_ent", "clean_lib", "m_canon_len", "m_key", "adduct_carrier"):
            context[name] = inputs.bind(bank_root / f"{name}.npy", analog["outputs"][f"{name}.npy"])
        donors = np.load(context["train_nb"], mmap_mode="r", allow_pickle=False)
        affinities = np.load(context["train_sim"], mmap_mode="r", allow_pickle=False)
        bank = AnalogStore(bank_root)
        model, state, device = _cuda(fit.parent)
        if (not model.config.lossless or not model.config.context_v2 or model.config.context != 4
                or state["holdout"] != pack.guard["cohort_sha256"] or tuple(state["vocab"]) != pack.vocab.tokens):
            raise ValueError("checkpoint does not match Writer V5 lossless-context roles")
        del state
        _cast_decoder_bf16(model, inference_autocast_dtype(device, fp32=False))
        set_num_threads(min(grant(), config.NUMBA_NUM_THREADS))
        admitted = roster.filter(pl.col("writer_owner").is_not_null() & pl.col("spectra").is_not_null())
        if admitted.is_empty():
            raise ValueError("Writer pack contains no signed recipient scans")
        roster.write_parquet(out / "owners.parquet")
        parts = {}
        workspace = {}
        try:
            with torch.inference_mode():
                for index, batch in enumerate(admitted.iter_slices(chunk)):
                    tag = f"part-{index:05d}"
                    rows = batch["writer_owner"].to_numpy()
                    spectra = [np.asarray(scans, np.int64) for scans in batch["spectra"].to_list()]
                    qids = batch["qid"].to_numpy()
                    donor_ids, similarity = donors[rows], affinities[rows]
                    selected = donor_ids >= 0
                    if np.any((donor_ids == rows[:, None]) & selected):
                        raise ValueError("Writer V5 train donor bank returned the recipient")
                    stats = decode_panel(
                        model, pack.vocab, pack, pack, qids, pack.m_formula[rows], spectra, [0.0],
                        DRAWS, DRAWS, query_batch, out, tag, workspace, an_store=bank,
                        an_list=list(zip(donor_ids, similarity, strict=True)),
                        seed=173 + 65_536 * fold + index, grouped_cross=True,
                    )
                    name = f"{tag}_w0p00.npz"
                    parts[name] = {"file": receipt.file_digest(out / name), "stats": stats}
        finally:
            for key in [key for key in workspace if isinstance(key, tuple) and key[0] == "gws"]:
                workspace.pop(key).close()
        torch.cuda.synchronize()
        report = {
            "format": DRAW_FORMAT, "fold": fold, "profile_size": profile_size,
            "inputs": inputs.digests, "checkpoint": receipt.file_digest(checkpoint),
            "outputs": {"owners.parquet": receipt.file_digest(out / "owners.parquet")},
            "parts": parts, "draws_per_owner": DRAWS, "owners": roster.height,
            "owners_with_pack_scans": admitted.height, "query_batch": query_batch, "chunk": chunk,
            "wall_s": perf_counter() - started, "gpu_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            "source": receipt.file_digest(Path(__file__)),
        }
    report["usage"] = scope.report()
    return report


def resolve_part(qids, ids, done, scores, truths, formulas, blocked, resolver):
    from casmi.chem import parse_formula

    @cache
    def counts(formula):
        try:
            return parse_formula(formula)
        except ValueError:
            return None

    eligible = done & np.isfinite(scores)
    order = [
        draws[np.argsort(-score[draws], kind="stable")]
        for draws, score in zip(map(np.flatnonzero, eligible), scores, strict=True)
    ]
    active = list(range(len(qids)))
    seen = [{key} for key in truths]
    offers = []
    checked = 0
    for start in range(0, DRAWS, CAP):
        frontier = [(row, draw) for row in active for draw in order[row][start:start + CAP]]
        if not frontier:
            break
        rows, draws = map(np.asarray, zip(*frontier, strict=True))
        records = resolver(ids[rows, draws])
        checked += len(frontier)
        for (row, draw), (key, smiles, formula) in zip(frontier, records, strict=True):
            rank = len(seen[row])
            same_formula = formula == formulas[row] or (counts(formula) and counts(formula) == counts(formulas[row]))
            if rank > CAP or not key or key in seen[row] or key in blocked or not same_formula:
                continue
            seen[row].add(key)
            offers.append((int(qids[row]), key, smiles, formulas[row], rank, float(scores[row, draw])))
        active = [row for row in active if len(seen[row]) <= CAP and len(order[row]) > start + CAP]
    return offers, {"complete_draws": int(done.sum()), "finite_draws": int(eligible.sum()), "checked_draws": checked}


def draw_batches(raw, pieces, inputs):
    """Amortize exact-key lookups over contiguous, digest-verified decode shards."""
    for group in batched(sorted(pieces.items()), PIECES_PER_RESOLVE):
        arrays = []
        for name, piece in group:
            with np.load(inputs.bind(raw / name, piece["file"]), allow_pickle=False) as tape:
                qids, ids, done, scores = (tape[k] for k in ("qids", "ids", "done", "score_cond"))
            shape = (len(qids), DRAWS)
            if ids.shape[:2] != shape or done.shape != shape or scores.shape != shape:
                raise ValueError("Writer draw tape changed its signed draw width")
            arrays.append((qids, ids, done, scores))
        yield tuple(np.concatenate(each) for each in zip(*arrays, strict=True))


def resolve(data, fold, out, raw, profile_size, workers):
    from casmi.denovo.tokens import Vocab

    started = perf_counter()
    with usage.Scope() as scope:
        inputs = Inputs()
        roles, _, checkpoint, _, blocked_path = open_sources(data, inputs)
        stamp = open_json(inputs, raw / "manifest.json")
        route_path = inputs.bind(data / ROUTES / "manifest.json", ROUTES_SHA256)
        if (stamp["format"] != DRAW_FORMAT or stamp["fold"] != fold or stamp["profile_size"] != profile_size
                or stamp["checkpoint"] != receipt.file_digest(checkpoint)
                or stamp["inputs"].get(str(route_path)) != receipt.file_digest(route_path)
                or stamp["draws_per_owner"] != DRAWS):
            raise ValueError("Writer token tape belongs to another roster or model")
        owners_path = inputs.bind(raw / "owners.parquet", stamp["outputs"]["owners.parquet"])
        owners = pl.read_parquet(owners_path, columns=["qid", "fold", "truth_key", "formula", "spectra"])
        roster = list(owners.filter(pl.col("spectra").is_not_null()).select("qid", "truth_key", "formula").iter_rows())
        blocked = set(pl.read_parquet(blocked_path, columns=["metric_key"])["metric_key"])
        vocab = Vocab(tuple(open_json(inputs, roles / "pack/vocab.json")["tokens"]))
        pool = ProcessPoolExecutor(workers, mp_context=mp.get_context("forkserver")) if workers > 1 else nullcontext()
        rows, statistics = [], Counter()
        cursor = 0
        with pool as worker_pool:
            for qids, ids, done, scores in draw_batches(raw, stamp["parts"], inputs):
                expected, truths, formulas = zip(*roster[cursor:cursor + len(qids)], strict=True)
                if not np.array_equal(qids, expected):
                    raise ValueError("Writer draw tape changed ordered owners")
                cursor += len(qids)
                resolver = DrawResolver(vocab, worker_pool)
                offers, part_stats = resolve_part(qids, ids, done, scores, truths, formulas, blocked, resolver)
                statistics.update(part_stats)
                rows.append(pl.DataFrame(offers, schema=OFFER_SCHEMA, orient="row"))
                if not profile_size:
                    resolver.publish_cache()
                print(json.dumps({"resolved_owners": cursor, "owners": len(roster), "rows": len(offers),
                                  "wall_s": perf_counter() - started}), flush=True)
        if cursor != len(roster) or cursor != stamp["owners_with_pack_scans"]:
            raise ValueError("Writer draw tape omits signed recipients")
        candidates = pl.concat(rows).sort("qid", "source_rank")
        candidates.write_parquet(out / "offers.parquet")
        owners = (
            owners.drop("spectra")
            .join(candidates.group_by("qid").len(name="offers"), on="qid", how="left", validate="1:1")
            .with_columns(pl.col("offers").fill_null(0).cast(pl.UInt8))
            .sort("qid")
        )
        owners.write_parquet(out / "owners.parquet")
        report = {
            "format": OFFER_FORMAT, "fold": fold, "profile_size": profile_size, "inputs": inputs.digests,
            "outputs": {name: receipt.file_digest(out / name) for name in ("offers.parquet", "owners.parquet")},
            "scope": "in-sample Writer V5 training negatives from signed V4 recipient scans and exact known formula",
            "counts": {"owners": owners.height, "owners_with_pack_scans": cursor, "rows": candidates.height,
                       "owners_with_offers": candidates["qid"].n_unique(), **statistics},
            "rank": "descending finite summed decoder log score, draw position breaks ties; then exact-key admission",
            "wall_s": perf_counter() - started, "workers": workers, "draws_per_owner": DRAWS, "cap": CAP,
            "pieces_per_resolve": PIECES_PER_RESOLVE,
            "source": receipt.file_digest(Path(__file__)),
        }
    report["usage"] = scope.report()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("decode", "resolve"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--fold", type=int, choices=range(4), required=True)
    parser.add_argument("--profile-size", type=int, default=0)
    parser.add_argument("--query-batch", type=int, default=64)
    parser.add_argument("--chunk", type=int, default=512)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if min(args.query_batch, args.chunk, args.workers) < 1 or args.profile_size < 0:
        parser.error("invalid work geometry")
    elif args.stage == "resolve" and args.raw is None:
        parser.error("resolving requires --raw")
    out = check_unsealed(args.out)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as temp:
        stage = Path(temp)
        if args.stage == "decode":
            report = decode(args.data, args.fold, stage, args.profile_size, args.chunk, args.query_batch)
        else:
            report = resolve(args.data, args.fold, stage, check_unsealed(args.raw), args.profile_size,
                             min(args.workers, grant()))
        receipt.write(stage / "manifest.json", report)
        stage.rename(out)
    print(json.dumps({key: report[key] for key in ("format", "fold", "profile_size", "wall_s", "usage")}), flush=True)


if __name__ == "__main__":
    main()
