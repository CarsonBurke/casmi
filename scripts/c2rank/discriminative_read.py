"""Read newly fitted c2 checkpoints on the frozen W1 and own-write endpoints."""

import argparse
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch

from casmi import usage
from casmi.aligned.pack import Acquired
from casmi.aligned.score import BUCKETS, SLOTS, ScoreShape, _pack
from casmi.denovo.tokens import Vocab
from casmi.fusion import fused
from casmi.inverse.annotate import formula_counts
from casmi.receipt import file_digest
from casmi.spectra import SpectrumStore

from scripts.c2rank.discriminative import ORIGIN, ROOT, encode, load, place, read
from scripts.toys.challenge_f0_manifest import decode
from scripts.toys.challenge_placebo_score import BANKS

LISTS = Path("data/eval_lists/v1")
ASTRA = Path("data/tmp/toys_20261119/astra")
PLACEMENT = ASTRA / "challenge_c2_510/placement"
PLACEBO = ASTRA / "challenge_f0_placement/displacement/placebo"
MANIFEST = ROOT / "read_binding.json"
KEYS = ["qid", "ik14"]
SLOT_KEYS = ["qid", "drawing_id", "metric_key"]
QKEY = ["spectra", "formula", "drawing_id"]


def source_files():
    return [LISTS / name for name in ("queries.parquet", "rows.parquet")] + [
        bank / name for bank in BANKS
        for name in ("cands.parquet", "sp_tok.npy", "sp_off.npy", "c_sp.npy", "vocab.json")
    ] + [PLACEBO / name for name in ("scoring/q_plan.parquet", "scoring/q_bags.parquet",
                                     "q_prior/crossings.parquet", "q_prior/endpoint_bindings.parquet",
                                     "bags.parquet")] + [PLACEMENT / "slot_inputs.parquet", PLACEBO.parents[1] / "policy/release_order.parquet"]


def listed():
    return (pl.scan_parquet(LISTS / "rows.parquet").filter(pl.col("source") == "listed")
            .select(*KEYS, "formula", "drawing_id", "metric_key", "q_smiles", "q_cond",
                    "w1_score", "weight2_score").collect())


def score_order(rows, q_column):
    inputs = rows.select(*KEYS, "formula", "w1_score", q_column)
    return fused(inputs, q_column, 2.0, ["w1_score"])["w1_score"].alias("score")


def slot_scores(rows):
    # The signed slot roster identifies listed representatives by drawing and key.
    # Two native IDs can share a drawing. The native release's exact raw ID resolves that case.
    native = pl.read_parquet(
        PLACEBO.parents[1] / "policy/release_order.parquet",
        columns=["qid", "ik14", "metric_key", "source", "old_rank"])
    slots = (pl.read_parquet(PLACEMENT / "slot_inputs.parquet")
             .filter(pl.col("eligible") & pl.col("compatible"))
             .join(native.filter(pl.col("source") == "listed").drop("source"),
                   on=["qid", "metric_key", "old_rank"], how="left", validate="1:1")
             .join(rows.select(*KEYS, "drawing_id", "metric_key", "score"),
                   on=[*KEYS, "drawing_id", "metric_key"], how="left", validate="1:1"))
    if slots["score"].null_count():
        raise ValueError("Frozen slot representative failed the exact raw-id join")
    return slots


def from_bank(shard, rows, vocab=None, validate=False):
    path = BANKS[2 * shard]
    if vocab is not None and tuple(json.loads((path / "vocab.json").read_text())["tokens"]) != vocab.tokens:
        raise ValueError("Released spelling vocabulary mismatch")
    store = SimpleNamespace(**{k: np.load(path / f"sp_{k}.npy", mmap_mode="r") for k in ("tok", "off")})
    index = (pl.read_parquet(path / "cands.parquet", columns=["ik14", "canonical"])
             .with_row_index("row").filter("canonical").select("row", "ik14"))
    selected = (rows.filter((pl.col("qid") % 2 == shard) & pl.col("q_cond").is_finite())
                .join(index, on="ik14", how="left", validate="m:1").sort("qid", "formula", "ik14"))
    if selected["row"].null_count():
        raise ValueError("A released finite q has no canonical token row")
    if validate:
        check = selected.select("ik14", "q_smiles").unique().join(
            decode(path).rename({"q_smiles": "archived"}), on="ik14", how="left", validate="m:1")
        if check.filter(pl.col("archived").is_null() | (pl.col("q_smiles") != pl.col("archived"))).height:
            raise ValueError("Released row spelling does not match the exact archived token bytes")
    pointer = np.load(path / "c_sp.npy", mmap_mode="r")[selected["row"].to_numpy()]
    return selected, pointer, store


def prepare():
    manifest = json.loads((LISTS / "build.json").read_text())
    source = {str(p): file_digest(p) for p in source_files()}
    for f in ("rows.parquet", "queries.parquet"):
        assert {k: manifest["outputs"][f][k] for k in ("sha256", "bytes")} == source[str(LISTS / f)]
    rows = listed()
    replay = score_order(rows, "q_cond")
    np.testing.assert_allclose(replay, rows["weight2_score"], atol=1e-12, rtol=0)
    old = slot_scores(rows.with_columns(replay))
    if (old.sort("qid", "old_rank").select((pl.col("score").diff().over("qid") > 1e-12).any()).item()):
        raise ValueError("Archived W1+2q does not reproduce the movable .510 order")
    counts = np.zeros(len(BUCKETS), dtype=np.int64)
    for shard in range(2):
        _, sp, store = from_bank(shard, rows, validate=True)
        sizes = np.diff(store.off)[sp]
        assert np.all((sizes > 1) & (sizes <= BUCKETS[-1].length))
        b = np.searchsorted([b.length for b in BUCKETS], sizes)
        counts += np.bincount(b, minlength=len(counts))
    return {"sources": source, "listed": len(rows), "read_paths": counts.tolist(),
            "exact_slot_replay": len(old), "listed_queries": rows["qid"].n_unique()}


def bound_inputs():
    binding = json.loads(MANIFEST.read_text())
    for p in source_files():
        if file_digest(p) != binding["sources"][str(p)]:
            raise ValueError(f"Frozen read input changed: {p}")
    return binding


def acquisitions(spectra, vocab):
    ordered = np.unique(np.concatenate([np.asarray(s, np.int64) for s in spectra]))
    batch = Acquired.of(SpectrumStore(Path("data/corpus/spectra_store")), ordered, vocab)
    return batch, [np.searchsorted(ordered, s) for s in spectra]


def edge_offsets(owner, count):
    return np.searchsorted(owner, np.arange(count + 1))


def read_requests(model, store, spellings, bag, spectra, formulas, hypothesis, vocab, device, *, memory_for=None):
    acquired, packed_spectra = acquisitions(spectra, vocab)
    edges = edge_offsets(bag, len(spectra))
    scores = np.full(len(spellings), np.nan, np.float32)
    batches = np.zeros(len(BUCKETS), dtype=np.int64)
    for b, buf, rows in _pack(acquired, model.config, store, spellings, edges, packed_spectra,
                              formulas, hypothesis):
        raw = ScoreShape(BUCKETS[b], model.config).views(buf.numpy())
        raw["tokens"] = raw["tokens"][:len(rows)]
        raw["owner"] = raw["owner"][:len(rows)]
        n_owners = int(raw["owner"].max()) + 1
        for k in raw.keys() - {"tokens", "owner"}:
            raw[k] = raw[k][:n_owners]
        owners = raw["owner"]
        if memory_for is not None:
            # The reader slot index is batch-local. Resolve it from the exact
            # record indices before consuming or transferring the decoder inputs.
            _, first = np.unique(owners, return_index=True)
            if len(first) != n_owners:
                raise ValueError("Read memory slots are not consecutive")
            bag_id, formula_id = bag[rows[first]], hypothesis[rows[first]]
            if not (np.array_equal(bag_id[owners], bag[rows]) and
                    np.array_equal(formula_id[owners], hypothesis[rows])):
                raise ValueError("A read memory slot mixes native acquisitions or formulas")
        v = place(raw, device)
        formula = v.pop("formula")
        groups = [(v.pop("tokens").long(), v.pop("owner").long())]
        if memory_for is None:
            memory = encode(model, formula, v)
        else:
            memory = memory_for(formula, v, [spectra[i][:model.config.spectra] for i in bag_id], formula_id)
        scores[rows] = -read(model, groups, formula, *memory)[:, 0].cpu().numpy()
        batches[b] += 1
    if not np.isfinite(scores).all():
        raise ValueError("Missing or nonfinite q on the frozen score support")
    return scores, batches.tolist()


def read_w1(model, vocab, device, *, memory_for=None):
    rows = listed()
    queries = pl.read_parquet(LISTS / "queries.parquet", columns=["qid", "q_spectra"]).sort("qid")
    np.testing.assert_array_equal(queries["qid"], range(len(queries)))
    spectra = queries["q_spectra"].to_list()
    names = rows["formula"].unique().sort()
    formulas = formula_counts(names.to_list())
    data, batches = [], []
    for i in range(2):
        select, sp, store = from_bank(i, rows, vocab)
        hypotheses = np.searchsorted(names.to_numpy(), select["formula"].to_numpy())
        score, batch = read_requests(model, store, sp, select["qid"].to_numpy(), spectra, formulas,
                                     hypotheses, vocab, device, memory_for=memory_for)
        data.append(select.select(*KEYS).with_columns(q_fp32=pl.Series(score).cast(pl.Float64)))
        batches.append(batch)
    scored = rows.join(pl.concat(data), on=KEYS, how="left", validate="1:1", maintain_order="left")
    assert scored["q_cond"].is_finite().fill_null(False).equals(scored["q_fp32"].is_not_null())
    return scored, batches


def diagnostic_paths():
    plan = pl.read_parquet(PLACEBO / "scoring/q_plan.parquet").filter(~pl.col("control"))
    end = pl.read_parquet(PLACEBO / "q_prior/endpoint_bindings.parquet")
    native = (end.join(pl.read_parquet(PLACEBO / "q_prior/crossings.parquet",
                                       columns=["edge_id", "q_spectra"]),
                       on="edge_id", validate="m:1")
              .select(spectra="q_spectra", formula="formula", drawing_id="drawing_id",
                      token_start="token_start", n_tokens="n_tokens")
              .with_columns(pl.col("spectra").cast(pl.List(pl.Int64))))
    bindings = plan.select(*QKEY, "token_start", "n_tokens")
    missing = native.join(bindings, on=QKEY, how="anti").unique(QKEY)
    combined = pl.concat([bindings, missing.select(bindings.columns).cast(bindings.schema)])
    if combined["token_start"].null_count() or combined["n_tokens"].null_count():
        raise ValueError("A fixed crossing lacks exact canonical tokens")
    return combined


def read_pairs(model, vocab, device):
    paths = diagnostic_paths()
    groups = paths.select("spectra").unique().sort("spectra").with_row_index("bag")
    paths = paths.join(groups, on="spectra", validate="m:1").sort("bag", "formula", "drawing_id")
    names = paths["formula"].unique().sort()
    forms = formula_counts(names.to_list())
    hypothesis = np.searchsorted(names.to_numpy(), paths["formula"].to_numpy())
    positional = paths.select("token_start", "n_tokens").unique().sort("token_start")
    starts, lengths = (positional[k].to_numpy() for k in ("token_start", "n_tokens"))
    tok = np.concatenate([np.load(bank / "sp_tok.npy", mmap_mode="r") for bank in BANKS])
    off = np.r_[0, np.cumsum(lengths)]
    flat = np.concatenate([tok[a:a + n] for a, n in zip(starts, lengths, strict=True)])
    assert (flat[off[:-1]] == vocab.bos).all() and (flat[off[1:] - 1] == vocab.eos).all()
    sp = np.searchsorted(starts, paths["token_start"].to_numpy())
    store = SimpleNamespace(tok=flat, off=off)
    native, batches = read_requests(model, store, sp, paths["bag"].to_numpy(), groups["spectra"].to_list(),
                                    forms, hypothesis, vocab, device)
    paths = paths.with_columns(q=pl.Series(native)).drop("bag", "token_start", "n_tokens")
    unique = paths.select("formula", "drawing_id").with_columns(sp=pl.Series(sp)).unique().sort("formula")
    offsets = unique["sp"].to_numpy()
    assignment = np.searchsorted([b.length for b in BUCKETS], lengths[offsets])
    formula_ids = np.searchsorted(names.to_numpy(), unique["formula"].to_numpy())
    vals = np.full(len(unique), np.nan, np.float32)
    for b, bucket in enumerate(BUCKETS):
        selected = np.flatnonzero(assignment == b)
        for lo in range(0, len(selected), bucket.rows):
            ix = selected[lo:lo + bucket.rows]
            owners, inverse = np.unique(formula_ids[ix], return_inverse=True)
            formula = torch.as_tensor(forms[owners], device=device)
            tokens = np.full((len(ix), bucket.length), vocab.pad, np.int64)
            for row, p in zip(tokens, offsets[ix], strict=True):
                a, z = off[p:p + 2]
                row[:z - a] = flat[a:z]
            args = [(torch.as_tensor(tokens, device=device), torch.as_tensor(inverse, device=device))]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                memory, mask = model.encode_formula(formula)
            vals[ix] = -read(model, args, formula, memory, mask)[:, 0].cpu().numpy()
    assert np.isfinite(vals).all()
    formula_only = unique.drop("sp").with_columns(q0=pl.Series(vals))
    assert not formula_only.select("formula", "drawing_id").is_duplicated().any()
    return paths.join(formula_only, on=["formula", "drawing_id"], validate="m:1"), batches


def score(arm):
    binding = bound_inputs()
    untouched = arm in ("origin", "origin118")
    checkpoint = ORIGIN if untouched else ROOT / f"{arm}.pt"
    digest = file_digest(checkpoint)
    expected = ({"sha256": json.loads((ROOT / "embargo_audit.json").read_text())["checkpoint_sha256"],
                 "bytes": checkpoint.stat().st_size} if untouched else
                json.loads((ROOT / f"{arm}.json").read_text())["checkpoint"])
    if digest != expected:
        raise ValueError(f"Checkpoint digest mismatch: {arm}")
    device = torch.device("cuda")
    model, vocabulary = load(device, checkpoint, peaks=None if arm == "origin118" else 64)
    if arm == "origin118" and model.config.peaks != 118:
        raise ValueError("Untouched checkpoint does not have the released 118-peak quota")
    model.eval()
    vocab = Vocab(vocabulary)
    with torch.inference_mode():
        rows, batches = read_w1(model, vocab, device)
        rows.select(*KEYS, "q_fp32").write_parquet(ROOT / f"{arm}_q.parquet")
        slots = slot_scores(rows.with_columns(score_order(rows, "q_fp32")))
        slots.select(*SLOT_KEYS, "score", arm=pl.lit(arm)).write_parquet(ROOT / f"{arm}_slots.parquet")
        diagnostics = {}
        if arm != "origin118":
            pairs, diagnostic_batches = read_pairs(model, vocab, device)
            pairs.write_parquet(ROOT / f"{arm}_pairs.parquet")
            diagnostics = {"diagnostic_paths": len(pairs), "diagnostic_batches": diagnostic_batches}
    return {"arm": arm, "checkpoint": digest, "peaks": model.config.peaks,
            "read_paths": binding["read_paths"], "batches": batches, **diagnostics,
            "gpu_peak_bytes": torch.cuda.max_memory_allocated()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    stage = ap.add_mutually_exclusive_group(required=True)
    stage.add_argument("--prepare", action="store_true")
    stage.add_argument("--score", choices=("origin", "mle", "listwise", "origin118"))
    args = ap.parse_args()
    started = time.perf_counter()
    with usage.Scope() as scope:
        result = prepare() if args.prepare else score(args.score)
    result |= {"wall_s": time.perf_counter() - started, "usage": scope.report()}
    path = MANIFEST if args.prepare else ROOT / f"{args.score}_read.json"
    with path.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(json.dumps({k: v for k, v in result.items() if k != "sources"}))
