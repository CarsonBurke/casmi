"""Bind a published training round to the graph judge or its native per-token PairTable.

The physical drawing and ordered corpus spectrum rows identify a scored observation. A caller may
rank complete graph rosters without token features. A token-side read keeps only lists with one
readable positive and one or more readable negatives; every omitted drawing remains in the ledger.

In an integrated checkout all entry points run in one environment. During concurrent development,
prepare/graph_roster use this checkout's src. For read/pair_table/minibatch use the c2-rank checkout's
src first on PYTHONPATH alongside the project root. These consumers take the frozen side on disk
and have no dependency on casmi.hardneg. Use python -m scripts.hardneg.judge with each environment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import time
from functools import partial
from pathlib import Path

import numpy as np
import polars as pl

IDENTITY = ["bag_id", "metric_key"]
PHYSICAL = [*IDENTITY, "smiles"]


def training_view(root: Path, iterations: list[int], bag_ids: list[str] | None = None):
    """Return native measured bags and their one-per-metric-key drawing rows, ready for a graph reader."""
    from casmi.hardneg import training_bags, training_pairs

    bags = training_bags(root, iterations, bag_ids).collect().sort("bag_id").with_row_index("bag")
    pairs = (
        training_pairs(root, iterations, bag_ids)
        .join(bags.lazy().select("bag_id", "bag", "formula"), on="bag_id", validate="m:1")
        .with_columns(hypothesis=pl.coalesce("native_hypothesis_formula", "candidate_formula"))
        .sort("bag", "metric_key")
        .collect()
    )
    if not pairs.height or pairs.select(pl.struct(IDENTITY).is_duplicated().any()).item():
        raise ValueError("expected distinct nonempty measured training identities")
    if pairs.group_by("bag_id").agg(pl.col("is_true").sum()).filter(pl.col("is_true") != 1).height:
        raise ValueError("every bag must retain one measured target")
    return bags, pairs


def graph_roster(root: Path, iterations: list[int], bag_ids: list[str] | None = None, workers: int = 4):
    """Resolve one shared drawn-graph SID per physical spelling, including targets and novel writer rivals.

    Return (bags, pairs, CSR graph store). The caller indexes graphs.columns() by pairs.graph_sid and
    SpectrumStore by bags.spectra. Source ranks, margins and token features are unnecessary.
    """
    bags, pairs = training_view(root, iterations, bag_ids)
    rows, cache = bind_graphs(pairs, workers)
    return bags, rows, cache


def bind_graphs(pairs: pl.DataFrame, workers: int = 4):
    """Bind a snapshot's exact input drawings to the registered graph arrays, once per unique drawing."""
    from casmi.structure.graph import graph_cache

    drawings = pairs.select("smiles").unique().sort("smiles")
    cache = graph_cache()
    drawings = drawings.with_columns(
        verified_sid=pl.Series(cache.rows(drawings["smiles"], workers), dtype=pl.UInt64)
    )
    pairs = pairs.join(drawings, on="smiles", validate="m:1", maintain_order="left")
    if pairs.filter(
        pl.col("graph_sid").is_not_null() & (pl.col("graph_sid") != pl.col("verified_sid"))
    ).height:
        raise ValueError("producer graph SID disagrees with the registered physical drawing")
    cols = cache.columns()
    graph_status = cols["status"][pairs["verified_sid"].to_numpy()]
    return (
        pairs.drop("graph_sid")
        .rename({"verified_sid": "graph_sid"})
        .with_columns(graph_available=pl.Series(graph_status == 0)),
        cache,
    )


def feedback(pairs: pl.DataFrame, scores: pl.DataFrame, checkpoint: str) -> pl.DataFrame:
    """Bind externally computed scores to exactly their source drawing and list; return rank and signed margin."""
    if not checkpoint:
        raise ValueError("the scoring checkpoint identifier is required")
    if pairs.select(pl.struct(IDENTITY).is_duplicated().any()).item():
        raise ValueError("each query must have one candidate per metric identity")
    if "model_id" not in scores or not scores["model_id"].eq(checkpoint).fill_null(False).all():
        raise ValueError("score rows must identify their actual frozen model")
    if scores.select(pl.struct(PHYSICAL).is_duplicated().any()).item():
        raise ValueError("multiple scores for one drawing")
    scored = pairs.select(*PHYSICAL, "is_true").join(
        scores.select(*PHYSICAL, "score"), on=PHYSICAL, how="left"
    )
    if len(scored) != len(scores) or not scored["score"].is_finite().all() or scored["score"].null_count():
        raise ValueError("scores must identify exactly the finite native physical roster")
    positives = scored.filter("is_true").select("bag_id", true_score="score")
    if positives["bag_id"].n_unique() != len(positives) or len(positives) != scored["bag_id"].n_unique():
        raise ValueError("require one scored positive for each bag")
    return (
        scored.join(positives, on="bag_id", validate="m:1")
        .sort(["bag_id", "score", "metric_key"], descending=[False, True, False])
        .with_columns(
            rank=pl.int_range(1, pl.len() + 1, dtype=pl.UInt32).over("bag_id"),
            score_margin=pl.col("score") - pl.col("true_score"),
            model_id=pl.lit(checkpoint),
        )
    )


def readable(pairs: pl.DataFrame, mask: np.ndarray) -> pl.DataFrame:
    """Retain usable complete training lists while preserving original physical-feature indices."""
    if len(mask) != len(pairs):
        raise ValueError("feature availability has a different row count from the snapshot")
    if "feature_row" in pairs:
        if not np.array_equal(pairs["feature_row"].to_numpy(), np.arange(len(pairs))):
            raise ValueError("signed feature_row does not match storage order")
    else:
        pairs = pairs.with_row_index("feature_row")
    return pairs.filter(pl.Series(mask)).filter(
        (pl.col("is_true").sum().over("bag_id") == 1) & (pl.len().over("bag_id") >= 2)
    )


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


SIDE_INPUTS = (
    "pairs.parquet",
    "bags.parquet",
    "cands/cands.parquet",
    "cands/c_sp.npy",
    "cands/sp_off.npy",
    "cands/sp_tok.npy",
    "cands/vocab.json",
)
SIDE_OUTPUTS = ("tok.npy", "tok_off.npy")


def _read_binding(side):
    if (side / "RETIRED.json").exists() or (side.parent / "RETIRED.json").exists():
        raise ValueError("this side was retired before training use")
    read = side / "read"
    binding = json.loads((read / "read.json").read_text())
    for root, field, names in ((side, "inputs", SIDE_INPUTS), (read, "outputs", SIDE_OUTPUTS)):
        if set(binding[field]) != set(names) or any(
            _digest(root / name) != binding[field][name] for name in names
        ):
            raise ValueError("TokenReader binding disagrees with its ordered side inputs or feature outputs")
    return binding


def pair_table(side: Path, device="cpu"):
    """Return the actual c2-rank PairTable and aligned eligible roster for a frozen TokenReader side.

    Side layout follows c2tables with an atomic read/ directory holding tok.npy and tok_off.npy. A binding
    pins feature order and physical candidates so another scorer's arrays cannot silently be substituted.
    """
    from casmi.aligned.head import PairTable

    from casmi.aligned.score import Candidates

    _read_binding(side)
    pairs = pl.read_parquet(side / "pairs.parquet")
    store = Candidates(side / "cands")
    terms = np.load(side / "read" / "tok.npy", mmap_mode="r")
    off = np.load(side / "read" / "tok_off.npy", mmap_mode="r")
    if (
        terms.ndim != 2
        or terms.shape[1] != 2
        or len(off) != len(pairs) + 1
        or off[0]
        or off[-1] != len(terms)
    ):
        raise ValueError("invalid native per-token term arrays")
    lengths = np.diff(off)
    if (lengths <= 0).any():
        raise ValueError("native token lengths must include an end token")
    finite = np.logical_and.reduceat(np.isfinite(terms).all(axis=1), off[:-1])
    if "strict_provenance" in pairs:
        if not pairs["strict_provenance"].all():
            raise ValueError("cannot mix strict and ordinary lists in one native side")
        finite = (
            pairs.with_columns(_finite=pl.Series(finite))
            .select(eligible=pl.col("_finite").all().over("bag_id") & pl.col("strict_eligible"))["eligible"]
            .to_numpy()
        )
    valid = readable(pairs, finite)
    table = PairTable.of(terms, off, store.tok, store.off, store.sp[pairs["c"].to_numpy()], device)
    return valid, table


def native_batch(table, rows: pl.DataFrame, model, *, kind=None):
    """Score a batch of complete lists with the actual c2 Judge. Its list_loss takes this returned tuple."""
    import torch

    bag = rows["bag_id"].to_numpy()
    if not len(bag) or not rows["bag_id"].is_sorted():
        raise ValueError("native training batches require nonempty contiguous lists sorted by bag_id")
    starts = np.flatnonzero(np.r_[True, bag[1:] != bag[:-1]])
    target = rows["is_true"].to_numpy()
    sizes = np.diff(np.r_[starts, len(bag)])
    if (sizes < 2).any() or not (np.add.reduceat(target.astype(int), starts) == 1).all():
        raise ValueError("each native list requires a measured target and at least one rival")
    device = table.off.device
    indices = torch.tensor(rows["feature_row"].to_numpy(), dtype=torch.long, device=device)
    group = torch.tensor(np.repeat(np.arange(len(starts)), sizes), dtype=torch.long, device=device)
    labels = torch.tensor(target, device=device)
    scores = model(*table.gather(indices), len(bag), group, kind=kind, ids=indices)
    return scores, group, labels, len(starts)


def _read_cpu(model, plan, store):
    """The native TokenScorer on a small CPU slice, excluding unused CUDA-graph pad rows and slots."""
    from casmi.aligned.score import BUCKETS, ScoreShape, TokenScorer
    from casmi.aligned.writer import EVIDENCE

    read = TokenScorer(model)
    lengths = np.diff(store.off)[plan.spelling] - 1
    off = np.cumsum(np.r_[0, lengths], dtype=np.int64)
    out = np.full((off[-1], 2), np.nan, dtype=np.float16)
    batches = 0
    for bucket, buf, records in plan.batches:
        views = ScoreShape(BUCKETS[bucket], model.config).views(buf)
        owner = views["owner"][: len(records)]
        slots = int(owner.max()) + 1
        tokens = views["tokens"][: len(records), : int(lengths[records].max()) + 1]
        got = read(tokens, owner, views["formula"][:slots], {k: views[k][:slots] for k in EVIDENCE}).numpy()
        at = np.arange(got.shape[1])
        live = at < lengths[records, None]
        out[(off[records, None] + at)[live]] = got[live]
        batches += 1
    return out, off, batches


def read_terms(side: Path, checkpoint: Path, device_name: str = "cuda"):
    """Concurrent retries share the same atomic, checksum-verified native feature directory."""
    from casmi.cache import locked

    with locked(side / ".read.lock"):
        return _read_terms_locked(side, checkpoint, device_name)


def _read_terms_locked(side: Path, checkpoint: Path, device_name: str):
    """Run c2's production TokenReader on *this* prepared training side. Called only in an allocated GPU job."""
    import inspect

    import torch

    from casmi.aligned.pack import Acquired
    from casmi.aligned.score import Candidates, TokenReader, _cuda, load, plan
    from casmi.denovo.tokens import Vocab
    from casmi.inverse.annotate import formula_counts
    from casmi.spectra import SpectrumStore

    if (side / "RETIRED.json").exists() or (side.parent / "RETIRED.json").exists():
        raise ValueError("this side was retired before training use")
    binding = {name: _digest(side / name) for name in SIDE_INPUTS}
    checkpoint_hash = _digest(checkpoint / "best.pt")
    code = Path(inspect.getfile(TokenReader)).parent
    runtime = {name: _digest(code / (name + ".py")) for name in ("score", "writer", "pack", "wdata")}
    runtime["adapter"] = _digest(Path(__file__))
    destination = side / "read"
    if destination.exists():
        saved = _read_binding(side)
        if (
            saved["checkpoint_sha256"] != checkpoint_hash
            or saved["device"] != device_name
            or saved["runtime"] != runtime
        ):
            raise ValueError("existing native feature table belongs to another checkpoint")
        return saved

    if device_name == "cuda":
        model, state, device = _cuda(checkpoint)
    elif device_name == "cpu":
        device = torch.device("cpu")
        model, state = load(checkpoint, device)
    else:
        raise ValueError("choose cpu or cuda for the native token reader")
    bag_rows = pl.read_parquet(side / "bags.parquet").sort("bag")
    pairs = pl.read_parquet(side / "pairs.parquet")
    if not pairs["bag"].is_sorted() or not pairs.height:
        raise ValueError("TokenReader expects nonempty input grouped by bag")
    lists = bag_rows["spectra"].to_list()
    flat = np.concatenate([np.asarray(rows, np.int64) for rows in lists])
    # Acquire each physical spectrum once even when multiple registered bags share that measurement.
    scans, inv = np.unique(flat, return_inverse=True)
    acq = Acquired.of(SpectrumStore(), scans, Vocab(tuple(state["vocab"])))
    observed = hashlib.sha256()
    for values in (scans, acq.peak_off, acq.p_mz, acq.p_w, acq.s_adduct, acq.s_ce, acq.s_pmz):
        observed.update(np.ascontiguousarray(values).tobytes())
    offsets = np.cumsum([0, *(len(rows) for rows in lists)])
    own = {int(b): inv[a:z] for b, a, z in zip(bag_rows["bag"], offsets[:-1], offsets[1:], strict=True)}
    bag = pairs["bag"].to_numpy()
    changes = np.flatnonzero(np.r_[True, bag[1:] != bag[:-1], True])
    store = Candidates(side / "cands")
    formulas = pairs["hypothesis"].to_list()
    start = time.monotonic()
    with torch.inference_mode():
        p = plan(
            acq,
            model.config,
            store,
            pairs["c"].to_numpy(),
            changes,
            [own[int(b)] for b in bag[changes[:-1]]],
            formula_counts(formulas),
            random=False,
        )
        if not np.array_equal(p.table_row, np.arange(len(pairs))):
            raise ValueError("candidate reader requires a single spelling per pair")
        if device.type == "cuda":
            reader = TokenReader(model, device)
            terms, off = reader.read(p, store)
            batches, gpu_s = reader.batches, reader.gpu_s
        else:
            terms, off, batches = _read_cpu(model, p, store)
            gpu_s = 0.0

    with tempfile.TemporaryDirectory(dir=side) as stage:
        tmp = Path(stage) / "ready"
        tmp.mkdir()
        np.save(tmp / "tok.npy", terms)
        np.save(tmp / "tok_off.npy", off)
        outputs = {name: _digest(tmp / name) for name in SIDE_OUTPUTS}
        if checkpoint_hash != _digest(checkpoint / "best.pt") or binding != {
            name: _digest(side / name) for name in SIDE_INPUTS
        }:
            raise ValueError("candidate side or frozen checkpoint changed during token read")
        result = dict(
            inputs=binding,
            outputs=outputs,
            checkpoint_sha256=checkpoint_hash,
            runtime=runtime,
            acquisition_sha256=observed.hexdigest(),
            step=state["step"],
            pairs=len(pairs),
            targets=int(off[-1]),
            device=device_name,
            batches=batches,
            gpu_s=gpu_s,
            read_wall_s=time.monotonic() - start,
        )
        (tmp / "read.json").write_text(json.dumps(result, indent=2) + "\n")
        tmp.rename(destination)
    return result


def archived_spellings(drawings, own_path: Path, pool_path: Path, contests: Path, vocab):
    """Gather original C5 spelling bytes for these exact drawn strings from the three signed score archives."""
    own = pl.scan_parquet(own_path).select(
        smiles="scored_smiles", native_row="archive_row", origin=pl.lit("own")
    )
    search = pl.scan_parquet(pool_path).select(
        "smiles",
        "native_row",
        origin=pl.col("source").replace_strict({"search_pool": "reach", "formula_isomer": "catalogue"}),
    )
    selected = (
        pl.concat([own, search], how="vertical_relaxed")
        .join(drawings.select("smiles").lazy(), on="smiles", how="semi")
        .sort("smiles", "origin", "native_row")
        .unique("smiles", keep="first")
        .collect()
    )
    out = {}
    for (origin,), rows in selected.group_by("origin"):
        path = contests / origin
        directory = path / "spelled" if origin == "own" else contests / (origin + "_rows")
        if tuple(json.loads((directory / "vocab.json").read_text())["tokens"]) != vocab.tokens:
            continue
        off = np.load(path / "off.npy", mmap_mode="r")
        tok = np.load(path / "tok.npy", mmap_mode="r")
        for smiles, r in rows.select("smiles", "native_row").iter_rows():
            seq = tok[off[r] : off[r + 1]]
            if int(seq[0]) != vocab.bos or int(seq[-1]) != vocab.eos or vocab.decode(seq) != smiles:
                raise ValueError("native spelling row does not bind its exact scored SMILES")
            out[smiles] = seq
    return out


def _encode_missing(drawings, vocab):
    result = []
    for smiles in drawings:
        try:
            seq = vocab.encode(smiles)
        except AssertionError:  # The tokenizer rejects unrepresentable literal characters.
            seq = None
        result.append((None if seq is None else seq.astype(np.uint8).tobytes(),))
    return result


def literal_spellings(store, smiles, vocab):
    """Return exact BOS..EOS uint8 arrays (or None) by literal spelling, using the shared vocabulary cache."""
    from casmi.cache import cached_values

    strings = list(dict.fromkeys(smiles))
    if not strings:
        return {}
    if len(vocab.tokens) > 256:
        raise ValueError("native packed vocabulary exceeds a byte")
    vocab_hash = hashlib.sha256(json.dumps(vocab.tokens, separators=(",", ":")).encode()).hexdigest()
    table = cached_values(
        Path(store) / "spellings" / ("literal-v1-" + vocab_hash),
        strings,
        partial(_encode_missing, vocab=vocab),
        {"tokens": pl.Binary},
        workers=1,
    )
    results = {}
    for text, packed in table.iter_rows():
        seq = None if packed is None else np.frombuffer(packed, np.uint8)
        if seq is not None and (
            len(seq) < 2 or seq[0] != vocab.bos or seq[-1] != vocab.eos or vocab.decode(seq) != text
        ):
            raise ValueError("cached lexical tokens disagree with their physical drawing")
        results[text] = seq
    if results.keys() != set(strings):
        raise ValueError("incomplete lexical cache response")
    return results


def prepare_side(
    store: Path,
    iterations: list[int],
    out: Path,
    vocab_dir: Path,
    bag_ids: list[str] | None = None,
    max_rivals: int | None = None,
    archives: tuple[Path, Path, Path] | None = None,
    excluded_keys: list[str] | None = None,
    physical_roster: tuple[pl.DataFrame, pl.DataFrame] | None = None,
    declared_pool: bool = False,
    stored_tokens: dict | None = None,
):
    """Write one physical spelling per distinct drawing for this snapshot, without reparsing molecular graphs.

    The ledger chooses the actual drawing. Tokenization preserves that spelling verbatim; unsupported drawings
    remain graph-reader inputs and are counted outside the token arm. The native vocabulary ABI names the
    supplied first spelling 'canonical'. We do not canonicalize again or replace a historical physical drawing.
    """
    from casmi.denovo.tokens import Vocab

    bags, graph_rows = (
        training_view(store, iterations, bag_ids) if physical_roster is None else physical_roster
    )
    if excluded_keys is not None:
        if graph_rows.filter(pl.col("is_true") & pl.col("metric_key").is_in(excluded_keys)).height:
            raise ValueError("a selected training target is embargoed")
        graph_rows = graph_rows.filter(~pl.col("metric_key").is_in(excluded_keys))
    vocab = Vocab(tuple(json.loads((vocab_dir / "vocab.json").read_text())["tokens"]))
    physical = graph_rows.select("smiles", "metric_key").unique().sort("smiles")
    if physical["smiles"].n_unique() != len(physical):
        raise ValueError("same drawing has conflicting metric identity")
    if len(vocab.tokens) > 256:
        raise ValueError("native packed vocabulary exceeds a byte")

    cached = archived_spellings(physical, *archives, vocab) if archives is not None else {}
    if stored_tokens is not None:
        cached.update(stored_tokens)
    # Every genuinely new lexical drawing is memoized once in the vocabulary's shared ledger cache.
    # Physical bytes already available from an upstream archive take precedence and need no local copy.
    missing = [smiles for smiles in physical["smiles"] if smiles not in cached]
    recovered = literal_spellings(store, missing, vocab)
    tokens = []
    supported = []
    for smiles in physical["smiles"]:
        seq = cached[smiles] if smiles in cached else recovered[smiles]
        ok = seq is not None and len(seq) <= 162
        supported.append(ok)
        if ok:
            tokens.append(seq)
    available = physical.filter(pl.Series(supported)).with_row_index("c")
    if not len(available):
        raise ValueError("no supplied structure spellings can be read in this vocabulary")
    token_rows = graph_rows.join(
        available, on=["smiles", "metric_key"], how="left", validate="m:1", maintain_order="left"
    )
    available_rows = (token_rows["c"].is_not_null() & token_rows["hypothesis"].is_not_null()).to_numpy()
    if declared_pool:
        token_rows = token_rows.filter(pl.Series(available_rows))
    else:
        token_rows = readable(token_rows, available_rows).drop("feature_row")
    if max_rivals is not None:
        if max_rivals < 1:
            raise ValueError("max_rivals must allow at least one rival")
        # Interleave physical proposal sources before the optional independent minibatch-size cut.
        rivals = (
            token_rows.filter(~pl.col("is_true"))
            .sort("bag", "source", "metric_key")
            .with_columns(pos=pl.int_range(pl.len()).over(["bag", "source"]))
        )
        rivals = (
            rivals.sort("bag", "pos", "source", "metric_key").group_by("bag").head(max_rivals).drop("pos")
        )
        token_rows = pl.concat([token_rows.filter("is_true"), rivals.select(token_rows.columns)]).sort(
            "bag", "metric_key"
        )
    if not len(token_rows):
        raise ValueError("no native token-readable target and rival share a training bag")
    bag_rows = bags.join(token_rows.select("bag").unique(), on="bag", how="semi").sort("bag")
    if out.exists():
        raise FileExistsError(f"use a new side path for a different snapshot: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as staging:
        ready = Path(staging) / "side"
        side = ready / "cands"
        side.mkdir(parents=True)
        available.select(
            "smiles", "metric_key", ik14="metric_key", canonical=pl.lit(True), spellings=pl.lit(1)
        ).write_parquet(side / "cands.parquet")
        np.save(side / "c_sp.npy", np.arange(len(available) + 1, dtype=np.int64))
        np.save(side / "sp_off.npy", np.cumsum([0, *map(len, tokens)], dtype=np.int64))
        np.save(side / "sp_tok.npy", np.concatenate(tokens))
        (side / "vocab.json").write_text((vocab_dir / "vocab.json").read_text())
        token_rows.with_columns(spelling=pl.col("c")).write_parquet(ready / "pairs.parquet")
        bag_rows.write_parquet(ready / "bags.parquet")
        result = {
            "iterations": iterations,
            "max_rivals": max_rivals,
            "archived_spelling_drawings": len(cached),
            "ledger_spelling_drawings": len(recovered),
            "bags_graph": len(bags),
            "pairs_graph": len(graph_rows),
            "pairs_readable": len(token_rows),
            "bags_readable": len(bag_rows),
            "unique_drawings": len(physical),
            "unique_readable_drawings": len(available),
        }
        (ready / "prepare.json").write_text(json.dumps(result, indent=2) + "\n")
        ready.rename(out)
    return result


def update_mini(side: Path, out: Path):
    """Publish a frozen native update, checking checkpoint and feedback bytes on repeat."""
    from casmi.cache import locked

    out.parent.mkdir(parents=True, exist_ok=True)
    with locked(out.parent / ("." + out.name + ".update.lock")):
        if out.exists():
            info = json.loads((out / "receipt.json").read_text())
            _read_binding(side)
            if (
                info["native_input_receipt"] != _digest(side / "read/read.json")
                or info["model_id"] != "native-judge:" + _digest(out / "judge.pt")
                or info["feedback_sha256"] != _digest(out / "feedback.parquet")
            ):
                raise ValueError("native update no longer matches its inputs or frozen outputs")
            return info
        with tempfile.TemporaryDirectory(dir=out.parent) as staging:
            ready = Path(staging) / "ready"
            result = _update_mini(side, ready)
            (ready / "receipt.json").write_text(json.dumps(result, indent=2) + "\n")
            ready.rename(out)
        return result


def _update_mini(side: Path, out: Path):
    """One actual listwise update on a complete, task-sized native token minibatch and its scored feedback."""
    import inspect

    import torch
    from casmi.aligned.head import Judge, list_loss

    rows, table = pair_table(side, device="cpu")
    if not len(rows):
        raise ValueError("no readable measured list for a native update")
    vocab = json.loads((side / "cands/vocab.json").read_text())["tokens"]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        model = Judge(len(vocab), d=32, heads=4, layers=1, hidden=32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    initial, group, target, n = native_batch(table, rows, model)
    before = list_loss(initial, group, target, n)
    optimizer.zero_grad(set_to_none=True)
    before.backward()
    grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 10))
    optimizer.step()
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "judge.pt"
    torch.save(
        dict(
            model=model.state_dict(),
            config={"vocab": len(vocab), "d": 32, "heads": 4, "layers": 1, "hidden": 32},
            native_read=_digest(side / "read/read.json"),
            updates=1,
        ),
        checkpoint,
    )
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    frozen = Judge(**state["config"]).eval()
    frozen.load_state_dict(state["model"])
    with torch.no_grad():
        logits, group, target, n = native_batch(table, rows, frozen)
        after = list_loss(logits, group, target, n)
    model_id = "native-judge:" + _digest(checkpoint)
    scores = rows.select(PHYSICAL).with_columns(score=pl.Series(logits.numpy()), model_id=pl.lit(model_id))
    fb = feedback(rows, scores, model_id)
    fb.write_parquet(out / "feedback.parquet")
    result = dict(
        before=float(before.detach()),
        after=float(after),
        gradient_norm=grad,
        groups=n,
        pairs=len(rows),
        targets=table.terms.shape[0],
        model_id=model_id,
        feedback_sha256=_digest(out / "feedback.parquet"),
        native_input_receipt=_digest(side / "read/read.json"),
        head_sha256=_digest(Path(inspect.getfile(Judge))),
    )
    return result


def main():
    cmd = argparse.ArgumentParser(description=__doc__)
    sub = cmd.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("store", type=Path)
    prep.add_argument("side", type=Path)
    prep.add_argument("vocab", type=Path)
    prep.add_argument("--iterations", type=int, nargs="+", required=True)
    prep.add_argument(
        "--max-rivals", type=int, help="optional deterministic per-list cut for a task-priced CPU read"
    )
    prep.add_argument(
        "--archives",
        type=Path,
        nargs=3,
        metavar=("OWN_ROWS", "SEARCH_POOL", "CONTESTS"),
        help="reuse the original physical spelling arrays",
    )
    prep.add_argument("--bags", type=Path, help="optional parquet with bag_id")
    read = sub.add_parser("read")
    read.add_argument("side", type=Path)
    read.add_argument("checkpoint", type=Path)
    read.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    step = sub.add_parser("minibatch")
    step.add_argument("side", type=Path)
    step.add_argument("out", type=Path)
    args = cmd.parse_args()
    from casmi.usage import Scope

    with Scope() as scope:
        if args.action == "prepare":
            ids = pl.read_parquet(args.bags, columns=["bag_id"])["bag_id"].to_list() if args.bags else None
            result = prepare_side(
                args.store, args.iterations, args.side, args.vocab, ids, args.max_rivals, args.archives
            )
        elif args.action == "read":
            result = read_terms(args.side, args.checkpoint, args.device)
        else:
            result = update_mini(args.side, args.out)
    print(json.dumps({**result, "scope": scope.report()}, indent=2))


if __name__ == "__main__":
    main()
