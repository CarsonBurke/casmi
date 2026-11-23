"""Read the independent A′ writer on the release's actual first-50 placement inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parents[2]
DATA = (REPO / "data").resolve()
MAIN = DATA.parent
SRC = Path(os.environ.get("CASMI_APRIME_SRC", MAIN / ".worktrees/basin-relax/src"))
sys.path.insert(0, str(SRC))
from casmi.usage import Scope  # noqa: E402

MAN = DATA / "eval_lists/v1"
PUB = MAN / "q_aprime_step15000"
STUDY = DATA / "tmp/toys_20261119/astra/challenge_f0_placement"
OUT = STUDY / "cross_writer/scoring"
RUN = MAIN / "runs/aligned/ab/novel-z-a1"
C2 = DATA / "kaggle/casmi-writer-c2-insert/run"
PACK = DATA / "aligned/wpack2"
HOLDS = DATA / "aligned/holdouts"
SUB = DATA / "tmp/aligned_20261116/submit"
BANKS = [SUB / f"i_w1_{s}/work" / name for s in (0, 1) for name in ("cands", "written")]
KEY = ["qid", "drawing_id"]
EXPECTED = 1_098_864
SUBGROUP = 128


def digest(p):
    with Path(p).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dump(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def checkpoint(run):
    import torch

    state = torch.load(run / "best.pt", map_location="meta", mmap=True, weights_only=False)
    return {k: state.get(k) for k in ("config", "step", "holdout", "vocab")} | {
        "sha256": digest(run / "best.pt")
    }


def lineage():
    import torch
    from casmi.aligned.holdout import Holdout
    from casmi.aligned.pack import key_ids

    predecessor = MAIN / "runs/aligned/trunk-novel-z/step12000.pt"
    endpoint = RUN / "last.pt"
    branch = torch.load(endpoint, weights_only=False, mmap=True, map_location="meta")
    assert MAIN / branch["recipe"]["branch"] == predecessor
    hold = Holdout.read(HOLDS / "novel_z_a1.parquet")
    assert hold.digest == branch["holdout"]
    q = pl.read_parquet(PACK / "queries.parquet")
    m = pl.read_parquet(PACK / "molecules.parquet")
    dev = q.filter(pl.col("set") == "s1").join(m.select("mol_id", "key"), on="mol_id", validate="1:1")
    truth = pl.read_parquet(MAN / "queries.parquet")
    dev = dev.filter(pl.Series(~np.isin(key_ids(dev["key"]), hold.structures)))
    rr = [json.loads(v) for v in (RUN / "dev.jsonl").read_text().splitlines()]
    scores = [(v["step"], v["s1"]["slice"]["own"]["rr"]["sel"]) for v in rr]
    selected = max(scores, key=lambda entry: entry[1])
    assert selected[0] == branch["step"] == 15000
    source = [
        predecessor,
        endpoint,
        RUN / "best.pt",
        C2 / "best.pt",
        PACK / "build.json",
        PACK / "prior_key.npy",
        PACK / "queries.parquet",
        PACK / "molecules.parquet",
        DATA / "aligned/synth2/present.npy",
        HOLDS / "novel_z.parquet",
        HOLDS / "novel_z_a1.parquet",
        DATA / "tmp/basin_20261119/a1/focus.npy",
        OUT / "training_draws.npz",
    ]
    return {
        "full_state_checkpoint_parent": str(predecessor.relative_to(MAIN)),
        "selected_ema_checkpoint": str((RUN / "best.pt").relative_to(MAIN)),
        "selection": "Highest S1 own conditional ranking RR, averaged across e180 and other",
        "read_steps_and_rr": scores,
        "s1_eligible_by_holdout": len(dev),
        "eval_ids_seen_in_s1_eligible": len(set(truth["mol_id"]) & set(dev["mol_id"])),
        "eval_keys_seen_in_s1_eligible": sorted(set(truth["key"]) & set(dev["key"])),
        "sha256": {str(f.relative_to(MAIN)): digest(f) for f in source},
    }


def exposure(q, state):
    from casmi.aligned.holdout import Holdout
    from casmi.aligned.pack import key_ids

    parent = Holdout.read(HOLDS / "novel_z.parquet")
    child = Holdout.read(HOLDS / "novel_z_a1.parquet")
    trunk = checkpoint(MAIN / "runs/aligned/trunk-novel-z")
    assert state["holdout"] == child.digest and trunk["holdout"] == parent.digest
    assert np.array_equal(child.structures, parent.structures) and np.array_equal(child.prior, parent.prior)
    keys = key_ids(q["key"])
    all_prior = np.load(PACK / "prior_key.npy", mmap_mode="r")
    irows = np.flatnonzero(np.isin(all_prior, keys))
    found = all_prior[irows]
    # The original full synth store plus the released replacement indices define A′'s eligible row set.
    focus = np.load(DATA / "tmp/basin_20261119/a1/focus.npy")
    ok = np.load(DATA / "aligned/synth2/ok.npy", mmap_mode="r")[irows].astype(bool)
    ok |= np.isin(irows, focus)
    prior = found[~np.isin(found, child.prior)]
    syn = found[ok & ~np.isin(found, child.synth)]
    base = pl.read_parquet(STUDY / "exposure.parquet").select(
        "qid", "key", "c2_measured_member", "c2_scan", "c2_mirror"
    )
    lookup = (
        q.select("qid", "key", "cls", "pool")
        .join(base, on=["qid", "key"], validate="1:1")
        .with_columns(
            prior_eligible=pl.Series(np.isin(keys, prior)),
            synth_eligible=pl.Series(np.isin(keys, syn)),
            in_restored=pl.Series(np.isin(keys, found[np.isin(irows, focus)])),
            formal_structure=pl.Series(np.isin(keys, key_ids(child.table.filter(kind="structure")["key"]))),
            held_structure_or_twin=pl.Series(np.isin(keys, child.structures)),
        )
    )
    assert not lookup["c2_measured_member"].any() and lookup["c2_scan"].sum() == 0
    assert len(focus) == 39334
    added = pl.read_parquet(PACK / "prior_added.parquet", columns=["key", "set"]).filter(
        pl.col("set") == "eval"
    )
    lookup = lookup.with_columns(prior_added=pl.col("key").is_in(added["key"].implode()))
    lookup.write_parquet(OUT / "exposure.parquet")
    return {
        "trunk": trunk["sha256"],
        "trunk_step": trunk["step"],
        "trunk_holdout": parent.digest,
        "branch_holdout": child.digest,
        "restored_neighbour_rows": len(focus),
        "eligible_is_not_sampled": True,
        "physical_lookups": len(irows),
        "by_class_source": lookup.group_by("pool", "cls")
        .agg(pl.len(), pl.exclude("qid", "key", "cls", "pool").sum())
        .sort("pool", "cls")
        .to_dicts(),
    }


def pair_manifest(q):
    cols = [
        "qid",
        "drawing_id",
        "ik14",
        "source",
        "metric_key",
        "admitted50",
        "formula",
        "q_cond",
        "q_smiles",
        "q_drawing_matches_key",
    ]
    rows = pl.read_parquet(MAN / "rows.parquet", columns=cols).with_columns(
        bank=((pl.col("qid") % 2) * 2 + (pl.col("source") == "written").cast(pl.UInt32)).cast(pl.UInt8),
    )
    listed = rows.filter(pl.col("source") == "listed").drop_nulls("metric_key")
    new = (
        rows.filter((pl.col("source") == "written") & pl.col("admitted50"))
        .drop_nulls("metric_key")
        .join(
            listed.select("qid", "metric_key").unique(),
            on=["qid", "metric_key"],
            how="anti",
        )
    )
    formulas = (
        new.select("qid", "formula")
        .drop_nulls()
        .unique()
        .join(listed.select("qid", "formula").unique(), on=["qid", "formula"], how="semi")
    )
    assert formulas["qid"].n_unique() == len(formulas) == 2741
    assert (
        formulas.join(q.select("qid", "w1_formula"), on="qid")
        .filter(pl.col("formula") != pl.col("w1_formula"))
        .is_empty()
    )
    inputs = pl.concat(
        [t.join(formulas, on=["qid", "formula"], how="semi") for t in (listed, new)]
    ).drop_nulls(KEY)
    possible = (
        rows.filter(pl.col("q_smiles").is_not_null())
        .select("drawing_id", "ik14", "bank")
        .sort("drawing_id", "bank", "ik14")
        .unique("drawing_id", keep="first", maintain_order=True)
    )
    references = []
    offsets = 0
    bank_hash = []
    for i, bank in enumerate(BANKS):
        bank_hash.append({p.name: digest(p) for p in sorted(bank.iterdir()) if p.is_file()})
        table = pl.read_parquet(bank / "cands.parquet", columns=["ik14", "canonical"]).with_row_index("crow")
        csp = np.load(bank / "c_sp.npy", mmap_mode="r")
        spoff = np.load(bank / "sp_off.npy", mmap_mode="r")
        assert np.array_equal(np.diff(csp), table["canonical"].to_numpy().astype(int))
        x = possible.filter(pl.col("bank") == i).join(table, on="ik14", how="left", validate="m:1")
        assert x["canonical"].all() and x["crow"].null_count() == 0
        sp = csp[x["crow"].to_numpy()]
        references.append(
            x.select("drawing_id").with_columns(
                token_start=pl.Series((spoff[sp] + offsets).astype(np.int64)),
                n_tokens=pl.Series((spoff[sp + 1] - spoff[sp]).astype(np.uint16)),
            )
        )
        offsets += int(spoff[-1])
    pairs = (
        inputs.group_by(KEY)
        .agg(
            pl.col("q_drawing_matches_key").any().alias("usable_identity"),
            pl.col("q_cond").filter(pl.col("q_drawing_matches_key")).drop_nulls().first().alias("native_q"),
        )
        .join(pl.concat(references), on="drawing_id", how="left", validate="m:1")
        .sort(KEY)
    )
    assert (
        len(pairs) == EXPECTED
        and len(pairs.drop_nulls("native_q").filter(pl.col("token_start").is_null())) == 0
    )
    groups = (
        pairs.group_by("qid")
        .agg(pl.len().alias("pairs"))
        .join(q.select("qid", "pool", "w1_formula", "q_spectra"), on="qid")
        .sort("pool", "pairs", "qid")
    )
    groups = (
        groups.with_columns(profile=pl.int_range(pl.len()).over("pool") % 16 == 0)
        .sort("qid")
        .with_row_index("bag")
    )
    assert groups["w1_formula"].null_count() == 0
    groups.write_parquet(OUT / "bags.parquet")
    pairs = pairs.join(
        groups.select("qid", "bag", "profile"), on="qid", maintain_order="left", validate="m:1"
    )
    pairs.write_parquet(OUT / "inputs.parquet")
    sizes = (
        pairs.group_by("profile")
        .agg(
            pl.len(),
            pl.col("token_start").count().alias("spelled"),
            pl.col("native_q").count().alias("own_finite"),
            pl.col("qid").n_unique().alias("bags"),
        )
        .to_dicts()
    )
    return groups, {
        "input": digest(OUT / "inputs.parquet"),
        "bags": digest(OUT / "bags.parquet"),
        "banks": bank_hash,
        "splits": sizes,
        "identity_excluded": int((~pairs["usable_identity"]).sum()),
        "reused_spelling_own_missing": pairs.filter(
            pl.col("token_start").is_not_null() & pl.col("native_q").is_null()
        ).height,
    }


def ce_flags():
    from casmi.spectra import SpectrumStore

    queries = pl.read_parquet(MAN / "queries.parquet", columns=["qid", "q_spectra"])
    active = set(pl.read_parquet(OUT / "bags.parquet", columns=["qid"])["qid"])
    spectra = SpectrumStore(DATA / "corpus/spectra_store")
    records = []
    for qid, ids in queries.iter_rows():
        ce = spectra.ce[np.asarray(ids, dtype=np.int64), :6]
        finite = np.isfinite(ce)
        n = finite.sum(1)
        distinct = [len(np.unique(row[good])) for row, good in zip(ce, finite, strict=True)]
        records.append(
            dict(
                qid=qid,
                active=qid in active,
                n_spectra=len(ce),
                multi_ce=bool((n > 1).any()),
                multi_distinct_ce=any(d > 1 for d in distinct),
                n_multi_scan=int((n > 1).sum()),
                n_empty_ce_scan=int((n == 0).sum()),
                n_with_zero=int(((ce == 0) & finite).any(1).sum()),
                n_repeat_ce=sum(int(d < count) for d, count in zip(distinct, n, strict=True)),
                later_only=bool((~finite[:, 0] & finite[:, 1:].any(1)).any()),
            )
        )
    table = pl.DataFrame(records).with_columns(pl.col("qid").cast(pl.UInt32))
    table.write_parquet(OUT / "ce_flags.parquet")
    return {
        "n": len(table),
        "flagged": table["multi_ce"].sum(),
        "active_flagged": table.filter("active")["multi_ce"].sum(),
        "active_multiscan": table.filter("active")["n_multi_scan"].sum(),
        "path": str(OUT / "ce_flags.parquet"),
    }


def prepare():
    from casmi.aligned.pack import Acquired
    from casmi.aligned.score import BUCKETS, SLOTS, ScoreShape
    from casmi.aligned.wdata import _acquired, annotate, copy_peaks
    from casmi.aligned.writer import EVIDENCE, config_of

    from casmi.denovo.tokens import Vocab
    from casmi.inverse.annotate import formula_counts
    from casmi.spectra import SpectrumStore

    state = checkpoint(RUN)
    config = config_of(state["config"])
    vocab = Vocab(tuple(state["vocab"]))
    for bank in BANKS:
        assert tuple(json.loads((bank / "vocab.json").read_text())["tokens"]) == vocab.tokens
    q = pl.read_parquet(MAN / "queries.parquet").sort("qid")
    audit = exposure(q, state)
    groups, plan = pair_manifest(q)
    spec = SpectrumStore(DATA / "corpus/spectra_store")
    usable = spec.adduct_id >= 0
    for original, stored in q.select("spectra", "q_spectra").iter_rows():
        assert [int(x) for x in original if usable[x]][: config.spectra] == stored
    spectra = groups["q_spectra"].to_list()
    cuts = np.cumsum(np.array([0] + [len(x) for x in spectra]))
    ids = np.concatenate(spectra).astype(np.int64)
    assert len(ids) == len(np.unique(ids)) and min(np.diff(cuts)) > 0
    ac = Acquired.of(spec, ids, vocab)
    attrs = (ac.peak_off, ac.p_mz, ac.p_w, ac.s_adduct, ac.s_ce, ac.s_pmz)
    formulas = formula_counts(groups["w1_formula"].to_list())
    assert (formulas.sum(axis=1) > 0).all()
    shape = ScoreShape(BUCKETS[0], config)
    saved = {"formula": [], **{k: [] for k in EVIDENCE}}
    for start in range(0, len(groups), SLOTS):
        end = min(len(groups), start + SLOTS)
        _, v = shape.empty(vocab.pad)
        for n, i in enumerate(range(start, end)):
            ix = np.arange(cuts[i], cuts[i + 1])
            v["formula"][n] = formulas[i]
            copy_peaks(n, ix, config.peaks // len(ix), *attrs, *_acquired(v))
            annotate(v, n, formulas[i], ac.adduct_deltas)
        for k in saved:
            saved[k].append(v[k][: end - start].copy())
    np.savez(OUT / "evidence.npz", **{k: np.concatenate(v) for k, v in saved.items()})
    return {
        "model": state,
        "release_c2": checkpoint(C2)["sha256"],
        "exposure": audit,
        "plan": plan,
        "spectra": len(ids),
        "max_spectra": max(map(len, spectra)),
        "multi_ce": int((np.isfinite(ac.s_ce).sum(1) > 1).sum()),
        "evidence_hash": digest(OUT / "evidence.npz"),
        "manifest_hash": digest(MAN / "build.json"),
        "source": {
            str(f): digest(SRC / "casmi" / f)
            for f in [
                "aligned/score.py",
                "aligned/pack.py",
                "aligned/wdata.py",
                "aligned/writer.py",
                "denovo/model.py",
            ]
        },
    }


def gather(host_tokens, starts, lengths, ids, width):
    # CPU inputs are exact offsets into the release's concatenated unmodified token streams.
    positions = np.arange(width, dtype=np.int64)[None, :]
    at = np.minimum(positions, lengths[ids, None] - 1)
    return np.where(positions < lengths[ids, None], host_tokens[starts[ids, None] + at], 0).astype(
        np.uint8, copy=False
    )


def native_inputs(model, z, bags, device):
    import torch
    from casmi.aligned.score import SLOTS
    from casmi.aligned.writer import EVIDENCE

    assert 0 < len(bags) <= SLOTS
    take = np.pad(bags, (0, SLOTS - len(bags)), mode="edge")
    formula = torch.as_tensor(z["formula"][take], device=device)
    evidence = {k: torch.as_tensor(z[k][take], device=device) for k in EVIDENCE}
    if hasattr(model.config, "energies"):
        evidence["s_ce"] = evidence["s_ce"][:, :, : model.config.energies].contiguous()
    else:
        evidence["s_ce"] = evidence["s_ce"][:, :, 0].contiguous()
    return formula, evidence


def release_model(device):
    """Use the actual released c2 writer whose collision-energy input has two dimensions."""
    import importlib.util

    import torch

    from casmi.denovo.tokens import Vocab

    path = C2.parent / "src/casmi/aligned/writer.py"
    spec = importlib.util.spec_from_file_location("casmi.aligned.c2_release_writer", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    state = torch.load(C2 / "best.pt", map_location=device, weights_only=False)
    model = module.Writer(module.config_of(state["config"]), Vocab(tuple(state["vocab"]))).to(device).eval()
    model.load_state_dict(state["model"])
    return model, state


def direct_controls(model, z, pairs, row_ids, tokens, device):
    """The native compiled, unfactored Scorer with its original 64 query slots and decode shapes."""
    import torch
    from casmi.aligned.score import BUCKETS, SLOTS, Scorer

    from casmi.cuda_graph import compile_static

    native = compile_static(Scorer(model, prior=False), variants=12)
    starts = pairs["token_start"].fill_null(0).to_numpy()
    n = pairs["n_tokens"].fill_null(0).to_numpy().astype(np.int64)
    b_of = np.searchsorted([b.length for b in BUCKETS], n[row_ids])
    result = np.empty(len(row_ids), dtype=np.float32)
    for i, shape in enumerate(BUCKETS):
        positions = np.flatnonzero(b_of == i)
        ids = row_ids[positions]
        queries, owners = np.unique(pairs["bag"].to_numpy()[ids], return_inverse=True)
        assert len(queries) <= SLOTS and len(ids) <= shape.rows
        f, evidence = native_inputs(model, z, queries, device)
        t = torch.zeros((shape.rows, shape.length), device=device, dtype=torch.uint8)
        o = torch.zeros(shape.rows, device=device, dtype=torch.uint8)
        t[: len(ids)].copy_(torch.from_numpy(gather(tokens, starts, n, ids, shape.length)))
        o[: len(ids)].copy_(torch.from_numpy(owners.astype(np.uint8)))
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            result[positions] = -native(t, o, f, evidence)[: len(ids), 0].float().cpu().numpy()
    return result


def summary_delta(a, b):
    err = np.asarray(a) - np.asarray(b)
    assert np.isfinite(err).all()
    return {
        "n": len(err),
        "median": float(np.median(err)),
        "abs_median": float(np.median(abs(err))),
        "abs_p95": float(np.quantile(abs(err), 0.95)),
        "abs_max": float(abs(err).max()),
    }


def score(phase):
    # This host's installed NVML and loaded kernel driver require the ordinary CUDA allocator.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:False")
    import torch
    from casmi.aligned.score import BUCKETS, SLOTS, _cuda

    from casmi.cuda_graph import compile_static

    os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(DATA / "cache/torchinductor_q_aprime"))
    assert phase in ("profile", "remainder")
    prep = json.loads((OUT / "prepare.json").read_text())
    assert digest(OUT / "inputs.parquet") == prep["plan"]["input"]
    assert digest(OUT / "evidence.npz") == prep["evidence_hash"]
    for k, expected in prep["source"].items():
        assert digest(SRC / "casmi" / k) == expected, (k, expected)
    assert digest(RUN / "best.pt") == prep["model"]["sha256"]
    for bank, files in zip(BANKS, prep["plan"]["banks"], strict=True):
        assert all(digest(bank / name) == sha for name, sha in files.items())
    pairs = pl.read_parquet(OUT / "inputs.parquet")
    data = np.load(OUT / "evidence.npz")
    z = {k: data[k] for k in data.files}
    is_profile = phase == "profile"
    lengths = pairs["n_tokens"].fill_null(0).to_numpy().astype(np.int64)
    starts = pairs["token_start"].fill_null(0).to_numpy()
    bags = pairs["bag"].to_numpy().astype(np.int64)
    shard = pairs["profile"].to_numpy() == is_profile
    readable = (lengths > 0) & pairs["usable_identity"].to_numpy()
    ids = np.flatnonzero(shard & readable)
    selected_bags = np.unique(bags[ids])
    host_tokens = np.concatenate([np.load(b / "sp_tok.npy", mmap_mode="r") for b in BANKS])
    assert np.all(host_tokens[starts[ids]] == 1) and np.all(host_tokens[starts[ids] + lengths[ids] - 1] == 2)
    assert (lengths[ids] <= BUCKETS[-1].length).all()
    bucket_of = np.searchsorted([b.length for b in BUCKETS], lengths)
    where = {b: ids[bucket_of[ids] == b] for b in range(len(BUCKETS))}
    model, state, device = _cuda(RUN)
    assert state["step"] == 15000 and state["holdout"] == prep["model"]["holdout"]
    del state
    assert torch.cuda.is_bf16_supported()
    torch.cuda.reset_peak_memory_stats()
    encode = compile_static(model.encode, variants=6)
    forward = compile_static(model.read, variants=12)
    config = model.config
    formula_cache = torch.empty(
        (SUBGROUP, z["formula"].shape[-1]), dtype=torch.from_numpy(z["formula"]).dtype, device=device
    )
    cache = None
    mask = torch.empty((SUBGROUP, config.memory), dtype=torch.bool, device=device)
    outs = np.full(len(pairs), np.nan, dtype=np.float32)
    shapes = {}
    times = {ix: dict(batches=0, records=0, events=[], cold_s=0.0) for ix in range(len(BUCKETS))}
    encoder_s = 0.0
    encoder_first_s = 0.0
    n_encode = 0
    pool = torch.cuda.graph_pool_handle()

    def read(bucket, row_ids, owners):
        shape = BUCKETS[bucket]
        table = torch.from_numpy(gather(host_tokens, starts, lengths, row_ids, shape.length))
        if bucket not in shapes:
            t = torch.zeros((shape.rows, shape.length), dtype=torch.uint8, device=device)
            o = torch.zeros(shape.rows, dtype=torch.int64, device=device)
            t[: len(row_ids)].copy_(table)
            o[: len(row_ids)].copy_(torch.from_numpy(owners))
            warm = time.perf_counter()
            # Autocast is identical to the trained reader; use one persistent graph per exact length bucket.
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                forward(t.long(), o.long(), formula_cache, cache, mask)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with (
                torch.cuda.graph(graph, pool=pool),
                torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False),
            ):
                result = forward(t.long(), o.long(), formula_cache, cache, mask)
            torch.cuda.synchronize()
            times[bucket]["cold_s"] = time.perf_counter() - warm
            shapes[bucket] = (t, o, graph, result)
            print(f"bucket {bucket} capture {times[bucket]['cold_s']:.2f}s", flush=True)
        t, o, g, result = shapes[bucket]
        t[: len(row_ids)].copy_(table)
        o[: len(row_ids)].copy_(torch.from_numpy(owners))
        e1, e2 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e1.record()
        g.replay()
        e2.record()
        outs[row_ids] = -result[: len(row_ids), 0].float().cpu().numpy()
        times[bucket]["events"].append(e1.elapsed_time(e2))
        times[bucket]["batches"] += 1
        times[bucket]["records"] += len(row_ids)

    start_gpu = time.perf_counter()
    with torch.no_grad():
        for lo in range(0, len(selected_bags), SUBGROUP):
            use = selected_bags[lo : lo + SUBGROUP]
            for j in range(0, len(use), SLOTS):
                native_bags = use[j : j + SLOTS]
                t0 = time.perf_counter()
                f, evidence = native_inputs(model, z, native_bags, device)
                with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    m, k = encode(f, **evidence)
                if cache is None:
                    cache = torch.empty((SUBGROUP, config.memory, config.d), dtype=m.dtype, device=device)
                n = len(native_bags)
                formula_cache[j : j + n].copy_(f[:n])
                mask[j : j + n].copy_(k[:n])
                cache[j : j + n].copy_(m[:n])
                torch.cuda.synchronize()
                duration_encode = time.perf_counter() - t0
                if n_encode:
                    encoder_s += duration_encode
                else:
                    encoder_first_s = duration_encode
                n_encode += n
            for bi, available in where.items():
                # Each shard and chunk contains whole queries; storage was sorted by qid/drawing.
                cuts = np.searchsorted(bags[available], [use[0], use[-1] + 1])
                these = available[cuts[0] : cuts[1]]
                for j in range(0, len(these), BUCKETS[bi].rows):
                    rows = these[j : j + BUCKETS[bi].rows]
                    owner = np.searchsorted(use, bags[rows])
                    assert np.array_equal(use[owner], bags[rows])
                    read(bi, rows, owner)
        torch.cuda.synchronize()
        duration = time.perf_counter() - start_gpu
        checks = {}
        controls_start = time.perf_counter()
        if is_profile:
            ix_list = []
            for avail in where.values():
                finite = avail[np.isfinite(pairs["native_q"].to_numpy()[avail])]
                chunk = finite[np.linspace(0, len(finite) - 1, min(len(finite), 48), dtype=int)]
                ix_list.append(chunk)
            controls = np.unique(np.concatenate(ix_list))
            direct = direct_controls(model, z, pairs, controls, host_tokens, device)
            checks["aprime_direct"] = summary_delta(outs[controls], direct)
            assert digest(C2 / "best.pt") == prep["release_c2"]
            c2, other = release_model(device)
            assert tuple(other["vocab"]) == tuple(prep["model"]["vocab"])
            own = direct_controls(c2, z, pairs, controls, host_tokens, device)
            checks["release_archived"] = summary_delta(own, pairs["native_q"].to_numpy()[controls])
            pairs[controls].select(*KEY, "native_q").with_columns(
                direct_aprime=pl.Series(direct), q_aprime=pl.Series(outs[controls]), direct_c2=pl.Series(own)
            ).write_parquet(OUT / "controls.parquet")
            print("controls", checks, flush=True)
            for label, c in checks.items():
                assert c["abs_median"] <= 0.08 and c["abs_max"] <= 0.60, (label, c)
    assert n_encode == len(selected_bags) and np.array_equal(np.isfinite(outs), shard & readable)
    out = (
        pairs.filter(pl.Series(shard))
        .select(*KEY)
        .with_columns(q_aprime=pl.Series(outs[shard], dtype=pl.Float64, nan_to_null=True))
    )
    out.write_parquet(OUT / f"{phase}.parquet")
    for t in times.values():
        events = t.pop("events")
        t["median_ms"] = float(np.median(events))
        t["gpu_s"] = sum(events) / 1000
    return dict(
        phase=phase,
        requested=len(out),
        scored=len(ids),
        encoded_bags=n_encode,
        costs=times,
        encoder_s=encoder_s,
        encoder_first_s=encoder_first_s,
        controls_s=time.perf_counter() - controls_start if is_profile else 0.0,
        native_c2_source_sha256=digest(C2.parent / "src/casmi/aligned/writer.py"),
        gpu_loop_s=duration,
        gpu_peak_gib=torch.cuda.max_memory_allocated() / 2**30,
        controls=checks,
        score_hash=digest(OUT / f"{phase}.parquet"),
        shard_input=prep["plan"]["input"],
        scorer_sha256=digest(Path(__file__)),
        torch_version=torch.__version__,
        cuda_name=torch.cuda.get_device_name(device),
    )


def finish():
    import shutil

    prep = json.loads((OUT / "prepare.json").read_text())
    refs = [json.loads((OUT / f"{p}.json").read_text()) for p in ("profile", "remainder")]
    assert all(r["shard_input"] == prep["plan"]["input"] for r in refs)
    assert refs[0]["scorer_sha256"] == refs[1]["scorer_sha256"]
    assert digest(OUT / "bags.parquet") == prep["plan"]["bags"]
    reads = []
    for r in refs:
        path = OUT / f"{r['phase']}.parquet"
        assert digest(path) == r["score_hash"]
        reads.append(pl.read_parquet(path))
    scores = pl.concat(reads).sort(KEY)
    pairs = pl.read_parquet(OUT / "inputs.parquet").sort(KEY)
    assert scores.select(KEY).equals(pairs.select(KEY))
    assert scores["q_aprime"].is_not_null().equals(pairs["usable_identity"] & pairs["n_tokens"].is_not_null())
    assert sum(r["encoded_bags"] for r in refs) == len(pl.read_parquet(OUT / "bags.parquet"))
    new = PUB.with_suffix(".building")
    new.mkdir(exist_ok=True)
    path = new / "scores.parquet"
    scores.write_parquet(path)
    with_refs = prep | {
        "evidence": "Conditional canonical next-token log-likelihood on exact release drawing and W1-chosen formula.",
        "rows": len(scores),
        "finite": scores["q_aprime"].is_not_null().sum(),
        "scores_sha256": digest(path),
        "bytes": path.stat().st_size,
        "profile": refs[0],
        "remainder": refs[1],
        "lineage": json.loads((OUT / "lineage.json").read_text()),
        "builder": str(Path(__file__).relative_to(REPO)),
        "key": KEY,
        "columns": {
            "qid": "UInt32, query row in data/eval_lists/v1/queries.parquet",
            "drawing_id": "UInt32, exact spelling row in data/eval_lists/v1/structures.parquet",
            "q_aprime": "Float64, sum of conditional natural-log token probabilities through EOS; higher ranks first",
        },
        "nulls": "Unusable native spelling or incompatible scoring identity. One record per requested pair.",
        "acquisition": (
            "Native supported-adduct query scans in their release order, capped at nine scans, "
            "118 peak slots total under the W1 formula, and up to six stored CE values per scan. "
            "Nonfinite energy is missing; an observed zero is retained."
        ),
        "native_banks": [str(b.relative_to(MAIN)) for b in BANKS],
    }
    dump(new / "binding.json", with_refs)
    if PUB.exists():
        assert digest(PUB / "scores.parquet") == with_refs["scores_sha256"]
        shutil.rmtree(new)
    else:
        new.replace(PUB)
    return {
        "rows": len(scores),
        "finite": with_refs["finite"],
        "sha256": with_refs["scores_sha256"],
        "bytes": with_refs["bytes"],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase", choices=["prepare", "ce_flags", "lineage", "profile", "remainder", "finish"])
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    start = time.perf_counter()
    with Scope() as scope:
        if args.phase == "ce_flags":
            result = ce_flags()
        elif args.phase == "lineage":
            result = lineage()
        elif args.phase == "prepare":
            result = prepare()
        elif args.phase == "finish":
            result = finish()
        else:
            result = score(args.phase)
    result.update(wall_s=time.perf_counter() - start, scope=scope.report())
    dump(OUT / f"{args.phase}.json", result)
    print(json.dumps(result, indent=1), flush=True)


if __name__ == "__main__":
    main()
