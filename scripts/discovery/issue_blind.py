"""Blind V5 decode on checked opaque acquisitions. Run this file in the pinned Writer tree."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import polars as pl

from casmi import receipt, usage

ROOT = Path("data/tmp/discovery_20261211")
BUNDLE = ROOT / "raw-v5-clean"
TREE = Path(".worktrees/v6-makefast-p2").resolve()
REVISION = "bc677c7d63967e90be72ba0a63204e255e5095d5"
TEST = "5dc3249ff6d79ea3a84676e20cbc040b19e3ec06a0ed3c131ca6382b32d55d92"
REFERENCES = "74f36871c7280585c70f9c87b122a4921c6fc2626ae96fd768bfc668cf10bf2f"
OUTPUT = ROOT / "v5-draws"
CONTEXT = ("adduct_deltas", "m_formula", "m_sp", "sp_off", "sp_tok")


def check(test, msg):
    if not test:
        raise ValueError(msg)


def read(root, stem):
    return np.load(root / f"{stem}.npy", mmap_mode="r", allow_pickle=False)


def bound(path, expected):
    check(not path.is_symlink() and receipt.file_digest(path)["sha256"] == expected, f"input drift {path}")
    return json.loads(path.read_bytes())


def runtime():
    import casmi

    check(Path(casmi.__file__).resolve().is_relative_to(TREE / "src"), "wrong Writer source")
    git = ["git", "-C", str(TREE)]
    check(
        subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() == REVISION, "Writer version"
    )
    subprocess.run(
        [
            *git,
            "diff",
            "--exit-code",
            "HEAD",
            "--",
            "src",
            "scripts/aligned",
            "scripts/specworld",
            "scripts/frag_physics",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )


def verify(inputs):
    from scripts.aligned.writer_v5_v4_analogs import OUTPUTS

    cust = inputs["custody"]
    check(
        inputs["format"] == "blind-v5-projection-v1"
        and inputs["raw"] == TEST
        and inputs["references"] == REFERENCES
        and inputs["n"] == 845
        and inputs["scans"] == 2053
        and cust["fit_identity_hits"] == cust["retained_denied"] == 0,
        "unqualified release",
    )
    raw = {"adducts.txt", "meta.parquet", "peak_off.npy", "mz.npy", "intensity.npy", "ce.npy"}
    files = {
        "queries.parquet",
        "fit/best.pt",
        "formulas/f_formula.npy",
        "formulas/f_mass.npy",
        "context/vocab.json",
        "analog/meta.json",
        *(f"raw/{f}" for f in raw),
        *(f"analog/{f}" for f in OUTPUTS if f.endswith(".npy")),
        *(f"context/{k}.npy" for k in CONTEXT),
    }
    check(files == set(inputs["files"]), f"unexpected payload {files ^ set(inputs['files'])}")
    paths = list(BUNDLE.rglob("*"))
    check(
        not any(p.is_symlink() for p in paths)
        and {str(p.relative_to(BUNDLE)) for p in paths if p.is_file()} == files | {"manifest.json"},
        "unexpected payload files",
    )
    for name, digest in inputs["files"].items():
        check(receipt.file_digest(BUNDLE / name) == digest, f"changed input {name}")
    a = BUNDLE / "analog"
    c = BUNDLE / "context"
    clean = read(a, "clean_lib")
    check(clean.dtype == bool and clean.sum() == cust["kept_donors"], "bad clean_lib")
    check(
        all(not read(a, stem)[~clean].any() for stem in ("m_key", "m_mass", "m_canon_len", "m_e180"))
        and not read(c, "m_formula")[~clean].any()
        and not read(a, "train_nb").size
        and not read(a, "train_sim").size,
        "exposed owner metadata",
    )
    check(
        np.array_equal(read(c, "m_sp"), np.arange(len(clean) + 1))
        and np.array_equal(np.diff(read(c, "sp_off")), read(a, "m_canon_len"))
        and read(c, "sp_off")[-1] == len(read(c, "sp_tok")),
        "owner spelling projection",
    )
    for name in ("cc", "lib"):
        lens = np.diff(read(a, f"{name}_off"))
        check(
            (lens >= 0).all()
            and not lens.reshape(len(clean), -1)[~clean].any()
            and lens.sum() == len(read(a, f"{name}_mz")),
            "exposed spectrum",
        )
    for name in ("l", "f"):
        owners = read(a, f"{name}_mol")
        check(
            owners.min() >= 0
            and owners.max() < len(clean)
            and clean[owners].all()
            and len(owners) == read(a, f"{name}_off")[-1],
            "exposed postings",
        )


def prepare(inputs, preflight):
    import torch

    from casmi.cuda_graph import use_expandable_segments

    use_expandable_segments()
    from numba import config, set_num_threads
    from scripts.aligned.writer_v5_v4_analogs import INDEX, LIBRARY, AnalogIndex
    from scripts.specworld.evaluate_clean_writer import _acquire

    from casmi.aligned.analog_store import AnalogStore
    from casmi.aligned.pack import adduct_deltas
    from casmi.aligned.score import _cuda
    from casmi.aligned.writer import config_of
    from casmi.compile_cache import grant
    from casmi.denovo.tokens import Vocab
    from casmi.device import inference_autocast_dtype
    from casmi.spectra import AdductVocab
    from scripts.aligned.c3_portfolio_decode import _cast_decoder_bf16

    roster = pl.read_parquet(BUNDLE / "queries.parquet")
    check(
        roster.columns == ["molecule_id", "spectra"]
        and roster.height == roster["molecule_id"].n_unique() == 845
        and roster["molecule_id"].str.contains("^[a-f0-9]{20}$").all()
        and roster["molecule_id"].is_sorted()
        and np.array_equal(roster["spectra"].explode(empty_as_null=False).to_numpy(), np.arange(2053)),
        "acquisition mapping",
    )
    roster = roster.with_row_index("qid").with_columns(pl.col("qid").cast(pl.Int64))
    if preflight:
        state = torch.load(BUNDLE / "fit/best.pt", map_location="cpu", mmap=True, weights_only=False)
        model, device = None, None
    else:
        check(os.getenv("MLQ_JOB_ID") and torch.cuda.is_bf16_supported(), "BF16 mlq job required")
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, 1.55 * 2**30 / total))
        model, state, device = _cuda(BUNDLE / "fit")
        dtype = inference_autocast_dtype(device, fp32=False)
        check(dtype == torch.bfloat16, "wrong calibration")
        _cast_decoder_bf16(model, dtype)
    cfg = config_of(state["config"])
    vocab = Vocab(tuple(json.loads((BUNDLE / "context/vocab.json").read_text())["tokens"]))
    names = (BUNDLE / "raw/adducts.txt").read_text().split("\n")
    context = SimpleNamespace(**{name: read(BUNDLE / "context", name) for name in CONTEXT})
    check(
        cfg.context_v2
        and cfg.lossless
        and cfg.context == 4
        and cfg.formula_head
        and tuple(state["vocab"]) == vocab.tokens
        and state["holdout"] == inputs["cohort"]
        and len(names) == cfg.adducts
        and np.array_equal(context.adduct_deltas, adduct_deltas(AdductVocab(names)), equal_nan=True),
        "Writer ABI",
    )
    cache_bytes = 3 * 64 * cfg.d * cfg.max_len * 2 * cfg.dec_layers * 2
    print("checkpoint", sorted(state), "spectrum cap", cfg.spectra, "BF16 K/V bytes", cache_bytes, flush=True)
    if preflight:
        for k in ("dev", "writer_v5_v4", "cursor"):
            obj = state[k]
            print(k, type(obj), list(obj)[:12] if isinstance(obj, dict) else len(str(obj)))

    del state
    workers = min(4, grant(), config.NUMBA_NUM_THREADS)
    set_num_threads(workers)
    bank_path = BUNDLE / "analog"
    index = AnalogIndex(
        bank_path,
        tuple(read(bank_path, x) for x in INDEX),
        tuple(read(bank_path, x) for x in LIBRARY),
        threads=workers,
    )
    bank = AnalogStore(bank_path)
    physical = [np.asarray(s, np.int64) for s in roster["spectra"].to_list()]
    source, spectra, scans = _acquire(BUNDLE / "raw", physical, names, context.adduct_deltas, vocab, cfg)
    check(
        all(
            len(actual) and np.array_equal(s[: cfg.spectra], actual)
            for s, actual in zip(physical, spectra, strict=True)
        ),
        "unmodelled scan loss",
    )
    mass, formula = (read(BUNDLE / "formulas", name) for name in ("f_mass", "f_formula"))
    check(
        len(mass) == len(formula) and np.all(np.isfinite(mass)) and np.all(mass[1:] >= mass[:-1]),
        "formula table",
    )
    start = perf_counter()
    ids, scores = index.retrieve(scans, owners=None)
    check(bank.clean_lib[ids[ids >= 0]].all(), "invalid nominee")
    data = dict(
        scans_used=sum(map(len, spectra)),
        scans=len(source.s_pmz),
        queries=len(roster),
        donors=int((ids >= 0).sum()),
        analog_s=perf_counter() - start,
        workers=workers,
    )
    print("input audit", data, flush=True)
    return (
        model,
        device,
        vocab,
        source,
        context,
        spectra,
        bank,
        list(zip(ids, scores, strict=True)),
        mass,
        formula,
        roster,
        data,
    )


def execute(manifest_sha256, preflight):
    runtime()
    import torch
    from scripts.specworld.evaluate_clean_writer import ROUTE_DRAWS, ROUTE_NAMES, _formulas, _prompt_routes

    from casmi.inverse.annotate import formula_counts
    from scripts.aligned.stage1_guided_decode import decode_panel

    start = perf_counter()
    inputs = bound(BUNDLE / "manifest.json", manifest_sha256)
    verify(inputs)
    prepared = prepare(inputs, preflight)
    model, device, vocab, source, ctx, spectra, bank, donors, mass, formula, roster, data = prepared
    check(tuple(ROUTE_DRAWS) == (320, 128, 64), "wrong decoding policy")
    if preflight:
        print("preflight ok", usage.process(), receipt.file_digest(Path(__file__)))
        return
    check(not OUTPUT.exists(), "draws already exist")
    with tempfile.TemporaryDirectory(dir=ROOT) as dirname, torch.inference_mode(), usage.Scope() as scope:
        stage = Path(dirname)
        menus, fallback = _formulas(model, source, ctx, spectra, mass, formula, bank, donors)
        torch.cuda.empty_cache()
        prompts = _prompt_routes(roster, menus, fallback)
        prompts.write_parquet(stage / "routes.parquet")
        ids = prompts.filter(route=0)["qid"].to_numpy()
        check(len(ids) > 0 and np.array_equal(ids, np.unique(ids)), "formula route")
        print("formula menus", len(ids), "eligible", flush=True)
        stats, workspaces = [], {}
        try:
            for i, (name, draws) in enumerate(zip(ROUTE_NAMES, ROUTE_DRAWS, strict=True)):
                route = prompts.filter(route=i)
                check(np.array_equal(route["qid"].to_numpy(), ids), "route binding")
                # Legacy decode retains both per-chunk and concatenated encoder
                # memories until returning. Stream one 24-query slab at a time.
                for j, pos in enumerate(range(0, len(ids), 24)):
                    batch = ids[pos : pos + 24]
                    formulas = route["formula"].slice(pos, 24).to_list()
                    tag = f"{name}-{j:03d}"
                    stats.append(
                        decode_panel(
                            model,
                            vocab,
                            source,
                            ctx,
                            batch,
                            formula_counts(formulas),
                            [spectra[k] for k in batch],
                            [0.0],
                            draws,
                            64,
                            3,
                            stage,
                            tag,
                            workspaces,
                            an_store=bank,
                            an_list=[donors[k] for k in batch],
                            seed=173 + i + len(ROUTE_NAMES) * j,
                            grouped_cross=True,
                        )
                    )
                    print(
                        tag,
                        "queries",
                        len(batch),
                        "peak GiB",
                        torch.cuda.max_memory_reserved(device) / 2**30,
                        flush=True,
                    )
        finally:
            for k in list(workspaces):
                if isinstance(k, tuple) and k[0] == "gws":
                    workspaces.pop(k).close()
        torch.cuda.synchronize(device)
        data.update(
            dtype="bf16",
            eligible=len(ids),
            peak_vram_gib=torch.cuda.max_memory_reserved(device) / 2**30,
            elapsed_s=perf_counter() - start,
            stages=stats,
            usage=scope.report(),
        )
        outputs = {f.name: receipt.file_digest(f) for f in stage.iterdir()}
        report = dict(
            version=1,
            revision=REVISION,
            manifest=manifest_sha256,
            inputs=receipt.file_digest(Path(__file__)),
            files=outputs,
            measurements=data,
        )
        (stage / "receipt.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        print("decode complete", receipt.file_digest(stage / "receipt.json"), data, flush=True)
        stage.rename(OUTPUT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--preflight", action="store_true")
    execute(**vars(parser.parse_args()))
