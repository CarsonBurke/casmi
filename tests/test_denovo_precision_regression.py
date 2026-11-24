"""Exact-path q regressions for the frozen A writer's D7 and D16 fixtures."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

from casmi.aligned.pack import WriterPack
from casmi.aligned.score import load
from casmi.aligned.wdata import evidence_rows
from scripts.denovo.path_positions import path_logits, position_rows
from scripts.denovo.precision_replay import ARM, DRAW, QID, replay
from scripts.denovo.td_decode import A_HASH, ARMS, HOLDOUT_HASH, digest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RUN = ROOT / "runs/aligned/ab/novel-z"
D7 = DATA / "tmp/denovo_parity_20261119"
TD = DATA / "tmp/td_20261119"
GATE = .006

pytestmark = pytest.mark.skipif(
    os.environ.get("CASMI_WRITER_D7_TESTS") != "1",
    reason="requires the registered D7 and D16 checkpoint and input artifacts",
)
CUDA = pytest.mark.skipif(
    os.environ.get("CASMI_QUEUED_GPU_TESTS") != "1",
    reason="run CUDA precision tests through the queue",
)


@pytest.fixture(scope="module")
def inputs():
    assert digest(RUN / "best.pt") == A_HASH
    binding = json.loads((D7 / "fixture.json").read_text())
    assert digest(D7 / "fixture.parquet") == binding["fixture_sha256"]
    pack = WriterPack(DATA / "aligned/wpack2")
    q144187 = pl.read_parquet(D7 / "fixture.parquet").filter(pl.col("qid") == 144187).row(0, named=True)
    archived = json.loads((TD / "decode.json").read_text())
    assert digest(TD / "plan.parquet") == archived["plan_sha256"]
    tape_binding = json.loads((DATA / "tmp/denovo_mass_20261119/prepare.json").read_text())
    assert digest(TD / "tokens.npy") == tape_binding["tape_sha256"]["tokens.npy"]
    plan = pl.read_parquet(TD / "plan.parquet").sort("qid")
    tape = np.load(TD / "tokens.npy", mmap_mode="r")
    slot = plan["qid"].to_list().index(QID)
    row = plan.row(slot, named=True)
    ids = tape[slot, ARMS.index(ARM), DRAW]
    path = ids[:int(np.flatnonzero(ids == pack.vocab.eos)[0]) + 1]
    hit = pl.read_parquet(TD / "hit_paths.parquet").filter(
        (pl.col("qid") == QID) & (pl.col("arm") == ARM) & (pl.col("draw") == DRAW)
    )
    s172005 = hit["d1_spelling_row"].item()
    assert s172005 == 2740295
    np.testing.assert_array_equal(path, pack.sp_tok[pack.sp_off[s172005]:pack.sp_off[s172005 + 1]])
    assert len(path) == 44
    q172005 = {**row, "tokens": path.tolist(), "pack_spectrum_rows": row["spectra"]}
    return pack, (q144187, q172005), plan, tape


@pytest.fixture
def writer(inputs):
    pack, *_ = inputs
    cpu, state = load(RUN, torch.device("cpu"))
    assert state["step"] == 15000 and state["holdout"] == HOLDOUT_HASH
    assert tuple(state["vocab"]) == pack.vocab.tokens
    del state
    precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        yield cpu
    finally:
        torch.set_float32_matmul_precision(precision)


@torch.inference_mode()
def exact_paths(writer, pack, cases, device):
    model = writer.to(device)
    scores = {}
    for row in cases:
        ids = torch.tensor(row["tokens"], dtype=torch.long, device=device)[None]
        formula = torch.as_tensor(pack.m_formula[[row["mol"]]], device=device)
        observations = {key: torch.as_tensor(value, device=device) for key, value in evidence_rows(
            pack, model.config, [row["pack_spectrum_rows"]]
        ).items()}
        with torch.autocast(device.type, enabled=False):
            memory, mask = model.encode(formula, **observations)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            dense, step, remaining = path_logits(
                model, ids, model.heavy(formula), model.token_atoms, memory, mask, fp32=True
            )
        assert dense.dtype == step.dtype == torch.float32
        positions = position_rows(dense[0], step[0], ids[0, 1:], remaining[0],
                                  model.token_atoms, pack.vocab, "fp32")
        values = np.asarray([row[-3:-1] for row in positions])
        assert np.isfinite(values).all()
        delta = np.abs(values[:, 1] - values[:, 0])
        np.testing.assert_allclose(values.sum(axis=0)[0], values.sum(axis=0)[1], atol=GATE, rtol=0)
        assert delta.max() <= GATE
        total = values.sum(axis=0)
        print(row["qid"], device.type, {"teacher": total[0], "step": total[1], "max_token": delta.max()})
        scores[row["qid"]] = total
    return scores


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=[CUDA, pytest.mark.gpu])])
def test_d7_and_d16_exact_paths_on_both_devices(writer, inputs, device):
    pack, cases, *_ = inputs
    cpu = exact_paths(writer, pack, cases, torch.device("cpu"))
    if device == "cuda":
        cuda = exact_paths(writer, pack, cases, torch.device("cuda"))
        for qid in cpu:
            np.testing.assert_allclose(cpu[qid], cuda[qid], atol=GATE, rtol=0)


@CUDA
@pytest.mark.gpu
def test_d16_exact_path_across_compiled_prefix_transfer(writer, inputs):
    pack, _, plan, tape = inputs
    result = replay(writer.to("cuda"), pack, plan, tape, fp32=True)
    assert (result["qid"], result["prefix_tokens"], result["scored_tokens"]) == (172005, 16, 43)
    prefix = abs(result["incremental_prefix"] - result["dense_prefix"])
    suffix = abs(sum(result["incremental_suffix_tokens"]) - sum(result["dense_suffix_tokens"]))
    total = abs(result["incremental_total"] - result["dense_total"])
    print("q172005 compiled width-8 to width-512 transfer", {"prefix": prefix, "suffix": suffix, "total": total})
    assert max(prefix, suffix, total) <= GATE
