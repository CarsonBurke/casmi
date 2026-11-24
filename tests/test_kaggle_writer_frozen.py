"""The frozen writer's source (commit 71db2af0, served by every slot_fill writer release) and the Kaggle patch to it,
`kaggle/writer/frozen/71db2af0-recompile.patch`: Dynamo's recompile limit summed over every compiled instance of a
class, one `ListReader` per (writer, prior) reused across passes, and no hard failure past the limit (a new shape runs
eager). Without them v7's writer raised on the hidden set's ninth specialisation of `Scorer.forward` (release record,
2026-11-23)."""

from __future__ import annotations

import io
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FROZEN = "71db2af0"
PATCH = ROOT / "kaggle/writer/frozen/71db2af0-recompile.patch"
PATCHES = (PATCH, ROOT / "kaggle/writer/frozen/71db2af0-query-seed.patch")  # in order


def _tree(out: Path, patched: bool) -> Path:
    try:
        archive = subprocess.run(["git", "-C", str(ROOT), "archive", FROZEN, "src"], check=True, capture_output=True).stdout
    except subprocess.CalledProcessError:
        pytest.skip(f"commit {FROZEN} is not in this clone")
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(out, filter="data")
    if patched:  # `patch`, not `git apply`: inside a repository's work tree git apply skips paths outside the cwd
        for patch in PATCHES:
            subprocess.run(["patch", "-s", "-p1", "-d", str(out), "-i", str(patch)], check=True)
    return out / "src"


@pytest.fixture(scope="module")
def trees(tmp_path_factory):
    return {patched: _tree(tmp_path_factory.mktemp(f"frozen-{patched}"), patched) for patched in (False, True)}


def _run(src: Path, code: str) -> str:
    env = {**os.environ, "PYTHONPATH": str(src), "PYTHONDONTWRITEBYTECODE": "1"}
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr[-3000:]
    return done.stdout.strip().splitlines()[-1]


# Four instances of one class whose weights differ in shape (as the writer's and A′'s do), each compiled with room
# for its three buckets and called at all three: twelve specialisations of one code object, over Dynamo's default 8.
# The eager backend keeps it fast; Dynamo's guards and recompile limit are the backend's either way.
SPECIALISATIONS = """
import torch, torch.nn as nn
_compile = torch.compile
torch.compile = lambda m, **k: _compile(m, backend="eager", dynamic=k.get("dynamic"), fullgraph=k.get("fullgraph", False))
from casmi.cuda_graph import compiled
class Body(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.linear = nn.Linear(4, width)
    def forward(self, x):
        return self.linear(x).sum(1)
try:
    for width in range(4, 8):
        forward = compiled(Body(width), variants=3)
        for rows in (512, 320, 176):
            forward(torch.randn(rows, 4))
    print("ok", torch._dynamo.config.recompile_limit, torch._dynamo.utils.counters["stats"]["unique_graphs"])
except Exception as error:
    print("raised", type(error).__name__)
"""


@pytest.mark.slow(reason="imports torch and traces with Dynamo in two fresh processes, about 5 CPU-s")
def test_the_frozen_writer_raised_past_eight_specialisations_and_the_patch_counts_every_instance(trees):
    assert _run(trees[False], SPECIALISATIONS) == "raised FailOnRecompileLimitHit"  # v7's failure, reproduced
    assert _run(trees[True], SPECIALISATIONS) == "ok 12 12"  # every specialisation compiled, none left to eager


# Two classes, each declaring six specialisations (two instances × three buckets), whose forwards reach one helper
# with a graph break, as Scorer, TokenScorer and Turn reach the Writer's own methods. The helper's frames collect all
# twelve: a per-class budget (8 here) would raise, as omni-scale's red-team reproduced on torch 2.10 and 2.14.
SHARED = """
import torch, torch.nn as nn
_compile = torch.compile
torch.compile = lambda m, **k: _compile(m, backend="eager", dynamic=k.get("dynamic"), fullgraph=k.get("fullgraph", False))
from casmi.cuda_graph import compiled
def helper(x, w):
    y = x @ w
    torch._dynamo.graph_break()
    return y.relu().sum(1)
class A(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.w = nn.Parameter(torch.randn(4, width))
    def forward(self, x):
        return helper(x, self.w)
class B(A):
    def forward(self, x):
        return helper(2 * x, self.w)
try:
    for cls, widths in ((A, (4, 5)), (B, (6, 7))):
        for width in widths:
            forward = compiled(cls(width), variants=3)
            for rows in (512, 320, 176):
                forward(torch.randn(rows, 4))
    print("ok", torch._dynamo.config.recompile_limit)
except Exception as error:
    print("raised", type(error).__name__)
"""


@pytest.mark.slow(reason="imports torch and traces with Dynamo in two fresh processes, about 5 CPU-s")
def test_a_frame_two_classes_share_has_room_for_both(trees):
    assert _run(trees[False], SHARED) == "raised FailOnRecompileLimitHit"
    assert _run(trees[True], SHARED) == "ok 12"


READERS = """
import sys, types
built = []
class ListReader:
    def __init__(self, model, device, prior=True):
        built.append((model, prior))
score = types.ModuleType("casmi.aligned.score")
score.ListReader = ListReader
sys.modules["casmi.aligned.score"] = score
from casmi.aligned.serve import Served, reader_of
writer, aprime = (Served(object(), None, "cuda", 0, None, {}) for _ in range(2))
first = reader_of(writer, False)
assert reader_of(writer, False) is first and reader_of(writer, True) is not first
reader_of(aprime, False)
for _ in range(3):
    reader_of(writer, True), reader_of(aprime, False)
print(len(built))
"""


def test_each_writer_and_prior_has_one_reader_across_passes(trees):
    assert _run(trees[True], READERS) == "3"


# The served writer's A′ and writer reads (`ListReader`): spellings of every length the vocabulary allows, from
# queries of many sizes and two formulas, as the hidden set's lists are (10,419 spellings on one query). `_pack` puts
# each into one of `BUCKETS`' fixed buffers, so whatever the lists, the compiled `Scorer` meets three shapes; a
# spelling past MAX_LEN is left unscored, never a fourth shape.
SHAPE_CLASSES = """
import numpy as np, types
from casmi.aligned.pack import MAX_LEN
from casmi.aligned.score import BUCKETS, ScoreShape, _pack
from casmi.aligned.writer import WriterConfig
rng = np.random.default_rng(0)
config = WriterConfig()
lengths = np.r_[np.arange(3, MAX_LEN + 9), rng.integers(3, MAX_LEN + 1, 4000)]
off = np.r_[0, np.cumsum(lengths)].astype(np.int64)
store = types.SimpleNamespace(off=off, tok=rng.integers(1, 52, off[-1]).astype(np.uint8))
spectra = 40
peaks = rng.integers(0, 30, spectra)
peak_off = np.r_[0, np.cumsum(peaks)].astype(np.int64)
pack = types.SimpleNamespace(peak_off=peak_off, p_mz=rng.uniform(50, 500, peak_off[-1]).astype(np.float32),
                             p_w=rng.uniform(0, 1, peak_off[-1]).astype(np.float32),
                             s_adduct=np.zeros(spectra, np.int64), s_ce=np.full((spectra, 8), 30.0, np.float32),
                             s_pmz=rng.uniform(200, 600, spectra).astype(np.float32),
                             adduct_deltas=np.zeros((32, 2)), vocab=types.SimpleNamespace(pad=0))
edges = np.r_[0, np.sort(rng.choice(np.arange(1, len(lengths)), 19, replace=False)), len(lengths)]
queries = [rng.choice(spectra, rng.integers(1, 4), replace=False) for _ in range(20)]
formulas = np.array([[10, 12, 0, 2] + [0] * 12, [9, 14, 1, 2] + [0] * 12], np.int64)
hypothesis = rng.integers(0, 2, len(lengths))
expected = {b: ScoreShape(BUCKETS[b], config).layout()[1] for b in range(len(BUCKETS))}
seen, packed = set(), 0
for b, buf, records in _pack(pack, config, store, np.arange(len(lengths)), edges, queries, formulas, hypothesis):
    assert buf.shape == (expected[b],), (b, buf.shape)
    assert lengths[records].max() <= BUCKETS[b].length and len(records) <= BUCKETS[b].rows
    seen.add((b, buf.shape)); packed += len(records)
print(len(np.unique(lengths)), len(seen), packed, int((lengths <= MAX_LEN).sum()))
"""


@pytest.mark.slow(reason="imports the frozen writer's score module (torch, numba) in a fresh process, about 5 CPU-s")
def test_the_writers_reads_pack_any_spelling_lengths_into_three_fixed_shapes(trees):
    distinct, shapes, packed, readable = map(int, _run(trees[True], SHAPE_CLASSES).split())
    assert distinct > 8 and shapes == 3 and packed == readable


# More distinct shapes than any declaration, so the summed limit is hit: v7's tree raised there, the patched one runs
# the rest eager (Dynamo logs it). The eager backend makes "the same answers" trivial here; what this shows is the
# flag. The fullgraph sites (the decoder's encode, fast_decode) raise past their limit whatever the flag, but each
# meets one or two fixed shapes. CUDA-graph capture of an eager frame is not covered (no device in tests).
PAST_THE_LIMIT = """
import torch, torch.nn as nn
_compile = torch.compile
torch.compile = lambda m, **k: _compile(m, backend="eager", dynamic=k.get("dynamic"), fullgraph=k.get("fullgraph", False))
from casmi.cuda_graph import compiled
torch.manual_seed(0)
body = nn.Linear(4, 3)
forward = compiled(body, variants=3)
try:
    for rows in range(1, 13):
        x = torch.randn(rows, 4)
        assert torch.equal(forward(x), body(x))
    print("ok", torch._dynamo.config.recompile_limit, torch._dynamo.utils.counters["stats"]["unique_graphs"])
except Exception as error:
    print("raised", type(error).__name__)
"""


@pytest.mark.slow(reason="imports torch and traces with Dynamo in two fresh processes, about 5 CPU-s")
def test_past_the_summed_limit_a_plain_compiled_frame_runs_eager_instead_of_raising(trees):
    assert _run(trees[False], PAST_THE_LIMIT) == "raised FailOnRecompileLimitHit"  # 71db2af0's hard failure
    assert _run(trees[True], PAST_THE_LIMIT) == "ok 8 8"  # eight compiled, the last four eager
