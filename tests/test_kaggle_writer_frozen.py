"""The frozen writer's source (commit 71db2af0, served by every slot_fill writer release) and the Kaggle patch to it,
`kaggle/writer/frozen/71db2af0-recompile.patch`: Dynamo's recompile limit summed over every compiled instance of a
class, and one `ListReader` per (writer, prior) reused across passes. Without them v7's writer raised on the hidden
set's ninth specialisation of `Scorer.forward` (release record, 2026-11-23)."""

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


def _tree(out: Path, patched: bool) -> Path:
    try:
        archive = subprocess.run(["git", "-C", str(ROOT), "archive", FROZEN, "src"], check=True, capture_output=True).stdout
    except subprocess.CalledProcessError:
        pytest.skip(f"commit {FROZEN} is not in this clone")
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(out, filter="data")
    if patched:  # `patch`, not `git apply`: inside a repository's work tree git apply skips paths outside the cwd
        subprocess.run(["patch", "-s", "-p1", "-d", str(out), "-i", str(PATCH)], check=True)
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
