"""Regional compile: each repeated block compiled alone, the code around the blocks compiled too.

`compile_blocks(blocks)` compiles each module's forward on its own (static shapes) and hides it from an
enclosing `torch.compile` (`torch.compiler.disable`). Dynamo does not resume a frame inside a loop, so the frame
that loops over the blocks (`Trunk.forward`, `Evidence.forward`) then runs eagerly, the module calls inside it
compile as frames of their own (one graph per shape and dtype each), and the frames around it (the loss, the
heads) still compile. The blocks of one class share one graph per input shape
(their code is one; their weights are inputs), so a model of L blocks compiles one block's graph, not L inlined
ones, and a code change outside the blocks leaves their cache entries valid.

On the writer's loss (agents/make-fast/one/rprobe.py, mfo-rprobe 21384; buckets N = 24/40/64, graphed fwd+bwd):
graphed steps were 0.995-1.004x the whole-graph compile's and gradients matched it to 1e-4 relative. Cold first
calls: 10-12 s per bucket for the code around the blocks, after the blocks' own 15-31 s (measured as the blocks
with the rest eager), against 68-71 s for the whole graph. Warm first calls: 1.4-1.8 s against 2.6-8.2 s.

The boundary works by swapping each block's class for a subclass whose `forward` Dynamo does not trace
(`torch.compiler.disable`) and which calls the compiled forward; parameters, buffers and state-dict keys are the block's own, so checkpoints load
either way.
"""

from __future__ import annotations

from collections.abc import Iterable
from functools import cache

import torch

from casmi.cuda_graph import compiled


@cache
def _regional(cls: type[torch.nn.Module], variants: int) -> type[torch.nn.Module]:
    """`cls` whose `forward` is one compiled function of (module, inputs), hidden from an enclosing compile: tracing
    the caller breaks at it, and a call runs the compiled graph (the weights are its inputs, so one graph per shape
    serves every block of the class), at most `variants` of them (`casmi.cuda_graph.compiled`)."""
    region = compiled(cls.forward, variants=variants)

    @torch.compiler.disable
    def forward(self, *args, **kwargs):
        return region(self, *args, **kwargs)

    return type(f"Regional{cls.__name__}", (cls,), {"forward": forward, "__module__": cls.__module__})


def compile_blocks(blocks: Iterable[torch.nn.Module], *, variants: int) -> None:
    """Compile each block alone behind a Dynamo boundary (module docstring). Idempotent. `variants`: the graphs a block
    class may take, one per input shape, dtype and grad mode its caller runs (the caller's buckets, times train and
    eval); past them a call is an error, not an eager step."""
    for block in blocks:
        if not type(block).__name__.startswith("Regional"):
            block.__class__ = _regional(type(block), variants)
