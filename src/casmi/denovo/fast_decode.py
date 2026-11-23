"""Reusable CUDA-graph workspaces for formula-constrained autoregressive decoding.

One replay consumes a fixed chunk of tokens and updates persistent sequence state.
The default chunk is one token. A query's encoder projections are shared across all draws/beams. Beam
ancestry gathers through temporary graph-owned buffers before copying back into
the existing KV cache; no cache object or device allocation changes at replay.
"""
from __future__ import annotations

from collections import OrderedDict

import torch
import torch.nn.functional as F

from casmi.cuda_graph import compiled
from casmi.denovo.model import DecodeCache, Generator
from casmi.denovo.tokens import Vocab
from casmi.device import inference_autocast_dtype, require_fp32_matmul


class DecodeWorkspace:
    """Mutable, single-stream decoding state reused by one generator instance."""

    def __init__(self, model: Generator, vocab: Vocab, memory: torch.Tensor, mask: torch.Tensor,
                 atoms: torch.Tensor, width: int, length: int, method: str,
                 temperature: float = 1.0, graph_chunk: int = 1, *, fp32: bool = False):
        _validate_graph_chunk(graph_chunk, length)
        self.model, self.vocab = model, vocab
        self.width, self.length, self.method = width, length, method
        self.temperature = temperature
        self.graph_chunk = graph_chunk
        self.rng = torch.Generator(device=memory.device) if method == 'sample' else None
        self.dtype = inference_autocast_dtype(memory.device, fp32=fp32)
        self.project = compiled(self._project_memory, variants=8, fullgraph=True, dynamic=None)
        with torch.autocast('cuda', dtype=self.dtype, enabled=self.dtype is not None):
            cross = self.project(memory)
        shape = (width, model.config.heads, length, model.config.d // model.config.heads)
        self.cache = DecodeCache([k.new_zeros(shape) for k, _ in cross],
                                 [v.new_zeros(shape) for _, v in cross],
                                 [(k.expand(width, *k.shape[1:]), v.expand(width, *v.shape[1:])) for k, v in cross],
                                 mask.clone().expand(width, -1), torch.zeros((), device=memory.device, dtype=torch.long))
        self.atoms = atoms
        self.token = torch.full((width,), vocab.bos, device=memory.device, dtype=torch.long)
        self.remaining = torch.zeros(width, atoms.shape[-1], device=memory.device, dtype=torch.float32)
        self.done = torch.zeros(width, device=memory.device, dtype=torch.bool)
        self.score = torch.zeros(width, device=memory.device, dtype=torch.float32)
        self.ids = torch.full((width, length), vocab.pad, device=memory.device, dtype=torch.long)
        if method == 'beam':
            self.archive_ids = torch.empty(length - 1, width, length, device=memory.device, dtype=torch.long)
            self.archive_scores = torch.empty(length - 1, width, device=memory.device, dtype=torch.float32)
        self.forward = compiled(model.step, variants=8, fullgraph=True, dynamic=None)
        self.probabilities = compiled(self._probabilities, variants=8, fullgraph=True, dynamic=None)
        self.finish_sample = compiled(self._finish_sample, variants=8, fullgraph=True, dynamic=None)
        self.finish_beam = compiled(self._finish_beam, variants=8, fullgraph=True, dynamic=None)
        self.graph = None
        self.remainder_graph = None

    def _project_memory(self, memory):
        return [block.project_cached_memory(memory) for block in self.model.decoder]

    def _probabilities(self, logits: torch.Tensor):
        allowed = (self.atoms[None] <= self.remaining[:, None]).all(-1)
        allowed[:, self.vocab.pad] = False
        allowed[:, self.vocab.bos] = False
        allowed[:, self.vocab.eos] = (self.remaining == 0).all(-1)
        inactive = self.done | ~self.score.isfinite()
        logits = logits.float().masked_fill(~allowed | inactive[:, None], -torch.inf)
        logits[:, self.vocab.eos] = torch.where(inactive, 0.0, logits[:, self.vocab.eos])
        logp = F.log_softmax(logits, -1)
        return logp, F.softmax(logp / self.temperature, -1) if self.method == 'sample' else logp

    def _finish_sample(self, logp: torch.Tensor, next_token: torch.Tensor):
        self.score.add_(logp.gather(1, next_token[:, None])[:, 0])
        self.token.copy_(next_token)
        self.ids.index_copy_(1, self.cache.position.reshape(1), next_token[:, None])
        self.remaining.sub_(self.atoms[next_token])
        self.done.logical_or_(next_token == self.vocab.eos)

    def _finish_beam(self, logp: torch.Tensor):
        # A completed path was archived when EOS first became its continuation;
        # absorbing EOS copies at later positions add no unique hypotheses.
        eos_score = (self.score + logp[:, self.vocab.eos]).masked_fill(self.done, -torch.inf)
        ended = self.ids.scatter(1, self.cache.position.expand(self.width, 1), self.vocab.eos)
        position = (self.cache.position - 1).reshape(1)
        self.archive_ids.index_copy_(0, position, ended[None])
        self.archive_scores.index_copy_(0, position, eos_score[None])
        next_score, chosen = (self.score[:, None] + logp).flatten().topk(self.width)
        parent, next_token = chosen // len(self.vocab.tokens), chosen % len(self.vocab.tokens)
        # Each gather must complete before its corresponding source is overwritten.
        # Inductor functionalizes these operations into graph-owned temporaries.
        for k, v in zip(self.cache.keys, self.cache.values, strict=True):
            k.copy_(k.index_select(0, parent))
            v.copy_(v.index_select(0, parent))
        self.ids.copy_(self.ids.index_select(0, parent))
        self.ids.index_copy_(1, self.cache.position.reshape(1), next_token[:, None])
        self.remaining.copy_(self.remaining.index_select(0, parent) - self.atoms[next_token])
        self.done.copy_(self.done.index_select(0, parent) | (next_token == self.vocab.eos))
        self.token.copy_(next_token)
        self.score.copy_(next_score)

    def _body(self):
        with torch.autocast('cuda', dtype=self.dtype, enabled=self.dtype is not None,
                            cache_enabled=False):
            logits = self.forward(self.token, self.remaining, self.cache)
            logp, probabilities = self.probabilities(logits)
            if self.method == 'sample':
                token = torch.multinomial(probabilities, 1, generator=self.rng)[:, 0]
                self.finish_sample(logp, token)
            else:
                self.finish_beam(logp)

    def reset(self, heavy: torch.Tensor):
        self.cache.position.zero_()
        self.token.fill_(self.vocab.bos)
        self.remaining.copy_(heavy.expand(self.width, -1))
        self.done.zero_()
        self.score.zero_()
        if self.method == 'beam':
            self.score[1:] = -torch.inf
        self.ids.fill_(self.vocab.pad)
        self.ids[:, 0] = self.vocab.bos
        # Future KV slots are masked, so old values need not be zeroed.

    def _new_graph(self) -> torch.cuda.CUDAGraph:
        """A graph to capture the decode into, with the sampling generator registered: a graph advances only the
        generators registered with it on replay. Torch 2.10 (Kaggle's image) refuses to capture a draw from any other
        ("Attempt to increase offset for a CUDA generator not in capture mode"); 2.14 captured it unregistered."""
        graph = torch.cuda.CUDAGraph()
        if self.rng is not None:
            graph.register_generator_state(self.rng)
        return graph

    def capture(self, heavy: torch.Tensor):
        """Compile/warm/capture without consuming the caller's sampling RNG state."""
        if self.graph is not None:
            return
        if self.dtype is None:
            require_fp32_matmul(self.token.device)
        rng_state = self.rng.get_state() if self.method == 'sample' else None
        side = torch.cuda.Stream(device=self.token.device)
        side.wait_stream(torch.cuda.current_stream(self.token.device))
        try:
            with torch.cuda.stream(side):
                for _ in range(2):
                    self.reset(heavy)
                    self._body()
            torch.cuda.current_stream(self.token.device).wait_stream(side)
            self.reset(heavy)
            graph = self._new_graph()
            with torch.cuda.graph(graph, capture_error_mode='thread_local'):
                for _ in range(self.graph_chunk):
                    self._body()
            remainder = (self.length - 1) % self.graph_chunk
            remainder_graph = None
            if remainder:
                self.reset(heavy)
                remainder_graph = self._new_graph()
                with torch.cuda.graph(remainder_graph, capture_error_mode='thread_local'):
                    for _ in range(remainder):
                        self._body()
            self.graph, self.remainder_graph = graph, remainder_graph
        finally:
            if rng_state is not None:
                self.rng.set_state(rng_state)
            self.reset(heavy)

    def update_memory(self, memory: torch.Tensor, mask: torch.Tensor):
        if self.dtype is None:
            require_fp32_matmul(memory.device)
        with torch.autocast('cuda', dtype=self.dtype, enabled=self.dtype is not None):
            for (new_k, new_v), (k, v) in zip(self.project(memory), self.cache.cross, strict=True):
                k[:1].copy_(new_k)
                v[:1].copy_(new_v)
        self.cache.mask[:1].copy_(mask)

    def close(self):
        """Release graph pools immediately when evicting a static shape."""
        self.graph = None
        self.remainder_graph = None
        self.rng = None
        self.forward = self.project = self.probabilities = None
        self.finish_sample = self.finish_beam = None
        self.cache = None
        self.token = self.remaining = self.done = self.score = self.ids = None
        if self.method == 'beam':
            self.archive_ids = self.archive_scores = None
        self.model = None

    def import_rng(self, source: torch.Generator):
        self.rng.set_state(source.get_state())

    def export_rng(self, target: torch.Generator):
        target.set_state(self.rng.get_state())

    def run(self, heavy: torch.Tensor, rng: torch.Generator | None = None, *, manage_rng: bool = True):
        source = rng if rng is not None else torch.cuda.default_generators[self.token.device.index]
        if self.method == 'sample' and manage_rng:
            self.import_rng(source)
        self.capture(heavy)
        self.reset(heavy)
        for _ in range((self.length - 1) // self.graph_chunk):
            self.graph.replay()
        if self.remainder_graph is not None:
            self.remainder_graph.replay()
        if self.method == 'sample':
            if manage_rng:
                self.export_rng(source)
            return self.ids, self.score
        valid = self.archive_scores.flatten().isfinite()
        return self.archive_ids.flatten(0, 1)[valid], self.archive_scores.flatten()[valid]


def _validate_graph_chunk(graph_chunk: int, length: int):
    if type(graph_chunk) is not int or not 1 <= graph_chunk < length:
        raise ValueError('graph chunk must be an integer from one to decode length minus one')


def workspace(model: Generator, vocab: Vocab, memory: torch.Tensor, mask: torch.Tensor,
              atoms: torch.Tensor, width: int, length: int, method: str,
              temperature: float = 1.0, graph_chunk: int = 1) -> DecodeWorkspace:
    """Cache graph workspaces by static shape/settings; query values are mutable buffers."""
    _validate_graph_chunk(graph_chunk, length)
    # Keep de novo-only attention short. Retrieved contexts pad to declared
    # capacity, so only two context classes serve relative counts 0..K.
    prefix = model.config.cond_tokens + 1
    capacity = prefix if memory.shape[1] == prefix else prefix + model.config.relatives * (model.config.rel_len + 1)
    if memory.shape[1] > capacity:
        raise ValueError('encoder memory exceeds configured relative capacity')
    if memory.shape[1] < capacity:
        padding = capacity - memory.shape[1]
        memory = F.pad(memory, (0, 0, 0, padding))
        mask = F.pad(mask, (0, padding), value=False)
    key = (vocab.tokens, width, length, capacity, method, temperature, graph_chunk)
    states = getattr(model, '_denovo_decode_workspaces', None)
    if states is None:
        states = model._denovo_decode_workspaces = OrderedDict()
    result = states.get(key)
    if result is None:
        # At most two sampling shapes (full batch and final partial batch), and
        # one beam shape. Remove old graph pools before allocating a replacement.
        same_method = [k for k in states if k[-3] == method]
        keep = 2 if method == 'sample' else 1
        while len(same_method) >= keep:
            old = states.pop(same_method.pop(0))
            old.close()
        result = states[key] = DecodeWorkspace(model, vocab, memory, mask, atoms, width, length,
                                              method, temperature, graph_chunk)
    else:
        states.move_to_end(key)
        result.update_memory(memory, mask)
    return result
