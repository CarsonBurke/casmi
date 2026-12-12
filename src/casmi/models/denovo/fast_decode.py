"""Reusable CUDA-graph workspaces for formula-constrained autoregressive decoding.

One replay consumes a fixed chunk of tokens and updates persistent sequence state.
The default chunk is one token. A query's encoder projections are shared across all draws/beams. Beam
ancestry gathers through temporary graph-owned buffers before copying back into
the existing KV cache; no cache object or device allocation changes at replay.
"""
from __future__ import annotations

import math
from collections import OrderedDict

import torch
import torch.nn.functional as F

from casmi.cuda_graph import compiled
from casmi.denovo.model import DecodeCache, Generator
from casmi.denovo.smiles_grammar import SmilesGrammar
from casmi.denovo.tokens import Vocab
from casmi.device import cuda_autocast, inference_autocast_dtype, require_fp32_matmul
from casmi.writer.constrained import FormulaConstrainedGrammar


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
        with cuda_autocast(memory.device, self.dtype):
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

    def _project_context(self, ctx_mem):
        return [attn.project_context(ctx_mem) for attn in self.model.ctx_attn]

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
        with cuda_autocast(self.token.device, self.dtype, cache_enabled=False):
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
        with cuda_autocast(memory.device, self.dtype):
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


class GuidedDecodeWorkspace:
    """Dual-cache (or cond-only when `use_prior=False`) CUDA-graph workspace for PMI-guided formula-constrained
    sampling over `q_batch` queries simultaneously (`batch = q_batch * width`):

        p_w(y_t | y_{<t}, S, F) proportional to p(y_t | y_{<t}, S, F)^(1+w) / p(y_t | y_{<t}, F)^w

    Runs both the conditional memory (Q, M, d) and (when `use_prior=True`) the formula-only prior memory (Q, 1, d) in
    lockstep on the exact same sampled token sequence, returning exact `score_cond = log p(y|S,F)` and `score_prior =
    log p(y|F)` for every draw at zero extra scoring passes. `guidance` is a mutable GPU scalar so one captured graph
    serves all `w >= 0`."""

    def __init__(self, model: Generator, vocab: Vocab, memory_cond: torch.Tensor, mask_cond: torch.Tensor,
                 memory_prior: torch.Tensor | None, mask_prior: torch.Tensor | None, atoms: torch.Tensor, width: int,
                 length: int, guidance: float = 0.0, temperature: float = 1.0, graph_chunk: int = 1, *,
                 fp32: bool = False, autocast_dtype: torch.dtype | None = None,
                 ctx_mem: torch.Tensor | None = None, ctx_mask: torch.Tensor | None = None,
                 use_prior: bool = True, compact_cross: bool = False, grouped_cross: bool = False,
                 strict_smiles: bool | str = False):
        _validate_graph_chunk(graph_chunk, length)
        if not use_prior and guidance != 0.0:
            raise ValueError('use_prior=False requires guidance == 0.0')
        self.model, self.vocab = model, vocab
        self.q_batch = int(memory_cond.shape[0])
        self.width, self.length = width, length
        self.total = self.q_batch * width
        t_init = float(temperature)
        if not (t_init > 0.0):
            raise ValueError(f"temperature must be positive, got {temperature!r}")
        self.graph_chunk = graph_chunk
        self.use_prior = bool(use_prior)
        self.compact_cross = compact_cross and self.q_batch > 1
        if grouped_cross and not self.compact_cross:
            raise ValueError("grouped cross-attention needs query-owned KV")
        self.grouped_cross = grouped_cross
        device = memory_cond.device
        self.temperature = torch.tensor(t_init, device=device, dtype=torch.float32)
        self.guidance = torch.tensor(float(guidance), device=device, dtype=torch.float32)
        self.rng = torch.Generator(device=device)
        self.dtype = autocast_dtype if (autocast_dtype is not None and not fp32) else inference_autocast_dtype(device, fp32=fp32)
        use_compile = device.type == "cuda"
        self.project = compiled(self._project_memory, variants=8, fullgraph=True, dynamic=None) if use_compile else self._project_memory
        self.project_ctx = (compiled(self._project_context, variants=8, fullgraph=True, dynamic=None) if use_compile else self._project_context) if ctx_mem is not None else None
        with cuda_autocast(device, self.dtype):
            cross_c = self.project(memory_cond)
            cross_p = self.project(memory_prior) if self.use_prior else None
            ctx_kv = self.project_ctx(ctx_mem) if ctx_mem is not None else None
        self.cond_pad = (-mask_cond.shape[-1]) % 8 if grouped_cross else 0
        self.prior_pad = (-mask_prior.shape[-1]) % 8 if grouped_cross and self.use_prior else 0
        self.ctx_pad = (-ctx_mask.shape[-1]) % 8 if grouped_cross and ctx_mask is not None else 0
        shape = (self.total, model.config.heads, length, model.config.d // model.config.heads)

        def _padded(t: torch.Tensor, pad: int) -> torch.Tensor:
            return F.pad(t, (0, 0, 0, pad) if t.ndim == 4 else (0, pad)) if pad else t

        def _tile(t: torch.Tensor, pad: int = 0) -> torch.Tensor:
            t = _padded(t, pad)
            if self.compact_cross:
                return t.clone()
            if self.q_batch == 1:
                return t.clone().expand(self.total, *t.shape[1:])
            return t[:, None].expand(self.q_batch, width, *t.shape[1:]).reshape(self.total, *t.shape[1:]).contiguous()

        if ctx_kv is not None:
            ctx_some = ctx_mask.any(1)
            ctx_safe_mask = _tile(ctx_mask | ~ctx_some[:, None], self.ctx_pad)
            ctx_some_exp = _tile(ctx_some)
            ctx_kv_exp = [(_tile(k, self.ctx_pad), _tile(v, self.ctx_pad)) for k, v in ctx_kv]
        else:
            ctx_kv_exp = ctx_safe_mask = ctx_some_exp = None
        cross_draws = width if self.compact_cross else 1
        self.cond_cache = DecodeCache(
            [k.new_zeros(shape) for k, _ in cross_c],
            [v.new_zeros(shape) for _, v in cross_c],
            [(_tile(k, self.cond_pad), _tile(v, self.cond_pad)) for k, v in cross_c],
            _tile(mask_cond, self.cond_pad),
            torch.zeros((), device=device, dtype=torch.long),
            ctx=ctx_kv_exp, ctx_mask=ctx_safe_mask, ctx_some=ctx_some_exp,
            cross_draws=cross_draws, grouped_cross=grouped_cross,
        )
        if self.use_prior:
            self.prior_cache = DecodeCache(
                [k.new_zeros(shape) for k, _ in cross_p],
                [v.new_zeros(shape) for _, v in cross_p],
                [(_tile(k, self.prior_pad), _tile(v, self.prior_pad)) for k, v in cross_p],
                _tile(mask_prior, self.prior_pad),
                torch.zeros((), device=device, dtype=torch.long),
                cross_draws=cross_draws, grouped_cross=grouped_cross,
            )
        else:
            self.prior_cache = None
        self.atoms = atoms
        self.token = torch.full((self.total,), vocab.bos, device=device, dtype=torch.long)
        self.remaining = torch.zeros(self.total, atoms.shape[-1], device=device, dtype=torch.float32)
        self.done = torch.zeros(self.total, device=device, dtype=torch.bool)
        self.score_cond = torch.zeros(self.total, device=device, dtype=torch.float32)
        self.score_prior = torch.zeros(self.total, device=device, dtype=torch.float32)
        self.ids = torch.full((self.total, length), vocab.pad, device=device, dtype=torch.long)
        if strict_smiles == "constrained":
            self.grammar = FormulaConstrainedGrammar(vocab, self.total, length, device)
        elif strict_smiles in (True, "grammar"):
            self.grammar = SmilesGrammar(vocab, self.total, length, device)
        elif strict_smiles in (False, "none", None):
            self.grammar = None
        else:
            raise ValueError(f"unknown strict_smiles mode: {strict_smiles!r}")
        self.forward_cond = compiled(model.step, variants=8, fullgraph=True, dynamic=None) if use_compile else model.step
        self.forward_prior = (compiled(model.step, variants=8, fullgraph=True, dynamic=None) if use_compile else model.step) if self.use_prior else None
        self.guided_probs = compiled(self._guided_probs, variants=8, fullgraph=True, dynamic=None) if use_compile else self._guided_probs
        self.cond_probs = (compiled(self._cond_probs, variants=8, fullgraph=True, dynamic=None) if use_compile else self._cond_probs) if not self.use_prior else None
        self.finish_sample = compiled(self._finish_sample, variants=8, fullgraph=True, dynamic=None) if use_compile else self._finish_sample
        self.graph = None
        self.remainder_graph = None

    def _project_memory(self, memory):
        return [block.project_cached_memory(memory) for block in self.model.decoder]

    def _project_context(self, ctx_mem):
        return [attn.project_context(ctx_mem) for attn in self.model.ctx_attn]

    def _legal(self):
        allowed = (self.atoms[None] <= self.remaining[:, None]).all(-1)
        heavy_complete = (self.remaining == 0).all(-1)
        inactive = self.done | ~self.score_cond.isfinite()
        if self.grammar is None:
            allowed[:, self.vocab.pad] = False
            allowed[:, self.vocab.bos] = False
            allowed[:, self.vocab.eos] = heavy_complete
            failed = torch.zeros_like(inactive)
        else:
            if isinstance(self.grammar, FormulaConstrainedGrammar):
                allowed = self.grammar.mask(allowed, heavy_complete, self.remaining, self.cond_cache.position)
            else:
                allowed = self.grammar.mask(allowed, heavy_complete)
            failed = ~allowed.any(-1) & ~inactive
        return allowed, inactive | failed, failed

    def _cond_probs(self, logits_cond: torch.Tensor):
        allowed, inactive, failed = self._legal()
        invalid = ~allowed | inactive[:, None]
        lc = logits_cond.float().masked_fill(invalid, -torch.inf)
        lc[:, self.vocab.eos] = torch.where(inactive, 0.0, lc[:, self.vocab.eos])
        logp_cond = F.log_softmax(lc, -1)
        probs = F.softmax(lc / self.temperature, -1)
        if self.grammar is not None:
            logp_cond = logp_cond.masked_fill(failed[:, None], -torch.inf)
        return logp_cond, torch.zeros_like(logp_cond), probs

    def _guided_probs(self, logits_cond: torch.Tensor, logits_prior: torch.Tensor):
        allowed, inactive, failed = self._legal()
        invalid = ~allowed | inactive[:, None]

        lc = logits_cond.float().masked_fill(invalid, -torch.inf)
        lp = logits_prior.float().masked_fill(invalid, -torch.inf)
        lc[:, self.vocab.eos] = torch.where(inactive, 0.0, lc[:, self.vocab.eos])
        lp[:, self.vocab.eos] = torch.where(inactive, 0.0, lp[:, self.vocab.eos])
        logp_cond = F.log_softmax(lc, -1)
        logp_prior = F.log_softmax(lp, -1)

        # Safe linear combination avoiding (-inf) - (-inf) = NaN on disallowed tokens.
        safe_c = torch.where(invalid, 0.0, logp_cond)
        safe_p = torch.where(invalid, 0.0, logp_prior)
        w = self.guidance
        guided = (1.0 + w) * safe_c - w * safe_p
        guided = guided.masked_fill(invalid, -torch.inf)
        guided[:, self.vocab.eos] = torch.where(inactive, 0.0, guided[:, self.vocab.eos])
        probs = F.softmax(guided / self.temperature, -1)
        if self.grammar is not None:
            logp_cond = logp_cond.masked_fill(failed[:, None], -torch.inf)
        return logp_cond, logp_prior, probs

    def _finish_sample(self, logp_cond: torch.Tensor, logp_prior: torch.Tensor, next_token: torch.Tensor):
        idx = next_token[:, None]
        chosen = logp_cond.gather(1, idx)[:, 0]
        if self.grammar is not None:
            active = ~self.done & self.score_cond.isfinite() & chosen.isfinite()
            self.grammar.advance(next_token, active)
            self.done.logical_or_(active & (next_token == self.vocab.eos))
        else:
            self.done.logical_or_(next_token == self.vocab.eos)
        self.score_cond.add_(chosen)
        self.score_prior.add_(logp_prior.gather(1, idx)[:, 0])
        self.token.copy_(next_token)
        self.ids.index_copy_(1, self.cond_cache.position.reshape(1), idx)
        self.remaining.sub_(self.atoms[next_token])

    def _body(self):
        with cuda_autocast(self.token.device, self.dtype, cache_enabled=False):
            logits_cond = self.forward_cond(self.token, self.remaining, self.cond_cache)
            if self.use_prior:
                logits_prior = self.forward_prior(self.token, self.remaining, self.prior_cache)
                logp_cond, logp_prior, probs = self.guided_probs(logits_cond, logits_prior)
            else:
                logp_cond, logp_prior, probs = self.cond_probs(logits_cond)
            self.finish_sample(logp_cond, logp_prior, self._sample_tokens(probs))

    def _sample_tokens(self, probs: torch.Tensor) -> torch.Tensor:
        """One draw per trajectory. Specialized workspaces may own fixed random inputs."""
        return torch.multinomial(probs, 1, generator=self.rng)[:, 0]

    def set_guidance(self, guidance: float) -> None:
        if not self.use_prior and guidance != 0.0:
            raise ValueError('use_prior=False requires guidance == 0.0')
        self.guidance.fill_(float(guidance))

    def set_temperature(self, temperature: float) -> None:
        """Update sampling temperature in-place without re-capturing CUDA graphs."""
        t = float(temperature)
        if not (t > 0.0):
            raise ValueError(f"temperature must be positive, got {temperature!r}")
        self.temperature.fill_(t)

    def reset(self, heavy: torch.Tensor, hydrogens: torch.Tensor | None = None):
        self.cond_cache.position.zero_()
        if self.prior_cache is not None:
            self.prior_cache.position.zero_()
        self.token.fill_(self.vocab.bos)
        if self.q_batch == 1:
            self.remaining.copy_(heavy.expand(self.total, -1))
        else:
            self.remaining.view(self.q_batch, self.width, -1).copy_(heavy[:, None, :])
        self.done.zero_()
        self.score_cond.zero_()
        self.score_prior.zero_()
        if self.grammar is not None:
            self.grammar.reset(hydrogens[:, None].expand(self.q_batch, self.width).reshape(-1))
        self.ids.fill_(self.vocab.pad)
        self.ids[:, 0] = self.vocab.bos

    def _new_graph(self) -> torch.cuda.CUDAGraph:
        graph = torch.cuda.CUDAGraph()
        graph.register_generator_state(self.rng)
        return graph

    def capture(self, heavy: torch.Tensor, hydrogens: torch.Tensor | None = None):
        if self.graph is not None:
            return
        if self.dtype is None:
            require_fp32_matmul(self.token.device)
        rng_state = self.rng.get_state()
        side = torch.cuda.Stream(device=self.token.device)
        side.wait_stream(torch.cuda.current_stream(self.token.device))
        try:
            with torch.cuda.stream(side):
                for _ in range(2):
                    self.reset(heavy, hydrogens)
                    self._body()
            torch.cuda.current_stream(self.token.device).wait_stream(side)
            self.reset(heavy, hydrogens)
            graph = self._new_graph()
            with torch.cuda.graph(graph, capture_error_mode='thread_local'):
                for _ in range(self.graph_chunk):
                    self._body()
            remainder = (self.length - 1) % self.graph_chunk
            remainder_graph = None
            if remainder:
                self.reset(heavy, hydrogens)
                remainder_graph = self._new_graph()
                with torch.cuda.graph(remainder_graph, capture_error_mode='thread_local'):
                    for _ in range(remainder):
                        self._body()
            self.graph, self.remainder_graph = graph, remainder_graph
        finally:
            self.rng.set_state(rng_state)
            self.reset(heavy, hydrogens)

    def _copy_tiled(self, dst: torch.Tensor, src: torch.Tensor, pad: int = 0) -> None:
        if pad:
            # The added masked positions were zeroed when the workspace was built.
            dst = dst[..., :-pad, :] if dst.ndim == 4 else dst[..., :-pad]
        if self.compact_cross:
            dst.copy_(src)
        elif self.q_batch == 1:
            dst[:1].copy_(src)
        else:
            dst.view(self.q_batch, self.width, *src.shape[1:]).copy_(src[:, None])

    def update_memory(self, memory_cond: torch.Tensor, mask_cond: torch.Tensor,
                      memory_prior: torch.Tensor | None = None, mask_prior: torch.Tensor | None = None,
                      ctx_mem: torch.Tensor | None = None, ctx_mask: torch.Tensor | None = None):
        if self.dtype is None:
            require_fp32_matmul(memory_cond.device)
        with cuda_autocast(memory_cond.device, self.dtype):
            for (new_k, new_v), (k, v) in zip(self.project(memory_cond), self.cond_cache.cross, strict=True):
                self._copy_tiled(k, new_k, self.cond_pad)
                self._copy_tiled(v, new_v, self.cond_pad)
            if self.use_prior and self.prior_cache is not None:
                for (new_k, new_v), (k, v) in zip(self.project(memory_prior), self.prior_cache.cross, strict=True):
                    self._copy_tiled(k, new_k, self.prior_pad)
                    self._copy_tiled(v, new_v, self.prior_pad)
                self._copy_tiled(self.prior_cache.mask, mask_prior, self.prior_pad)
            if ctx_mem is not None and self.cond_cache.ctx is not None:
                for (new_k, new_v), (k, v) in zip(self.project_ctx(ctx_mem), self.cond_cache.ctx, strict=True):
                    self._copy_tiled(k, new_k, self.ctx_pad)
                    self._copy_tiled(v, new_v, self.ctx_pad)
                some = ctx_mask.any(1)
                self._copy_tiled(self.cond_cache.ctx_mask, ctx_mask | ~some[:, None], self.ctx_pad)
                self._copy_tiled(self.cond_cache.ctx_some, some)
        self._copy_tiled(self.cond_cache.mask, mask_cond, self.cond_pad)

    def sample_rounds(self, heavy: torch.Tensor, rounds: int, *, hydrogens: torch.Tensor | None = None,
                      max_steps: int | None = None, early_exit_frac: float = 1.0,
                      ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.grammar is not None and (hydrogens is None or hydrogens.shape != (self.q_batch,)):
            raise ValueError("strict SMILES sampling requires one hydrogen count per query")
        self.capture(heavy, hydrogens)
        full_steps = self.length - 1
        eff_steps = full_steps if max_steps is None else max(1, min(int(max_steps), full_steps))
        n_full_chunks = full_steps // self.graph_chunk
        max_chunks = min(n_full_chunks, (eff_steps + self.graph_chunk - 1) // self.graph_chunk)
        run_remainder = (self.remainder_graph is not None) and (eff_steps >= full_steps)
        ids, sc, sp, done = [], [], [], []
        for _ in range(rounds):
            self.reset(heavy, hydrogens)
            for _ in range(max_chunks):
                self.graph.replay()
                if self._enough_finished(early_exit_frac):
                    break
            if run_remainder and not self._enough_finished(early_exit_frac):
                self.remainder_graph.replay()
            if self.q_batch == 1:
                ids.append(self.ids.to(torch.uint8).cpu())
                sc.append(self.score_cond.cpu())
                sp.append(self.score_prior.cpu())
                done.append(self.done.cpu())
            elif self.grouped_cross:
                ids.append(self.ids.view(self.q_batch, self.width, self.length).to(torch.uint8))
                sc.append(self.score_cond.view(self.q_batch, self.width).clone())
                if self.use_prior:
                    sp.append(self.score_prior.view(self.q_batch, self.width).clone())
                done.append(self.done.view(self.q_batch, self.width).clone())
            else:
                ids.append(self.ids.view(self.q_batch, self.width, self.length).to(torch.uint8).cpu())
                sc.append(self.score_cond.view(self.q_batch, self.width).cpu())
                sp.append(self.score_prior.view(self.q_batch, self.width).cpu())
                done.append(self.done.view(self.q_batch, self.width).cpu())
        if self.grouped_cross:
            sequence = torch.cat(ids, 1).cpu()
            cond = torch.cat(sc, 1).cpu()
            prior = torch.cat(sp, 1).cpu() if self.use_prior else torch.zeros_like(cond)
            return sequence, cond, prior, torch.cat(done, 1).cpu()
        dim = 0 if self.q_batch == 1 else 1
        return torch.cat(ids, dim), torch.cat(sc, dim), torch.cat(sp, dim), torch.cat(done, dim)

    def _all_finished(self):
        if self.grammar is None:
            return bool(self.done.all())
        return bool((self.done | ~self.score_cond.isfinite()).all())

    def _enough_finished(self, frac: float) -> bool:
        if frac >= 1.0:
            return self._all_finished()
        finished = self.done if self.grammar is None else (self.done | ~self.score_cond.isfinite())
        target = max(1, math.ceil(float(frac) * self.total))
        return int(finished.sum().item()) >= target

    def close(self):
        self.graph = None
        self.remainder_graph = None
        self.rng = None
        self.forward_cond = self.forward_prior = self.project = self.project_ctx = None
        self.guided_probs = self.cond_probs = self.finish_sample = None
        self.cond_cache = self.prior_cache = None
        self.token = self.remaining = self.done = self.score_cond = self.score_prior = self.ids = None
        self.model = None
