"""Batched graph sampling with a bounded, reusable CUDA replay workspace."""

from __future__ import annotations

import math
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import fields

import numpy as np
import torch
from rdkit import rdBase
from torch.nn.attention import SDPBackend, sdpa_kernel

from casmi.cuda_graph import capture, eager
from casmi.specworld.generator import GeneratorRollout, _formula_slots
from casmi.specworld.generator_ar import ATOM_STATES, BOS, EOS, HYDROGEN, _decode_with_validity, _Grammar

_REPLAY_STEPS = 8
_MAX_VALENCE = tuple(max((h + order for e, _, h, order in ATOM_STATES if e == i), default=0)
                     for i in range(max(state[0] for state in ATOM_STATES) + 1))


class _Sampler:
    """One batch/length class. Cross-attention KV is shared across draws."""

    def __init__(self, model, memory, counts, cap, dtype):
        self.model, self.cap, self.dtype = model, cap, dtype
        device = counts.device
        shape = len(counts), model.heads, cap, model.dim
        self.self_kv = [(torch.zeros(shape, device=device, dtype=dtype), torch.zeros(shape, device=device, dtype=dtype))
                        for _ in model.blocks]
        self.cross_kv = [tuple(torch.empty((*memory.shape[:2], model.heads, model.dim), dtype=dtype, device=device)
                               for _ in range(2)) for _ in model.blocks]
        self.formula = torch.empty((len(counts), model.token.embedding_dim), device=device, dtype=dtype)
        self.grammar = _Grammar.create(counts, model.max_atoms)
        self.positions = torch.arange(cap, device=device)
        self.atom_positions = torch.arange(model.max_atoms, device=device)
        self.orders = torch.arange(1, 4, device=device)
        self.position = torch.zeros(1, device=device, dtype=torch.long)
        self.token = torch.full_like(counts[:, 0], BOS)
        self.output = torch.zeros(cap, len(counts), dtype=torch.int16, device=device)
        self.uniform = torch.zeros(cap, len(counts), device=device)
        self.inverse_temperature = torch.ones((), device=device)
        self.graph = None

    def reset(self, counts, memory, temperature):
        self.position.zero_()
        self.token.fill_(BOS)
        self.inverse_temperature.fill_(1 / temperature)
        grammar = _Grammar.create(counts, self.model.max_atoms)
        for field in fields(grammar):
            getattr(self.grammar, field.name).copy_(getattr(grammar, field.name))
        self.grammar.active &= counts.any(-1)
        for key, value in self.self_kv:
            # SDPA still reads masked slots. Clear the initial allocation and
            # keep all later cache values finite so stale slots stay harmless.
            key.zero_()
            value.zero_()
        self.formula.copy_(self.model.formula(counts.to(self.model.formula.weight.dtype).asinh()))
        for block, (key, value) in zip(self.model.blocks, self.cross_kv, strict=True):
            k, v = block.memory_kv(memory)
            key.copy_(k)
            value.copy_(v)

    def step(self):
        model = self.model
        x = (model.token(self.token) + model.position(self.position.clamp_max(model.max_length))).to(self.dtype) + self.formula
        for block, cross, (key, value) in zip(model.blocks, self.cross_kv, self.self_kv, strict=True):
            x = block.decode(x, cross, key, value, self.position, self.positions)
        legal = self.grammar.mask(model.atom_states, self.atom_positions, self.orders)
        logits = (model.output(x).float() * self.inverse_temperature).masked_fill(~legal, -torch.inf)
        # Inverse-CDF sampling uses one random number per draw and token step.
        cdf = logits.softmax(-1).cumsum(-1)
        u = self.uniform.index_select(0, self.position).T
        token = (cdf <= u).sum(-1)
        # A rounded CDF may finish below the largest possible uniform draw.
        last_legal = legal.shape[-1] - 1 - legal.flip(-1).long().argmax(-1)
        token = torch.minimum(token, last_legal)
        self.grammar.advance(token, model.atom_states)
        self.token.copy_(token)
        self.output.index_copy_(0, self.position, token.to(torch.int16).unsqueeze(0))
        self.position.add_(1)

    def chunk(self):
        with torch.autocast("cuda", dtype=self.dtype, enabled=self.token.is_cuda, cache_enabled=False):
            for _ in range(_REPLAY_STEPS):
                self.step()

    def run(self, counts, memory, generator, temperature):
        self.uniform.uniform_(generator=generator)
        self.reset(counts, memory, temperature)
        if self.token.is_cuda and self.graph is None:
            torch.cuda.synchronize(self.token.device)
            eager(self.chunk, torch.cuda.Stream(device=self.token.device))
            torch.cuda.synchronize(self.token.device)
            self.reset(counts, memory, temperature)
            self.graph = capture(self.chunk)
            torch.cuda.synchronize(self.token.device)
        end = 0
        while end < self.cap:
            end += _REPLAY_STEPS
            if self.graph is None:
                self.chunk()
            else:
                self.graph.replay()
            if not bool(self.grammar.active.any()):
                break
        return self.output[:end].T.cpu().numpy()


@contextmanager
def sampler_scope(model):
    """Keep all shapes for a bounded panel live until its CUDA stream drains."""
    previous = getattr(model, "_samplers", None)
    was_scoped = getattr(model, "_scoped_samplers", False)
    model._samplers = OrderedDict()
    model._scoped_samplers = True
    try:
        yield
        if model.token.weight.is_cuda:
            torch.cuda.synchronize(model.token.weight.device)
    finally:
        model._samplers = previous
        model._scoped_samplers = was_scoped


def _sampler_for(model, memory, counts, cap, dtype, backends):
    cache = getattr(model, "_samplers", None)
    if cache is None:
        model._samplers = cache = OrderedDict()
    # Separate different model/autocast allocations after moves or weight reloads.
    key = (counts.device, counts.shape[0], memory.shape[0], cap, dtype, backends, model.token.weight.data_ptr())
    sampler = cache.pop(key, None)
    if sampler is None:
        sampler = _Sampler(model, memory, counts, cap, dtype)
    cache[key] = sampler
    if len(cache) > 4 and not getattr(model, "_scoped_samplers", False):
        _, old = cache.popitem(last=False)
        if old.graph is not None:
            torch.cuda.synchronize(old.token.device)
            old.graph.reset()
    return sampler


def _sample_formula_posteriors(model, spec, posterior, analog, formulas, *, draws, generator, temperature, dtype):
    """Keep the posterior tied to its own hypothesis, preserving round-robin draw order."""
    batch, width, bits = posterior.shape
    if (batch != len(formulas) or bits != 8192 or any(len(menu) > width for menu in formulas)):
        raise ValueError("posterior tensor must cover every formula hypothesis")
    out = GeneratorRollout(*([[""] * draws for _ in range(batch)] for _ in range(3)),
                           np.full((batch, draws), -1, np.int64),
                           *(np.zeros((batch, draws), dtype=bool) for _ in range(3)))
    for size in sorted({len(menu) for menu in formulas} - {0}):
        rows = [b for b, menu in enumerate(formulas) if len(menu) == size]
        selected = torch.as_tensor(rows, device=posterior.device)

        sub_spec = _select_rows(spec, selected)
        sub_analog = None if analog is None else _select_rows(analog, selected)
        for idx in range(min(size, draws)):
            positions = np.arange(idx, draws, size)
            menus = [(formulas[b][idx],) for b in rows]
            chunk = sample_graphs(model, sub_spec, posterior[selected, idx], sub_analog, menus,
                                  draws=len(positions), generator=generator, temperature=temperature, dtype=dtype)
            for b, i in enumerate(rows):
                for name in ("smiles", "ik14", "keys"):
                    dest, src = getattr(out, name)[i], getattr(chunk, name)[b]
                    for position, text in zip(positions, src, strict=True):
                        dest[position] = text
                out.formula_ids[i, positions] = np.where(chunk.formula_ids[b] >= 0, idx, -1)
                for name in ("parse_valid", "formula_valid", "completed"):
                    getattr(out, name)[i, positions] = getattr(chunk, name)[b]
    return out


def _select_rows(record, ids):
    return type(record)(**{f.name: value[ids] for f in fields(record)
                          if (value := getattr(record, f.name)) is not None})


def sample_graphs(model, spec, posterior, analog, formulas, *, draws, generator, temperature, dtype):
    batch, device = spec.h_query.shape[0], spec.h_query.device
    if len(formulas) != batch or draws < 1 or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("expected a formula menu per query, positive draws and temperature")
    if posterior.ndim == 3:
        return _sample_formula_posteriors(model, spec, posterior, analog, formulas, draws=draws,
                                          generator=generator, temperature=temperature, dtype=dtype)
    if posterior.shape != (batch, 8192):
        raise ValueError("expected one formula menu and 8192 posterior bits per query")
    atoms, valid = (None, None) if analog is None else (analog.h_atom, analog.atom_mask & analog.cand_valid[..., None])
    if atoms is not None and atoms.shape[1] != 3:
        raise ValueError("AR graph memory requires three donor slots, including masked slots")

    ids = np.full((batch, draws), -1, np.int64)
    counts = np.zeros((batch, draws, len(_MAX_VALENCE)), np.int64)
    max_length = 0
    for b, menu in enumerate(formulas):
        for f, formula in enumerate(menu[:draws]):
            try:
                _, vector = _formula_slots(formula)
            except ValueError:
                continue
            heavy = sum(vector) - vector[HYDROGEN]
            if not 0 < heavy <= model.max_atoms or any(x < 0 for x in vector):
                continue
            max_bond_sum = (sum(n * v for n, v in zip(vector, _MAX_VALENCE, strict=True)) - vector[HYDROGEN]) // 2
            if max_bond_sum < heavy - 1:
                continue
            ids[b, f::len(menu)] = f
            counts[b, f::len(menu)] = vector
            max_length = max(max_length, heavy + max_bond_sum + 1)
    smiles, ik14, keys = ([[""] * draws for _ in range(batch)] for _ in range(3))
    parse_valid, formula_valid, completed = (np.zeros((batch, draws), dtype=bool) for _ in range(3))
    if not max_length:
        return GeneratorRollout(smiles, ik14, keys, ids, parse_valid, formula_valid, completed)
    cap = 32 * ((max_length + 31) // 32)
    if dtype is None:
        if device.type == "cuda":
            with torch.cuda.device(device):
                bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
            dtype = torch.bfloat16 if bf16 else torch.float16
        else:
            dtype = model.token.weight.dtype
    count_tensor = torch.from_numpy(counts.reshape(-1, len(_MAX_VALENCE))).to(device)
    # Use one portable SDPA backend for the captured decode across draw
    # group widths and cache bands.
    backends = (SDPBackend.MATH,)
    with (sdpa_kernel(list(backends)),
          torch.autocast("cuda", dtype=dtype, enabled=device.type == "cuda", cache_enabled=False)):
        memory = model.condition(spec.h_query, spec.h_peak, spec.peak_valid, posterior, atoms, valid)
        sampler = _sampler_for(model, memory, count_tensor, cap, dtype, backends)
        try:
            tape = sampler.run(count_tensor, memory, generator, temperature)
        except torch.AcceleratorError as error:
            error.add_note(f"AR replay shape batch={batch}, draws={draws}, positions={cap}, dtype={dtype}")
            raise
    with rdBase.BlockLogs():
        for row, graph in enumerate(tape):
            b, draw = divmod(row, draws)
            if ids[b, draw] >= 0 and EOS in graph:
                completed[b, draw] = True
                end = int(np.argmax(graph == EOS))
                drawing, parse_valid[b, draw], formula_valid[b, draw] = _decode_with_validity(
                    tuple(graph[:end + 1].tolist()), tuple(counts[b, draw].tolist()),
                )
                smiles[b][draw], ik14[b][draw], keys[b][draw] = drawing
    return GeneratorRollout(smiles, ik14, keys, ids, parse_valid, formula_valid, completed)
