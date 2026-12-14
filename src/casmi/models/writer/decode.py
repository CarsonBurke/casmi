from __future__ import annotations

import math
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi.core.chem import ELEMENT_INDEX, ELEMENT_MASSES, formula_vector, metric_key, parse_formula
from casmi.core.device import cuda_autocast, inference_autocast_dtype, require_fp32_matmul
from casmi.core.spectra import AdductVocab
from casmi.models.inverse.annotate import ion_deltas
from casmi.models.writer.annotate import (
    ABSENT,
    adduct_carrier_table,
    align_peaks_lossless,
    annotate_row_iso,
    fill_peak_analog_slot,
)
from casmi.models.writer.grammar import FormulaConstrainedGrammar
from casmi.models.writer.model import (
    N_ELEMENTS,
    AnalogWriter,
    DecodeCache,
    WriterConfig,
    c_feat_dim,
    config_of,
    context_len,
    evidence_fields,
)
from casmi.models.writer.vocab import Vocab, canonical_smiles, stereo_free
from casmi.nn.cuda_graph import compiled

RDLogger.DisableLog("rdApp.*")

_FAST_TAUT = rdMolStandardize.TautomerEnumerator()
_FAST_TAUT.SetMaxTautomers(64)
_FAST_TAUT.SetMaxTransforms(64)
_FAST_TAUT.SetReassignStereo(False)

_M2_SEED_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


@lru_cache(maxsize=65536)
def _seed_metric_key(smiles: str) -> str:
    if not smiles:
        return ""
    try:
        return str(metric_key(smiles) or "")
    except Exception:
        return ""


@lru_cache(maxsize=65536)
def _seed_m2_fp(smiles: str) -> np.ndarray | None:
    if not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    raw = _M2_SEED_GEN.GetFingerprintAsNumPy(mol)
    return raw.reshape(256, 8)[:, ::-1].reshape(2048).astype(np.float32, copy=False)


I_H = ELEMENT_INDEX["H"]

PORTFOLIO_PRESETS: dict[
    str,
    tuple[tuple[str, ...], tuple[float, ...], tuple[str, ...]]
    | tuple[tuple[str, ...], tuple[float, ...], tuple[str, ...], tuple[bool, ...]],
] = {
    "v4_full": (
        ("lib_t090", "mix_t095", "db_t090", "db_t105", "blind_t090", "blind_t105"),
        (0.90, 0.95, 0.90, 1.05, 0.90, 1.05),
        ("lib", "mix", "db_all4", "db_all4", "blind", "blind"),
        (True, True, True, False, True, False),
    ),
    "v4_full_96": (
        ("lib_t090", "mix_t095", "db_t090", "blind_t090"),
        (0.90, 0.95, 0.90, 0.90),
        ("lib", "mix", "db_all4", "blind"),
        (True, True, True, True),
    ),
    "db_fp": (
        ("db_t090", "db_t105", "blind_t090", "blind_t105"),
        (0.90, 1.05, 0.90, 1.05),
        ("db_all4", "db_all4", "blind", "blind"),
        (True, False, True, False),
    ),
    "db_fp_96": (
        ("db_t090", "db_t105", "blind_t090", "blind_t105"),
        (0.90, 1.05, 0.90, 1.05),
        ("db_all4", "db_all4", "blind", "blind"),
        (True, True, True, True),
    ),
    "refine_db": (
        ("refine_t075", "refine_t092"),
        (0.75, 0.92),
        ("db_all4", "db_all4"),
        (True, True),
    ),
    "v2": (
        ("lib_t100_a", "lib_t100_b", "lib_t100_c", "db1_lib", "db2_lib", "db3_lib", "db4_lib", "db_all4"),
        (1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00),
        ("lib", "lib", "lib", "db1", "db2", "db3", "db4", "db_all4"),
    ),
    "v1": (
        ("lib_t100", "lib_t115", "db1_lib", "db2_lib", "db3_lib", "db4_lib", "db_all4", "blind_t115"),
        (1.00, 1.15, 1.00, 1.00, 1.00, 1.00, 1.00, 1.15),
        ("lib", "lib", "db1", "db2", "db3", "db4", "db_all4", "blind"),
    ),
    "lib_only": (
        ("lib_t090", "lib_t100", "lib_t110", "blind_t105"),
        (0.90, 1.00, 1.10, 1.05),
        ("lib", "lib", "lib", "blind"),
    ),
    "fp_balanced": (
        ("lib_t090", "lib_t105", "blind_t085", "blind_t100"),
        (0.90, 1.05, 0.85, 1.00),
        ("lib", "lib", "blind", "blind"),
        (True, False, True, False),
    ),
    "blind_fp": (
        ("blind_t085", "blind_t100", "blind_t105"),
        (0.85, 1.00, 1.05),
        ("blind", "blind", "blind"),
        (True, False, True),
    ),
    "blind": (
        ("blind_t100", "blind_t115"),
        (1.00, 1.15),
        ("blind", "blind"),
    ),
}


def _unpack_portfolio_preset(
    preset_spec: tuple,
) -> tuple[tuple[str, ...], tuple[float, ...], tuple[str, ...], tuple[bool, ...]]:
    if len(preset_spec) == 3:
        names, temps, kinds = preset_spec
        return names, temps, kinds, (True,) * len(names)
    if len(preset_spec) == 4:
        names, temps, kinds, use_fps = preset_spec
        return names, temps, kinds, tuple(bool(x) for x in use_fps)
    raise ValueError(f"invalid portfolio preset tuple length: {len(preset_spec)}")


def resolve_portfolio_preset(
    preset: str,
    *,
    context_slots: int,
    has_lib: bool,
    has_db: bool,
    trained_db: bool = False,
    has_fp: bool = False,
    total_draws: int | None = None,
) -> str:
    if preset != "auto" and preset not in PORTFOLIO_PRESETS:
        raise ValueError(f"unknown portfolio preset {preset!r}")
    if context_slots <= 0:
        return "blind"
    compact_fp = total_draws is not None and int(total_draws) <= 96
    if preset == "auto":
        if trained_db and has_db:
            if has_fp:
                if has_lib:
                    return "v4_full_96" if compact_fp else "v4_full"
                return "db_fp_96" if compact_fp else "db_fp"
            return "v2"
        if has_lib:
            return "fp_balanced" if has_fp else "lib_only"
        return "blind_fp" if has_fp else "blind"
    if preset in ("v1", "v2", "v4_full", "v4_full_96", "db_fp", "db_fp_96", "refine_db") and not has_db:
        if has_lib:
            return "fp_balanced" if has_fp else "lib_only"
        return "blind_fp" if has_fp else "blind"
    return preset


@dataclass(frozen=True)
class AnalogSeed:
    smiles: str
    formula: np.ndarray
    mass: float
    sim: float
    mz: np.ndarray
    w: np.ndarray
    carrier: int = -1
    kind: float = 0.0


@dataclass(frozen=True)
class GeneratedCandidate:
    smiles: str
    key: str
    formula: str
    logp: float
    count: int
    source: str = "c3_writer"


_DEFAULT_CUDA_GRAPH_CHUNK = 8


def _resolve_graph_chunk(graph_chunk: int | None, length: int, use_cuda_graph: bool) -> int:
    if isinstance(length, bool) or int(length) < 2:
        raise ValueError(f"decode length must be an integer >= 2, got {length!r}")
    max_chunk = int(length) - 1
    if graph_chunk is None:
        return min(_DEFAULT_CUDA_GRAPH_CHUNK, max_chunk) if use_cuda_graph else 1
    if type(graph_chunk) is not int or graph_chunk < 1:
        raise ValueError("graph chunk must be a positive integer")
    return min(graph_chunk, max_chunk)


class WriterDecodeWorkspace:
    def __init__(
        self,
        model: AnalogWriter,
        vocab: Vocab,
        memory: torch.Tensor,
        mask: torch.Tensor,
        atoms: torch.Tensor,
        width: int,
        length: int,
        *,
        temperature: float = 1.0,
        graph_chunk: int | None = None,
        fp32: bool = False,
        autocast_dtype: torch.dtype | None = None,
        ctx_mem: torch.Tensor | None = None,
        ctx_mask: torch.Tensor | None = None,
        compact_cross: bool = False,
        grouped_cross: bool = False,
        strict_smiles: bool | str = "constrained",
        use_compile: bool | None = None,
        use_cuda_graph: bool | None = None,
    ):
        t_init = float(temperature)
        if not (t_init > 0.0):
            raise ValueError(f"temperature must be positive, got {temperature!r}")
        self.model = model
        self.vocab = vocab
        self.q_batch = int(memory.shape[0])
        self.width = int(width)
        self.length = int(length)
        self.total = self.q_batch * self.width
        self.compact_cross = bool(compact_cross) and self.q_batch > 1
        if grouped_cross and not self.compact_cross:
            raise ValueError("grouped cross-attention needs query-owned KV")
        self.grouped_cross = bool(grouped_cross)
        device = memory.device
        self.device = device
        self.temperature = torch.tensor(t_init, device=device, dtype=torch.float32)
        self.rng = torch.Generator(device=device)
        self.dtype = (
            autocast_dtype
            if (autocast_dtype is not None and not fp32)
            else inference_autocast_dtype(device, fp32=fp32)
        )
        is_cuda = device.type == "cuda"
        self.use_compile = is_cuda if use_compile is None else (bool(use_compile) and is_cuda)
        self.use_cuda_graph = is_cuda if use_cuda_graph is None else (bool(use_cuda_graph) and is_cuda)
        self.graph_chunk = _resolve_graph_chunk(graph_chunk, self.length, self.use_cuda_graph)

        self.project = (
            compiled(self._project_memory, variants=8, fullgraph=True, dynamic=None)
            if self.use_compile
            else self._project_memory
        )
        self.project_ctx = (
            (
                compiled(self._project_context, variants=8, fullgraph=True, dynamic=None)
                if self.use_compile
                else self._project_context
            )
            if ctx_mem is not None
            else None
        )
        with cuda_autocast(device, self.dtype):
            cross = self.project(memory)
            ctx_kv = self.project_ctx(ctx_mem) if ctx_mem is not None else None

        self.cond_pad = (-mask.shape[-1]) % 8 if self.grouped_cross else 0
        self.ctx_pad = (-ctx_mask.shape[-1]) % 8 if (self.grouped_cross and ctx_mask is not None) else 0
        shape = (self.total, model.config.heads, length, model.config.d // model.config.heads)

        def _padded(t: torch.Tensor, pad: int) -> torch.Tensor:
            return F.pad(t, (0, 0, 0, pad) if t.ndim == 4 else (0, pad)) if pad else t

        def _tile(t: torch.Tensor, pad: int = 0) -> torch.Tensor:
            t = _padded(t, pad)
            if self.compact_cross:
                return t.clone()
            if self.q_batch == 1:
                return t.clone().expand(self.total, *t.shape[1:])
            return (
                t[:, None]
                .expand(self.q_batch, self.width, *t.shape[1:])
                .reshape(self.total, *t.shape[1:])
                .contiguous()
            )

        if ctx_kv is not None and ctx_mask is not None:
            ctx_some = ctx_mask.any(1)
            ctx_safe_mask = _tile(ctx_mask | ~ctx_some[:, None], self.ctx_pad)
            ctx_some_exp = _tile(ctx_some)
            ctx_kv_exp = [(_tile(k, self.ctx_pad), _tile(v, self.ctx_pad)) for k, v in ctx_kv]
        else:
            ctx_kv_exp = ctx_safe_mask = ctx_some_exp = None

        cross_draws = self.width if self.compact_cross else 1
        self.cache = DecodeCache(
            [k.new_zeros(shape) for k, _ in cross],
            [v.new_zeros(shape) for _, v in cross],
            [(_tile(k, self.cond_pad), _tile(v, self.cond_pad)) for k, v in cross],
            _tile(mask, self.cond_pad),
            torch.zeros((), device=device, dtype=torch.long),
            ctx=ctx_kv_exp,
            ctx_mask=ctx_safe_mask,
            ctx_some=ctx_some_exp,
            cross_draws=cross_draws,
            grouped_cross=self.grouped_cross,
        )
        self.atoms = atoms.to(device=device, dtype=torch.float32)
        self.has_elem_tok = (self.atoms > 0).any(0)
        self.token = torch.full((self.total,), vocab.bos, device=device, dtype=torch.long)
        self.remaining = torch.zeros(self.total, atoms.shape[-1], device=device, dtype=torch.float32)
        self.done = torch.zeros(self.total, device=device, dtype=torch.bool)
        self.score = torch.zeros(self.total, device=device, dtype=torch.float32)
        self.ids = torch.full((self.total, length), vocab.pad, device=device, dtype=torch.long)

        if strict_smiles in (True, "constrained"):
            self.grammar: FormulaConstrainedGrammar | None = FormulaConstrainedGrammar(vocab, self.total, length, device)
        elif strict_smiles in (False, "none", None):
            self.grammar = None
        else:
            raise ValueError(f"unknown strict_smiles mode: {strict_smiles!r}")

        self.forward_step = (
            compiled(model.step, variants=8, fullgraph=True, dynamic=None) if self.use_compile else model.step
        )
        self.step_probs = (
            compiled(self._step_probs, variants=8, fullgraph=True, dynamic=None)
            if self.use_compile
            else self._step_probs
        )
        self.finish_sample = (
            compiled(self._finish_sample, variants=8, fullgraph=True, dynamic=None)
            if self.use_compile
            else self._finish_sample
        )
        self.graph: torch.cuda.CUDAGraph | None = None
        self.remainder_graph: torch.cuda.CUDAGraph | None = None

    def _project_memory(self, memory: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
        return [block.project_cached_memory(memory) for block in self.model.decoder]

    def _project_context(self, ctx_mem: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
        return [attn.project_context(ctx_mem) for attn in self.model.ctx_attn]

    def _legal(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        allowed = (self.atoms[None] <= self.remaining[:, None]).all(-1)
        heavy_complete = (self.remaining == 0).all(-1)
        inactive = self.done | ~self.score.isfinite()
        if self.grammar is None:
            allowed[:, self.vocab.pad] = False
            allowed[:, self.vocab.bos] = False
            allowed[:, self.vocab.eos] = heavy_complete
            oov_elem = ((self.remaining > 0) & (~self.has_elem_tok[None])).any(-1)
            allowed = allowed & (~oov_elem[:, None])
            failed = (~allowed.any(-1) | oov_elem) & ~inactive
        else:
            allowed = self.grammar.mask(allowed, heavy_complete, self.remaining, self.cache.position)
            failed = ~allowed.any(-1) & ~inactive
        return allowed, inactive | failed, failed

    def _step_probs(self, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        allowed, inactive, failed = self._legal()
        invalid = ~allowed | inactive[:, None]
        lc = logits.float().masked_fill(invalid, -torch.inf)
        lc[:, self.vocab.eos] = torch.where(inactive, 0.0, lc[:, self.vocab.eos])
        logp = F.log_softmax(lc, -1)
        probs = F.softmax(lc / self.temperature, -1)
        logp = logp.masked_fill(failed[:, None], -torch.inf)
        return logp, probs

    def _finish_sample(self, logp: torch.Tensor, next_token: torch.Tensor) -> None:
        idx = next_token[:, None]
        chosen = logp.gather(1, idx)[:, 0]
        active = ~self.done & self.score.isfinite() & chosen.isfinite()
        if self.grammar is not None:
            self.grammar.advance(next_token, active)
        self.done.logical_or_(active & (next_token == self.vocab.eos))
        self.score.add_(chosen)
        self.token.copy_(next_token)
        self.ids.index_copy_(1, self.cache.position.reshape(1), idx)
        self.remaining.sub_(self.atoms[next_token])

    def _body(self) -> None:
        with cuda_autocast(self.device, self.dtype, cache_enabled=False):
            logits = self.forward_step(self.token, self.remaining, self.cache)
            logp, probs = self.step_probs(logits)
            next_token = torch.multinomial(probs, 1, generator=self.rng)[:, 0]
            self.finish_sample(logp, next_token)

    def set_temperature(self, temperature: float) -> None:
        t = float(temperature)
        if not (t > 0.0):
            raise ValueError(f"temperature must be positive, got {temperature!r}")
        self.temperature.fill_(t)

    def seed(self, seed: int) -> None:
        self.rng.manual_seed(int(seed))

    def reset(
        self,
        heavy: torch.Tensor,
        hydrogens: torch.Tensor | None = None,
        target_charge: torch.Tensor | None = None,
    ) -> None:
        self.cache.position.zero_()
        self.token.fill_(self.vocab.bos)
        if self.q_batch == 1:
            self.remaining.copy_(heavy.expand(self.total, -1))
        else:
            self.remaining.view(self.q_batch, self.width, -1).copy_(heavy[:, None, :])
        self.done.zero_()
        self.score.zero_()
        if self.grammar is not None:
            if hydrogens is None:
                raise ValueError("strict SMILES sampling requires one hydrogen count per query")
            h_rep = hydrogens[:, None].expand(self.q_batch, self.width).reshape(-1)
            q_rep = (
                None
                if target_charge is None
                else target_charge[:, None].expand(self.q_batch, self.width).reshape(-1)
            )
            self.grammar.reset(h_rep, q_rep)
        self.ids.fill_(self.vocab.pad)
        self.ids[:, 0] = self.vocab.bos

    def _new_graph(self) -> torch.cuda.CUDAGraph:
        graph = torch.cuda.CUDAGraph()
        graph.register_generator_state(self.rng)
        return graph

    def capture(
        self,
        heavy: torch.Tensor,
        hydrogens: torch.Tensor | None = None,
        target_charge: torch.Tensor | None = None,
    ) -> None:
        if not self.use_cuda_graph or self.graph is not None:
            return
        if self.dtype is None:
            require_fp32_matmul(self.device)
        rng_state = self.rng.get_state()
        side = torch.cuda.Stream(device=self.device)
        side.wait_stream(torch.cuda.current_stream(self.device))
        try:
            with torch.cuda.stream(side):
                for _ in range(2):
                    self.reset(heavy, hydrogens, target_charge)
                    self._body()
            torch.cuda.current_stream(self.device).wait_stream(side)
            self.reset(heavy, hydrogens, target_charge)
            graph = self._new_graph()
            with torch.cuda.graph(graph, capture_error_mode="thread_local"):
                for _ in range(self.graph_chunk):
                    self._body()
            remainder = (self.length - 1) % self.graph_chunk
            remainder_graph = None
            if remainder:
                self.reset(heavy, hydrogens, target_charge)
                remainder_graph = self._new_graph()
                with torch.cuda.graph(remainder_graph, pool=graph.pool(), capture_error_mode="thread_local"):
                    for _ in range(remainder):
                        self._body()
            self.graph, self.remainder_graph = graph, remainder_graph
        finally:
            self.rng.set_state(rng_state)
            self.reset(heavy, hydrogens, target_charge)

    def _copy_tiled(self, dst: torch.Tensor, src: torch.Tensor, pad: int = 0) -> None:
        if pad:
            dst = dst[..., :-pad, :] if dst.ndim == 4 else dst[..., :-pad]
        if self.compact_cross:
            dst.copy_(src)
        elif self.q_batch == 1:
            dst[:1].copy_(src)
        else:
            dst.view(self.q_batch, self.width, *src.shape[1:]).copy_(src[:, None])

    def update_memory(
        self,
        memory: torch.Tensor,
        mask: torch.Tensor,
        *,
        ctx_mem: torch.Tensor | None = None,
        ctx_mask: torch.Tensor | None = None,
    ) -> None:
        if self.dtype is None and self.device.type == "cuda":
            require_fp32_matmul(self.device)
        with cuda_autocast(self.device, self.dtype):
            for (new_k, new_v), (k, v) in zip(self.project(memory), self.cache.cross, strict=True):
                self._copy_tiled(k, new_k, self.cond_pad)
                self._copy_tiled(v, new_v, self.cond_pad)
            if ctx_mem is not None and ctx_mask is not None and self.cache.ctx is not None:
                for (new_k, new_v), (k, v) in zip(self.project_ctx(ctx_mem), self.cache.ctx, strict=True):
                    self._copy_tiled(k, new_k, self.ctx_pad)
                    self._copy_tiled(v, new_v, self.ctx_pad)
                some = ctx_mask.any(1)
                self._copy_tiled(self.cache.ctx_mask, ctx_mask | ~some[:, None], self.ctx_pad)
                self._copy_tiled(self.cache.ctx_some, some)
        self._copy_tiled(self.cache.mask, mask, self.cond_pad)

    def _enough_finished(self, frac: float) -> bool:
        finished = self.done | ~self.score.isfinite()
        if frac >= 1.0:
            return bool(finished.all())
        target = max(1, math.ceil(float(frac) * self.total))
        return int(finished.sum().item()) >= target

    @torch.inference_mode()
    def sample_rounds(
        self,
        heavy: torch.Tensor,
        rounds: int,
        *,
        hydrogens: torch.Tensor | None = None,
        target_charge: torch.Tensor | None = None,
        max_steps: int | None = None,
        early_exit_frac: float = 1.0,
        check_every: int = 16,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.grammar is not None and (hydrogens is None or hydrogens.shape != (self.q_batch,)):
            raise ValueError("strict SMILES sampling requires one hydrogen count per query")
        full_steps = self.length - 1
        eff_steps = full_steps if max_steps is None else max(1, min(int(max_steps), full_steps))
        eff_check = max(1, int(check_every))
        if self.use_cuda_graph:
            self.capture(heavy, hydrogens, target_charge)
        n_chunks = eff_steps // self.graph_chunk
        tail = eff_steps - n_chunks * self.graph_chunk
        chunk_check = max(1, (eff_check + self.graph_chunk - 1) // self.graph_chunk)
        run_remainder = (self.remainder_graph is not None) and (eff_steps == full_steps)
        ids_out, sc_out, done_out = [], [], []
        for _ in range(rounds):
            self.reset(heavy, hydrogens, target_charge)
            if self.use_cuda_graph and self.graph is not None:
                exited = False
                for chunk_i in range(n_chunks):
                    self.graph.replay()
                    steps_done = (chunk_i + 1) * self.graph_chunk
                    if (
                        steps_done < eff_steps
                        and (chunk_i + 1) % chunk_check == 0
                        and self._enough_finished(early_exit_frac)
                    ):
                        exited = True
                        break
                if not exited and tail > 0:
                    if run_remainder:
                        self.remainder_graph.replay()
                    else:
                        base_step = n_chunks * self.graph_chunk
                        for t in range(tail):
                            self._body()
                            step_num = base_step + t + 1
                            if (
                                step_num < eff_steps
                                and step_num % eff_check == 0
                                and self._enough_finished(early_exit_frac)
                            ):
                                break
            else:
                for step in range(eff_steps):
                    self._body()
                    if (
                        step + 1 < eff_steps
                        and (step + 1) % eff_check == 0
                        and self._enough_finished(early_exit_frac)
                    ):
                        break
            ids_out.append(self.ids.view(self.q_batch, self.width, self.length).to(torch.uint8).cpu())
            sc_out.append(self.score.view(self.q_batch, self.width).cpu())
            done_out.append(self.done.view(self.q_batch, self.width).cpu())
        return torch.cat(ids_out, dim=1), torch.cat(sc_out, dim=1), torch.cat(done_out, dim=1)

    def close(self) -> None:
        self.graph = None
        self.remainder_graph = None
        self.cache = None
        self.model = None


def build_evidence_rows(
    scans_batch: list[list[dict]],
    formulas: np.ndarray,
    adduct_vocab: AdductVocab,
    config: WriterConfig,
) -> dict[str, np.ndarray]:
    b = len(scans_batch)
    s_max = config.spectra
    t_max = config.peaks
    a_max = config.alts
    out = {
        "source": np.zeros(b, dtype=np.uint8),
        "s_adduct": np.full((b, s_max), -1, dtype=np.int16),
        "s_ce": np.full((b, s_max, config.energies), np.nan, dtype=np.float32),
        "s_pmz": np.zeros((b, s_max), dtype=np.float32),
        "p_slot": np.full((b, t_max), ABSENT, dtype=np.uint8),
        "p_mz": np.zeros((b, t_max), dtype=np.float32),
        "p_w": np.zeros((b, t_max), dtype=np.float32),
        "p_sw": np.zeros((b, t_max, s_max), dtype=np.float32),
        "p_n": np.zeros((b, t_max), dtype=np.uint8),
        "p_alt": np.zeros((b, t_max, a_max, N_ELEMENTS), dtype=np.uint8),
        "p_err": np.zeros((b, t_max, a_max), dtype=np.int16),
        "p_kind": np.zeros((b, t_max, a_max), dtype=np.uint8),
    }
    deltas = np.stack(
        [ion_deltas(int(adduct_vocab.charge[i]), float(adduct_vocab.carrier_mass[i])) for i in range(len(adduct_vocab))],
        axis=0,
    )
    ad_index = adduct_vocab.index
    for i, scans in enumerate(scans_batch):
        use = scans[:s_max]
        k = len(use)
        if k == 0:
            continue
        cand_slot_parts: list[np.ndarray] = []
        cand_mz_parts: list[np.ndarray] = []
        cand_w_parts: list[np.ndarray] = []
        valid_slots = 0
        for sc in use:
            if "adduct_id" in sc and sc["adduct_id"] is not None:
                ad_id = int(sc["adduct_id"])
            else:
                ad_id = int(ad_index.get(str(sc.get("adduct") or "[M+H]+"), -1))
            if ad_id < 0 or ad_id >= config.adducts:
                continue
            sl = valid_slots
            valid_slots += 1
            out["s_adduct"][i, sl] = ad_id
            pmz_raw = sc.get("precursor_mz")
            pmz_val = float(pmz_raw) if pmz_raw is not None else 0.0
            out["s_pmz"][i, sl] = pmz_val if (math.isfinite(pmz_val) and pmz_val > 0.0) else 0.0
            ce_vals = sc.get("ce") if sc.get("ce") is not None else sc.get("collision_energy_ev")
            if ce_vals is not None:
                ce_arr = np.asarray(ce_vals, dtype=np.float32).reshape(-1)[: config.energies]
                out["s_ce"][i, sl, : len(ce_arr)] = np.where(np.isfinite(ce_arr) & (ce_arr > 0.0), ce_arr, np.nan)
            mz = np.asarray(sc.get("mz", ()), dtype=np.float64).reshape(-1)
            inten = np.asarray(sc.get("intensity", ()), dtype=np.float32).reshape(-1)
            ok = np.isfinite(mz) & np.isfinite(inten) & (mz > 0.0) & (inten > 0.0)
            mz, inten = mz[ok], inten[ok]
            if len(mz) == 0:
                continue
            if len(mz) > 128:
                keep = np.argsort(-inten, kind="mergesort")[:128]
                mz, inten = mz[keep], inten[keep]
            top = float(inten.max())
            w = np.sqrt(inten / max(top, 1e-12)).astype(np.float32)
            cand_slot_parts.append(np.full(len(mz), sl, dtype=np.int64))
            cand_mz_parts.append(mz)
            cand_w_parts.append(w)
        if cand_mz_parts:
            cand_slot = np.concatenate(cand_slot_parts)
            cand_mz = np.concatenate(cand_mz_parts)
            cand_w = np.concatenate(cand_w_parts)
            align_peaks_lossless(
                i,
                valid_slots,
                out["s_adduct"],
                cand_slot,
                cand_mz,
                cand_w,
                len(cand_mz),
                out["p_slot"],
                out["p_mz"],
                out["p_w"],
                out["p_sw"],
            )
            if config.annotated:
                annotate_row_iso(
                    i,
                    np.asarray(formulas[i], dtype=np.int64),
                    deltas,
                    out["s_adduct"],
                    out["p_slot"],
                    out["p_mz"],
                    out["p_n"],
                    out["p_alt"],
                    out["p_err"],
                    out["p_kind"],
                )
    return out


def build_context_rows(
    evidence: dict[str, np.ndarray],
    formulas: np.ndarray,
    config: WriterConfig,
    vocab: Vocab,
    adduct_carrier: np.ndarray,
    *,
    spectral_analogs: list[list[AnalogSeed]] | None = None,
    db_seeds: list[list[AnalogSeed]] | None = None,
    slice_kind: str = "lib",
    query_fp_m2: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    n = len(formulas)
    k_slots = config.context
    la = min(context_len(config.max_len), config.max_len)
    is_v2 = bool(config.context_v2)
    ctx = {
        "c_tok": np.full((n, k_slots, la), config.pad, dtype=np.uint8),
        "c_formula": np.zeros((n, k_slots, N_ELEMENTS), dtype=np.int16),
        "c_feat": np.zeros((n, k_slots, c_feat_dim(config)), dtype=np.float32),
        "p_analog": np.zeros((n, config.peaks, k_slots, 4), dtype=np.float32),
    }
    if k_slots <= 0 or slice_kind == "blind":
        return ctx
    el_mass = np.asarray(ELEMENT_MASSES, dtype=np.float64)
    for i in range(n):
        q_mass = float(formulas[i].astype(np.float64) @ el_mass)
        q_heavy = float(max(int(formulas[i, 0]) + int(formulas[i, 2:].sum()), 1))
        q_peaks = int((evidence["p_slot"][i] != ABSENT).sum())
        libs = spectral_analogs[i] if spectral_analogs is not None else []
        dbs = db_seeds[i] if db_seeds is not None else []
        chosen: list[tuple[AnalogSeed, float]] = []
        if slice_kind == "lib":
            chosen = [(s, 0.0) for s in libs[:k_slots]]
        elif slice_kind == "mix":
            half_k = max(1, k_slots // 2)
            chosen.extend((s, 0.0) for s in libs[:half_k])
            need_db = k_slots - len(chosen)
            chosen.extend((s, 1.0) for s in dbs[:need_db])
            if len(chosen) < k_slots:
                chosen.extend((s, 0.0) for s in libs[half_k : half_k + (k_slots - len(chosen))])
        elif slice_kind in ("db1", "db2", "db3", "db4"):
            idx = int(slice_kind[2:]) - 1
            if idx < len(dbs):
                chosen.append((dbs[idx], 1.0))
            need = k_slots - len(chosen)
            chosen.extend((s, 0.0) for s in libs[:need])
        elif slice_kind == "db_all4":
            chosen = [(s, 1.0) for s in dbs[:k_slots]]
        else:
            raise ValueError(f"unknown slice_kind {slice_kind!r}")
        q_m2_i = query_fp_m2[i] if query_fp_m2 is not None else None
        q_m2_norm = float(np.linalg.norm(q_m2_i)) if q_m2_i is not None else 0.0
        q_m2_sum = float(q_m2_i.sum()) if q_m2_i is not None else 0.0
        for slot_r, (seed, kind_val) in enumerate(chosen[:k_slots]):
            ids = vocab.encode(seed.smiles)
            if ids is None or len(ids) > la:
                continue
            ctx["c_tok"][i, slot_r, : len(ids)] = ids.astype(np.uint8)
            ctx["c_formula"][i, slot_r] = seed.formula.astype(np.int16)
            if q_peaks > 0 and len(seed.mz) > 0:
                mz_a = np.asarray(seed.mz, dtype=np.float32)
                w_a = np.asarray(seed.w, dtype=np.float32)
                w_max = float(w_a.max())
                if w_max > 0.0:
                    w_a = w_a / w_max
                if len(mz_a) > 1 and (mz_a[1:] < mz_a[:-1]).any():
                    ord_m = np.argsort(mz_a, kind="mergesort")
                    mz_a, w_a = mz_a[ord_m], w_a[ord_m]
                cos_d, cos_m, fd, fs, fabs = fill_peak_analog_slot(
                    i,
                    i,
                    slot_r,
                    q_peaks,
                    evidence["p_slot"],
                    evidence["p_mz"],
                    evidence["p_w"],
                    evidence["s_adduct"],
                    adduct_carrier,
                    q_mass,
                    float(seed.mass),
                    int(seed.carrier),
                    mz_a,
                    w_a,
                    len(mz_a),
                    ctx["p_analog"],
                )
                ctx["c_feat"][i, slot_r, 0] = cos_d
                ctx["c_feat"][i, slot_r, 1] = cos_d if kind_val >= 0.5 else cos_m
                ctx["c_feat"][i, slot_r, 2] = fd
                ctx["c_feat"][i, slot_r, 3] = 0.0 if kind_val >= 0.5 else fs
                if is_v2:
                    ctx["c_feat"][i, slot_r, 4] = fabs
                    ctx["c_feat"][i, slot_r, 5] = kind_val
            elif kind_val >= 0.5:
                s_heavy = float(max(int(seed.formula[0]) + int(seed.formula[2:].sum()), 1))
                fp_cos = 0.0
                fp_prec = 0.0
                fp_rec = 0.0
                if q_m2_i is not None and q_m2_norm > 1e-6 and q_m2_sum > 1e-6:
                    s_m2 = _seed_m2_fp(seed.smiles)
                    if s_m2 is not None:
                        s_sum = float(s_m2.sum())
                        if s_sum > 0.5:
                            dot = float(np.dot(q_m2_i, s_m2))
                            fp_cos = min(max(dot / (q_m2_norm * math.sqrt(s_sum)), 0.0), 1.0)
                            fp_prec = min(max(dot / max(s_sum, 1.0), 0.0), 1.0)
                            fp_rec = min(max(dot / q_m2_sum, 0.0), 1.0)
                ctx["c_feat"][i, slot_r, 0] = fp_cos
                ctx["c_feat"][i, slot_r, 1] = fp_prec
                ctx["c_feat"][i, slot_r, 2] = fp_rec
                ctx["c_feat"][i, slot_r, 3] = min(q_heavy, s_heavy) / max(q_heavy, s_heavy)
                if is_v2:
                    ctx["c_feat"][i, slot_r, 4] = 0.0
                    ctx["c_feat"][i, slot_r, 5] = kind_val
            else:
                ctx["c_feat"][i, slot_r, 0] = 0.0
                ctx["c_feat"][i, slot_r, 1] = 0.0
                ctx["c_feat"][i, slot_r, 2] = 0.0
                ctx["c_feat"][i, slot_r, 3] = 0.0
                if is_v2:
                    ctx["c_feat"][i, slot_r, 4] = 0.0
                    ctx["c_feat"][i, slot_r, 5] = kind_val
    return ctx


def _fast_metric_key(canon: str) -> str | None:
    mol = Chem.MolFromSmiles(canon)
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    try:
        can = _FAST_TAUT.Canonicalize(mol)
        mk = str(Chem.MolToInchiKey(can))[:14]
        if mk:
            return mk
    except (ValueError, RuntimeError):
        pass
    try:
        return str(Chem.MolToInchiKey(mol))[:14] or None
    except (ValueError, RuntimeError):
        return None


def deduplicate_valid_smiles(
    ids: np.ndarray,
    logp: np.ndarray,
    done: np.ndarray,
    vocab: Vocab,
    target_formula: np.ndarray,
    *,
    exclude_keys: set[str] | None = None,
    max_candidates: int | None = None,
) -> list[GeneratedCandidate]:
    if max_candidates is not None and max_candidates <= 0:
        return []
    excl = exclude_keys or set()
    target_vec = np.asarray(target_formula, dtype=np.int16)
    by_raw: dict[str, tuple[float, int]] = {}
    for row_ids, lp, is_done in zip(ids, logp.tolist(), done.tolist(), strict=True):
        if not is_done or not math.isfinite(lp):
            continue
        raw = vocab.decode(row_ids)
        if not raw:
            continue
        lp_f = float(lp)
        prev_r = by_raw.get(raw)
        if prev_r is None:
            by_raw[raw] = (lp_f, 1)
        else:
            by_raw[raw] = (lp_f if lp_f > prev_r[0] else prev_r[0], prev_r[1] + 1)

    formula_ok: dict[str, bool] = {}
    by_canon: dict[str, tuple[str, float, int]] = {}
    for raw, (raw_lp, raw_cnt) in by_raw.items():
        mol = Chem.MolFromSmiles(raw)
        if mol is None or mol.GetNumAtoms() == 0:
            continue
        f_str = CalcMolFormula(mol)
        ok_f = formula_ok.get(f_str)
        if ok_f is None:
            try:
                f_vec = formula_vector(parse_formula(f_str))
                ok_f = bool(np.array_equal(f_vec, target_vec))
            except (KeyError, ValueError):
                ok_f = False
            formula_ok[f_str] = ok_f
        if not ok_f:
            continue
        canon = Chem.MolToSmiles(stereo_free(mol))
        prev_c = by_canon.get(canon)
        if prev_c is None:
            by_canon[canon] = (f_str, raw_lp, raw_cnt)
        else:
            by_canon[canon] = (prev_c[0], raw_lp if raw_lp > prev_c[1] else prev_c[1], prev_c[2] + raw_cnt)

    if excl or (max_candidates is not None and len(by_canon) > max_candidates * 2):
        canon_items = sorted(by_canon.items(), key=lambda kv: (-kv[1][2], -kv[1][1], kv[0]))
        if not excl and max_candidates is not None:
            canon_items = canon_items[: max_candidates * 2]
    else:
        canon_items = list(by_canon.items())

    by_key: dict[str, tuple[str, str, float, int]] = {}
    cap_keys = max_candidates * 2 if (max_candidates is not None and excl) else None
    for canon, (f_str, c_lp, c_cnt) in canon_items:
        mk = _fast_metric_key(canon)
        if not mk:
            continue
        key = mk.decode("utf-8") if isinstance(mk, bytes) else str(mk)
        if key in excl:
            continue
        prev = by_key.get(key)
        if prev is None:
            by_key[key] = (canon, f_str, c_lp, c_cnt)
            if cap_keys is not None and len(by_key) >= cap_keys:
                break
        else:
            by_key[key] = (prev[0], prev[1], c_lp if c_lp > prev[2] else prev[2], prev[3] + c_cnt)
    ranked = sorted(by_key.items(), key=lambda kv: (-kv[1][3], -kv[1][2], kv[0]))
    if max_candidates is not None:
        ranked = ranked[:max_candidates]
    return [
        GeneratedCandidate(smiles=smi, key=k, formula=f_str, logp=lp, count=cnt)
        for k, (smi, f_str, lp, cnt) in ranked
    ]


LOW_VRAM_BYTES = 18 * (1024**3)
LOW_VRAM_MAX_N_WIDTH = 768


def _cuda_total_bytes(device: torch.device) -> int:
    if device.type != "cuda" or not torch.cuda.is_available():
        return 0
    try:
        return int(torch.cuda.get_device_properties(device).total_memory)
    except (RuntimeError, AttributeError):
        return 0


def _is_low_vram_cuda(device: torch.device) -> bool:
    if os.environ.get("CASMI_SIMULATE_T4") == "1" or os.environ.get("CASMI_FORCE_STAGE_GPU") == "1":
        return True
    if device.type != "cuda":
        return False
    tot = _cuda_total_bytes(device)
    return 0 < tot <= LOW_VRAM_BYTES


def load_writer_checkpoint(
    ckpt_path: Path | str,
    device: torch.device | str = "cpu",
    *,
    use_ema: bool = True,
) -> tuple[AnalogWriter, Vocab, dict]:
    saved = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    vocab = Vocab(tuple(saved["vocab"]))
    cfg = config_of(saved["config"])
    model = AnalogWriter(cfg, vocab)
    state = saved.get("ema_model") if (use_ema and saved.get("ema_model") is not None) else saved["model"]
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model, vocab, saved


def _prepare_query_fp(
    query_fp_probs: np.ndarray | torch.Tensor | None,
    n: int,
    config: WriterConfig,
    device: torch.device,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    if not config.fp_cond:
        return None, None
    if query_fp_probs is None:
        return None, torch.zeros((n,), device=device, dtype=torch.bool)
    fp_t = torch.as_tensor(query_fp_probs, device=device, dtype=torch.float32)
    if fp_t.ndim == 1:
        if fp_t.shape[0] != config.fp_bits:
            raise ValueError(f"query_fp_probs expected length {config.fp_bits}, got {tuple(fp_t.shape)}")
        fp_t = fp_t[None, :].expand(n, config.fp_bits).contiguous()
    elif fp_t.ndim == 2:
        if fp_t.shape[1] != config.fp_bits:
            raise ValueError(f"query_fp_probs expected last dim {config.fp_bits}, got {tuple(fp_t.shape)}")
        if fp_t.shape[0] == 1 and n > 1:
            fp_t = fp_t.expand(n, config.fp_bits).contiguous()
        elif fp_t.shape[0] != n:
            raise ValueError(f"query_fp_probs batch size {fp_t.shape[0]} does not match formulas ({n})")
    else:
        raise ValueError(f"query_fp_probs must be 1D or 2D, got shape {tuple(fp_t.shape)}")
    fp_t = torch.nan_to_num(fp_t, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
    return fp_t, torch.ones((n,), device=device, dtype=torch.bool)


@torch.inference_mode()
def decode_portfolio(
    model: AnalogWriter,
    vocab: Vocab,
    evidence: dict[str, np.ndarray],
    formulas: np.ndarray,
    adduct_carrier: np.ndarray,
    *,
    spectral_analogs: list[list[AnalogSeed]] | None = None,
    db_seeds: list[list[AnalogSeed]] | None = None,
    query_fp_probs: np.ndarray | torch.Tensor | None = None,
    exclude_keys: list[set[str]] | None = None,
    preset: str = "lib_only",
    draws_per_slice: int = 64,
    width: int = 64,
    max_candidates: int | None = 256,
    seed: int = 0,
    temp_scale: float = 1.0,
    fp32: bool = False,
    use_compile: bool | None = None,
    use_cuda_graph: bool | None = None,
    graph_chunk: int | None = None,
    early_exit_frac: float = 1.0,
    check_every: int = 16,
    workspace_cache: dict[tuple, WriterDecodeWorkspace] | None = None,
) -> list[list[GeneratedCandidate]]:
    first_param = next(model.parameters(), None)
    device = first_param.device if first_param is not None else torch.device("cpu")
    param_ptr = int(first_param.data_ptr()) if first_param is not None else 0
    dtype = inference_autocast_dtype(device, fp32=fp32)
    c = model.config
    n = len(formulas)
    eff_use_cuda_graph = (
        device.type == "cuda" if use_cuda_graph is None else (bool(use_cuda_graph) and device.type == "cuda")
    )
    eff_graph_chunk = _resolve_graph_chunk(graph_chunk, c.max_len, eff_use_cuda_graph)
    t_scale = float(temp_scale)
    if not (t_scale > 0.0) or not math.isfinite(t_scale):
        raise ValueError(f"temp_scale must be finite and positive, got {temp_scale!r}")
    has_fp_eff = bool(c.fp_cond) and query_fp_probs is not None
    eff_preset = (
        resolve_portfolio_preset(
            preset,
            context_slots=c.context,
            has_lib=bool(spectral_analogs and any(spectral_analogs)),
            has_db=bool(db_seeds and any(db_seeds)),
            trained_db=False,
            has_fp=has_fp_eff,
        )
        if preset == "auto"
        else preset
    )
    slice_names, slice_temps, slice_kinds, slice_use_fps = _unpack_portfolio_preset(PORTFOLIO_PRESETS[eff_preset])
    if draws_per_slice <= 0:
        raise ValueError(f"draws_per_slice must be positive, got {draws_per_slice}")
    if width <= 0:
        raise ValueError(f"width must be positive, got {width}")
    if draws_per_slice % width != 0:
        width = min(width, draws_per_slice)
        rounds = max(1, (draws_per_slice + width - 1) // width)
    else:
        rounds = draws_per_slice // width
    fields = evidence_fields(c)
    ev_t = {k: torch.as_tensor(evidence[k], device=device) for k in fields}
    counts = torch.as_tensor(formulas, device=device)
    heavy = model.heavy(counts)
    hydrogens = counts[:, I_H].to(torch.int32)
    peaks_start = 1 + c.spectra
    peaks_end = peaks_start + c.peaks
    fp_t_on, fp_v_on = _prepare_query_fp(query_fp_probs, n, c, device)
    fp_t_off, fp_v_off = _prepare_query_fp(None, n, c, device)
    q_fp_m2_np = (
        fp_t_on[:, :2048].detach().cpu().numpy().astype(np.float32, copy=False)
        if (fp_t_on is not None and fp_t_on.shape[-1] >= 2048)
        else None
    )

    all_ids: list[np.ndarray] = []
    all_lp: list[np.ndarray] = []
    all_done: list[np.ndarray] = []

    encoded_cache: dict[
        tuple[str, bool], tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]
    ] = {}
    ws: WriterDecodeWorkspace | None = None
    ws_owned = workspace_cache is None
    try:
        for sid, (_, temp, kind, use_fp_slice) in enumerate(
            zip(slice_names, slice_temps, slice_kinds, slice_use_fps, strict=True)
        ):
            eff_use_fp = bool(use_fp_slice) and (query_fp_probs is not None) and bool(c.fp_cond)
            cache_key = (kind, eff_use_fp)
            if cache_key not in encoded_cache:
                sl_fp_t, sl_fp_v = (fp_t_on, fp_v_on) if eff_use_fp else (fp_t_off, fp_v_off)
                if c.context > 0:
                    ctx_np = build_context_rows(
                        evidence,
                        formulas,
                        c,
                        vocab,
                        adduct_carrier,
                        spectral_analogs=spectral_analogs,
                        db_seeds=db_seeds,
                        slice_kind=kind,
                        query_fp_m2=q_fp_m2_np if eff_use_fp else None,
                    )
                    c_tok = torch.as_tensor(ctx_np["c_tok"], device=device)
                    c_f = torch.as_tensor(ctx_np["c_formula"], device=device)
                    c_feat = torch.as_tensor(ctx_np["c_feat"], device=device)
                    p_an = torch.as_tensor(ctx_np["p_analog"], device=device)
                    c_present = (c_tok != c.pad).any(-1)
                    with cuda_autocast(device, dtype):
                        mem, msk = model.encode(
                            counts,
                            **ev_t,
                            p_analog=p_an,
                            c_present=c_present,
                            fp_probs=sl_fp_t,
                            fp_valid=sl_fp_v,
                        )
                        cm, cmk = model.encode_context(
                            counts, mem[:, peaks_start:peaks_end], c_tok, c_f, c_feat, p_an, p_w=ev_t["p_w"]
                        )
                else:
                    with cuda_autocast(device, dtype):
                        mem, msk = model.encode(counts, **ev_t, fp_probs=sl_fp_t, fp_valid=sl_fp_v)
                    cm = cmk = None
                encoded_cache[cache_key] = (mem, msk, cm, cmk)

            mem, msk, cm, cmk = encoded_cache[cache_key]
            eff_temp = float(temp) * t_scale
            if ws is None:
                if workspace_cache is not None:
                    ws_key = (
                        c.max_len,
                        n,
                        width,
                        int(msk.shape[-1]),
                        int(cmk.shape[-1]) if cmk is not None else -1,
                        str(device),
                        str(dtype),
                        bool(fp32),
                        param_ptr,
                        eff_use_cuda_graph,
                        eff_graph_chunk,
                    )
                    cached_ws = workspace_cache.get(ws_key)
                    if cached_ws is not None and cached_ws.model is model:
                        ws = cached_ws
                        ws.update_memory(mem, msk, ctx_mem=cm, ctx_mask=cmk)
                        ws.set_temperature(eff_temp)
                    else:
                        stale_keys = [
                            k for k in workspace_cache if k[5] != str(device) or k[8] != param_ptr
                        ]
                        evicted = bool(stale_keys)
                        for sk in stale_keys:
                            workspace_cache.pop(sk).close()
                        max_ws = 1 if _is_low_vram_cuda(device) else 4
                        while len(workspace_cache) >= max_ws:
                            oldest = next(iter(workspace_cache))
                            workspace_cache.pop(oldest).close()
                            evicted = True
                        if evicted and max_ws == 1 and device.type == "cuda" and torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        ws = WriterDecodeWorkspace(
                            model,
                            vocab,
                            mem,
                            msk,
                            model.token_atoms,
                            width=width,
                            length=c.max_len,
                            temperature=eff_temp,
                            graph_chunk=eff_graph_chunk,
                            fp32=fp32,
                            ctx_mem=cm,
                            ctx_mask=cmk,
                            compact_cross=(n > 1 and device.type == "cuda"),
                            grouped_cross=(n > 1 and device.type == "cuda"),
                            strict_smiles="constrained",
                            use_compile=use_compile,
                            use_cuda_graph=use_cuda_graph,
                        )
                        workspace_cache[ws_key] = ws
                else:
                    ws = WriterDecodeWorkspace(
                        model,
                        vocab,
                        mem,
                        msk,
                        model.token_atoms,
                        width=width,
                        length=c.max_len,
                        temperature=eff_temp,
                        graph_chunk=eff_graph_chunk,
                        fp32=fp32,
                        ctx_mem=cm,
                        ctx_mask=cmk,
                        compact_cross=(n > 1 and device.type == "cuda"),
                        grouped_cross=(n > 1 and device.type == "cuda"),
                        strict_smiles="constrained",
                        use_compile=use_compile,
                        use_cuda_graph=use_cuda_graph,
                    )
            else:
                ws.update_memory(mem, msk, ctx_mem=cm, ctx_mask=cmk)
                ws.set_temperature(eff_temp)
            ws.seed(seed + 1009 * sid)
            ids_s, lp_s, done_s = ws.sample_rounds(
                heavy,
                rounds,
                hydrogens=hydrogens,
                early_exit_frac=early_exit_frac,
                check_every=check_every,
            )
            all_ids.append(ids_s[:, :draws_per_slice].numpy())
            all_lp.append(lp_s[:, :draws_per_slice].numpy())
            all_done.append(done_s[:, :draws_per_slice].numpy())
    finally:
        if ws is not None and ws_owned:
            ws.close()

    cat_ids = np.concatenate(all_ids, axis=1)
    cat_lp = np.concatenate(all_lp, axis=1)
    cat_done = np.concatenate(all_done, axis=1)
    out: list[list[GeneratedCandidate]] = []
    for i in range(n):
        excl = exclude_keys[i] if exclude_keys is not None else None
        out.append(
            deduplicate_valid_smiles(
                cat_ids[i],
                cat_lp[i],
                cat_done[i],
                vocab,
                formulas[i],
                exclude_keys=excl,
                max_candidates=max_candidates,
            )
        )
    return out


@dataclass(frozen=True)
class _PreparedQuery:
    scans: list[dict]
    formulas: np.ndarray
    formula_logliks: np.ndarray | None
    spectral_analogs: list[AnalogSeed]
    db_seeds: list[AnalogSeed]
    query_fp_probs: np.ndarray | torch.Tensor | None
    exclude_keys: set[str]
    preset: str
    draws_per_slice: int
    max_candidates: int
    has_fp: bool


def _expand_query_fp_2d(
    query_fp_probs: np.ndarray | torch.Tensor,
    n_rows: int,
    fp_bits: int,
    device: torch.device,
) -> torch.Tensor:
    fp_t = torch.as_tensor(query_fp_probs, device=device, dtype=torch.float32)
    if fp_t.ndim == 1:
        if fp_t.shape[0] != fp_bits:
            raise ValueError(f"query_fp_probs expected length {fp_bits}, got {tuple(fp_t.shape)}")
        return fp_t[None, :].expand(n_rows, fp_bits).contiguous()
    if fp_t.ndim == 2:
        if fp_t.shape[1] != fp_bits:
            raise ValueError(f"query_fp_probs expected last dim {fp_bits}, got {tuple(fp_t.shape)}")
        if fp_t.shape[0] == 1 and n_rows > 1:
            return fp_t.expand(n_rows, fp_bits).contiguous()
        if fp_t.shape[0] != n_rows:
            raise ValueError(f"query_fp_probs batch size {fp_t.shape[0]} does not match formulas ({n_rows})")
        return fp_t
    raise ValueError(f"query_fp_probs must be 1D or 2D, got shape {tuple(fp_t.shape)}")


def _merge_formula_candidates(
    per_f: list[list[GeneratedCandidate]],
    limit: int,
    formula_logliks: np.ndarray | None = None,
) -> list[GeneratedCandidate]:
    if limit <= 0:
        return []
    log_pf: np.ndarray | None = None
    if formula_logliks is not None and len(formula_logliks) == len(per_f) and len(per_f) > 1:
        fll = np.asarray(formula_logliks, dtype=np.float64)
        if np.isfinite(fll).all():
            z = fll - float(np.max(fll))
            log_pf = z - float(np.log(np.sum(np.exp(np.clip(z, -60.0, 0.0)))))
    merged: dict[str, tuple[float, GeneratedCandidate]] = {}
    for fi, cands in enumerate(per_f):
        f_bonus = float(log_pf[fi]) if log_pf is not None else 0.0
        for c in cands:
            score = math.log1p(max(c.count, 0)) + f_bonus
            prev = merged.get(c.key)
            if prev is None or (score, c.count, c.logp) > (prev[0], prev[1].count, prev[1].logp):
                merged[c.key] = (score, c)
    if log_pf is not None:
        return [item[1] for item in sorted(merged.values(), key=lambda x: (-x[0], -x[1].logp, x[1].key))[:limit]]
    return [item[1] for item in sorted(merged.values(), key=lambda x: (-x[1].count, -x[1].logp, x[1].key))[:limit]]


class WriterCandidateProvider:
    def __init__(
        self,
        model: AnalogWriter,
        vocab: Vocab,
        adduct_vocab: AdductVocab,
        *,
        preset: str = "auto",
        draws_per_slice: int = 64,
        width: int = 64,
        max_candidates: int = 128,
        seed: int = 0,
        temp_scale: float = 1.0,
        fp32: bool = False,
        use_compile: bool | None = None,
        use_cuda_graph: bool | None = None,
        graph_chunk: int | None = None,
        total_draws: int | None = None,
        trained_db: bool = False,
        check_every: int = 16,
    ):
        t_scale = float(temp_scale)
        if not (t_scale > 0.0) or not math.isfinite(t_scale):
            raise ValueError(f"temp_scale must be finite and positive, got {temp_scale!r}")
        if total_draws is not None and int(total_draws) <= 0:
            raise ValueError(f"total_draws must be positive, got {total_draws!r}")
        if preset != "auto" and preset not in PORTFOLIO_PRESETS:
            raise ValueError(f"unknown portfolio preset {preset!r}")
        if graph_chunk is not None and (type(graph_chunk) is not int or graph_chunk < 1):
            raise ValueError("graph chunk must be a positive integer")
        self.model = model.eval()
        self.vocab = vocab
        self.adduct_vocab = adduct_vocab
        self.adduct_carrier = adduct_carrier_table(adduct_vocab.names)
        self.preset = preset
        self.draws_per_slice = int(draws_per_slice)
        self.width = int(width)
        self.max_candidates = int(max_candidates)
        self.seed = int(seed)
        self.temp_scale = t_scale
        self.fp32 = bool(fp32)
        self.use_compile = use_compile
        self.use_cuda_graph = use_cuda_graph
        self.graph_chunk = graph_chunk
        self.total_draws = int(total_draws) if total_draws is not None else None
        self.trained_db = bool(trained_db)
        self.check_every = max(1, int(check_every))
        self._workspaces: dict[tuple, WriterDecodeWorkspace] = {}

    def clear_workspaces(self) -> None:
        for ws in self._workspaces.values():
            ws.close()
        self._workspaces.clear()

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: Path | str,
        adduct_vocab: AdductVocab,
        device: torch.device | str = "cuda",
        **kwargs,
    ) -> WriterCandidateProvider:
        model, vocab, saved = load_writer_checkpoint(ckpt_path, device=device)
        if "trained_db" not in kwargs:
            recipe = saved.get("recipe") if isinstance(saved, dict) else None
            kwargs["trained_db"] = (
                bool(recipe.get("use_synth", False) or recipe.get("use_struct_nbrs", False))
                if isinstance(recipe, dict)
                else False
            )
        return cls(model, vocab, adduct_vocab, **kwargs)

    def _prepare_query(
        self,
        scans: list[dict],
        target_formulas: list[str | np.ndarray],
        *,
        formula_logliks: list[float] | np.ndarray | None = None,
        spectral_analogs: list[AnalogSeed] | None = None,
        db_seeds: list[AnalogSeed] | None = None,
        query_fp_probs: np.ndarray | torch.Tensor | None = None,
        exclude_keys: set[str] | None = None,
        preset: str | None = None,
        draws_per_slice: int | None = None,
        max_candidates: int | None = None,
    ) -> _PreparedQuery | None:
        f_vecs: list[np.ndarray] = []
        for f in target_formulas:
            if isinstance(f, str):
                f_vecs.append(formula_vector(parse_formula(f)))
            else:
                f_vecs.append(np.asarray(f, dtype=np.int16))
        if not f_vecs:
            return None
        eff_max = self.max_candidates if max_candidates is None else int(max_candidates)
        if eff_max <= 0:
            return None
        formulas = np.stack(f_vecs, axis=0)
        f_lls: np.ndarray | None = None
        if formula_logliks is not None:
            raw_lls = np.asarray(formula_logliks, dtype=np.float64).reshape(-1)
            if len(raw_lls) >= len(f_vecs):
                f_lls = raw_lls[: len(f_vecs)]
        raw_preset = preset or self.preset
        has_db_eff = (
            bool(db_seeds) and (self.trained_db or any(len(s.mz) > 0 for s in db_seeds))
            if raw_preset == "auto"
            else bool(db_seeds)
        )
        eff_fp = query_fp_probs
        if eff_fp is not None and bool(self.model.config.fp_cond):
            fp_last = int(eff_fp.shape[-1]) if hasattr(eff_fp, "shape") and len(eff_fp.shape) >= 1 else -1
            if fp_last != int(self.model.config.fp_bits):
                eff_fp = None
        has_fp_eff = bool(self.model.config.fp_cond) and eff_fp is not None
        eff_preset = resolve_portfolio_preset(
            raw_preset,
            context_slots=self.model.config.context,
            has_lib=bool(spectral_analogs),
            has_db=has_db_eff,
            trained_db=self.trained_db,
            has_fp=has_fp_eff,
            total_draws=self.total_draws,
        )
        if draws_per_slice is not None:
            eff_draws = int(draws_per_slice)
        elif self.total_draws is not None:
            n_slices = len(PORTFOLIO_PRESETS[eff_preset][0])
            eff_draws = max(1, (self.total_draws + n_slices - 1) // n_slices)
        else:
            eff_draws = self.draws_per_slice
        return _PreparedQuery(
            scans=scans,
            formulas=formulas,
            formula_logliks=f_lls,
            spectral_analogs=list(spectral_analogs) if spectral_analogs else [],
            db_seeds=list(db_seeds) if db_seeds else [],
            query_fp_probs=eff_fp,
            exclude_keys=set(exclude_keys) if exclude_keys else set(),
            preset=eff_preset,
            draws_per_slice=eff_draws,
            max_candidates=eff_max,
            has_fp=has_fp_eff,
        )

    def _decode_prepared_chunk(self, chunk: list[_PreparedQuery]) -> list[list[GeneratedCandidate]]:
        first = chunk[0]
        n_f = len(first.formulas)
        eff_preset = first.preset
        eff_draws = first.draws_per_slice
        has_fp = first.has_fp
        all_scans: list[list[dict]] = []
        spec_batch: list[list[AnalogSeed]] = []
        db_batch: list[list[AnalogSeed]] = []
        excl_batch: list[set[str]] = []
        for p in chunk:
            all_scans.extend([p.scans] * n_f)
            spec_batch.extend([p.spectral_analogs] * n_f)
            db_batch.extend([p.db_seeds] * n_f)
            excl_batch.extend([p.exclude_keys] * n_f)
        formulas = first.formulas if len(chunk) == 1 else np.concatenate([p.formulas for p in chunk], axis=0)
        ev = build_evidence_rows(all_scans, formulas, self.adduct_vocab, self.model.config)
        if not has_fp:
            fp_batch: np.ndarray | torch.Tensor | None = None
        elif len(chunk) == 1:
            fp_batch = first.query_fp_probs
        else:
            first_param = next(self.model.parameters(), None)
            dev = first_param.device if first_param is not None else torch.device("cpu")
            fp_bits = self.model.config.fp_bits
            fp_batch = torch.cat(
                [_expand_query_fp_2d(p.query_fp_probs, n_f, fp_bits, dev) for p in chunk if p.query_fp_probs is not None],
                dim=0,
            )
        first_param = next(self.model.parameters(), None)
        dev = first_param.device if first_param is not None else torch.device("cpu")
        low_vram = _is_low_vram_cuda(dev)
        eff_width = min(self.width, eff_draws)
        if low_vram:
            eff_width = min(eff_width, max(1, LOW_VRAM_MAX_N_WIDTH // max(len(chunk) * n_f, 1)))
        per_row = decode_portfolio(
            self.model,
            self.vocab,
            ev,
            formulas,
            self.adduct_carrier,
            spectral_analogs=spec_batch,
            db_seeds=db_batch,
            query_fp_probs=fp_batch,
            exclude_keys=excl_batch,
            preset=eff_preset,
            draws_per_slice=eff_draws,
            width=eff_width,
            max_candidates=max(p.max_candidates for p in chunk),
            seed=self.seed,
            temp_scale=self.temp_scale,
            fp32=self.fp32,
            use_compile=self.use_compile,
            use_cuda_graph=self.use_cuda_graph,
            graph_chunk=self.graph_chunk,
            check_every=self.check_every,
            workspace_cache=self._workspaces,
        )
        out: list[list[GeneratedCandidate]] = []
        for k, p in enumerate(chunk):
            out.append(_merge_formula_candidates(per_row[k * n_f : (k + 1) * n_f], p.max_candidates, p.formula_logliks))
        return out

    def generate_for_query(
        self,
        scans: list[dict],
        target_formulas: list[str | np.ndarray],
        *,
        formula_logliks: list[float] | np.ndarray | None = None,
        spectral_analogs: list[AnalogSeed] | None = None,
        db_seeds: list[AnalogSeed] | None = None,
        query_fp_probs: np.ndarray | torch.Tensor | None = None,
        exclude_keys: set[str] | None = None,
        preset: str | None = None,
        draws_per_slice: int | None = None,
        max_candidates: int | None = None,
    ) -> list[GeneratedCandidate]:
        prep = self._prepare_query(
            scans,
            target_formulas,
            formula_logliks=formula_logliks,
            spectral_analogs=spectral_analogs,
            db_seeds=db_seeds,
            query_fp_probs=query_fp_probs,
            exclude_keys=exclude_keys,
            preset=preset,
            draws_per_slice=draws_per_slice,
            max_candidates=max_candidates,
        )
        if prep is None:
            return []
        return self._decode_prepared_chunk([prep])[0]

    def generate_for_queries(
        self,
        queries: list[dict],
        *,
        batch_q: int = 16,
    ) -> list[list[GeneratedCandidate]]:
        if isinstance(batch_q, bool) or int(batch_q) < 1:
            raise ValueError(f"batch_q must be positive, got {batch_q!r}")
        if not queries:
            return []
        q_step = int(batch_q)
        results: list[list[GeneratedCandidate]] = [[] for _ in range(len(queries))]
        groups: dict[tuple[str, int, int, bool], list[tuple[int, _PreparedQuery]]] = {}
        for idx, q in enumerate(queries):
            prep = self._prepare_query(
                list(q.get("scans") or ()),
                list(q.get("target_formulas") or ()),
                formula_logliks=q.get("formula_logliks"),
                spectral_analogs=q.get("spectral_analogs"),
                db_seeds=q.get("db_seeds"),
                query_fp_probs=q.get("query_fp_probs"),
                exclude_keys=q.get("exclude_keys"),
                preset=q.get("preset"),
                draws_per_slice=q.get("draws_per_slice"),
                max_candidates=q.get("max_candidates"),
            )
            if prep is None:
                continue
            key = (prep.preset, len(prep.formulas), prep.draws_per_slice, prep.has_fp)
            groups.setdefault(key, []).append((idx, prep))
        first_param = next(self.model.parameters(), None)
        dev = first_param.device if first_param is not None else torch.device("cpu")
        low_vram = _is_low_vram_cuda(dev)
        for (_preset_k, n_f, eff_draws, _has_fp_k), items in groups.items():
            eff_q_step = q_step
            if low_vram:
                eff_w = min(self.width, eff_draws)
                eff_q_step = min(eff_q_step, max(1, LOW_VRAM_MAX_N_WIDTH // max(n_f * eff_w, 1)))
            chunk_sz = min(eff_q_step, len(items))
            for start in range(0, len(items), chunk_sz):
                sub = items[start : start + chunk_sz]
                sub_out = self._decode_prepared_chunk([p for _, p in sub])
                for (orig_idx, _), cands in zip(sub, sub_out, strict=True):
                    results[orig_idx] = cands
        return results

    def __call__(
        self,
        *,
        scans: list[dict],
        target_formulas: list[str | np.ndarray],
        formula_logliks: list[float] | np.ndarray | None = None,
        spectral_analogs: list[AnalogSeed] | None = None,
        db_seeds: list[AnalogSeed] | None = None,
        query_fp_probs: np.ndarray | torch.Tensor | None = None,
        exclude_keys: set[str] | None = None,
        preset: str | None = None,
        draws_per_slice: int | None = None,
        max_candidates: int | None = None,
    ) -> list[dict]:
        cands = self.generate_for_query(
            scans,
            target_formulas,
            formula_logliks=formula_logliks,
            spectral_analogs=spectral_analogs,
            db_seeds=db_seeds,
            query_fp_probs=query_fp_probs,
            exclude_keys=exclude_keys,
            preset=preset,
            draws_per_slice=draws_per_slice,
            max_candidates=max_candidates,
        )
        return [
            {
                "smiles": c.smiles,
                "key": c.key,
                "formula": c.formula,
                "route": c.source,
                "source": c.source,
                "pms3": 0.0,
                "writer_logp": c.logp,
                "writer_count": c.count,
            }
            for c in cands
        ]


def _query_is_neg(scans: list[dict], adduct_vocab: AdductVocab) -> bool | None:
    n_pos = 0
    n_neg = 0
    ad_index = adduct_vocab.index
    charges = adduct_vocab.charge
    for sc in scans:
        aid = sc.get("adduct_id")
        if aid is not None:
            aid_i = int(aid)
            if 0 <= aid_i < len(charges):
                if int(charges[aid_i]) < 0:
                    n_neg += 1
                else:
                    n_pos += 1
                continue
        add = str(sc.get("adduct") or "").strip()
        if add in ad_index:
            if int(charges[ad_index[add]]) < 0:
                n_neg += 1
            else:
                n_pos += 1
            continue
        if add.endswith("-"):
            n_neg += 1
            continue
        if add.endswith("+"):
            n_pos += 1
            continue
        mode = str(sc.get("ionization_mode") or "").strip().lower()
        if mode.startswith("neg") or mode == "-":
            n_neg += 1
        elif mode.startswith("pos") or mode == "+":
            n_pos += 1
    if n_neg == 0 and n_pos == 0:
        return None
    return n_neg > n_pos


def _call_analog_lookup(
    lookup,
    key: str,
    is_neg: bool | None,
    *,
    exclude_keys: set[str] | frozenset[str] | None = None,
    removed_rows: set[int] | frozenset[int] | None = None,
) -> dict | None:
    if lookup is None or not key:
        return None
    if exclude_keys and key in exclude_keys:
        return None
    got: dict | None = None
    if exclude_keys or removed_rows:
        try:
            got = (
                lookup(key, is_neg, exclude_keys=exclude_keys, removed_rows=removed_rows)
                if is_neg is not None
                else lookup(key, exclude_keys=exclude_keys, removed_rows=removed_rows)
            )
        except TypeError:
            got = None
            if is_neg is not None:
                try:
                    got = lookup(key, is_neg)
                except TypeError:
                    got = lookup(key)
            else:
                got = lookup(key)
    else:
        if is_neg is not None:
            try:
                got = lookup(key, is_neg)
            except TypeError:
                got = lookup(key)
        else:
            got = lookup(key)
    if got is None:
        return None
    if exclude_keys:
        gk = str(got.get("key") or "")
        gi = str(got.get("ik14") or "")
        if (gk and gk in exclude_keys) or (gi and gi in exclude_keys):
            return None
        if not gk and not gi:
            smi_c = str(got.get("smiles") or key)
            mk = _fast_metric_key(smi_c)
            if mk and mk in exclude_keys:
                return None
    if removed_rows:
        rid = got.get("row_id")
        if rid is not None and int(rid) in removed_rows:
            return None
    return got


def make_extra_candidates_fn(
    provider: WriterCandidateProvider,
    *,
    analog_lookup=None,
    db_seed_lookup=None,
    max_formulas: int = 4,
    max_candidates: int | None = None,
):
    ad_carrier = provider.adduct_carrier
    ad_index = provider.adduct_vocab.index

    def _seeds_from_ctx(bag_ctx: dict, seeds_ctx: dict) -> tuple[list[AnalogSeed], list[AnalogSeed]]:
        q_is_neg = _query_is_neg(list(bag_ctx.get("scans") or ()), provider.adduct_vocab)
        ref_excl_raw = seeds_ctx.get("ref_exclude_keys")
        ref_excl: set[str] | frozenset[str] | None = (
            ref_excl_raw if isinstance(ref_excl_raw, (set, frozenset)) else (set(ref_excl_raw) if ref_excl_raw else None)
        )
        rem_rows_raw = seeds_ctx.get("removed_rows")
        rem_rows: set[int] | frozenset[int] | None = (
            rem_rows_raw
            if isinstance(rem_rows_raw, (set, frozenset))
            else ({int(r) for r in rem_rows_raw} if rem_rows_raw is not None and len(rem_rows_raw) > 0 else None)
        )
        def _is_masked_ref(rk_v: str, smi_v: str, nb_v: dict | None = None) -> bool:
            if ref_excl:
                if rk_v and rk_v in ref_excl:
                    return True
                if nb_v is not None:
                    for fld in ("ref_ik14", "ik14", "key", "metric_key"):
                        fv = str(nb_v.get(fld) or "")
                        if fv and fv in ref_excl:
                            return True
                if smi_v:
                    mk_s = _seed_metric_key(smi_v)
                    if mk_s and mk_s in ref_excl:
                        return True
            if rem_rows and nb_v is not None:
                rid = nb_v.get("row_id")
                if rid is not None and int(rid) in rem_rows:
                    return True
            return False

        spec_out: list[AnalogSeed] = []
        seen_spec: set[str] = set()
        empty_spec_smis: list[str] = []
        for nb in seeds_ctx.get("analog_neighbors") or ():
            if len(spec_out) >= 4:
                break
            smi = str(nb.get("ref_smiles") or "")
            rk = str(nb.get("ref_key") or "")
            if _is_masked_ref(rk, smi, nb):
                continue
            nb_pol = nb.get("polarity")
            eff_is_neg = (
                int(nb_pol) < 0
                if (isinstance(nb_pol, (int, np.integer)) and int(nb_pol) != 0)
                else q_is_neg
            )
            if not smi and analog_lookup is not None and rk:
                got = _call_analog_lookup(
                    analog_lookup, rk, eff_is_neg, exclude_keys=ref_excl, removed_rows=rem_rows
                )
                if got is not None:
                    smi = str(got.get("smiles") or "")
                    nb = {**nb, **got}
            if not smi or smi in seen_spec or _is_masked_ref(rk, smi, nb):
                continue
            mz = nb.get("ref_mz") if nb.get("ref_mz") is not None else nb.get("mz")
            w = nb.get("ref_w") if nb.get("ref_w") is not None else nb.get("w")
            if mz is None or w is None or len(mz) == 0 or len(w) == 0:
                if analog_lookup is not None and rk:
                    got = _call_analog_lookup(
                        analog_lookup, rk, eff_is_neg, exclude_keys=ref_excl, removed_rows=rem_rows
                    )
                    if got is not None:
                        mz = got.get("mz")
                        w = got.get("w")
                        if nb.get("carrier") is None and got.get("carrier") is not None:
                            nb = {**nb, "carrier": got["carrier"]}
                        if not nb.get("adduct") and got.get("adduct"):
                            nb = {**nb, "adduct": got["adduct"]}
                if mz is None or w is None:
                    mz = np.zeros(0, dtype=np.float32)
                    w = np.zeros(0, dtype=np.float32)
            mz_arr = np.asarray(mz)
            w_arr = np.asarray(w)
            if len(mz_arr) == 0 or len(w_arr) == 0:
                if not _is_masked_ref(rk, smi, nb):
                    empty_spec_smis.append(smi)
                continue
            carrier = int(nb["carrier"]) if "carrier" in nb and nb["carrier"] is not None else -1
            if carrier < 0 and nb.get("adduct") in ad_index:
                carrier = int(ad_carrier[ad_index[str(nb["adduct"])]])
            sim_raw = nb.get("sim")
            if sim_raw is None:
                sim_raw = nb.get("sim_joint")
            if sim_raw is None:
                sim_raw = nb.get("score")
            sim = float(sim_raw) if sim_raw is not None else 0.5
            seed = make_analog_seed(smi, mz_arr, w_arr, sim=sim, carrier=carrier, kind=0.0)
            if seed is not None:
                seen_spec.add(smi)
                spec_out.append(seed)
        if not spec_out:
            for item in seeds_ctx.get("spec_seeds") or ():
                if len(spec_out) >= 4:
                    break
                rk, smi = str(item[0]), str(item[1])
                sim = float(item[3]) if len(item) >= 4 else 0.5
                if not smi or smi in seen_spec or _is_masked_ref(rk, smi):
                    continue
                mz = np.zeros(0, dtype=np.float32)
                w = np.zeros(0, dtype=np.float32)
                carrier = -1
                if analog_lookup is not None:
                    got = _call_analog_lookup(
                        analog_lookup, rk, q_is_neg, exclude_keys=ref_excl, removed_rows=rem_rows
                    ) or _call_analog_lookup(
                        analog_lookup, smi, q_is_neg, exclude_keys=ref_excl, removed_rows=rem_rows
                    )
                    if got is not None:
                        mz = np.asarray(got.get("mz", ()), dtype=np.float32)
                        w = np.asarray(got.get("w", ()), dtype=np.float32)
                        carrier = int(got.get("carrier", -1))
                if len(mz) == 0 or len(w) == 0:
                    if not _is_masked_ref(rk, smi):
                        empty_spec_smis.append(smi)
                    continue
                seed = make_analog_seed(smi, mz, w, sim=sim, carrier=carrier, kind=0.0)
                if seed is not None:
                    seen_spec.add(smi)
                    spec_out.append(seed)

        is_r2_self = bool(bag_ctx.get("is_round2_self_seed"))
        raw_pms3 = list(seeds_ctx.get("pms3_cores") or ())
        pms3_ranked = [
            (
                str(item[0] or ""),
                int(item[2]) if (len(item) >= 3 and isinstance(item[2], (int, np.integer))) else 0,
                float(item[3]) if len(item) >= 4 else 0.5,
            )
            for item in sorted(raw_pms3, key=lambda x: -float(x[3]) if len(x) >= 4 else 0.0)
            if item and str(item[0] or "") and (len(item) < 4 or float(item[3]) >= 0.25)
        ]
        pms3_db_smis: list[str] = []
        for smi_p, pol_p, sim_p in pms3_ranked:
            if _is_masked_ref("", smi_p):
                continue
            routed_spec = False
            if analog_lookup is not None and not is_r2_self and len(spec_out) < 4 and smi_p not in seen_spec:
                eff_p_neg = (pol_p < 0) if pol_p != 0 else q_is_neg
                got_p = _call_analog_lookup(
                    analog_lookup, smi_p, eff_p_neg, exclude_keys=ref_excl, removed_rows=rem_rows
                )
                if got_p is not None:
                    mz_p = np.asarray(got_p.get("mz", ()), dtype=np.float32)
                    w_p = np.asarray(got_p.get("w", ()), dtype=np.float32)
                    if len(mz_p) > 0 and len(w_p) > 0:
                        seed_p = make_analog_seed(
                            smi_p, mz_p, w_p, sim=sim_p, carrier=int(got_p.get("carrier", -1)), kind=0.0
                        )
                        if seed_p is not None:
                            seen_spec.add(smi_p)
                            spec_out.append(seed_p)
                            routed_spec = True
            if not routed_spec:
                pms3_db_smis.append(smi_p)

        db_out: list[AnalogSeed] = []
        seen_db: set[str] = set()
        cand_db_smis = list(
            dict.fromkeys(
                pms3_db_smis[:2]
                + empty_spec_smis[:2]
                + [str(s or "") for s in (bag_ctx.get("cat_top_smiles") or ())[:4]]
            )
        )[:4]
        for smi_s in cand_db_smis:
            if not smi_s or smi_s in seen_db:
                continue
            mz = np.zeros(0, dtype=np.float32)
            w = np.zeros(0, dtype=np.float32)
            carrier = -1
            if db_seed_lookup is not None and not is_r2_self:
                got = _call_analog_lookup(
                    db_seed_lookup, smi_s, None, exclude_keys=ref_excl, removed_rows=rem_rows
                )
                if got is not None:
                    mz = np.asarray(got.get("mz", ()), dtype=np.float32)
                    w = np.asarray(got.get("w", ()), dtype=np.float32)
                    carrier = int(got.get("carrier", -1))
            seed = make_analog_seed(smi_s, mz, w, sim=0.0, carrier=carrier, kind=1.0)
            if seed is not None:
                seen_db.add(smi_s)
                db_out.append(seed)
        return spec_out, db_out

    def _extra_candidates_fn(bag_ctx: dict, seeds_ctx: dict) -> list[dict]:
        scans = list(bag_ctx.get("scans") or ())
        raw_f = bag_ctx.get("top_formula_vecs") or bag_ctx.get("top_formulas") or ()
        target_formulas = list(raw_f)[:max_formulas]
        if not scans or not target_formulas:
            return []
        spec_seeds, db_seeds = _seeds_from_ctx(bag_ctx, seeds_ctx)
        excl = set(seeds_ctx.get("exclude_keys") or ())
        q_fp = bag_ctx.get("query_fp_probs")
        if q_fp is None:
            q_fp = seeds_ctx.get("query_fp_probs")
        f_lls = bag_ctx.get("top_formula_lls")
        extra_kw: dict[str, object] = {}
        if q_fp is not None:
            extra_kw["query_fp_probs"] = q_fp
        if f_lls is not None:
            extra_kw["formula_logliks"] = f_lls[: len(target_formulas)]
        if bag_ctx.get("writer_preset") is not None:
            extra_kw["preset"] = str(bag_ctx["writer_preset"])
        if bag_ctx.get("writer_draws_per_slice") is not None:
            extra_kw["draws_per_slice"] = int(bag_ctx["writer_draws_per_slice"])
        eff_max_c = (
            int(bag_ctx["writer_max_candidates"])
            if bag_ctx.get("writer_max_candidates") is not None
            else max_candidates
        )
        return provider(
            scans=scans,
            target_formulas=target_formulas,
            spectral_analogs=spec_seeds or None,
            db_seeds=db_seeds or None,
            exclude_keys=excl or None,
            max_candidates=eff_max_c,
            **extra_kw,
        )

    clear_ws = getattr(provider, "clear_workspaces", None)
    if callable(clear_ws):
        _extra_candidates_fn.clear_workspaces = clear_ws
    return _extra_candidates_fn


def make_analog_seed(
    smiles: str,
    mz: np.ndarray,
    w: np.ndarray,
    *,
    sim: float = 0.5,
    carrier: int = -1,
    kind: float = 0.0,
) -> AnalogSeed | None:
    canon = canonical_smiles(smiles)
    if canon is None:
        return None
    mol = Chem.MolFromSmiles(canon)
    if mol is None:
        return None
    try:
        fv = formula_vector(parse_formula(CalcMolFormula(mol)))
    except (KeyError, ValueError):
        return None
    mass = float(fv.astype(np.float64) @ np.asarray(ELEMENT_MASSES, dtype=np.float64))
    mz_a = np.asarray(mz, dtype=np.float32).reshape(-1)
    w_a = np.asarray(w, dtype=np.float32).reshape(-1)
    ok = np.isfinite(mz_a) & np.isfinite(w_a) & (mz_a > 0.0) & (w_a > 0.0)
    mz_a, w_a = mz_a[ok], w_a[ok]
    if len(mz_a) > 1:
        ord_m = np.argsort(mz_a, kind="mergesort")
        mz_a, w_a = mz_a[ord_m], w_a[ord_m]
    return AnalogSeed(smiles=canon, formula=fv, mass=mass, sim=float(sim), mz=mz_a, w=w_a, carrier=int(carrier), kind=float(kind))
