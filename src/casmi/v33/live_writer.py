"""Query-local Writer V5 inference on the raw competition measurements.

LiveWriter(root, manifest_sha256=pin).stream(frame.iter_rows(named=True))
yields (molecule_id, tuple[Proposal, ...]) in physical order, including empty
answers. The caller supplies the SHA-256 pinned by an independent release
review. That review must establish fit and donor provenance. A file checksum
alone cannot establish how weights or a reference library were built.

The development projection and historical training checkpoints are not
inputs. The only identifiers retained are for contiguous grouping and output.
One CUDA workspace is reused across routes and queries, with fresh random
streams per route so shard boundaries cannot change the samples.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, fields
from functools import lru_cache
from itertools import groupby
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

from casmi.aligned.analog_store import N_CARRIERS, adduct_carrier_table
from casmi.aligned.pack import Acquired
from casmi.aligned.synth import adduct_lines
from casmi.aligned.wdata import fill_analog_slots, hypothesis_rows
from casmi.aligned.writer import (
    FORMULA_COUNT_CAP,
    Writer,
    WriterConfig,
    context_len,
    evidence_fields,
)
from casmi.chem import (
    ELEMENT_MASSES,
    ELEMENTS,
    MORGAN_BITS,
    MORGAN_RADIUS,
    formula_vector,
    metric_key_mol,
    mol_formula_and_mass,
    parse_adduct,
    parse_formula,
)
from casmi.denovo.fast_decode import GuidedDecodeWorkspace
from casmi.denovo.tokens import SPECIALS, TOKEN, Vocab
from casmi.device import cuda_autocast, inference_autocast_dtype
from casmi.spectra import MAX_CE_VALUES, AdductVocab

_FORMAT = "writer-v5-live-single-query-v1"
_CUSTODY = {
    "fit": "approved-inference-weights",
    "references": "query-independent-public-donors",
    "formulas": "query-independent-composition-table",
}
_INDEX = ("f_off", "f_mol", "f_mz", "f_val", "f_norm", "l_off", "l_mol", "l_mz", "l_val", "l_norm")
_LIBRARY = ("lib_off", "lib_mz", "lib_qw", "lib_ent")
_ARRAYS = (
    *_INDEX,
    *_LIBRARY,
    "cc_off",
    "cc_mz",
    "cc_w",
    "m_group",
    "m_mass",
    "m_formula",
    "sp_off",
    "sp_tok",
    "formula_mass",
    "formula_counts",
)
_FILES = {"weights.pt", *(f"{k}.npy" for k in _ARRAYS)}
_RAW = {
    "molecule_id",
    "spectrum_id",
    "adduct",
    "precursor_mz",
    "collision_energy_ev",
    "ms2_mzs",
    "ms2_normalized_intensities",
}
_OPTIONAL = {"instrument_type", "collision_energy_orig"}
_DRAWS = (320, 128, 64)
_WIDTH = 64
_LIMIT = 16
Id = str | int
Row = Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class Proposal:
    key: str
    smiles: str
    formula: str
    mass: float
    fp: bytes


def _require(ok, message):
    if not ok:
        raise ValueError(f"live writer: {message}")


def _unique(pairs):
    out = dict(pairs)
    _require(len(out) == len(pairs), "duplicate manifest field")
    return out


def _verify(root: Path, pin: str) -> dict:
    """Flat closed release. No extra sidecars, source paths, train tables or owner masks."""
    _require(root.is_dir() and not root.is_symlink(), "invalid bundle root")
    paths = list(root.iterdir())
    _require(
        {p.name for p in paths} == _FILES | {"manifest.json"}
        and all(p.is_file() and not p.is_symlink() for p in paths),
        "unexpected bundle contents",
    )
    doc = (root / "manifest.json").read_bytes()
    _require(hashlib.sha256(doc).hexdigest() == pin, "manifest digest mismatch")
    spec = json.loads(doc, object_pairs_hook=_unique)
    _require(
        set(spec) == {"format", "custody", "audit_sha256", "config", "tokens", "adducts", "files"}
        and spec["format"] == _FORMAT
        and spec["custody"] == _CUSTODY
        and re.fullmatch("[0-9a-f]{64}", spec["audit_sha256"])
        and set(spec["files"]) == _FILES,
        "unapproved projection",
    )
    for name, digest in spec["files"].items():
        with (root / name).open("rb") as f:
            _require(hashlib.file_digest(f, "sha256").hexdigest() == digest, f"changed {name}")
    return spec


def _bank(root, adducts, vocab):
    from scripts.aligned.build_analog_store_v4_clean import N_BINS

    a = {k: np.load(root / f"{k}.npy", mmap_mode="r", allow_pickle=False) for k in _ARRAYS}
    b = SimpleNamespace(**a)
    n = len(b.m_mass)
    _require(n and len(b.formula_mass), "empty bank")
    for name, arr in a.items():
        matrix = name in ("formula_counts", "m_formula")
        shape = (len(arr), len(ELEMENTS)) if matrix else (len(arr),)
        integer = matrix or name.endswith(("_off", "_mol")) or name in ("m_group", "sp_tok")
        _require(
            arr.shape == shape and arr.dtype.kind in ("iu" if integer else "f") and arr.flags.c_contiguous,
            f"invalid {name}",
        )
        if not integer:
            for start in range(0, len(arr), 1 << 20):
                _require(np.isfinite(arr[start : start + (1 << 20)]).all(), f"nonfinite {name}")

    def csr(off, groups, *values):
        _require(
            len(off) == groups + 1
            and off[0] == 0
            and np.all(off[1:] >= off[:-1])
            and all(off[-1] == len(v) for v in values),
            "invalid CSR",
        )

    carriers = n * N_CARRIERS
    csr(b.cc_off, carriers, b.cc_mz, b.cc_w)
    csr(b.lib_off, carriers, b.lib_mz, b.lib_qw, b.lib_ent)
    csr(b.sp_off, n, b.sp_tok)
    _require(
        np.all(b.cc_off[N_CARRIERS::N_CARRIERS] > b.cc_off[:-1:N_CARRIERS])
        and np.all(b.sp_off[1:] > b.sp_off[:-1])
        and b.sp_tok.min() >= 0
        and b.sp_tok.max() < len(vocab.tokens),
        "masked donor or invalid spelling",
    )
    _require(
        np.all(b.sp_tok[b.sp_off[:-1]] == vocab.bos)
        and np.all(b.sp_tok[b.sp_off[1:] - 1] == vocab.eos)
        and not np.any(b.sp_tok == vocab.pad),
        "invalid donor token framing",
    )
    for p in ("f", "l"):
        off, mol, mz, val, norm = (a[f"{p}_{k}"] for k in ("off", "mol", "mz", "val", "norm"))
        csr(off, N_CARRIERS * N_BINS, mol, mz, val)
        _require(
            len(norm) == carriers and (not len(mol) or 0 <= mol.min() <= mol.max() < n),
            "posting outside compact donor table",
        )
    _require(
        len(b.m_group) == n
        and 0 <= b.m_group.min() <= b.m_group.max() < n
        and np.array_equal(np.unique(b.m_group), np.arange(int(b.m_group.max()) + 1)),
        "expected anonymous donor groups",
    )
    _require(np.all(b.formula_mass[1:] >= b.formula_mass[:-1]), "unordered formula masses")
    for mass, counts in ((b.formula_mass, b.formula_counts), (b.m_mass, b.m_formula)):
        _require(
            len(mass) == len(counts)
            and mass.min() > 0
            and counts.min() >= 0
            and counts.max() <= np.iinfo(np.int16).max,
            "invalid composition",
        )
        for pos in range(0, len(mass), 16384):
            block = slice(pos, pos + 16384)
            _require(
                np.allclose(counts[block] @ ELEMENT_MASSES, mass[block], rtol=0, atol=1e-7),
                "mass and composition disagree",
            )
    b.adduct_carrier = adduct_carrier_table(adducts.names)
    b.m_sp = np.arange(n, dtype=np.int64)
    # No population filter. _query_batch_clean requires the disabled argument.
    b.no_filter = np.zeros(n, dtype=np.bool_)
    return b


def _model(root, spec, device):
    tokens, names = tuple(spec["tokens"]), spec["adducts"]
    _require(
        tokens[:3] == SPECIALS
        and len(set(tokens)) == len(tokens) <= 256
        and all(TOKEN.fullmatch(t) for t in tokens[3:]),
        "bad vocabulary",
    )
    _require(len(set(names)) == len(names) and all(parse_adduct(s) for s in names), "bad adducts")
    adducts, vocab = AdductVocab(names), Vocab(tokens)
    _require(set(spec["config"]) == {f.name for f in fields(WriterConfig)}, "unexpected config fields")
    cfg = WriterConfig(**spec["config"])
    _require(
        cfg.context == 4
        and cfg.context_v2
        and cfg.lossless
        and cfg.formula_head
        and not cfg.board
        and not cfg.parent_context
        and cfg.spectra > 0
        and cfg.peaks > 0
        and cfg.adducts == len(adducts)
        and cfg.max_len >= context_len(cfg.max_len),
        "wrong V5 configuration",
    )
    state = torch.load(root / "weights.pt", weights_only=True, mmap=True, map_location="cpu")
    with torch.random.fork_rng(devices=[]):
        model = Writer(cfg, vocab)
    expected = model.state_dict()
    _require(
        type(state) is dict
        and state.keys() == expected.keys()
        and all(
            type(v) is torch.Tensor
            and v.shape == expected[k].shape
            and v.dtype == expected[k].dtype
            and torch.isfinite(v).all()
            for k, v in state.items()
        ),
        "expected only V5 tensors",
    )
    _require(
        torch.equal(state["token.weight"], state["output.weight"])
        and np.array_equal(state["adduct_line"].numpy(), adduct_lines(adducts)),
        "weights, vocabulary or adduct calibration mismatch",
    )
    model.load_state_dict(state, strict=True)
    model.to(device).eval().requires_grad_(False)
    if device.type == "cuda":
        _require(inference_autocast_dtype(device, fp32=False) == torch.bfloat16, "native BF16 required")
        # Match _cast_decoder_bf16. Keep tied encoder embeddings in float32.
        for stack in (model.remaining, model.decoder, model.output, model.ctx_attn):
            for layer in stack.modules():
                if isinstance(layer, torch.nn.Linear):
                    for name, v in layer.named_parameters(recurse=False):
                        setattr(layer, name, torch.nn.Parameter(v.detach().bfloat16(), requires_grad=False))
    return model, vocab, adducts


def _groups(rows: Iterable[Row], adducts: AdductVocab, cap: int):
    seen, scans = set(), set()
    for uid, group in groupby(rows, key=lambda row: row.get("molecule_id")):
        _require(type(uid) in (str, int) and uid != "" and uid not in seen, "invalid or split molecule ID")
        seen.add(uid)
        packed = []
        for row in group:
            _require(_RAW <= row.keys() <= _RAW | _OPTIONAL, "expected raw acquisition columns only")
            sid = row["spectrum_id"]
            _require(
                type(sid) in (str, int) and sid != "" and sid not in scans, "invalid or duplicate spectrum ID"
            )
            scans.add(sid)
            pmz, ad = float(row["precursor_mz"]), row["adduct"]
            _require(0 < pmz < np.inf and ad in adducts.index, "invalid precursor or unsupported adduct")
            mz = np.asarray(row["ms2_mzs"], np.float64)
            it = np.asarray(row["ms2_normalized_intensities"], np.float32)
            _require(
                mz.ndim == 1
                and mz.shape == it.shape
                and len(mz)
                and np.isfinite(mz).all()
                and mz.min() > 0
                and np.isfinite(it).all()
                and it.min() >= 0
                and it.max() > 0,
                "invalid peaks",
            )
            ce = row["collision_energy_ev"]
            if np.isscalar(ce):
                ce = [ce]
            values = np.array([v for v in ce if v is not None] if ce is not None else [], np.float32)
            _require(
                values.ndim == 1 and len(values) <= MAX_CE_VALUES and np.isfinite(values).all(),
                "invalid collision energies",
            )
            if len(packed) < cap:
                packed.append((pmz, adducts.index[ad], mz.copy(), it.copy(), values))
        yield uid, packed


def _acquire(scans, adducts, vocab, peaks):
    pmz, ad, mz, it, energies = zip(*scans, strict=True)
    ce = np.full((len(scans), MAX_CE_VALUES), np.nan, np.float32)
    for i, vals in enumerate(energies):
        ce[i, : len(vals)] = vals
    physical = SimpleNamespace(
        adducts=adducts,
        precursor_mz=np.asarray(pmz),
        adduct_id=np.asarray(ad, np.int16),
        ce=ce,
        peak_off=np.cumsum([0, *map(len, mz)], dtype=np.int64),
        mz=np.concatenate(mz),
        intensity=np.concatenate(it),
    )
    return Acquired.of(physical, np.arange(len(scans)), vocab, peaks=peaks)


def _donors(source, bank):
    from scripts.aligned.build_analog_store_v4_clean import _pack_eval_queries, _query_batch_clean

    scans = [
        (bank.adduct_carrier[source.s_adduct[i]], source.p_mz[a:b], source.p_w[a:b], source.s_pmz[i])
        for i, (a, b) in enumerate(zip(source.peak_off[:-1], source.peak_off[1:], strict=True))
    ]
    q = _pack_eval_queries([scans], max_s1=32)
    found, scores = _query_batch_clean(
        *q,
        np.zeros(1, np.uint64),
        *(getattr(bank, k) for k in (*_INDEX, *_LIBRARY)),
        bank.m_mass,
        bank.m_group,
        bank.no_filter,
        False,
        256,
        32,
        1,
    )
    seen, take = set(), []
    for j, i in enumerate(found[0]):
        if i >= 0 and bank.m_group[i] not in seen:
            seen.add(bank.m_group[i])
            take.append(j)
            if len(take) == 16:
                break
    return found[0, take], scores[0, take]


def _window(masses, measured):
    if not np.isfinite(measured) or measured <= 0:
        return np.empty(0, np.int64)
    tol = max(measured * 15e-6, 0.005)
    lo = masses.searchsorted(measured - tol)
    hi = masses.searchsorted(measured + tol, side="right")
    if lo == hi:
        idx = min((max(0, lo - 1), min(len(masses) - 1, lo)), key=lambda i: abs(masses[i] - measured))
        return np.array([idx])
    indices = np.arange(lo, hi)
    if len(indices) > 512:
        indices = indices[np.argsort(abs(masses[indices] - measured), kind="stable")[:512]]
    return indices


@lru_cache(maxsize=1)
def _fingerprinter():
    from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

    return GetMorganGenerator(radius=MORGAN_RADIUS, fpSize=MORGAN_BITS)


@lru_cache(maxsize=32768)
def _describe(literal: str) -> Proposal | None:
    # Isolated, bounded cache of emitted spellings only. No corpus cache reads.
    from rdkit import Chem

    mol = Chem.MolFromSmiles(literal) if literal else None
    if mol is None or not mol.GetNumAtoms():
        return None
    try:
        formula, mass = mol_formula_and_mass(mol)
    except (ValueError, KeyError):
        return None
    key = metric_key_mol(mol)
    if not key:
        return None
    drawing = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
    fp = np.packbits(_fingerprinter().GetFingerprintAsNumPy(mol)).tobytes()
    return Proposal(key, drawing, formula, mass, fp)


def _resolve(vocab, draws, formulas):
    _require(len(draws) == len(formulas) == len(_DRAWS), "wrong route count")
    for (ids, scores, done), n in zip(draws, _DRAWS, strict=True):
        _require(
            ids.ndim == 2
            and len(ids) == n
            and ids.dtype == np.uint8
            and scores.shape == done.shape == (n,)
            and done.dtype == bool,
            "wrong draw shape",
        )
    tokens, scores, done = (np.concatenate(x) for x in zip(*draws, strict=True))
    route = np.repeat(np.arange(len(_DRAWS)), _DRAWS)
    good = np.flatnonzero(done & np.isfinite(scores))
    unique = {}
    visited = set()
    for j in good[np.argsort(-scores[good], kind="stable")]:
        # The same spelling can be wrong on one route and valid on another.
        pair = (route[j], tokens[j].tobytes())
        if pair in visited:
            continue
        visited.add(pair)
        proposal = _describe(vocab.decode(tokens[j]))
        if (
            proposal
            and proposal.key not in unique
            and np.array_equal(formula_vector(parse_formula(proposal.formula)), formulas[route[j]])
        ):
            unique[proposal.key] = proposal
            if len(unique) == _LIMIT:
                break
    return tuple(unique.values())


def _sample_cpu(ws, heavy, rounds):
    """Small FP32 reference fixtures use the same token step without a CUDA graph."""
    blocks = []
    for _ in range(rounds):
        ws.reset(heavy)
        for _ in range(ws.length - 1):
            ws._body()
            if ws.done.all():
                break
        blocks.append((ws.ids.to(torch.uint8), ws.score_cond.clone(), ws.done.clone()))
    return tuple(torch.cat(x).numpy() for x in zip(*blocks, strict=True))


class LiveWriter:
    """Issue a bounded ordered stream. CPU is an eager FP32 reference only."""

    def __init__(self, root: Path, *, manifest_sha256: str, device: str = "cuda"):
        root = Path(root)
        spec = _verify(root, manifest_sha256)
        self.device = torch.device(device)
        _require(self.device.type in ("cpu", "cuda"), "unsupported device")
        self.model, self.vocab, self.adducts = _model(root, spec, self.device)
        self.bank = _bank(root, self.adducts, self.vocab)
        self.cfg = self.model.config
        self.workspace = None

    def stream(self, rows: Iterable[Row]) -> Iterator[tuple[Id, tuple[Proposal, ...]]]:
        """Give exactly the raw acquisition columns, grouped contiguously by molecule."""
        try:
            for uid, scans in _groups(rows, self.adducts, self.cfg.spectra):
                # Never yield from inside inference_mode: caller may also be training.
                with torch.inference_mode():
                    src = _acquire(scans, self.adducts, self.vocab, self.cfg.peaks)
                    proposals = self._issue(src)
                yield uid, proposals
        finally:
            if self.workspace is not None:
                self.workspace.close()
                self.workspace = None

    def _evidence(self, src, donors, formula=None):
        spectra = [np.arange(len(src.s_pmz), dtype=np.int64)]
        rows = hypothesis_rows(src, self.cfg, spectra, None if formula is None else formula[None])
        evidence = {k: torch.as_tensor(rows[k], device=self.device) for k in evidence_fields(self.cfg)}
        if formula is None:
            mass = self.model.neutral_mass_from_pmz(evidence["s_adduct"], evidence["s_pmz"])
            neutral = mass.item()
        else:
            mass = None
            neutral = float(formula @ ELEMENT_MASSES)
        # hypothesis_rows allocates a two-token bucket. Inference keeps the
        # full reference spelling budget used by stage1_guided_decode.
        rows["c_tok"] = np.full((1, self.cfg.context, context_len(self.cfg.max_len)), self.cfg.pad, np.uint8)
        b = self.bank
        fill_analog_slots(rows, 0, 0, neutral, *donors, b.m_sp, b.sp_off, b.sp_tok, b.m_formula, b)
        context = {
            k: torch.as_tensor(rows[k], device=self.device)
            for k in ("c_tok", "c_formula", "c_feat", "p_analog")
        }
        return evidence, context, mass

    def _menu(self, src, donors):
        ev, ctx, measured = self._evidence(src, donors)
        choices = _window(self.bank.formula_mass, measured.item())
        if not len(choices):
            return []
        formulas = self.bank.formula_counts[choices].astype(np.int16, copy=False)
        if len(formulas) == 1:
            return [formulas[0]]
        dummy = torch.zeros((1, len(ELEMENTS)), dtype=torch.long, device=self.device)
        mem, mask = self.model.encode_blind_for_formula(dummy, ev | ctx, blind_mass=measured)
        counts = torch.as_tensor(formulas, device=self.device)
        logits = self.model.formula_head(
            counts, mem.expand(len(counts), -1, -1), mask.expand(len(counts), -1)
        )
        losses = (
            torch.nn.functional.cross_entropy(
                logits.float().flatten(0, 1),
                counts.long().clamp(0, FORMULA_COUNT_CAP - 1).flatten(),
                reduction="none",
            )
            .view(len(counts), -1)
            .sum(-1)
            .cpu()
            .numpy()
        )
        _require(np.isfinite(losses).all(), "nonfinite formula head")
        menu = {}
        for j in np.lexsort((choices, losses)):
            menu[formulas[j].tobytes()] = formulas[j]
            if len(menu) == len(_DRAWS):
                break
        return list(menu.values())

    def _condition(self, src, donors, formula):
        ev, ctx, _ = self._evidence(src, donors, formula)
        counts = torch.as_tensor(formula[None], device=self.device)
        mem, mask = self.model.encode(
            counts, **ev, p_analog=ctx["p_analog"], c_present=(ctx["c_tok"] != self.cfg.pad).any(-1)
        )
        ctx_mem, ctx_mask = self.model.encode_context(
            counts, mem[:, 1 + self.cfg.spectra :], **ctx, p_w=ev["p_w"]
        )
        if self.workspace is None:
            self.workspace = GuidedDecodeWorkspace(
                self.model,
                self.vocab,
                mem,
                mask,
                None,
                None,
                self.model.token_atoms,
                width=_WIDTH,
                length=self.cfg.max_len,
                graph_chunk=23,
                ctx_mem=ctx_mem,
                ctx_mask=ctx_mask,
                use_prior=False,
                fp32=self.device.type == "cpu",
            )
        else:
            self.workspace.update_memory(mem, mask, ctx_mem=ctx_mem, ctx_mask=ctx_mask)
        return self.model.heavy(counts)

    def _issue(self, src):
        donors = _donors(src, self.bank)
        dtype = inference_autocast_dtype(self.device, fp32=self.device.type == "cpu")
        with cuda_autocast(self.device, dtype):
            menu = self._menu(src, donors)
        if not menu:
            return ()
        draws, formulas = [], []
        for route, count in enumerate(_DRAWS):
            if route < len(menu):
                with cuda_autocast(self.device, dtype):
                    heavy = self._condition(src, donors, menu[route])
            formulas.append(menu[min(route, len(menu) - 1)])
            ws = self.workspace
            ws.rng.manual_seed(173 + route)
            if self.device.type == "cpu":
                block = _sample_cpu(ws, heavy, count // _WIDTH)
            else:
                ids, score, _, done = ws.sample_rounds(heavy, count // _WIDTH)
                block = ids.numpy(), score.numpy(), done.numpy()
            draws.append(block)
        return _resolve(self.vocab, draws, formulas)
