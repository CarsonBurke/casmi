"""Train `CoreDecorator` (`analog_v5_edit`, Ceiling Rewrite #1): warm-started from `analog_v4_24k/best.pt`.

Trains the 3-layer 2D graph-biased `CoreEncoder` + equivariant atom-pointer output head (`q(h) . k(core_mem)`)
jointly with the pretrained `analog_v4_24k` lossless rotary spectrum encoder, `context_v2` analog encoder, and
8-layer decoder (differential LR: `backbone_lr_mult = 0.15` on pretrained `Writer`, `1.0` on new modules).

Reads precomputed `core_edit_v1_clean` arrays via `mmap_mode="r"` (ZERO RDKit / SMILES parsing in training!).
Supports clean resumable WSD slices (`--steps 6000 --until 3000`, then `--until 6000`).
"""

from __future__ import annotations

import argparse
import json
import math
import mmap
import os
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from casmi import compile_cache, usage  # noqa: E402
from casmi.aligned.analog_store import AnalogStore, SynthAnalogStore  # noqa: E402
from casmi.aligned.core_edit import MAX_CORE_ATOMS, MAX_EDIT_LEN  # noqa: E402
from casmi.aligned.decorator import CoreDecorator, DecoratorConfig  # noqa: E402
from casmi.aligned.pack import WriterPack  # noqa: E402
from casmi.aligned.wdata import (  # noqa: E402
    SynthRows,
    _BatchPrefetcher,
    _evidence,
    _targets_lossless,
    annotate,
    draw_aug,
    drop_iso_row,
    fill_analog_slots,
    fill_query_lossless,
    fill_synth_iso_slot,
    no_aug,
    spectra_counts,
)
from casmi.aligned.writer import (  # noqa: E402
    ABSENT,
    N_ELEMENTS,
    Writer,
    WriterConfig,
    c_feat_dim,
    config_of,
    context_fields,
    context_len,
    evidence_fields,
)
from casmi.chem import ELEMENT_MASSES  # noqa: E402
from casmi.checkpoint import save_atomic  # noqa: E402
from casmi.cuda_graph import use_expandable_segments  # noqa: E402
from casmi.denovo.tokens import Vocab  # noqa: E402
from casmi.optim import Muon  # noqa: E402
from casmi.training import EMA, Waited, device_lrs, lr_at, param_groups, set_lr_scale  # noqa: E402

DEFAULT_PACK = ROOT / "data/tmp/writer_analog_20261124/wpack2_p128_guarded"
DEFAULT_SYNTH = ROOT / "data/tmp/writer_analog_20261124/synth_v4_clean"
DEFAULT_ANALOG = ROOT / "data/tmp/writer_analog_20261124/analog_store_v4_clean"
DEFAULT_SYNTH_ANALOG = ROOT / "data/tmp/writer_analog_20261124/synth_analog_v4_clean"
DEFAULT_EDIT_STORE = ROOT / "data/tmp/writer_analog_20261124/core_edit_v1_clean"
DEFAULT_INIT = ROOT / "data/tmp/writer_analog_20261124/runs/analog_v4_24k/best.pt"
DEFAULT_OUT = ROOT / "data/tmp/writer_analog_20261124/runs/core_decorator_v1"

CTX_LEN = 128  # matches `context_len(162)` at eval time so 97..128-token heavy NP analogs are never dropped!
STRIP_FOR_DECORATOR_PREFIXES = ("formula_head.", "formula_unknown", "adduct_line")


def load_writer_for_decorator(init_ckpt: dict, vocab: Vocab) -> tuple[Writer, WriterConfig]:
    """Load a pretrained `Writer` checkpoint for `CoreDecorator`, stripping any unused `FormulaHead` weights
    (e.g. when warm-starting from `analog_v5b_falsifier/best.pt`) so Muon/compile see zero unused parameters."""
    wcfg = config_of(init_ckpt["config"])
    state = init_ckpt["model"]
    if wcfg.formula_head:
        wcfg = replace(wcfg, formula_head=False)
        state = {
            k: v
            for k, v in state.items()
            if not any(k == p or k.startswith(p) for p in STRIP_FOR_DECORATOR_PREFIXES)
        }
    writer = Writer(wcfg, vocab)
    writer.load_state_dict(state, strict=True)
    return writer, wcfg


@dataclass
class TrainRecipe:
    steps: int = 6_000
    batch_size: int = 192
    lr: float = 3e-4
    muon_lr: float = 5e-3
    backbone_lr_mult: float = 0.15
    min_lr_frac: float = 0.05
    weight_decay: float = 0.01
    muon_wd: float = 0.05
    warmup: int = 200
    schedule: str = "wsd"
    decay: int = 1_500
    ema_steps: int = 300
    eval_every: int = 500
    log_every: int = 100
    ce_drop_p: float = 0.15
    single_scan_p: float = 0.0
    aug_rate: float = 0.50
    ctx_keep_p: float = 0.65
    synth_share: float = 0.50
    heavy_share: float = 0.0
    deep_rem_share: float = 0.0
    seed: int = 20261126
    workers: int = 4
    core_layers: int = 3


class CoreEditStore:
    """Memory-mapped reader for `core_edit_v1_clean` / `core_edit_v2_clean`."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.meta = json.loads((self.path / "build.json").read_text())
        self.atom_z = np.load(self.path / "atom_z.npy", mmap_mode="r")
        self.atom_feat = np.load(self.path / "atom_feat.npy", mmap_mode="r")
        self.adj = np.load(self.path / "adj.npy", mmap_mode="r")
        if getattr(self.adj, "_mmap", None) is not None:
            self.adj._mmap.madvise(mmap.MADV_RANDOM)
        self.core_formula = np.load(self.path / "core_formula.npy", mmap_mode="r")
        self.train_src_kind = np.load(self.path / "train_src_kind.npy", mmap_mode="r")
        self.train_src_row = np.load(self.path / "train_src_row.npy", mmap_mode="r")
        self.train_core_id = np.load(self.path / "train_core_id.npy", mmap_mode="r")
        self.train_edit_tok = np.load(self.path / "train_edit_tok.npy", mmap_mode="r")
        rem_p = self.path / "train_rem_heavy.npy"
        mass_p = self.path / "train_mass.npy"
        self.train_rem_heavy = np.load(rem_p, mmap_mode="r") if rem_p.exists() else None
        self.train_mass = np.load(mass_p, mmap_mode="r") if mass_p.exists() else None
        self.s1_q_idx = np.load(self.path / "s1_q_idx.npy", mmap_mode="r")
        self.s1_core_id = np.load(self.path / "s1_core_id.npy", mmap_mode="r")
        self.s1_edit_tok = np.load(self.path / "s1_edit_tok.npy", mmap_mode="r")


def _alloc_batch(B: int, cfg: WriterConfig, pad: int) -> dict[str, np.ndarray]:
    s, t, a = cfg.spectra, cfg.peaks, cfg.alts
    v = {
        "edit_tok": np.full((B, MAX_EDIT_LEN), pad, dtype=np.uint8),
        "formula": np.zeros((B, N_ELEMENTS), dtype=np.int16),
        "core_formula": np.zeros((B, N_ELEMENTS), dtype=np.int16),
        "atom_z": np.zeros((B, MAX_CORE_ATOMS), dtype=np.uint8),
        "atom_feat": np.zeros((B, MAX_CORE_ATOMS, 5), dtype=np.int8),
        "adj": np.zeros((B, MAX_CORE_ATOMS, MAX_CORE_ATOMS), dtype=np.uint8),
        "src_kind": np.zeros((B,), dtype=np.uint8),
        "source": np.zeros((B,), dtype=np.uint8),
        "s_adduct": np.full((B, s), -1, dtype=np.int16),
        "s_ce": np.full((B, s, cfg.energies), np.nan, dtype=np.float32),
        "s_pmz": np.zeros((B, s), dtype=np.float32),
        "p_slot": np.full((B, t), ABSENT, dtype=np.uint8),
        "p_mz": np.zeros((B, t), dtype=np.float32),
        "p_w": np.zeros((B, t), dtype=np.float32),
        "p_sw": np.zeros((B, t, s), dtype=np.float32),
        "p_n": np.zeros((B, t), dtype=np.uint8),
        "p_alt": np.zeros((B, t, a, N_ELEMENTS), dtype=np.uint8),
        "p_err": np.zeros((B, t, a), dtype=np.int16),
        "p_kind": np.zeros((B, t, a), dtype=np.uint8),
    }
    if cfg.context > 0:
        v["c_idx"] = np.arange(B, dtype=np.int64)
        v["p_analog"] = np.zeros((B, t, cfg.context, 4), dtype=np.float32)
        v["c_tok"] = np.full((B, cfg.context, CTX_LEN), pad, dtype=np.uint8)
        v["c_formula"] = np.zeros((B, cfg.context, N_ELEMENTS), dtype=np.int16)
        v["c_feat"] = np.zeros((B, cfg.context, c_feat_dim(cfg)), dtype=np.float32)
    return v


class CoreEditBatches(torch.utils.data.IterableDataset):
    """Deterministic multi-worker batch stream pairing precomputed `(core_graph, edit_tok)` with real measured
    `ROLE_TRAIN` spectra (50%) and `synth_v4_clean` NP spectra (50%) + `clean_lib` / `iso_nb` analog context."""

    def __init__(
        self,
        pack_path: Path,
        synth_path: Path,
        analog_path: Path,
        synth_analog_path: Path,
        edit_path: Path,
        cfg: WriterConfig,
        batch_size: int,
        seed: int,
        start: int = 0,
        ce_drop_p: float = 0.15,
        single_scan_p: float = 0.0,
        aug_rate: float = 0.50,
        ctx_keep_p: float = 0.65,
        synth_share: float = 0.50,
        heavy_share: float = 0.0,
        deep_rem_share: float = 0.0,
    ):
        self.pack_path = pack_path
        self.synth_path = synth_path
        self.analog_path = analog_path
        self.synth_analog_path = synth_analog_path
        self.edit_path = edit_path
        self.cfg = cfg
        self.batch_size = batch_size
        self.seed = seed
        self.start = start
        self.ce_drop_p = ce_drop_p
        self.single_scan_p = single_scan_p
        self.aug_rate = aug_rate
        self.ctx_keep_p = ctx_keep_p
        self.synth_share = synth_share
        self.heavy_share = heavy_share
        self.deep_rem_share = deep_rem_share
        self._ready = False

    def _prepare(self) -> None:
        pack = WriterPack(self.pack_path)
        self.pack = pack
        self.pad = pack.vocab.pad
        self.edit = CoreEditStore(self.edit_path)
        expected_sha = pack.guard.get("cohort_sha256", "") if pack.guard else ""
        assert self.edit.meta.get("cohort_sha256") == expected_sha, "cohort_sha256 mismatch!"

        mols, off = pack.train_spectra()
        self.train_mols = np.asarray(mols, dtype=np.int64)
        self.train_off = np.asarray(off, dtype=np.int64)
        self.train_rows = pack.train_rows
        self.counts = spectra_counts(pack)[: self.cfg.spectra + 1]
        self.counts = self.counts / self.counts.sum()
        self.ev_src = _evidence(pack)
        self.deltas = np.asarray(pack.adduct_deltas)
        self.m_sp = np.asarray(pack.m_sp)
        self.sp_off = np.asarray(pack.sp_off)
        self.sp_tok = pack.sp_tok
        self.m_formula = np.asarray(pack.m_formula)
        self.prior_off = np.asarray(pack.prior_off)
        self.prior_formula = np.asarray(pack.prior_formula)
        self.el_mass = np.asarray(ELEMENT_MASSES, np.float64)

        self.synth_source = SynthRows(self.synth_path, pack, self.cfg, self.counts, public_templates=True)
        self.analog = AnalogStore(self.analog_path) if self.cfg.context > 0 else None
        self.synth_an = (
            SynthAnalogStore(self.synth_analog_path, expected_cohort_sha=expected_sha)
            if self.cfg.context > 0
            else None
        )
        if self.synth_an is not None:
            n_synth_rows = len(self.synth_source.store.present)
            assert len(self.synth_an.iso_nb) == n_synth_rows and len(self.synth_an.lib_nb) == n_synth_rows, (
                f"synth/synth_analog row count mismatch: {n_synth_rows} vs iso={len(self.synth_an.iso_nb)} lib={len(self.synth_an.lib_nb)}"
            )
            sb_dig = self.synth_an.meta.get("synth_build_digest")
            sb_path = self.synth_path / "build.json"
            if sb_dig and sb_path.exists():
                from casmi import receipt
                assert sb_dig == receipt.file_digest(sb_path), (
                    f"synth_analog {self.synth_analog_path} was not built from synth store {self.synth_path}!"
                )

        # Partition train pairs into measured (kind=0, split e180 vs other!) and synth NP (kind=1)
        sk = np.asarray(self.edit.train_src_kind)
        sr = np.asarray(self.edit.train_src_row)
        e180_arr = pack.molecules["e180"].to_numpy()
        meas_idx = np.flatnonzero(sk == 0)
        meas_e180_flag = e180_arr[sr[meas_idx]]
        self.meas_e180 = meas_idx[meas_e180_flag]
        self.meas_other = meas_idx[~meas_e180_flag]
        self.synth_idx = np.flatnonzero(sk == 1)

        # Optional heavy-NP (>=450 Da) and deep-edit (rem >= 10) stratification pools on synth_idx
        self._synth_pools: list[tuple[np.ndarray, float]] = []
        use_h = self.heavy_share > 0.0 and self.edit.train_mass is not None
        use_d = self.deep_rem_share > 0.0 and self.edit.train_rem_heavy is not None
        if use_h or use_d:
            s_heavy = (
                np.asarray(self.edit.train_mass[self.synth_idx]) >= 450.0
                if use_h
                else np.ones(len(self.synth_idx), dtype=bool)
            )
            s_deep = (
                np.asarray(self.edit.train_rem_heavy[self.synth_idx]) >= 10
                if use_d
                else np.ones(len(self.synth_idx), dtype=bool)
            )
            if use_h and use_d:
                cand = [
                    (self.synth_idx[s_heavy & s_deep], self.heavy_share * self.deep_rem_share),
                    (self.synth_idx[s_heavy & ~s_deep], self.heavy_share * (1.0 - self.deep_rem_share)),
                    (self.synth_idx[~s_heavy & s_deep], (1.0 - self.heavy_share) * self.deep_rem_share),
                    (self.synth_idx[~s_heavy & ~s_deep], (1.0 - self.heavy_share) * (1.0 - self.deep_rem_share)),
                ]
            elif use_h:
                cand = [
                    (self.synth_idx[s_heavy], self.heavy_share),
                    (self.synth_idx[~s_heavy], 1.0 - self.heavy_share),
                ]
            else:
                cand = [
                    (self.synth_idx[s_deep], self.deep_rem_share),
                    (self.synth_idx[~s_deep], 1.0 - self.deep_rem_share),
                ]
            non_empty = [(p, w) for p, w in cand if len(p) > 0 and w > 0.0]
            w_tot = sum(w for _, w in non_empty)
            if non_empty and w_tot > 0.0:
                self._synth_pools = [(p, w / w_tot) for p, w in non_empty]

        self._prefetch = _BatchPrefetcher(pack, self.synth_source.store, self.analog)
        self._adj_fd: tuple[int, int, int] | None = None
        if hasattr(os, "posix_fadvise"):
            p = self.edit.path / "adj.npy"
            if p.exists():
                hdr = p.stat().st_size - self.edit.adj.nbytes
                self._adj_fd = (os.open(p, os.O_RDONLY), self.edit.adj.strides[0], hdr)
        self._ready = True

    def __del__(self) -> None:
        adj_fd = getattr(self, "_adj_fd", None)
        if adj_fd is not None:
            try:
                os.close(adj_fd[0])
            except OSError:
                pass
            self._adj_fd = None

    def _draw_synth(self, rng: np.random.Generator, n_synth: int) -> np.ndarray:
        if not self._synth_pools:
            return self.synth_idx[rng.integers(len(self.synth_idx), size=n_synth)]
        picks = []
        rem = n_synth
        for k_i, (pool, w) in enumerate(self._synth_pools):
            cnt = rem if k_i == len(self._synth_pools) - 1 else min(rem, int(round(n_synth * w)))
            if cnt > 0:
                picks.append(pool[rng.integers(len(pool), size=cnt)])
                rem -= cnt
        return np.concatenate(picks) if picks else self.synth_idx[rng.integers(len(self.synth_idx), size=n_synth)]

    def _make_batch(self, step_n: int) -> dict[str, np.ndarray]:
        rng = np.random.default_rng([self.seed, step_n])
        B = self.batch_size
        n_synth = int(round(B * self.synth_share))
        n_meas = B - n_synth
        v = _alloc_batch(B, self.cfg, self.pad)
        ev_tgt = _targets_lossless(v)
        c = self.cfg

        # Pick measured pairs (35% e180 / 65% other when heavy-stratified so scarce heavy E180 isn't replayed; else 50/50)
        e180_frac = 0.35 if self.heavy_share > 0.0 else 0.50
        n_e = int(round(n_meas * e180_frac))
        p_e = self.meas_e180[rng.integers(len(self.meas_e180), size=n_e)] if len(self.meas_e180) and n_e > 0 else np.empty(0, np.int64)
        p_o = self.meas_other[rng.integers(len(self.meas_other), size=n_meas - len(p_e))] if n_meas > len(p_e) else np.empty(0, np.int64)
        meas_picks = np.concatenate([p_e, p_o])
        synth_picks = self._draw_synth(rng, n_synth)
        all_picks = np.concatenate([meas_picks, synth_picks])
        cids = np.asarray(self.edit.train_core_id[all_picks], dtype=np.int64)

        # Pre-plan all measured scan rows and synth slots so we issue ONE parallel NVMe prefetch burst!
        meas_mols = np.asarray(self.edit.train_src_row[meas_picks], dtype=np.int64)
        meas_chosen: list[np.ndarray] = []
        meas_aug: list[tuple] = []
        meas_ce_drop = rng.random(n_meas) < self.ce_drop_p
        meas_do_ctx = rng.random(n_meas) < self.ctx_keep_p
        for i in range(n_meas):
            mi = int(np.searchsorted(self.train_mols, int(meas_mols[i])))
            a, b = int(self.train_off[mi]), int(self.train_off[mi + 1])
            avail = self.train_rows[a:b]
            if self.single_scan_p > 0.0 and rng.random() < self.single_scan_p:
                k = 1
            else:
                k_want = int(rng.choice(len(self.counts), p=self.counts))
                k = max(1, min(k_want, len(avail), c.spectra))
            chosen = avail if k == len(avail) else avail[rng.choice(len(avail), size=k, replace=False)]
            meas_chosen.append(chosen)
            meas_aug.append(draw_aug(rng, k, aug_rate=self.aug_rate))

        synth_prs = np.asarray(self.edit.train_src_row[synth_picks], dtype=np.int64)
        synth_plans: list[tuple[int, list[tuple]]] = []
        synth_ce_drop = rng.random(n_synth) < self.ce_drop_p
        synth_do_ctx = rng.random(n_synth) < self.ctx_keep_p
        synth_ctx_lib = rng.random(n_synth) < 0.50
        for j in range(n_synth):
            pr = int(synth_prs[j])
            synth_plans.append((pr, self.synth_source.plan(pr, rng, single_scan_p=self.single_scan_p)))

        # Parallel NVMe prefetch: core adj + measured scans + synth ions/templates + analog neighbors
        if self._adj_fd is not None:
            fd, stride, hdr = self._adj_fd
            willneed = os.POSIX_FADV_WILLNEED
            for cid in cids.tolist():
                os.posix_fadvise(fd, hdr + cid * stride, stride, willneed)
        self._prefetch.prefetch_query_scans(self.pack.peak_off, meas_chosen)
        self._prefetch.prefetch_synth_slots(self.pack.peak_off, synth_plans)
        if self.analog is not None:
            self._prefetch.prefetch_train_nb(meas_mols[meas_do_ctx])
            an_mols: list[np.ndarray] = []
            for m in meas_mols[meas_do_ctx].tolist():
                an_mols.append(np.asarray(self.analog.train_nb[m], dtype=np.int32))
            if self.synth_an is not None:
                for j in np.flatnonzero(synth_do_ctx & synth_ctx_lib).tolist():
                    pos = self.synth_source.store.position(int(synth_prs[j]))
                    an_mols.append(np.asarray(self.synth_an.lib_nb[pos], dtype=np.int32))
            if an_mols:
                self._prefetch.prefetch_analog_mols(self.analog.cc_off, an_mols)

        # Copy core graphs + edit tokens in vectorized bulk
        v["atom_z"][:] = self.edit.atom_z[cids]
        v["atom_feat"][:] = self.edit.atom_feat[cids]
        v["adj"][:] = self.edit.adj[cids]
        v["core_formula"][:] = self.edit.core_formula[cids]
        v["edit_tok"][:] = self.edit.train_edit_tok[all_picks]
        v["src_kind"][:n_meas] = 0
        v["src_kind"][n_meas:] = 1

        # Fill measured rows (0..n_meas-1)
        for i in range(n_meas):
            mol = int(meas_mols[i])
            v["formula"][i] = self.m_formula[mol]
            v["source"][i] = 0
            caps, floors, drop_iso = meas_aug[i]
            fill_query_lossless(i, meas_chosen[i], caps, floors, drop_iso, *self.ev_src, *ev_tgt)
            if meas_ce_drop[i]:
                v["s_ce"][i] = np.nan
            if self.analog is not None and meas_do_ctx[i]:
                nb_m = np.asarray(self.analog.train_nb[mol], dtype=np.int32)
                nb_s = np.asarray(self.analog.train_sim[mol], dtype=np.float32)
                q_mass = float(v["formula"][i].astype(np.float64) @ self.el_mass)
                fill_analog_slots(
                    v, i, i, q_mass, nb_m, nb_s, self.m_sp, self.sp_off, self.sp_tok, self.m_formula, self.analog,
                    slot_kind=0.0,
                )

        # Fill synth NP rows (n_meas..B-1)
        for j in range(n_synth):
            i = n_meas + j
            pr, slots = synth_plans[j]
            v["formula"][i] = self.prior_formula[pr]
            drop_iso = self.synth_source.fill_planned(v, i, slots, rng, aug_rate=self.aug_rate)
            annotate(v, i, v["formula"][i], self.deltas, isotopes=True)
            if drop_iso:
                drop_iso_row(i, v["p_slot"], v["p_mz"], v["p_w"], v["p_sw"], v["p_n"], v["p_alt"], v["p_err"], v["p_kind"])
            if synth_ce_drop[j]:
                v["s_ce"][i] = np.nan
            if self.analog is not None and self.synth_an is not None and synth_do_ctx[j]:
                q_mass = float(v["formula"][i].astype(np.float64) @ self.el_mass)
                pos = self.synth_source.store.position(pr)
                if synth_ctx_lib[j]:
                    nb_m = np.asarray(self.synth_an.lib_nb[pos], dtype=np.int32)
                    nb_s = np.asarray(self.synth_an.lib_sim[pos], dtype=np.float32)
                    fill_analog_slots(
                        v, i, i, q_mass, nb_m, nb_s, self.m_sp, self.sp_off, self.sp_tok, self.m_formula, self.analog,
                        slot_kind=0.0,
                    )
                else:
                    iso_nbs = np.asarray(self.synth_an.iso_nb[pos], dtype=np.int32)
                    valid_nbs = [int(x) for x in iso_nbs.tolist() if x >= 0][: c.context]
                    slot_r = 0
                    for nb_pos in valid_nbs:
                        if fill_synth_iso_slot(
                            v, i, i, slot_r, q_mass, nb_pos, self.synth_source.store, self.pack,
                            self.prior_off, self.analog.adduct_carrier, slot_kind=1.0,
                        ):
                            slot_r += 1
        return v

    def __iter__(self):
        if not self._ready:
            self._prepare()
        info = torch.utils.data.get_worker_info()
        wid = info.id if info is not None else 0
        nw = info.num_workers if info is not None else 1
        n = self.start + wid
        while True:
            yield self._make_batch(n)
            n += nw


def _build_s1_eval_batches(
    pack: WriterPack,
    edit: CoreEditStore,
    analog: AnalogStore | None,
    cfg: WriterConfig,
    batch_size: int = 128,
) -> list[dict[str, np.ndarray]]:
    """Pre-build deterministic S1 validation batches (exact measured scans + `clean_lib` analogs) ONCE on CPU."""
    s1_q = pack.queries.filter(set="s1").sort("qid")
    q_mols = s1_q["mol"].to_numpy().astype(np.int64)
    q_spectra = [np.asarray(x, np.int64)[: cfg.spectra] for x in s1_q["spectra"].to_list()]
    q_qids = s1_q["qid"].to_numpy().astype(np.int64)

    an_by_q: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    if analog is not None:
        s1_an_path = analog.path / "eval_analogs" / "s1.parquet"
        if s1_an_path.exists():
            import polars as pl
            for qid, nb, sf, sl in pl.read_parquet(s1_an_path).iter_rows():
                an_by_q[int(qid)] = (
                    np.asarray(nb, np.int32),
                    np.stack([np.asarray(sf, np.float32), np.asarray(sl, np.float32)], -1),
                )

    ev_src = _evidence(pack)
    m_sp = np.asarray(pack.m_sp)
    sp_off = np.asarray(pack.sp_off)
    sp_tok = pack.sp_tok
    m_formula = np.asarray(pack.m_formula)
    el_mass = np.asarray(ELEMENT_MASSES, np.float64)

    n = len(edit.s1_q_idx)
    batches: list[dict[str, np.ndarray]] = []
    for s0 in range(0, n, batch_size):
        s1 = min(n, s0 + batch_size)
        m = s1 - s0
        v = _alloc_batch(m, cfg, pack.vocab.pad)
        ev_tgt = _targets_lossless(v)
        cids = np.asarray(edit.s1_core_id[s0:s1], dtype=np.int64)
        v["atom_z"][:] = edit.atom_z[cids]
        v["atom_feat"][:] = edit.atom_feat[cids]
        v["adj"][:] = edit.adj[cids]
        v["core_formula"][:] = edit.core_formula[cids]
        v["edit_tok"][:] = edit.s1_edit_tok[s0:s1]
        for i in range(m):
            qi = int(edit.s1_q_idx[s0 + i])
            mol = int(q_mols[qi])
            v["formula"][i] = m_formula[mol]
            v["source"][i] = 0
            sp_rows = q_spectra[qi]
            if len(sp_rows):
                caps, floors, _ = no_aug(len(sp_rows))
                fill_query_lossless(i, sp_rows, caps, floors, False, *ev_src, *ev_tgt)
            if analog is not None and int(q_qids[qi]) in an_by_q:
                nb_m, nb_s = an_by_q[int(q_qids[qi])]
                q_mass = float(v["formula"][i].astype(np.float64) @ el_mass)
                fill_analog_slots(v, i, i, q_mass, nb_m, nb_s, m_sp, sp_off, sp_tok, m_formula, analog, slot_kind=0.0)
        batches.append(v)
    return batches


def _to_device(v: dict[str, np.ndarray], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: torch.as_tensor(arr).to(device, non_blocking=True) for k, arr in v.items()}


def _compute_metrics(logits: torch.Tensor, tgt: torch.Tensor, pad: int, base_vocab: int) -> dict[str, float]:
    """Compute exact overall, pointer (`<@a>`), and base-SMILES NLL & top-1 accuracy."""
    V = logits.shape[-1]
    loss_tok = F.cross_entropy(logits.float().reshape(-1, V), tgt.reshape(-1), ignore_index=pad, reduction="none").view_as(tgt)
    mask = tgt != pad
    pred = logits.argmax(-1)
    correct = (pred == tgt) & mask
    is_ptr = (tgt >= base_vocab) & mask
    is_smi = (tgt < base_vocab) & mask
    return {
        "nll_sum": float(loss_tok[mask].sum().item()),
        "tok_n": float(mask.sum().item()),
        "seq_n": float(tgt.shape[0]),
        "ptr_nll": float(loss_tok[is_ptr].sum().item()),
        "ptr_ok": float(correct[is_ptr].sum().item()),
        "ptr_n": float(is_ptr.sum().item()),
        "smi_nll": float(loss_tok[is_smi].sum().item()),
        "smi_ok": float(correct[is_smi].sum().item()),
        "smi_n": float(is_smi.sum().item()),
    }


@torch.inference_mode()
def evaluate_s1(
    model: CoreDecorator,
    pack: WriterPack,
    edit: CoreEditStore,
    analog: AnalogStore | None,
    device: torch.device,
) -> dict[str, float]:
    """Stream S1 validation batches on demand (zero permanent host RAM retention!)."""
    model.eval()
    acc = {k: 0.0 for k in ("nll_sum", "tok_n", "seq_n", "ptr_nll", "ptr_ok", "ptr_n", "smi_nll", "smi_ok", "smi_n")}
    ev_keys = (*evidence_fields(model.writer.config), *context_fields(model.writer.config))
    for raw in _build_s1_eval_batches(pack, edit, analog, model.writer.config, batch_size=128):
        b = _to_device(raw, device)
        ev = {k: b[k] for k in ev_keys if k in b}
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits = model(b["edit_tok"][:, :-1], b["formula"], ev, b["core_formula"], b["atom_z"], b["atom_feat"], b["adj"])
        m = _compute_metrics(logits, b["edit_tok"][:, 1:].long(), model.dvoc.pad, model.base_vocab_size)
        for k in acc:
            acc[k] += m[k]
    model.train()
    return {
        "edit_nll": acc["nll_sum"] / max(1.0, acc["tok_n"]),
        "seq_nll": acc["nll_sum"] / max(1.0, acc["seq_n"]),
        "ptr_nll": acc["ptr_nll"] / max(1.0, acc["ptr_n"]),
        "ptr_acc": acc["ptr_ok"] / max(1.0, acc["ptr_n"]),
        "smi_nll": acc["smi_nll"] / max(1.0, acc["smi_n"]),
        "smi_acc": acc["smi_ok"] / max(1.0, acc["smi_n"]),
        "n_pairs": int(acc["seq_n"]),
    }


def _make_differential_optimizers(model: CoreDecorator, r: TrainRecipe) -> list[torch.optim.Optimizer]:
    base_hidden = model.writer.hidden_matrices()
    # Keep non-square input projections (`core_feat` 512x5, `core_delta` 512x96) in AdamW (Muon scales by sqrt(out/in)!)
    new_hidden = [
        m.weight
        for mod in (model.core_blocks, model.anchor_in, model.ptr_q, model.ptr_k)
        for m in mod.modules()
        if isinstance(m, torch.nn.Linear) and m.weight.ndim == 2
    ]
    hidden_ids = {id(p) for p in (*base_hidden, *new_hidden)}
    writer_ids = {id(p) for p in model.writer.parameters()}

    base_adam = [p for p in model.writer.parameters() if p.requires_grad and id(p) not in hidden_ids]
    new_adam = [p for p in model.parameters() if p.requires_grad and id(p) not in writer_ids and id(p) not in hidden_ids]

    muon_groups = [
        {"params": base_hidden, "lr": r.muon_lr * r.backbone_lr_mult, "weight_decay": r.muon_wd},
        {"params": new_hidden, "lr": r.muon_lr, "weight_decay": r.muon_wd},
    ]
    adam_groups = []
    for g in param_groups(base_adam, model, r.weight_decay):
        adam_groups.append({**g, "lr": r.lr * r.backbone_lr_mult})
    for g in param_groups(new_adam, model, r.weight_decay):
        adam_groups.append({**g, "lr": r.lr})

    muon = Muon(muon_groups, lr=r.muon_lr, weight_decay=r.muon_wd, normuon=True)
    is_cuda = torch.cuda.is_available()
    adam = torch.optim.AdamW(adam_groups, lr=r.lr, betas=(0.9, 0.95), eps=1e-8, fused=is_cuda, capturable=is_cuda)
    opts = [muon, adam]
    device_lrs(opts)
    return opts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pack", type=Path, default=DEFAULT_PACK)
    ap.add_argument("--synth", type=Path, default=DEFAULT_SYNTH)
    ap.add_argument("--analog-store", type=Path, default=DEFAULT_ANALOG)
    ap.add_argument("--synth-analog", type=Path, default=DEFAULT_SYNTH_ANALOG)
    ap.add_argument("--edit-store", type=Path, default=DEFAULT_EDIT_STORE)
    ap.add_argument("--init", type=Path, default=DEFAULT_INIT)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--steps", type=int, default=6_000)
    ap.add_argument("--until", type=int, default=0, help="Stop slice at this step (0 = run to --steps)")
    ap.add_argument("--batch-size", type=int, default=192)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--muon-lr", type=float, default=5e-3)
    ap.add_argument("--backbone-lr-mult", type=float, default=0.15)
    ap.add_argument("--decay", type=int, default=1_500)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--ce-drop-p", type=float, default=0.15)
    ap.add_argument("--single-scan-p", type=float, default=0.0)
    ap.add_argument("--aug-rate", type=float, default=0.50)
    ap.add_argument("--synth-share", type=float, default=0.50)
    ap.add_argument("--heavy-share", type=float, default=0.0)
    ap.add_argument("--deep-rem-share", type=float, default=0.0)
    ap.add_argument("--no-compile", action="store_true")
    args = ap.parse_args()

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    stop = args.until if args.until > 0 else args.steps
    recipe = TrainRecipe(
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        muon_lr=args.muon_lr,
        backbone_lr_mult=args.backbone_lr_mult,
        decay=args.decay,
        eval_every=args.eval_every,
        ce_drop_p=args.ce_drop_p,
        single_scan_p=args.single_scan_p,
        aug_rate=args.aug_rate,
        synth_share=args.synth_share,
        heavy_share=args.heavy_share,
        deep_rem_share=args.deep_rem_share,
        workers=min(args.workers, max(1, compile_cache.grant())),
    )

    use_expandable_segments()
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    pack = WriterPack(args.pack)
    edit = CoreEditStore(args.edit_store)
    analog = AnalogStore(args.analog_store)

    init_ckpt = torch.load(args.init, map_location="cpu", weights_only=False)
    writer, wcfg = load_writer_for_decorator(init_ckpt, pack.vocab)
    del init_ckpt
    dcfg = DecoratorConfig(core_layers=recipe.core_layers, max_core=MAX_CORE_ATOMS, max_edit_len=MAX_EDIT_LEN)
    model = CoreDecorator(writer, pack.vocab, dcfg).to(device)

    opts = _make_differential_optimizers(model, recipe)
    ema = EMA(list(model.parameters()), 1.0 - 1.0 / recipe.ema_steps)

    last_path = out / "last.pt"
    best_path = out / "best.pt"
    step, best_nll = 0, math.inf
    if last_path.exists():
        st = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(st["model"])
        for opt, saved in zip(opts, st["opts"], strict=True):
            opt.load_state_dict(saved)
        ema.load_state_dict(st["ema"])
        step = int(st["step"])
        best_nll = float(st["best_nll"])
        print(f"[resume] step={step} best_nll={best_nll:.4f}", flush=True)
        if step >= stop:
            print(json.dumps({"paused": step, "until": stop}), flush=True)
            return

    def make_state() -> dict:
        return {
            "model": model.state_dict(),
            "opts": [o.state_dict() for o in opts],
            "ema": ema.state_dict(),
            "step": step,
            "best_nll": best_nll,
            "writer_config": asdict(wcfg),
            "dec_config": asdict(dcfg),
            "recipe": asdict(recipe),
            "vocab": pack.vocab.tokens,
            "init": str(args.init),
            "cohort_sha256": pack.guard.get("cohort_sha256", "") if pack.guard else "",
        }

    print(
        f"[init] params={sum(p.numel() for p in model.parameters()):,} (new={sum(p.numel() for p in model.parameters()) - sum(p.numel() for p in model.writer.parameters()):,}) "
        f"| s1_pairs={len(edit.s1_q_idx)} | train_pairs={len(edit.train_src_kind):,} | B={recipe.batch_size} workers={recipe.workers} | stop={stop}/{recipe.steps}",
        flush=True,
    )

    # Initial S1 read at step 0
    dev_log = out / "dev.jsonl"
    if step == 0:
        with ema.applied():
            d0 = evaluate_s1(model, pack, edit, analog, device)
        print(f"[dev step=0] {json.dumps(d0)}", flush=True)
        with dev_log.open("a") as f:
            f.write(json.dumps({"step": 0, **d0}) + "\n")

    fwd = model if (args.no_compile or device.type != "cuda") else torch.compile(model, dynamic=False)
    ev_keys = (*evidence_fields(wcfg), *context_fields(wcfg))
    pad_id = model.dvoc.pad
    V = model.total_vocab

    # Warm up torch.compile BEFORE spawning DataLoader workers so Inductor compile workers & DataLoader workers
    # never overlap in host RAM (cuts peak anon by ~1.5 GiB and prevents cgroup MemoryHigh thrash!).
    if not args.no_compile and device.type == "cuda":
        t_c = time.monotonic()
        raw_d = _alloc_batch(recipe.batch_size, wcfg, pack.vocab.pad)
        raw_d["edit_tok"][:, 0] = model.dvoc.bos
        raw_d["edit_tok"][:, 1] = model.dvoc.eos
        raw_d["atom_z"][:, 0] = 6
        dummy = _to_device(raw_d, device)
        dummy_ev = {k: dummy[k] for k in ev_keys if k in dummy}
        with torch.autocast(device.type, dtype=torch.bfloat16):
            dl = fwd(dummy["edit_tok"][:, :-1], dummy["formula"], dummy_ev, dummy["core_formula"], dummy["atom_z"], dummy["atom_feat"], dummy["adj"])
        dloss = F.cross_entropy(dl.float().reshape(-1, V), dummy["edit_tok"][:, 1:].long().reshape(-1), ignore_index=pad_id)
        dloss.backward()
        for opt in opts:
            opt.zero_grad(set_to_none=True)
        del raw_d, dummy, dummy_ev, dl, dloss
        torch.cuda.synchronize()
        print(f"[compile] warmed in {time.monotonic()-t_c:.1f}s (vram={torch.cuda.max_memory_allocated(device)/2**30:.2f}G)", flush=True)

    ds = CoreEditBatches(
        args.pack, args.synth, args.analog_store, args.synth_analog, args.edit_store,
        wcfg, recipe.batch_size, recipe.seed, start=step,
        ce_drop_p=recipe.ce_drop_p, single_scan_p=recipe.single_scan_p, aug_rate=recipe.aug_rate,
        ctx_keep_p=recipe.ctx_keep_p, synth_share=recipe.synth_share,
        heavy_share=recipe.heavy_share, deep_rem_share=recipe.deep_rem_share,
    )
    loader = torch.utils.data.DataLoader(
        ds,
        batch_size=None,
        num_workers=recipe.workers,
        multiprocessing_context="forkserver" if recipe.workers > 0 else None,
        prefetch_factor=2 if recipe.workers > 0 else None,
        persistent_workers=recipe.workers > 0,
        pin_memory=False,
    )

    model.train()
    waited = Waited(loader)
    t_slice = time.monotonic()
    t_win = time.monotonic()
    # Accumulate metrics on device -> zero per-step GPU->CPU syncs!
    win_loss = torch.zeros((), device=device, dtype=torch.float64)
    win_ptr_ok = torch.zeros((), device=device, dtype=torch.float64)
    win_ptr_n = torch.zeros((), device=device, dtype=torch.float64)
    win_steps = 0

    for raw_batch in waited:
        if step >= stop:
            break
        scale = lr_at(step, recipe.steps, recipe.warmup, recipe) / recipe.lr
        set_lr_scale(opts, scale)

        b = _to_device(raw_batch, device)
        ev = {k: b[k] for k in ev_keys if k in b}
        edit_in = b["edit_tok"][:, :-1]
        edit_tgt = b["edit_tok"][:, 1:].long()

        for opt in opts:
            opt.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits = fwd(edit_in, b["formula"], ev, b["core_formula"], b["atom_z"], b["atom_feat"], b["adj"])
        loss = F.cross_entropy(logits.float().reshape(-1, V), edit_tgt.reshape(-1), ignore_index=pad_id)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for opt in opts:
            opt.step()
        ema.update()
        step += 1

        with torch.no_grad():
            win_loss.add_(loss.detach().double())
            is_ptr = (edit_tgt >= model.base_vocab_size) & (edit_tgt != pad_id)
            win_ptr_ok.add_(((logits.argmax(-1) == edit_tgt) & is_ptr).sum().double())
            win_ptr_n.add_(is_ptr.sum().double())
            win_steps += 1

        if step in (1, 10, 50) or step % recipe.log_every == 0 or step == stop:
            dt = time.monotonic() - t_win
            wt = waited.take()
            vram_gb = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
            wl = float(win_loss.item()) / max(1, win_steps)
            pa = float(win_ptr_ok.item()) / max(1.0, float(win_ptr_n.item()))
            print(
                f"[step {step:5d}/{recipe.steps}] loss={wl:.4f} ptr_acc={pa:.3f} "
                f"lr_s={scale:.3f} ms/st={1e3*dt/max(1,win_steps):.1f} wait={100*wt/max(1e-6,dt):.1f}% vram={vram_gb:.2f}G",
                flush=True,
            )
            win_loss.zero_()
            win_ptr_ok.zero_()
            win_ptr_n.zero_()
            win_steps = 0
            t_win = time.monotonic()

        if step % recipe.eval_every == 0 or step == stop:
            with ema.applied():
                dev = evaluate_s1(model, pack, edit, analog, device)
            is_best = dev["edit_nll"] < best_nll
            if is_best:
                best_nll = dev["edit_nll"]
                with ema.applied():
                    save_atomic({
                        "model": model.state_dict(),
                        "step": step,
                        "best_nll": best_nll,
                        "dev": dev,
                        "writer_config": asdict(wcfg),
                        "dec_config": asdict(dcfg),
                        "recipe": asdict(recipe),
                        "vocab": pack.vocab.tokens,
                        "init": str(args.init),
                        "cohort_sha256": pack.guard.get("cohort_sha256", "") if pack.guard else "",
                    }, best_path)
            save_atomic(make_state(), last_path)
            with dev_log.open("a") as f:
                f.write(json.dumps({"step": step, "best": is_best, **dev}) + "\n")
            print(f"[dev step={step}] best={is_best} {json.dumps(dev)}", flush=True)

    summary = {
        "step": step,
        "stop": stop,
        "best_nll": best_nll,
        "wall_s": round(time.monotonic() - t_slice, 2),
        "vram_peak_gb": round(torch.cuda.max_memory_allocated(device) / 2**30, 2) if device.type == "cuda" else 0.0,
        "proc": usage.process(),
    }
    (out / "status.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[done] {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
