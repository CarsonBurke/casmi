from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import queue
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from numba import njit
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from torch import nn

from casmi.core.cache import locked
from casmi.core.molgraph import BONDS_PER_TOKEN, MAX_ATOMS, graph_bond_extra, graph_pairs
from casmi.core.molstore import N_ATOM_FEAT, N_BOND_FEAT
from casmi.core.structure.digests import skeletons
from casmi.models.forward.model import ATOM_VOCAB, ForwardConfig
from casmi.models.forward.model import MoleculeEncoder as GraphEncoder
from casmi.models.inverse.regularization import muon_parity
from casmi.nn.training import EMA, freeze_gc, lr_at, make_optimizers, set_lr_scale
from casmi.pipeline.crossfit import ROOT, folds

MOL_EXCLUDE_SCHEMA = "mol_ssl_exclude_v2"
MOL_CHECKPOINT_SCHEMA = "mol_graph_pretrain_v1"
N_FORMULA12 = 12
MORGAN_BITS = 2048
ROW_LEN = MAX_ATOMS + 1


def default_mol_pack_dir() -> Path:
    env = os.environ.get("CASMI_MOL_SSL_PACK")
    if env:
        return Path(env)
    local = ROOT / "data/cache/molencoder_ssl_12m_v1"
    if local.is_dir():
        return local
    git_marker = ROOT / ".git"
    if git_marker.is_file():
        line = git_marker.read_text(encoding="utf-8").strip()
        if line.startswith("gitdir:"):
            gd = Path(line.split(":", 1)[1].strip())
            gd = (ROOT / gd).resolve() if not gd.is_absolute() else gd.resolve()
            if gd.parent.name == "worktrees" and gd.parent.parent.name == ".git":
                main_pack = gd.parent.parent.parent / "data/cache/molencoder_ssl_12m_v1"
                if main_pack.is_dir():
                    return main_pack
    return local


@njit(cache=True, nogil=True)
def _hash_fp_rows(fp_u64: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n, w = fp_u64.shape
    h0 = np.empty(n, np.uint64)
    h1 = np.empty(n, np.uint64)
    p0 = np.uint64(0x9E3779B97F4A7C15)
    p1 = np.uint64(0xBF58476D1CE4E5B9)
    m0 = np.uint64(0x94D049BB133111EB)
    m1 = np.uint64(0xD6E8FEB86659FD93)
    for i in range(n):
        a = np.uint64(0xCBF29CE484222325)
        b = np.uint64(0x84222325CBF29CE4)
        for j in range(w):
            v = fp_u64[i, j]
            a = (a ^ (v + p0)) * m0
            a ^= a >> np.uint64(31)
            b = (b ^ (v + p1)) * m1
            b ^= b >> np.uint64(29)
        h0[i] = a
        h1[i] = b
    return h0, h1


@njit(cache=True, nogil=True)
def _match_pairs_sorted(q0: np.ndarray, q1: np.ndarray, k0: np.ndarray, k1: np.ndarray) -> np.ndarray:
    n = len(q0)
    m = len(k0)
    out = np.zeros(n, np.bool_)
    if m == 0:
        return out
    for i in range(n):
        a = q0[i]
        b = q1[i]
        lo = 0
        hi = m
        while lo < hi:
            mid = (lo + hi) >> 1
            if k0[mid] < a or (k0[mid] == a and k1[mid] < b):
                lo = mid + 1
            else:
                hi = mid
        if lo < m and k0[lo] == a and k1[lo] == b:
            out[i] = True
    return out


def _shard_dirs(pack_dir: Path) -> list[Path]:
    return sorted(p for p in pack_dir.iterdir() if p.is_dir() and p.name.startswith("shard_"))


def _mask_shard_dir(sd: Path, blocked_skels: np.ndarray, b0: np.ndarray, b1: np.ndarray) -> tuple[np.ndarray, int, int]:
    skel = np.fromfile(sd / "skel.bin", dtype=np.uint64)
    fp = np.fromfile(sd / "fp_morgan2.bin", dtype=np.uint8).reshape(len(skel), MORGAN_BITS // 8)
    m_sk = np.isin(skel, blocked_skels, assume_unique=False) & (skel != 0)
    q0, q1 = _hash_fp_rows(fp.view(np.uint64))
    m_fp = _match_pairs_sorted(q0, q1, b0, b1)
    return (m_sk | m_fp), int(m_sk.sum()), int(m_fp.sum())


def build_mol_fold_exclude(pack_dir: Path, held: int) -> tuple[np.ndarray, np.ndarray, dict]:
    assert held in (-2, -1) or 0 <= held < folds.FOLDS, f"invalid held fold {held}"
    fgen = folds.generation()
    shards = _shard_dirs(pack_dir)
    expected_train = sum(int(json.loads((s / "meta.json").read_text())["n_mols"]) for s in shards)
    val_dir = pack_dir / "val"
    expected_val = int(json.loads((val_dir / "meta.json").read_text())["n_mols"]) if val_dir.is_dir() else 0
    if held == -1:
        mask = np.zeros(expected_train, np.bool_)
        val_mask = np.zeros(expected_val, np.bool_)
        return mask, val_mask, {
            "schema": MOL_EXCLUDE_SCHEMA,
            "held": held,
            "fold_generation": fgen,
            "n_total": expected_train,
            "n_excluded": 0,
            "n_val_total": expected_val,
            "n_val_excluded": 0,
            "exclude_sha256": "",
        }
    tag = "all" if held == -2 else f"f{held}"
    cache_npy = pack_dir / f"exclude_s2_{fgen}_{tag}.npy"
    cache_val = pack_dir / f"exclude_s2_{fgen}_{tag}_val.npy"
    cache_meta = pack_dir / f"exclude_s2_{fgen}_{tag}.json"
    with locked(cache_npy):
        if cache_npy.exists() and cache_val.exists() and cache_meta.exists():
            meta = json.loads(cache_meta.read_text())
            if (
                meta.get("schema") == MOL_EXCLUDE_SCHEMA
                and meta.get("fold_generation") == fgen
                and meta.get("held") == held
                and meta.get("n_total") == expected_train
                and meta.get("n_val_total") == expected_val
            ):
                mask = np.load(cache_npy)
                val_mask = np.load(cache_val)
                if len(mask) == expected_train and len(val_mask) == expected_val:
                    return mask, val_mask, meta
        f = folds.load()
        st = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["mol_id", "smiles"])
        blocked_f = f if held == -2 else f.filter((pl.col("fold") == held) | ((pl.col("buffer") & (1 << held)) != 0))
        blocked = blocked_f.join(st, on="mol_id", how="inner")
        assert len(blocked) == len(blocked_f), f"blocked join lost rows: {len(blocked)} != {len(blocked_f)}"
        smis = [s for s in blocked["smiles"].to_list() if s]
        assert len(smis) == len(blocked_f), "empty smiles in blocked fold"
        sk = skeletons(smis, workers=min(8, os.cpu_count() or 4), extend=False)
        blocked_skels = np.unique(sk[sk != 0].astype(np.uint64))
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=MORGAN_BITS)
        fp_rows = np.empty((len(smis), MORGAN_BITS // 8), np.uint8)
        nf = 0
        for s in smis:
            m = Chem.MolFromSmiles(s)
            if m is not None:
                fp_rows[nf] = np.packbits(gen.GetFingerprintAsNumPy(m).astype(np.uint8), bitorder="big")
                nf += 1
        assert nf == len(smis), f"RDKit failed on {len(smis) - nf} blocked molecules"
        b0, b1 = _hash_fp_rows(fp_rows[:nf].view(np.uint64))
        ord_b = np.lexsort((b1, b0))
        b0, b1 = np.ascontiguousarray(b0[ord_b]), np.ascontiguousarray(b1[ord_b])

        parts = []
        n_skel_hit = 0
        n_fp_hit = 0
        for sd in shards:
            m_sd, sh_i, fh_i = _mask_shard_dir(sd, blocked_skels, b0, b1)
            n_skel_hit += sh_i
            n_fp_hit += fh_i
            parts.append(m_sd)
        mask = np.concatenate(parts) if parts else np.zeros(0, np.bool_)
        if val_dir.is_dir():
            val_mask, val_sk, val_fp = _mask_shard_dir(val_dir, blocked_skels, b0, b1)
        else:
            val_mask, val_sk, val_fp = np.zeros(0, np.bool_), 0, 0
        assert len(mask) == expected_train and len(val_mask) == expected_val
        sha = hashlib.sha256(mask.tobytes() + val_mask.tobytes()).hexdigest()
        meta = {
            "schema": MOL_EXCLUDE_SCHEMA,
            "held": int(held),
            "fold_generation": fgen,
            "n_blocked_corpus": len(smis),
            "n_total": int(len(mask)),
            "n_excluded": int(mask.sum()),
            "n_skel_hit": int(n_skel_hit),
            "n_fp_hit": int(n_fp_hit),
            "n_clean": int((~mask).sum()),
            "n_val_total": int(len(val_mask)),
            "n_val_excluded": int(val_mask.sum()),
            "n_val_skel_hit": int(val_sk),
            "n_val_fp_hit": int(val_fp),
            "exclude_sha256": sha,
        }
        tmp_npy = cache_npy.with_suffix(".tmp.npy")
        np.save(tmp_npy, mask)
        tmp_npy.replace(cache_npy)
        tmp_val = cache_val.with_suffix(".tmp.npy")
        np.save(tmp_val, val_mask)
        tmp_val.replace(cache_val)
        tmp_meta = cache_meta.with_suffix(".tmp.json")
        tmp_meta.write_text(json.dumps(meta, indent=2))
        tmp_meta.replace(cache_meta)
        return mask, val_mask, meta


@njit(cache=True, nogil=True)
def _pack_mol_batch(
    idx: np.ndarray,
    atom: np.ndarray,
    atom_off: np.ndarray,
    bond: np.ndarray,
    bond_feat: np.ndarray,
    bond_off: np.ndarray,
    fp_packed: np.ndarray,
    formula12: np.ndarray,
    np_like: np.ndarray,
    rows: int,
    row_len: int,
    g_feat: np.ndarray,
    g_kind: np.ndarray,
    g_mol: np.ndarray,
    g_bond_pos: np.ndarray,
    g_bond: np.ndarray,
    g_mol_tok: np.ndarray,
    fp_out: np.ndarray,
    form_out: np.ndarray,
    np_out: np.ndarray,
    mol_valid: np.ndarray,
) -> int:
    max_b = g_bond.shape[1]
    max_mols = len(mol_valid)
    fill = np.zeros(rows, np.int64)
    b_used = np.zeros(rows, np.int64)
    n_packed = 0
    for k in range(len(idx)):
        if n_packed >= max_mols:
            break
        mi = idx[k]
        a0 = atom_off[mi]
        a1 = atom_off[mi + 1]
        na = a1 - a0
        if na <= 0 or na > MAX_ATOMS:
            continue
        b0 = bond_off[mi]
        b1 = bond_off[mi + 1]
        nb = b1 - b0
        need = 1 + na
        placed = -1
        for r in range(rows):
            if fill[r] + need <= row_len and b_used[r] + nb <= max_b:
                placed = r
                break
        if placed < 0:
            continue
        o = fill[placed]
        fill[placed] = o + need
        base = placed * row_len + o
        s = n_packed
        g_kind[base] = 1
        g_mol[base] = s
        g_mol_tok[s] = base
        for a in range(na):
            pos = base + 1 + a
            g_kind[pos] = 2
            g_mol[pos] = s
            for f in range(N_ATOM_FEAT):
                g_feat[pos, f] = atom[a0 + a, f]
        be = b_used[placed]
        for b in range(nb):
            u = bond[b0 + b, 0]
            v = bond[b0 + b, 1]
            g_bond_pos[placed, be + b, 0] = o + 1 + u
            g_bond_pos[placed, be + b, 1] = o + 1 + v
            bt = bond_feat[b0 + b, 0] & np.uint8(7)
            conj = bond_feat[b0 + b, 1] & np.uint8(1)
            ring = bond_feat[b0 + b, 2] & np.uint8(1)
            g_bond[placed, be + b] = bt | (conj << np.uint8(3)) | (ring << np.uint8(4))
        b_used[placed] = be + nb
        for j in range(MORGAN_BITS // 8):
            fp_out[s, j] = fp_packed[mi, j]
        for j in range(N_FORMULA12):
            form_out[s, j] = np.float32(formula12[mi, j])
        np_out[s] = np_like[mi]
        mol_valid[s] = True
        n_packed += 1
    return n_packed


class _ShardData:
    def __init__(self, shard_dir: Path, keep_idx: np.ndarray | None = None):
        meta = json.loads((shard_dir / "meta.json").read_text())
        nm, na, nb = int(meta["n_mols"]), int(meta["n_atoms_total"]), int(meta["n_bonds_total"])
        self.n_mols = nm
        self.atom = np.fromfile(shard_dir / "atom.bin", dtype=np.uint8).reshape(na, N_ATOM_FEAT)
        self.atom_off = np.fromfile(shard_dir / "atom_off.bin", dtype=np.int64)
        self.bond = np.fromfile(shard_dir / "bond.bin", dtype=np.uint8).reshape(nb, 2)
        self.bond_feat = np.fromfile(shard_dir / "bond_feat.bin", dtype=np.uint8).reshape(nb, N_BOND_FEAT)
        self.bond_off = np.fromfile(shard_dir / "bond_off.bin", dtype=np.int64)
        self.fp = np.fromfile(shard_dir / "fp_morgan2.bin", dtype=np.uint8).reshape(nm, MORGAN_BITS // 8)
        self.formula12 = np.fromfile(shard_dir / "formula12.bin", dtype=np.uint8).reshape(nm, N_FORMULA12)
        self.np_like = np.fromfile(shard_dir / "np_likeness.bin", dtype=np.float32)
        self.keep = np.arange(nm, dtype=np.int64) if keep_idx is None else np.asarray(keep_idx, dtype=np.int64)


def _alloc_batch(rows: int, max_mols: int, pin: bool = False) -> dict[str, torch.Tensor]:
    assert max_mols < 32767
    B = BONDS_PER_TOKEN * ROW_LEN
    specs = {
        "g_feat": (torch.uint8, (rows * ROW_LEN, N_ATOM_FEAT)),
        "g_kind": (torch.uint8, (rows * ROW_LEN,)),
        "g_mol": (torch.int16, (rows * ROW_LEN,)),
        "g_bond_pos": (torch.uint8, (rows, B, 2)),
        "g_bond": (torch.uint8, (rows, B)),
        "g_mol_tok": (torch.int32, (max_mols,)),
        "fp_packed": (torch.uint8, (max_mols, MORGAN_BITS // 8)),
        "formula12": (torch.float32, (max_mols, N_FORMULA12)),
        "np_like": (torch.float32, (max_mols,)),
        "mol_valid": (torch.bool, (max_mols,)),
    }
    out = {}
    for k, (dt, sh) in specs.items():
        t = torch.empty(sh, dtype=dt, pin_memory=pin)
        t.zero_()
        out[k] = t
    return out


def _fill_batch_tensors(shard: _ShardData, idx: np.ndarray, buf: dict[str, torch.Tensor], rows: int) -> int:
    max_mols = buf["mol_valid"].shape[0]
    buf["g_kind"].zero_()
    buf["g_bond"].zero_()
    buf["g_bond_pos"].zero_()
    buf["g_mol"].fill_(max_mols)
    buf["g_mol_tok"].zero_()
    buf["np_like"].zero_()
    buf["mol_valid"].zero_()
    return int(_pack_mol_batch(
        idx, shard.atom, shard.atom_off, shard.bond, shard.bond_feat, shard.bond_off,
        shard.fp, shard.formula12, shard.np_like, rows, ROW_LEN,
        buf["g_feat"].numpy(), buf["g_kind"].numpy(), buf["g_mol"].numpy(),
        buf["g_bond_pos"].numpy(), buf["g_bond"].numpy(), buf["g_mol_tok"].numpy(),
        buf["fp_packed"].numpy(), buf["formula12"].numpy(), buf["np_like"].numpy(),
        buf["mol_valid"].numpy(),
    ))


class _MolStream:
    def __init__(self, pack_dir: Path, exclude: np.ndarray, rows: int, batch_mols: int, seed: int, pin: bool,
                 n_slots: int = 6):
        self.pack_dir = pack_dir
        self.shards = _shard_dirs(pack_dir)
        self.rows = rows
        self.batch_mols = batch_mols
        self.seed = seed
        self.pin = pin
        offsets = [0]
        for sd in self.shards:
            offsets.append(offsets[-1] + int(json.loads((sd / "meta.json").read_text())["n_mols"]))
        self.keep_per_shard = [
            np.flatnonzero(~exclude[offsets[i] : offsets[i + 1]]).astype(np.int64)
            for i in range(len(self.shards))
        ]
        assert any(len(k) >= batch_mols for k in self.keep_per_shard), "no shard has enough clean molecules for batch_mols"
        self._slots = [_alloc_batch(rows, batch_mols, pin=pin) for _ in range(n_slots)]
        self._free: queue.Queue = queue.Queue(maxsize=n_slots)
        for s in range(n_slots):
            self._free.put((s, None))
        self._ready: queue.Queue = queue.Queue(maxsize=n_slots)
        self._stop = threading.Event()
        self._err: list[BaseException] = []
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def _run(self) -> None:
        try:
            rng = np.random.default_rng(self.seed)
            while not self._stop.is_set():
                order = rng.permutation(len(self.shards))
                for si in order.tolist():
                    if self._stop.is_set():
                        return
                    keep = self.keep_per_shard[si]
                    if len(keep) < self.batch_mols:
                        continue
                    sd = _ShardData(self.shards[si], keep)
                    perm = rng.permutation(sd.keep)
                    for p0 in range(0, len(perm) - self.batch_mols + 1, self.batch_mols):
                        if self._stop.is_set():
                            return
                        slot_ev = None
                        while not self._stop.is_set():
                            try:
                                slot_ev = self._free.get(timeout=0.5)
                                break
                            except queue.Empty:
                                continue
                        if slot_ev is None or self._stop.is_set():
                            return
                        slot, ev = slot_ev
                        if ev is not None:
                            ev.synchronize()
                        buf = self._slots[slot]
                        n_pk = _fill_batch_tensors(sd, perm[p0 : p0 + self.batch_mols], buf, self.rows)
                        while not self._stop.is_set():
                            try:
                                self._ready.put((slot, n_pk), timeout=0.5)
                                break
                            except queue.Full:
                                continue
                    del sd
        except BaseException as e:
            self._err.append(e)

    def next(self) -> tuple[int, dict[str, torch.Tensor], int]:
        while True:
            try:
                slot, n_pk = self._ready.get(timeout=0.5)
                return slot, self._slots[slot], n_pk
            except queue.Empty:
                if self._err:
                    raise self._err[0] from None
                if not self._t.is_alive():
                    raise RuntimeError("mol stream worker exited unexpectedly") from None

    def release(self, slot: int, ev: torch.cuda.Event | None = None) -> None:
        self._free.put((slot, ev))

    def close(self) -> None:
        self._stop.set()
        while not self._ready.empty():
            with contextlib.suppress(queue.Empty):
                self._ready.get_nowait()
        self._t.join(timeout=5.0)


@dataclass
class MolSSLConfig:
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 8
    ffn_mult: int = 4
    dropout: float = 0.05
    attn_dropout: float = 0.0
    rich_bonds: bool = True
    mask_rate: float = 0.20
    fp_weight: float = 50.0
    formula_weight: float = 0.5
    np_weight: float = 0.25


class MolSSLModel(nn.Module):
    def __init__(self, cfg: MolSSLConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.graph = GraphEncoder(
            ForwardConfig(
                d_model=d,
                n_layers=cfg.n_layers,
                n_heads=cfg.n_heads,
                ffn_mult=cfg.ffn_mult,
                dropout=cfg.dropout,
                attn_dropout=cfg.attn_dropout,
                qk_norm=True,
                zero_init=True,
                relu2=True,
            ),
            global_input=True,
        )
        self.bond_extra = nn.Embedding(5, cfg.n_heads, padding_idx=0) if cfg.rich_bonds else None
        if self.bond_extra is not None:
            nn.init.zeros_(self.bond_extra.weight)
        self.global_tok = nn.Parameter(torch.zeros(d))
        self.unknown = nn.Parameter(torch.randn(len(ATOM_VOCAB), d) * 0.02)
        self.atom_head = nn.Linear(d, sum(ATOM_VOCAB))
        self.fp_head = nn.Sequential(nn.Linear(d, 512), nn.GELU(), nn.Linear(512, MORGAN_BITS))
        self.formula_head = nn.Linear(d, N_FORMULA12)
        self.np_head = nn.Linear(d, 1)
        self.register_buffer("bit_shifts", torch.arange(7, -1, -1, dtype=torch.uint8), persistent=False)

    def _unpack_fp(self, fp_packed: torch.Tensor) -> torch.Tensor:
        return ((fp_packed.unsqueeze(-1) >> self.bit_shifts) & 1).flatten(1).float()

    def forward(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        feat = batch["g_feat"].long()
        kind = batch["g_kind"].long()
        mol_idx = batch["g_mol"].long()
        mol_tok = batch["g_mol_tok"].long()
        mol_valid = batch["mol_valid"]
        M = mol_valid.shape[0]
        atom_mask = kind == 2
        if self.training and self.cfg.mask_rate > 0.0:
            hide_atom = (torch.rand(atom_mask.shape, device=atom_mask.device) < self.cfg.mask_rate) & atom_mask
        else:
            hide_atom = torch.zeros_like(atom_mask)
            if self.cfg.mask_rate > 0.0:
                idx = torch.arange(atom_mask.shape[0], device=atom_mask.device)
                hide_atom = ((idx * 2654435761) % 100 < int(round(self.cfg.mask_rate * 100))) & atom_mask
        hide = hide_atom[:, None].expand(-1, len(ATOM_VOCAB))
        pair = graph_pairs(batch)
        be_w = self.bond_extra.weight if self.bond_extra is not None else None
        be_c = graph_bond_extra(batch) if self.bond_extra is not None else None
        glob = self.global_tok[None].expand(M + 1, -1)
        x, g = self.graph(
            feat, kind, pair, mol_tok, glob, mol_idx, hide, self.unknown,
            bond_extra_weight=be_w, bond_extra_code=be_c,
        )
        atom_logits = self.atom_head(x).float()
        hw = hide_atom.float()
        nh = hw.sum().clamp(min=1.0)
        l_atom = torch.zeros((), device=x.device)
        off = 0
        elem_acc = torch.zeros((), device=x.device)
        for fi, nv in enumerate(ATOM_VOCAB):
            lg = atom_logits[:, off : off + nv]
            tgt = feat[:, fi].clamp(0, nv - 1)
            ce = (F.cross_entropy(lg, tgt, reduction="none") * hw).sum() / nh
            l_atom = l_atom + ce
            if fi == 0:
                elem_acc = ((lg.argmax(-1) == tgt).float() * hw).sum() / nh
            off += nv
        l_atom = l_atom / len(ATOM_VOCAB)

        mw = mol_valid.float()
        nm = mw.sum().clamp(min=1.0)
        fp_tgt = self._unpack_fp(batch["fp_packed"])
        fp_logits = self.fp_head(g).float()
        l_fp = (F.binary_cross_entropy_with_logits(fp_logits, fp_tgt, reduction="none").mean(-1) * mw).sum() / nm
        f_pred = self.formula_head(g).float()
        f_tgt = torch.log1p(batch["formula12"].float())
        l_form = (F.smooth_l1_loss(f_pred, f_tgt, reduction="none").mean(-1) * mw).sum() / nm
        np_pred = self.np_head(g).float().squeeze(-1)
        np_tgt = batch["np_like"].float()
        np_finite = torch.isfinite(np_tgt) & mol_valid
        np_w = np_finite.float()
        np_safe = torch.where(np_finite, np_tgt, torch.zeros_like(np_tgt))
        l_np = (F.smooth_l1_loss(np_pred, np_safe, reduction="none") * np_w).sum() / np_w.sum().clamp(min=1.0)

        loss = l_atom + self.cfg.fp_weight * l_fp + self.cfg.formula_weight * l_form + self.cfg.np_weight * l_np
        return loss, {
            "loss": loss.detach(),
            "atom": l_atom.detach(),
            "fp": l_fp.detach(),
            "form": l_form.detach(),
            "np": l_np.detach(),
            "elem_acc": elem_acc.detach(),
            "mols": nm.detach(),
        }

    def export_bag_state(self) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for k, v in self.graph.state_dict().items():
            out[f"mol.graph.{k}"] = v.detach().cpu().clone()
        if self.bond_extra is not None:
            for k, v in self.bond_extra.state_dict().items():
                out[f"mol.bond_extra.{k}"] = v.detach().cpu().clone()
        return out


def _hidden_matrices(model: MolSSLModel) -> list[nn.Parameter]:
    out = []
    for n, p in model.graph.named_parameters():
        if p.ndim == 2 and "layers." in n and p.requires_grad:
            out.append(p)
    return out


def load_mol_pretrain_init(path: str | Path, held: int) -> dict[str, torch.Tensor]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    assert ckpt.get("schema") == MOL_CHECKPOINT_SCHEMA, f"unexpected schema {ckpt.get('schema')}"
    held_pre = int(ckpt["held"])
    assert held_pre in (held, -2), f"mol pretrain held {held_pre} != {held}"
    if held != -1:
        assert ckpt.get("fold_generation") == folds.generation(), "mol pretrain fold_generation mismatch"
    sd = ckpt["model"]
    assert sd and all(k.startswith(("mol.graph.", "mol.bond_extra.")) for k in sd)
    return {k: v.detach().clone() for k, v in sd.items()}


@dataclass
class MolTrainConfig:
    held: int = 0
    steps: int = 8000
    rows: int = 288
    batch_mols: int = 1024
    optimizer: str = "normuon"
    lr: float = 5e-4
    muon_lr: float = 5e-3
    weight_decay: float = 0.05
    muon_wd: float = 0.05
    warmup_steps: int = 400
    min_lr_frac: float = 0.05
    ema_decay: float = 0.995
    val_every: int = 1000
    val_batches: int = 16
    seed: int = 0
    model: MolSSLConfig = None

    def __post_init__(self):
        if self.model is None:
            self.model = MolSSLConfig()


def _eval_val(model: MolSSLModel, val_shard: _ShardData, rows: int, batch_mols: int, n_batches: int, dev: torch.device) -> dict:
    model.eval()
    buf = _alloc_batch(rows, batch_mols, pin=False)
    totals = {"loss": 0.0, "atom": 0.0, "fp": 0.0, "form": 0.0, "np": 0.0, "elem_acc": 0.0}
    n_done = 0
    amp = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    keep = val_shard.keep
    with torch.no_grad():
        for b in range(n_batches):
            p0 = b * batch_mols
            if p0 + batch_mols > len(keep):
                break
            idx = keep[p0 : p0 + batch_mols]
            _fill_batch_tensors(val_shard, idx, buf, rows)
            gb = {k: v.to(dev, non_blocking=True) for k, v in buf.items()}
            with torch.amp.autocast(dev.type, dtype=amp, enabled=(dev.type == "cuda")):
                _, st = model(gb)
            for k in totals:
                totals[k] += float(st[k])
            n_done += 1
    model.train()
    return {k: v / max(n_done, 1) for k, v in totals.items()}


def train_mol_ssl(cfg: MolTrainConfig, run_dir: Path, pack_dir: Path | None = None,
                  device: str | None = None) -> dict:
    pdir = default_mol_pack_dir() if pack_dir is None else Path(pack_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    exclude, val_exclude, excl_meta = build_mol_fold_exclude(pdir, cfg.held)
    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed)
    model = MolSSLModel(cfg.model).to(dev)
    ema = EMA([p for p in model.parameters() if p.requires_grad], cfg.ema_decay, fused=(dev.type == "cuda"))
    hidden = _hidden_matrices(model)
    lr_scale, blocks = muon_parity(model)
    opts = make_optimizers(model, hidden, cfg, lr_scale=lr_scale, blocks=blocks, stacked=True)
    compiled = torch.compile(model) if dev.type == "cuda" else model
    amp = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    val_dir = pdir / "val"
    val_shard = _ShardData(val_dir, np.flatnonzero(~val_exclude)) if val_dir.is_dir() else None
    stream = _MolStream(pdir, exclude, cfg.rows, cfg.batch_mols, cfg.seed, pin=(dev.type == "cuda"))

    best_val = float("inf")
    last_val: dict | None = None
    mols_seen = 0
    t0 = time.time()
    waited = 0.0
    log_path = run_dir / "train.jsonl"
    fgen = folds.generation()

    def _save(name: str, step_i: int, val_m: dict | None) -> None:
        with ema.applied():
            sd = model.export_bag_state()
        dst = run_dir / name
        tmp = dst.with_suffix(".tmp.pt")
        torch.save({
            "schema": MOL_CHECKPOINT_SCHEMA,
            "held": int(cfg.held),
            "fold_generation": fgen,
            "exclude_meta": excl_meta,
            "config": asdict(cfg),
            "step": int(step_i),
            "mols_seen": int(mols_seen),
            "val_metrics": val_m,
            "model": sd,
        }, tmp)
        tmp.replace(dst)

    try:
        with freeze_gc():
            for step in range(1, cfg.steps + 1):
                tw = time.time()
                slot, buf, n_pk = stream.next()
                waited += time.time() - tw
                mols_seen += n_pk
                gb = {k: v.to(dev, non_blocking=True) for k, v in buf.items()}
                ev = torch.cuda.Event() if dev.type == "cuda" else None
                if ev is not None:
                    ev.record()
                stream.release(slot, ev)
                scale = lr_at(step - 1, cfg.steps, cfg.warmup_steps, cfg) / cfg.lr
                set_lr_scale(opts, scale)
                for opt in opts:
                    opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(dev.type, dtype=amp, enabled=(dev.type == "cuda")):
                    loss, st = compiled(gb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                for opt in opts:
                    opt.step()
                ema.update()

                if step % 200 == 0 or step == 1 or step == cfg.steps:
                    dt = time.time() - t0
                    rec = {
                        "step": step,
                        "mols_seen": mols_seen,
                        "mols_per_s": round(mols_seen / max(dt, 1e-3), 1),
                        "wall_s": round(dt, 1),
                        "waited_s": round(waited, 1),
                        "loss": round(float(st["loss"]), 4),
                        "atom": round(float(st["atom"]), 4),
                        "fp": round(float(st["fp"]), 4),
                        "form": round(float(st["form"]), 4),
                        "np": round(float(st["np"]), 4),
                        "elem_acc": round(float(st["elem_acc"]), 4),
                    }
                    with log_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec) + "\n")
                    print(json.dumps(rec), flush=True)

                if val_shard is not None and (step % cfg.val_every == 0 or step == cfg.steps):
                    with ema.applied():
                        vm = _eval_val(model, val_shard, cfg.rows, cfg.batch_mols, cfg.val_batches, dev)
                    last_val = vm
                    vrec = {"step": step, "val": {k: round(v, 4) for k, v in vm.items()}}
                    with log_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(vrec) + "\n")
                    print(json.dumps(vrec), flush=True)
                    if vm["loss"] < best_val:
                        best_val = vm["loss"]
                        _save("best.pt", step, vm)
    finally:
        stream.close()

    if dev.type == "cuda":
        torch.cuda.synchronize()
    if last_val is None and val_shard is not None:
        with ema.applied():
            last_val = _eval_val(model, val_shard, cfg.rows, cfg.batch_mols, cfg.val_batches, dev)
    _save("last.pt", cfg.steps, last_val)
    if not (run_dir / "best.pt").exists():
        _save("best.pt", cfg.steps, last_val)
    summary = {
        "schema": MOL_CHECKPOINT_SCHEMA,
        "held": int(cfg.held),
        "fold_generation": fgen,
        "steps": cfg.steps,
        "mols_seen": mols_seen,
        "wall_s": round(time.time() - t0, 1),
        "waited_s": round(waited, 1),
        "best_val_loss": None if not math.isfinite(best_val) else round(best_val, 5),
        "final_val": last_val,
        "exclude": excl_meta,
    }
    tmp_sum = (run_dir / "summary.json").with_suffix(".tmp.json")
    tmp_sum.write_text(json.dumps(summary, indent=2))
    tmp_sum.replace(run_dir / "summary.json")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--held", type=str, default="0")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--rows", type=int, default=288)
    ap.add_argument("--batch-mols", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--muon-lr", type=float, default=5e-3)
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pack-dir", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    held_val = -2 if a.held.strip().lower() == "all" else int(a.held)
    out = a.out or (ROOT / ("runs/mol_pretrain/mol-all-excl" if held_val == -2 else f"runs/mol_pretrain/mol-f{held_val}"))
    cfg = MolTrainConfig(
        held=held_val,
        steps=a.steps,
        rows=a.rows,
        batch_mols=a.batch_mols,
        lr=a.lr,
        muon_lr=a.muon_lr,
        val_every=a.val_every,
        seed=a.seed,
    )
    summary = train_mol_ssl(cfg, out, a.pack_dir)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
