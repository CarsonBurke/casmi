from __future__ import annotations

import numpy as np
import torch
from numba import njit

from casmi.core.cache import FingerprintCache
from casmi.core.graph_records import (  # noqa: F401
    BONDS_PER_TOKEN,
    EMPTY,
    HEADER,
    MAX_ATOMS,
    GraphCache,
    encode,
    graph_cache,
    record_from_drawn,
)
from casmi.core.molstore import N_ATOM_FEAT, N_BOND_FEAT

MAX_SPD = 16
SPD_GLOBAL_OUT = MAX_SPD + 2
SPD_GLOBAL_IN = MAX_SPD + 3
SPD_SELF = MAX_SPD + 4
SPD_MASKED = MAX_SPD + 5
N_SPD_CODES = MAX_SPD + 5
N_BOND_CODES = 6
NO_BOND = N_BOND_CODES - 1


class GraphStore:
    def __init__(self, data: np.ndarray, off: np.ndarray):
        self.data, self.off = data, off

    @classmethod
    def cached(cls, cache: FingerprintCache) -> GraphStore:
        data, _, off = cache.arrays()
        return cls(data, off)

    def __len__(self) -> int:
        return len(self.off) - 1

    def atoms(self, rows: np.ndarray) -> np.ndarray:
        return np.asarray(self.data[self.off[rows]], np.int64)

    def take(self, rows: np.ndarray) -> GraphStore:
        return GraphStore(*self.gather(rows))

    def gather(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        starts = self.off[rows]
        lens = self.off[rows + 1] - starts
        out_off = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
        pos = np.arange(int(out_off[-1]), dtype=np.int64) + np.repeat(starts - out_off[:-1], lens)
        return np.asarray(self.data[pos]), out_off


def graph_fields(rows: int, row_len: int, mols: int, tower_tokens: int) -> dict:
    assert row_len <= 256, "bond endpoints are bytes"
    B = BONDS_PER_TOKEN * row_len
    return {
        "g_feat": (np.uint8, (rows * row_len, N_ATOM_FEAT)),
        "g_kind": (np.uint8, (rows * row_len,)),
        "g_mol": (np.int16, (rows * row_len,)),
        "g_bond_pos": (np.uint8, (rows, B, 2)),
        "g_bond": (np.uint8, (rows, B)),
        "g_mol_tok": (np.int32, (mols,)),
        "g_tok": (np.int32, (mols, tower_tokens)),
        "g_len": (np.int16, (mols,)),
    }


@njit(cache=True, nogil=True)
def _fill(data, off, slot, row, start, row_len, feat, kind, tok_mol, bond_pos, bond, mol_tok, tok, length):
    A = tok.shape[1]
    rows, capacity = bond.shape
    used = np.zeros(rows, np.int64)
    for r in range(rows):
        while used[r] < capacity and bond[r, used[r]] != 0:
            used[r] += 1
    for i in range(len(slot)):
        r = row[i]
        if r < 0:
            continue
        s, o, rec = slot[i], start[i], off[i]
        n = data[rec]
        m = data[rec + 1] + 256 * data[rec + 2]
        base = r * row_len + o
        kind[base] = 1
        tok_mol[base] = s
        mol_tok[s] = base
        length[s] = 1 + n
        for t in range(A):
            tok[s, t] = base + t if t <= n else base
        at = rec + HEADER
        for a in range(n):
            kind[base + 1 + a] = 2
            tok_mol[base + 1 + a] = s
            for f in range(N_ATOM_FEAT):
                feat[base + 1 + a, f] = data[at + a * N_ATOM_FEAT + f]
        if used[r] + m > capacity:
            return i
        bd = at + n * N_ATOM_FEAT
        bf = bd + 2 * m
        for b in range(m):
            e = used[r] + b
            bond_pos[r, e, 0] = o + 1 + data[bd + 2 * b]
            bond_pos[r, e, 1] = o + 1 + data[bd + 2 * b + 1]
            bt = data[bf + b * N_BOND_FEAT] & np.uint8(7)
            conj = data[bf + b * N_BOND_FEAT + 1] & np.uint8(1)
            ring = data[bf + b * N_BOND_FEAT + 2] & np.uint8(1)
            bond[r, e] = bt | (conj << np.uint8(3)) | (ring << np.uint8(4))
        used[r] += m
    return -1


def pack_graphs(store: GraphStore, rows: np.ndarray, slots: np.ndarray, out: dict, pack) -> np.ndarray:
    R = out["g_bond"].shape[0]
    L = out["g_kind"].shape[0] // R
    data, off = store.gather(rows)
    sizes = 1 + np.asarray(data[off[:-1]], np.int64)
    row, start = pack(sizes, L, R)
    over = _fill(data, off, np.asarray(slots, np.int64), row, start, L, out["g_feat"], out["g_kind"], out["g_mol"],
                 out["g_bond_pos"], out["g_bond"], out["g_mol_tok"], out["g_tok"], out["g_len"])
    if over >= 0:
        raise ValueError(f"store row {rows[over]}: a token row's bonds exceed {out['g_bond'].shape[1]} slots")
    return row >= 0


def reset_graphs(out: dict, dummy: int) -> None:
    out["g_kind"][:] = 0
    out["g_bond"][:] = 0
    out["g_bond_pos"][:] = 0
    out["g_mol"][:] = dummy
    out["g_len"][:] = 1


def graph_pairs(batch: dict[str, torch.Tensor]) -> torch.Tensor:
    pos, bond = batch["g_bond_pos"].long(), batch["g_bond"].long() & 7
    R, B = bond.shape
    L = batch["g_kind"].shape[0] // R
    kind, mol = batch["g_kind"].view(R, L), batch["g_mol"].view(R, L)
    atom, glob = kind == 2, kind == 1
    same = mol[:, :, None] == mol[:, None, :]
    base = torch.arange(R, device=bond.device)[:, None] * (L * L)
    uv = (base + pos[..., 0] * L + pos[..., 1]).view(-1)
    vu = (base + pos[..., 1] * L + pos[..., 0]).view(-1)
    dtype = torch.float16 if bond.is_cuda else torch.float32
    bonded = (bond > 0).view(-1).to(dtype)
    adj = torch.zeros(R * L * L, dtype=dtype, device=bond.device)
    adj = adj.index_add(0, uv, bonded).index_add(0, vu, bonded).view(R, L, L)
    eye = torch.eye(L, dtype=torch.bool, device=bond.device)
    seen = eye & atom[:, :, None]
    spd = torch.full((R, L, L), MAX_SPD + 1, dtype=torch.uint8, device=bond.device).masked_fill(seen, 0)
    for d in range(1, MAX_SPD + 1):
        reached = (torch.bmm(seen.to(dtype), adj) > 0) | seen
        spd = spd.masked_fill(reached & ~seen, d)
        seen = reached
    code = torch.full((R, L, L), SPD_MASKED * N_BOND_CODES + NO_BOND, dtype=torch.int32, device=bond.device)
    code = torch.where(atom[:, :, None] & atom[:, None, :] & same, spd.to(torch.int32) * N_BOND_CODES, code)
    code = torch.where(glob[:, :, None] & atom[:, None, :] & same, SPD_GLOBAL_OUT * N_BOND_CODES + NO_BOND, code)
    code = torch.where(atom[:, :, None] & glob[:, None, :] & same, SPD_GLOBAL_IN * N_BOND_CODES + NO_BOND, code)
    code = torch.where(eye & ~atom[:, :, None], SPD_SELF * N_BOND_CODES + NO_BOND, code)
    b32 = bond.to(torch.int32).view(-1)
    code = code.view(-1).index_add(0, uv, b32).index_add(0, vu, b32).view(R, L, L)
    return code.to(torch.uint8)


def graph_bond_extra(batch: dict[str, torch.Tensor]) -> torch.Tensor:
    pos, raw = batch["g_bond_pos"].long(), batch["g_bond"].long()
    R = raw.shape[0]
    L = batch["g_kind"].shape[0] // R
    base = torch.arange(R, device=raw.device)[:, None] * (L * L)
    uv = (base + pos[..., 0] * L + pos[..., 1]).view(-1)
    vu = (base + pos[..., 1] * L + pos[..., 0]).view(-1)
    bonded = (raw & 7) > 0
    extra = torch.where(bonded, 1 + ((raw >> 3) & 3), torch.zeros_like(raw)).to(torch.int32).view(-1)
    out = torch.zeros(R * L * L, dtype=torch.int32, device=raw.device)
    out = out.index_add(0, uv, extra).index_add(0, vu, extra).view(R, L, L)
    return out.clamp(0, 4).to(torch.uint8)

