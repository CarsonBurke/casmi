"""Compile and replay elimination circuits for charged connected fragments."""

import ctypes
import hashlib
import os
import subprocess
from functools import cache
from pathlib import Path

import numpy as np

SOURCE = Path(__file__).with_suffix(".cpp")
ROOT = Path("data/tmp/discovery_cluster_circuit_20261212")


@cache
def _compile():
    ROOT.mkdir(exist_ok=True, parents=True)
    binary = ROOT / (hashlib.sha256(SOURCE.read_bytes()).hexdigest() + ".so")
    if not binary.exists():
        temp = binary.with_suffix(f".{os.getpid()}.tmp")
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-Wall",
                "-Werror",
                "-fPIC",
                "-shared",
                str(SOURCE),
                "-o",
                str(temp),
            ],
            check=True,
            env={**os.environ, "TMPDIR": str(ROOT.resolve())},
        )
        temp.replace(binary)
    fn = ctypes.CDLL(str(binary.resolve())).cluster_compile
    fn.argtypes = [ctypes.c_int, *([ctypes.c_void_p] * 7), ctypes.c_int]
    fn.restype = ctypes.c_int
    return fn


def build(atom_off, bond_off, src, dst, order):
    a, b = (np.ascontiguousarray(t, np.int32) for t in (atom_off, bond_off))
    u, v, o = (np.ascontiguousarray(t, np.uint8) for t in (src, dst, order))
    if (
        any(t.ndim != 1 for t in (a, b, u, v, o))
        or len(a) < 2
        or len(a) != len(b)
        or a[0] != 0
        or b[0] != 0
        or a[-1] != len(o)
        or b[-1] != len(u)
        or len(u) != len(v)
        or not ((np.diff(a) > 0) & (np.diff(a) <= 128) & (np.diff(b) >= 0) & (np.diff(b) <= 256)).all()
    ):
        raise ValueError("invalid graph boundaries")
    offsets = np.empty_like(a)
    capacity = len(o) * 16
    while True:
        data = np.empty(capacity, np.uint64)
        n = _compile()(len(a) - 1, *(x.ctypes.data for x in (a, b, u, v, o, offsets, data)), capacity)
        if n < 0:
            raise ValueError("invalid cluster input or oversized separator")
        if n <= capacity:
            return offsets, data[:n]
        capacity = n


def replay(code, phase, charge, keep, exchange, h):
    """Differentiable slow replay, including zero adjoints for edgeless graphs."""
    one = phase[0] * 0 + 1
    zero = one * 0
    acc = zero + 0 * (keep.sum() + exchange.sum())
    store = []
    for op in code.tolist():
        x = (op >> 8) & 0xFFFFFF
        y = op >> 32
        tag = op & 15
        if tag == 1:
            a, b = phase[x], phase[x] * charge[x]
        elif tag in (2, 3):
            z = h if tag == 3 else h.conj()
            plus, minus = exchange[x]
            a, b = (1 - keep[x]) * (1 + plus * (z - 1) + minus * (z.conj() - 1)), zero
        elif tag in (4, 5):
            a, b = one * (keep[x] if tag == 4 else 1 - keep[x]), zero
        elif tag in (6, 7):
            p, q = store[x]
            r, s = store[y]
            a, b = (p * r, p * s + q * r) if tag == 6 else (p + r, q + s)
        else:
            raise ValueError("bad circuit")
        store.append((a, b))
        if op & 16:
            acc = acc + b
    return acc
