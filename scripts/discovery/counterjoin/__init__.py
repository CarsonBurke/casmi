"""Read-only paired structural negatives. No receiver, model, proposal tape or graph access."""

import json
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np

from scripts.discovery import fit_projection as fit
from scripts.discovery import sibling
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = Path("data/tmp/discovery_counterjoin_20261212")
RECEIPT_SHA = "b9097670c588891f1d557ef5453e8dedd88a7ef0bd607e4b30004f2a98d7fc61"
VOCAB_SHA = "c46809aee5d6e9cb147bb8de460b9980809d2bc1541f0779c2ba2a8e1cd553e2"
CAP = 4
WIDTH = 1152


@dataclass(frozen=True, slots=True, eq=False, repr=False)
class Support:
    """Owner coordinates are zero-based indices of the signed fit owner axis.

    index[i,k] selects i's packed negative and counter[i,k] the other product
    for partner[i,k]. Every unused field is -1, so mask before gathering.
    pairs[p] contains [i,j,index_i,index_j], one row per undirected exchange.
    """

    owners: np.ndarray
    bits: np.ndarray
    index: np.ndarray
    partner: np.ndarray
    counter: np.ndarray
    pairs: np.ndarray
    sha256: str = RECEIPT_SHA


def validate(s):
    n, m = len(s.owners), len(s.bits)
    require(
        s.owners.shape == (n,)
        and s.owners.dtype == np.dtype("<u4")
        and np.all(np.diff(s.owners.astype(np.int64)) > 0)
        and s.bits.shape == (m, WIDTH)
        and s.bits.dtype == np.uint8
        and s.pairs.ndim == 2
        and s.pairs.shape[1] == 4
        and s.pairs.dtype == np.int32,
        "invalid counterjoin axes",
    )
    used = s.index >= 0
    for x, size in ((s.index, m), (s.partner, n), (s.counter, m)):
        require(
            x.shape == (n, CAP)
            and x.dtype == np.int32
            and (x >= -1).all()
            and (x < size).all()
            and np.array_equal(x >= 0, used),
            "index or mask mismatch",
        )
    require(
        not (used[:, 1:] & ~used[:, :-1]).any()
        and np.array_equal(np.unique(s.index[used]), np.arange(m))
        and int(used.sum()) == len(s.pairs) * 2,
        "noncontiguous or orphan addresses",
    )
    u, k = np.nonzero(used)
    v = s.partner[u, k]
    a, b = s.index[u, k], s.counter[u, k]
    require(
        (u != v).all()
        and (a != b).all()
        and len(np.unique(u * m + a)) == len(u)
        and len(np.unique(u * n + v)) == len(u),
        "repeated or reflexive exchange",
    )
    # Compare every directed edge to both orientations of the recorded pair.
    directed = np.column_stack((u, v, a, b))
    expected = np.concatenate((s.pairs, s.pairs[:, [1, 0, 3, 2]])).astype(np.int64)

    def ordered(edges):
        return edges[np.argsort(edges[:, 0] * n + edges[:, 1])]

    require(np.array_equal(ordered(directed), ordered(expected)), "asymmetric exchange")


def load():
    meta = json.loads(fit._read(ROOT / "receipt.json", RECEIPT_SHA))
    require(
        meta["schema"] == "casmi.discovery.counterjoin.v1"
        and meta["fit"] == fit.RECEIPT_SHA
        and meta["teacher"] == [0]
        and meta["owners"] == fit.OWNERS_SHA
        and meta["pairs"] == fit.PAIRS_SHA
        and meta["vocab"] == VOCAB_SHA
        and meta["code"] == digest(sibling("counterjoin_issue.py"))
        and meta["selection"] == digest(sibling("counterjoin_pairs.py"))
        and meta["encoder"] == digest(sibling("inverse_writer_absent_bits.py"))
        and meta["channels"] == ["morgan2-2048", "morgan3-4096", "atompair-2048", "torsion-1024"]
        and meta["allow_promotion"] is False
        and meta["allow_evaluation"] is False,
        "changed counterjoin law",
    )
    raw = fit._read(ROOT / "support.npz", meta["support"], meta["support_bytes"])
    with np.load(BytesIO(raw), allow_pickle=False) as f:
        columns = {k: f[k] for k in ("owners", "index", "partner", "counter", "pairs")}
    for col in columns.values():
        col.flags.writeable = False
    require(
        sha(columns["owners"]) == fit.OWNERS_SHA and len(columns["pairs"]) == meta["count"]["links"],
        "unbound fit axis",
    )
    matrix = fit._read(ROOT / "bits.u8", meta["bits"], meta["count"]["negatives"] * WIDTH)
    result = Support(**columns, bits=np.frombuffer(matrix, dtype=np.uint8).reshape(-1, WIDTH))
    validate(result)
    return result
