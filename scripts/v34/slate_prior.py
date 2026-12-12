"""Authenticated candidate-only features for the fixed development slate.

Direct scores are higher-is-better. The prior controls are flat (zero),
catalogue (catalogue curation only), log_pi (curation or generation route),
balanced (equal mass per available channel) and source (Direct intercepts
for writer-only and shared support). They condition on spectral selection.
The separate proposal, channel_term and Direct scores read spectra.
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np

from scripts.discovery.direct_issue import DIRECT, GLOBAL

ROOT = Path("data/tmp/v34_slate_prior_20261211")
SCHEMA = "casmi.v34.slate-prior.v1"
PROJECTION = "7bf65f436df727abeb94423281bbb35d171189f98bbf9459db30088c61932617"
SOURCES = ("search_only", "shared", "writer_only")
PACKETS = {
    "panel": "148b49a8be8248ad44dd0f183ee949acb6f7ccb2435cd9739fae46c52b44e646",
    "libraries": "e2289bc72ba5bbc701eac12d720c58b701ba83e12b362d13f056b94008a7f2fd",
}
PRIMARY = "13562279ace9e6666f2afa445b57a385feb6e2dc5a47bbf8593527153c3af322"
OBSERVATIONS = "bff0a7d0724de333a5fec112258e70df6c05ee443d8d8be71a2d4627e147c51d"
SEARCH = ("ll_E", "c1_term", "log_pi", "channel_term")
CONTROLS = ("source", "proposal", "direct", "direct_clear")
OWNERS, SLOTS = 845, 34615


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def array_sha(x):
    """Hash the canonical C-order bytes directly when the array is contiguous."""
    return sha(np.ascontiguousarray(x))


def balanced(start, generated, log_pi):
    """Normalize inside catalogue and generated groups, sharing mass equally across present groups."""
    n = np.diff(np.r_[start, len(log_pi)])
    index = np.repeat(2 * np.arange(len(start)), n) + generated
    z = np.full(2 * len(n), -np.inf)
    np.logaddexp.at(z, index, log_pi)
    groups = np.isfinite(z).reshape(-1, 2).sum(1)
    return log_pi - z[index] - np.repeat(np.log(groups), n)


def validate(data, n=OWNERS, m=SLOTS):
    """Fail closed on missing, extra, malformed or internally inconsistent observations."""
    expected = {
        "start": (np.int64, (n,)),
        "owner": (np.int64, (m,)),
        "formula_id": (np.int64, (m,)),
        "generated": (bool, (m,)),
        "channel": (np.uint8, (m,)),
        "is_search": (bool, (m,)),
        "origin": (np.float64, (m, len(GLOBAL))),
    }
    for name in (*SEARCH, "flat", "catalogue", "balanced", "fallback"):
        expected[name] = (np.float64, (m,))
    for suffix in ("", "_library"):
        expected["terms" + suffix] = (np.float64, (m, len(DIRECT)))
        for name in CONTROLS:
            expected[name + suffix] = (np.float64, (m,))
    require(data.keys() == expected.keys(), "unexpected prior fields")
    for name, (dtype, shape) in expected.items():
        x = data[name]
        require(x.dtype == dtype and x.shape == shape and np.isfinite(x).all(), f"invalid {name}")
    start, owner = data["start"], data["owner"]
    nslots = np.diff(np.r_[start, m])
    require(start[0] == 0 and (nslots > 0).all(), "invalid slate boundaries")
    require(np.array_equal(owner, np.repeat(np.arange(n), nslots)), "wrong slot ownership")
    require((data["formula_id"] >= 0).all(), "invalid formula mapping")

    channel, search, gen = data["channel"], data["is_search"], data["generated"]
    origin = data["origin"]
    require((channel < len(SOURCES)).all() and np.array_equal(search, channel != 2), "unknown channel")
    require(
        np.array_equal(origin[:, 2], channel == 2)
        and np.array_equal(origin[:, 4], channel == 1)
        and gen[~search].all(),
        "wrong proposal origin",
    )
    require(not data["flat"].any() and all(not data[k][~search].any() for k in SEARCH), "spurious evidence")
    require(np.array_equal(data["catalogue"], np.where(gen, 0, data["log_pi"])), "wrong catalogue prior")
    require(np.array_equal(data["balanced"], balanced(start, gen, data["log_pi"])), "wrong channel prior")
    empty_writer = ~np.logical_or.reduceat(channel != 0, start)[owner]
    require(not data["fallback"][~empty_writer].any(), "unexpected search fallback")
    primary = sum(data[k] for k in SEARCH)
    np.testing.assert_allclose(data["fallback"][empty_writer], primary[empty_writer], atol=1e-11, rtol=0)
    for suffix in ("", "_library"):
        terms = data["terms" + suffix]
        require(not terms[empty_writer].any(), "writer fallback double counted")
        require(np.array_equal(data["source" + suffix], terms[:, 2] + terms[:, 4]), "source term changed")
        require(np.array_equal(data["proposal" + suffix], terms[:, :6].sum(1)), "proposal terms changed")
        np.testing.assert_allclose(
            data["direct" + suffix], terms.sum(1) + data["fallback"], rtol=0, atol=1e-11
        )


def receipt(receipt_sha, root=ROOT):
    """Check the projection metadata even when the caller already has the arrays."""
    raw = (root / "receipt.json").read_bytes()
    require(sha(raw) == receipt_sha, "changed prior receipt")
    meta = json.loads(raw)
    require(
        meta["schema"] == SCHEMA
        and meta["projection"] == PROJECTION
        and meta["packets"] == PACKETS
        and meta["observations"] == OBSERVATIONS
        and meta["primary"] == PRIMARY
        and tuple(meta["features"]) == DIRECT
        and tuple(meta["channels"]) == SOURCES
        and meta["direction"] == "higher"
        and meta["allow_promotion"] is False,
        "wrong prior projection",
    )
    return meta


def load_with_receipt(receipt_sha, root=ROOT):
    """Return the same authenticated metadata used to verify the read-only arrays."""
    meta = receipt(receipt_sha, root)
    payload = (root / "prior.npz").read_bytes()
    require(sha(payload) == meta["predictions"], "changed prior observations")
    with np.load(io.BytesIO(payload), allow_pickle=False) as z:
        require(len(z.files) == len(set(z.files)), "duplicate prior fields")
        data = dict(z)
    validate(data)
    for key, v in data.items():
        require(array_sha(v) == meta["arrays"][key], f"changed prior axis {key}")
        v.setflags(write=False)
    return meta, data


def load(receipt_sha, root=ROOT):
    """Read only the pinned receipt and its closed prediction schema, in original Direct slot order."""
    return load_with_receipt(receipt_sha, root)[1]
