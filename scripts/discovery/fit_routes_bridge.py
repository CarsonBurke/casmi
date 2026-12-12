"""Authenticated FIT-only physical inputs on the raw products menu.

load(pin) returns the ordinary Conditional. Its .source carries public
logits, native logits and 96 declared measurement tuples. .owner and
.position map virtual rows and slots back to the original FIT menu.
reused(pin, bridge) and novel(pin, bridge) are K2 build aids. Neither is
a feature available to any reader.
"""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from casmi.compile_cache import grant
from scripts.discovery import observed_bridge as bridge
from scripts.discovery import observed_bridge_channel as channel
from scripts.discovery import refit_model_data as data
from scripts.discovery import rel_ions
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_fit_routes_bridge_20261212")
ISSUE = ROOT / "issue"
N = 70902
K = 128


def layout(n, c, v, e, a, b):
    # section, dtype, shape, keyed by actual basename for opaque staging.
    return dict(
        sid=("axis", "<i4", (n,)),
        physical=("axis", "<i4", (N, K)),
        unique=("sites", "u1", (n, 48, 8)),
        whole=("bridge", "u1", (n, 24)),
        cut_off=("bridge", "<i4", (n + 1,)),
        cuts=("bridge", "u1", (c, 24)),
        mask=("bridge", "<u8", (c, 2)),
        owner=("virtual", "<i4", (v,)),
        position=("virtual", "<i4", (v, K)),
        index=("virtual", "<i4", (v, K)),
        channel=("virtual", "u1", (v, 96)),
        heavy=("virtual", "u1", (v, 96)),
        code=("virtual", "u1", (v, 96)),
        hit_off=("bridge", "<i4", (v * K + 1,)),
        hits=("bridge", "u1", (e, 8)),
        isotope=("bridge", "u1", (e,)),
        reuse=("join", "<i4", (v, K)),
        novel=("new", "<i4", (a,)),
        ring_off=("new", "<i4", (a + 1,)),
        ring=("new", "u1", (b, 24)),
        group=("new", "u1", (b,)),
        exposure=("new", "<i4", (a, 2)),
    )


def _manifest(pin):
    from scripts.discovery import fit_routes_bridge_issue as producer

    receipt = ISSUE / "receipt.json"
    require(
        len(pin) == 64
        and ISSUE.resolve() == ISSUE.absolute()
        and not receipt.is_symlink()
        and receipt.stat().st_nlink == 1
        and not receipt.stat().st_mode & 0o222
        and receipt.stat().st_size <= 65536,
        "wrong FIT K1 receipt",
    )
    raw = receipt.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == pin, "wrong FIT K1 receipt digest")
    doc = json.loads(raw)
    require(doc["binding"] == producer.binding(doc["binding"]["menu"]), "different virtual projection")
    spec = layout(**doc["size"])
    require(
        set(spec) == set(doc["files"]) and {p.name for p in ISSUE.iterdir()} == set(spec) | {"receipt.json"},
        "unexpected FIT K1 columns",
    )
    return doc, spec


def _read(doc, spec, sections, stage=None, workers=None):
    from scripts.discovery import path_archive

    cols = [
        path_archive.Column(section, ISSUE / name, doc["files"][name], dtype, shape)
        for name, (section, dtype, shape) in spec.items()
        if section in sections
    ]
    cols.sort(key=lambda c: -c.size)
    pending = {}
    arrays = {}
    with ThreadPoolExecutor(max_workers=min(4 if workers is None else workers, grant())) as pool:
        handles = [(c, pool.submit(c.read, stage)) for c in cols]
        for c, h in handles:
            value, staged, identity = h.result()
            require(path_archive._identity(c.path.lstat()) == identity, "changed signed physical column")
            arrays[c.path.name] = value
            if staged is not None:
                pending[c.key] = staged
    return arrays, pending


def _coverage(raw, v, owner, position, index):
    """Check virtual owner and candidate identity with a bounded live block."""
    require(
        owner.shape == (v,)
        and len(owner) > 0
        and owner[0] == 0
        and owner[-1] == len(raw.index) - 1
        and np.count_nonzero(index) == np.count_nonzero(raw.index)
        and np.all(np.isin(np.diff(owner), [0, 1])),
        "crossed virtual owner rows",
    )
    count = np.zeros(raw.index.size, np.uint8)
    for start in range(0, len(owner), 2048):
        rows = slice(start, start + 2048)
        p = position[rows]
        live = p >= 0
        address = p[live]
        require(
            np.all(p >= -1)
            and np.all(address < raw.index.size)
            and np.array_equal(address // K, np.broadcast_to(owner[rows, None], p.shape)[live])
            and np.array_equal(index[rows] > 0, live)
            and np.array_equal(raw.index.ravel()[address], index[rows][live]),
            "virtual row not reversible",
        )
        np.add.at(count, address, 1)
    require(np.array_equal(count.reshape(raw.index.shape), raw.index > 0), "not a complete virtual partition")


def load(pin, *, stage=None, stats=None, staged=None, workers=None, menu_out=None):
    """Return a validated virtual view. No optional scratch escapes before checks."""
    from scripts.discovery import fit_routes_menu

    t = perf_counter()
    doc, spec = _manifest(pin)
    menu = fit_routes_menu.load(doc["binding"]["menu"])
    ions = rel_ions.load_fit()
    info = doc["size"]
    q = perf_counter()
    arrays, pending = _read(doc, spec, {"axis", "sites", "bridge", "virtual"}, stage=stage, workers=workers)
    done = perf_counter()
    raw = bridge.Inputs(
        arrays["sid"],
        arrays["unique"],
        ions.values,
        arrays["whole"],
        arrays["cut_off"],
        arrays["cuts"],
        arrays["mask"],
        arrays["physical"],
        None,
        None,
        role="fit",
        menu=menu.sha256,
        sha256=pin,
        policy="products",
        owners=menu.owners,
        groups=menu.groups,
        native=menu.native,
        scores=menu.scores,
    )
    require(
        menu.role == "fit"
        and menu.sha256 == doc["binding"]["menu"]
        and ions.sha256 == doc["binding"]["ions"]
        and np.array_equal(menu.owners, ions.owners)
        and raw.sid[0] == -1
        and np.all(raw.sid[1:] > raw.sid[:-1])
        and raw.index.min() >= 0
        and raw.index.max() < len(raw.sid)
        and np.array_equal(raw.sid[raw.index], menu.sid)
        and np.array_equal(menu.valid, raw.index > 0)
        and not raw.whole[0].any()
        and not raw.sites[0].any()
        and raw.cut_off[0] == raw.cut_off[1] == 0
        and raw.cut_off[-1] == len(raw.cuts)
        and (np.diff(raw.cut_off) >= 0).all(),
        "inconsistent physical K1 axes",
    )
    owner = arrays["owner"]
    position = arrays["position"]
    index = arrays["index"]
    _coverage(raw, info["v"], owner, position, index)
    values = raw.values[owner]
    values[:, :, 6] = arrays["code"]
    require(data.sha(values) == doc["values"], "changed carrier or measurement")
    values.flags.writeable = False
    result = channel.Conditional(
        raw,
        owner,
        position,
        index,
        values,
        arrays["channel"],
        arrays["heavy"],
        arrays["isotope"],
        arrays["hit_off"],
        arrays["hits"],
    )
    counts = np.diff(result.hit_off)
    require(
        result.hit_off[0] == 0
        and result.hit_off[-1] == len(result.hits)
        and (counts >= 0).all()
        and not counts[index.ravel() == 0].any(),
        "invalid FIT K1 exposure",
    )
    if staged is not None:
        staged.update(pending)
    if stats is not None:
        stats.update(
            menu_s=q - t,
            columns_s=done - q,
            total_s=perf_counter() - t,
            bytes=sum(x.nbytes for x in arrays.values()),
            staged=len(pending),
        )
    if menu_out is not None:
        menu_out["menu"] = menu
    return result


def _aux(pin, virtual, section):
    doc, spec = _manifest(pin)
    require(
        virtual.role == "fit"
        and virtual.sha256 == pin
        and virtual.menu == doc["binding"]["menu"]
        and data.sha(virtual.sid) == doc["sid"]
        and data.sha(virtual.index) == doc["index"],
        "different FIT physical view",
    )
    return _read(doc, spec, {section})[0]


def reused(pin, bridge):
    """Virtual-slot → certified original FIT physical flat slot or -1."""
    return _aux(pin, bridge, "join")["reuse"]


def novel(pin, bridge):
    """No padding. Original FIT catalogue entries are deliberately absent."""
    x = _aux(pin, bridge, "new")
    return SimpleNamespace(sid=x.pop("novel"), **x)
