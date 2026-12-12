"""Signed native v8 Forward evidence in the fixed Direct scan and offer axes."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from scripts.v34 import slate_inputs
from scripts.v34.slate_inputs import checked

ROOT = Path("data/tmp/common_forward_20261211")
PROJECTION = "7bf65f436df727abeb94423281bbb35d171189f98bbf9459db30088c61932617"
SLOTS = "1cf1dad892570a00198bd3e2438dae51bab089320c4846d6294d7433569f224c"
RAW = Path("data/tmp/v33_masked_20261211/inputs/test.parquet")
RAW_SHA = "5dc3249ff6d79ea3a84676e20cbc040b19e3ec06a0ed3c131ca6382b32d55d92"
CHECKPOINT = Path("runs/forward_v8/v8_heavy3cut_clean/ema_best.pt")
CKPT_SHA = "81ee7dda4f43fa6463ef3e4e8e7c22dd7bdeba3f9f83b7063e6808bc1b7da715"
CONFIG_SHA = "ce633a5d90433d3307957547da60bc1869b6fc1995de569bf24f8737bcd7c170"
SCORER_SHA = "330400cb232ed1aab1731e40309c615977102d510a57ca4e29a3c257406da197"
SCHEMA = "casmi.v35.common-forward.v1"
PEAKS = 256
OBS = ("peak_matched", "peak_explained", "peak_llr", "peak_ll", "peak_w_safe")
CAND = ("cand_ll_obs", "cand_unmatched_mass", "cand_smooth_log_m")
AGG = ("ll_fwd_sum", "ll_fwd_max", "ll_fwd_mh_mean", "ll_fwd_nonmh_mean")
FIELDS = ("obs", "off", "global", "slots", "cand")
CONTRACT = dict(
    schema=SCHEMA,
    projection=PROJECTION,
    slots=SLOTS,
    raw=RAW_SHA,
    checkpoint=CKPT_SHA,
    config=CONFIG_SHA,
    scorer=SCORER_SHA,
    max_peaks=PEAKS,
    obs_channels=list(OBS),
    slot_channels=list(AGG),
    cand_channels=list(CAND),
    global_channel="ll_fwd",
    allow_promotion=False,
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def ordered_starts(off, order):
    """Gather whole packed segments in the new order, leaving each segment unchanged."""
    length = np.diff(off)[order]
    out = np.r_[0, length.cumsum()]
    index = np.arange(out[-1]) + np.repeat(off[order] - out[:-1], length)
    return out, index


def source_order(sp, mapped):
    """Invert the query-major order of the native scorer, including its ragged arrays."""
    require(np.array_equal(np.sort(mapped), np.arange(len(sp.kept))), "not a scan permutation")
    require(sp.kept.all() and sp.feat is None, "unexpected native scan filtering")
    order = np.argsort(mapped)
    off, take = ordered_starts(sp.off, order)
    data = {k: a[order] for k, a in vars(sp).items() if k not in ("mz", "w", "feat", "off")}
    return type(sp)(**data, off=off, mz=sp.mz[take], w=sp.w[take], feat=None)


def check(d, sp):
    """Require a bijection between instance keys and observed slots on this projection."""
    n = len(d["rows"])
    m = len(d["owner"])
    shape = dict(obs=(int(d["off"][-1]), len(OBS)), off=(n + 1,), slots=(m, len(AGG)), cand=(m, len(CAND)))
    shape["global"] = (n,)
    for k, sizes in shape.items():
        dtype = {"off": np.int64, "slots": np.float64}.get(k, np.float32)
        require(d[k].shape == sizes and d[k].dtype == dtype, f"wrong {k} schema")
    require(
        d["off"][0] == 0 and np.array_equal(np.diff(d["off"]), np.diff(sp.off)[d["scan_ids"]]),
        "native peak axis drift",
    )
    require(np.isfinite(d["global"]).all() and np.isfinite(d["cand"]).all(), "nonfinite evidence")
    require(np.isfinite(d["slots"][:, :2]).all() and not np.isinf(d["slots"]).any(), "nonfinite slot")
    require(np.isfinite(d["obs"]).all(), "nonfinite per-peak evidence")


def align(d, mapped, total, stats, is_mh):
    """Invert graph sorting and scan grouping without aggregating or reweighting peaks."""
    pp = stats["per_peak"]
    sp = source_order(pp["packed_sp"], mapped)
    cand, sid = pp["inst_cand"], mapped[pp["inst_spec"]]
    pt = d["slot_off"][cand] + pp["inst_spos"]
    require((pt < d["slot_off"][cand + 1]).all(), "invalid scan ordinal")
    keys = d["slot_instance"][pt]
    require(
        np.array_equal(np.sort(keys), np.arange(len(d["rows"])))
        and np.array_equal(d["rows"][keys], d["mol_rows"][cand])
        and np.array_equal(d["scan_ids"][keys], sid)
        and np.array_equal(d["owner"][cand], d["scan_owner"][sid])
        and np.array_equal(pp["inst_q"], d["owner"][cand]),
        "native scan or candidate mismatch",
    )
    order = np.argsort(keys)
    off, take = ordered_starts(pp["inst_pk_off"], order)
    out = dict(off=off, obs=np.empty((off[-1], len(OBS)), np.float32))
    for i, field in enumerate(OBS):
        out["obs"][:, i] = pp[field][take]
    out["global"] = pp["inst_bilat"][order].astype(np.float32)
    out["cand"] = np.column_stack([pp[k] for k in CAND]).astype(np.float32, copy=False)
    out["slots"] = np.column_stack([total, *(stats[k] for k in AGG[1:])])
    check(d | out, sp)
    # Rebuild the four v31 aggregates in supplied slot order before float32 transport.
    ll = pp["inst_bilat"][order][d["slot_instance"]]
    mh = is_mh[d["scan_ids"][d["slot_instance"]]]
    start = d["slot_off"][:-1]
    expected = [np.add.reduceat(ll, start), np.maximum.reduceat(ll, start)]
    for mask in (mh, ~mh):
        count = np.add.reduceat(mask, start)
        sums = np.add.reduceat(np.where(mask, ll, 0.0), start)
        expected.append(np.divide(sums, count, out=np.full_like(sums, np.nan), where=count > 0))
    np.testing.assert_allclose(out["slots"], np.column_stack(expected), rtol=1e-13, atol=1e-12)
    return out, sp


def per_peak(d, sp):
    """Recreate the native reader mapping in Direct axis order."""
    ids = d["scan_ids"]
    inst = d["slot_instance"]
    first = d["slot_off"][:-1]
    cand = np.empty(len(inst), np.int64)
    cand[inst] = np.repeat(np.arange(len(first)), np.diff(d["slot_off"]))
    by_q = np.split(np.argsort(d["scan_owner"], kind="stable"), np.bincount(d["scan_owner"]).cumsum()[:-1])
    out = dict(
        inst_spec=ids,
        inst_cand=cand,
        inst_q=d["scan_owner"][ids],
        inst_spos=np.argsort(inst) - first[cand],
        inst_pk_off=d["off"],
        inst_bilat=d["global"],
        packed_sp=sp,
        q_valid_sids=by_q,
        _cand_to_insts={i: inst[a:b] for i, (a, b) in enumerate(zip(first, d["slot_off"][1:], strict=True))},
    )
    out.update({key: d["obs"][:, i] for i, key in enumerate(OBS)})
    out.update({key: d["cand"][:, i] for i, key in enumerate(CAND)})
    return out


def load(receipt_sha, root=ROOT):
    """Return the signed evidence plus the original projection and native p256 spectra."""
    from casmi.e2s.kpack import PackedSpectra

    meta = json.loads(checked(root / "receipt.json", receipt_sha).read_bytes())
    require(all(meta[k] == v for k, v in CONTRACT.items()), "wrong v8 contract")
    wanted = {f"{k}.npy" for k in FIELDS}
    wanted.update(f"spectra/{k}.npy" for k in PackedSpectra.__dataclass_fields__ if k != "feat")
    require(set(meta["files"]) == wanted and not (root / "spectra/feat.npy").exists(), "wrong v8 fields")
    for name, digest in meta["files"].items():
        checked(root / name, digest)
    d, _ = slate_inputs.load(PROJECTION)
    d.update({k: np.load(root / f"{k}.npy", mmap_mode="r", allow_pickle=False) for k in FIELDS})
    sp = PackedSpectra.load(root / "spectra")
    check(d, sp)
    return d, sp
