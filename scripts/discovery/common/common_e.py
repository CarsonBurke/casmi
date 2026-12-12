"""Candidate-symmetric likelihood over the entire retained Direct menu.

CommonEvidence uses the same trained comparative peak reader, Forward anchor
and once-only retrieval shift on all proposals. No source rank, library or
identity labels enter this module. Only the signed output reader needs paths.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

SCHEMA = "casmi.discovery.common-e.v1"
ROOT = Path("data/tmp/discovery_common_e_20261211")
PROJECTION = "7bf65f436df727abeb94423281bbb35d171189f98bbf9459db30088c61932617"
SLOTS = "1cf1dad892570a00198bd3e2438dae51bab089320c4846d6294d7433569f224c"
CHECKPOINT = "f5341c45cfc62bba3d617cccec9095666a5356d610412d877f099055900806f0"
OBSERVATIONS = "bff0a7d0724de333a5fec112258e70df6c05ee443d8d8be71a2d4627e147c51d"
CORRECTED = "22df6343ee06333a05d8b28c9968320e1425a15122e1b97399952f053cb2ba7f"
READER = "e1bb046989902dc28946d70e4e85dd0517fd8b2c35761e7ea999aff2dfbd0c0a"
OUTPUTS = ("ll_fwd", "log_L_E", "delta_ll_E")
PEAKS = ("peak_matched", "peak_explained", "peak_llr", "peak_ll")
AXES = ("peak_mz", "peak_feat", "peak_adduct", "peak_w_safe")
CANDIDATES = ("ll_fwd", "formula_id", "cand_phys_feat", "cand_valid")
ARMS = ("v8", "v10_48")
N = 34615


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(values):
    return hashlib.sha256(np.ascontiguousarray(values)).hexdigest()


def validate(scores, n):
    require(set(scores) == set(OUTPUTS), "unexpected likelihood fields")
    for name, x in scores.items():
        require(x.dtype == np.float64 and x.shape == (n,) and np.isfinite(x).all(), f"invalid {name}")
    reconstructed = scores["ll_fwd"].astype(np.float32) + scores["delta_ll_E"].astype(np.float32)
    require(np.array_equal(reconstructed, scores["log_L_E"]), "changed Forward anchor")


def load(receipt_sha, arm="v8", *, root=ROOT):
    """Authenticated float64 vectors in the published Direct slot order, higher is better."""
    require(arm in ARMS, "unknown likelihood arm")
    root = Path(root) / arm
    raw = (root / "receipt.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == receipt_sha, "changed likelihood receipt")
    meta = json.loads(raw)
    require(
        meta["schema"] == SCHEMA
        and meta["arm"] == arm
        and meta["slots"] == SLOTS
        and meta["projection"] == PROJECTION
        and meta["observations"] == OBSERVATIONS
        and meta["checkpoint"] == CHECKPOINT
        and (arm != "v10_48" or meta["forward"] == CORRECTED)
        and len(meta["forward"]) == 64
        and meta["allow_promotion"] is False,
        "wrong likelihood projection",
    )
    path = root / "scores.npz"
    require(sha(path) == meta["predictions"], "changed likelihood archive")
    with np.load(path, allow_pickle=False) as source:
        require(len(source.files) == len(OUTPUTS), "unexpected score count")
        scores = dict(source)
    validate(scores, N)
    require(meta["arrays"] == {k: digest(x) for k, x in scores.items()}, "changed likelihood axes")
    return scores


def pack(spectra, scans, *, index, off, obs, formula, retrieval, forward, absence, allow_empty=False):
    """Pack a complete query in canonical candidate order, without any channel tags.

    index[k, s] points into the acquisition × drawing arrays. Each five-column
    measurement is matched, posterior, llr, peak_ll, w_safe. The three
    absence features are scan sums in native order.
    """
    from casmi.forward.peak_comparative import pack_bag_per_peak

    k, s = index.shape
    require(k > 0 and s > 0 and scans.shape == (s,) and len(np.unique(scans)) == s, "bad scan axis")
    require(
        index.dtype == np.int64
        and index.min() >= 0
        and index.max() + 1 < len(off)
        and (scans >= 0).all()
        and (scans + 1 < len(spectra.off)).all()
        and np.unique(index).size == index.size,
        "bad observed index",
    )
    counts = spectra.off[scans + 1] - spectra.off[scans]
    require(
        np.all(counts >= 0)
        and np.all(off[index + 1] - off[index] == counts)
        and (counts.sum() or allow_empty),
        "missing measured peaks",
    )
    require(
        forward.shape == retrieval.shape == formula.shape == (k,)
        and formula.dtype.kind in "iu"
        and np.all(formula >= 0)
        and absence.shape == (k, 3)
        and all(np.isfinite(x).all() for x in (forward, retrieval, absence)),
        "missing candidate features",
    )
    # One gather per query. Every candidate sees exactly the same centroid ordinals.
    lengths = np.tile(counts, k)
    offsets = np.r_[0, lengths.cumsum()]
    selected = np.arange(offsets[-1]) + np.repeat(off[index.ravel()] - offsets[:-1], lengths)
    values = obs[selected]
    require(values.shape == (offsets[-1], 5) and np.isfinite(values).all(), "invalid measured evidence")
    weights = values[:, 4].reshape(k, -1)
    require(
        np.all(weights >= 0) and np.all(np.ptp(weights, axis=0) <= 1e-6 + 1e-5 * weights.min(axis=0)),
        "candidate-dependent measured weights",
    )
    pp = dict(
        packed_sp=spectra,
        q_valid_sids=[scans],
        inst_spec=np.tile(scans, k),
        inst_cand=np.repeat(np.arange(k), s),
        inst_pk_off=offsets,
        peak_w_safe=values[:, 4],
        **dict(zip(PEAKS, values[:, :4].T, strict=True)),
    )
    bag = pack_bag_per_peak(pp, 0, np.arange(k), formula, forward, max_peaks=256)
    if allow_empty and not len(selected):
        # Global all-ion Forward outputs remain present. Collation masks every peak.
        bag["cand_valid"][:] = True
    require(bag["cand_valid"].all(), "unsupported physical evidence")
    features = np.zeros((k, 16), np.float32)
    features[:, 8] = retrieval
    features[:, 13:] = absence
    bag["cand_phys_feat"] = features
    return bag


def batches(bags, max_groups=24, max_logits=32 << 20):
    """Sort by measured length and bound attention's padded comparison count."""
    lengths = np.array([len(b["peak_mz"]) for b in bags])
    batch = []
    k = 0
    for idx in np.argsort(lengths, kind="stable").tolist():
        p = max(1, lengths[idx])
        next_k = max(k, len(bags[idx]["ll_fwd"]))
        cost = (len(batch) + 1) * 4 * next_k * p * max(p, next_k)
        if batch and (len(batch) >= max_groups or cost > max_logits):
            yield batch
            batch, k = [], 0
        batch.append(idx)
        k = max(k, len(bags[idx]["ll_fwd"]))
    if batch:
        yield batch


class CommonEvidence:
    """One released v32 E network. Score whole queries together or individually."""

    def __init__(self, checkpoint, device="cpu"):
        import torch

        from casmi.forward import peak_comparative as pc
        from scripts.discovery import live_evidence

        require(sha(pc.__file__) == READER, "unexpected v32 peak reader")
        require(sha(checkpoint) == CHECKPOINT == live_evidence.CHECKPOINT, "wrong E checkpoint")
        blob = torch.load(checkpoint, weights_only=True, map_location="cpu")
        cfg, meta = dict(blob["cfg"]), blob["metadata"]
        require(
            tuple(meta["drop_phys_cols"]) == tuple(range(8))
            and meta["drop_ref_peak_feat"] is True
            and cfg.pop("s_ret_recenter_to") == meta["s_ret_recenter_to"] == live_evidence.LOCATION == 4.76
            and cfg["max_peaks"] == 256
            and cfg["cand_phys_dim"] == 16
            and not cfg["learn_fwd_scale"]
            and not cfg["center_s_ret"]
            and not cfg["use_frag_branch"]
            and not cfg["use_motif_branch"],
            "incompatible calibrated reader",
        )
        self.device = torch.device(device)
        self.model = pc.PeakComparativeResidual(pc.PeakComparativeConfig(**cfg))
        (state,) = blob["state_dicts"]
        self.model.load_state_dict(state, strict=True)
        self.model.eval().requires_grad_(False).to(self.device)

    def score(self, bags):
        """Return arrays in input order. Padding never creates extra rivals or observed peaks."""
        from contextlib import nullcontext

        import torch

        from casmi.forward.peak_comparative import collate_bag_batch
        from scripts.discovery.live_evidence import GroupedCPUAttention, _calibrated

        require(len(bags) > 0, "empty likelihood request")
        for bag in bags:
            require(
                set(bag) == set(PEAKS + AXES + CANDIDATES)
                and len(bag["peak_mz"]) <= 256
                and bag["cand_valid"].all()
                and not bag["cand_phys_feat"][:, :8].any()
                and not bag["cand_phys_feat"][:, 9:13].any()
                and all(np.isfinite(v).all() for v in bag.values()),
                "invalid common inputs",
            )
        out = []
        order = []
        local = GroupedCPUAttention() if self.device.type == "cpu" else nullcontext()
        with torch.inference_mode(), local:
            for ids in batches(bags):
                batch = collate_bag_batch(
                    [_calibrated(bags[i]) for i in ids],
                    device=self.device,
                    cand_phys_dim=16,
                    max_peaks=256,
                    pin_memory=self.device.type == "cuda",
                )
                batch.pop("target")
                ll, delta = self.model.forward_log_likelihood(**batch)
                out.append(torch.stack((batch["ll_fwd"], ll, delta), -1))
                order.append(ids)
        result = [None] * len(bags)
        # Copy in a single transfer, not one synchronization per acquisition.
        flat = torch.cat([x.flatten(0, 1) for x in out]).cpu().numpy().astype(np.float64)
        start = 0
        for ids, part in zip(order, out, strict=True):
            for i in ids:
                result[i] = flat[start : start + len(bags[i]["ll_fwd"])]
                start += part.shape[1]
        scores = dict(zip(OUTPUTS, np.concatenate(result).T, strict=True))
        validate(scores, sum(len(b["ll_fwd"]) for b in bags))
        return scores
