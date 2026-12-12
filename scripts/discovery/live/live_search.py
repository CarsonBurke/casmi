"""Capture the original v32 finalizer's production inputs for live Direct.

The public v32 result has already log-summed stereoisomers and truncated the
ordered posterior. Its scalar diagnostics omit the E and pre-merge logits.
Keep the unmodified producer's feature construction, replace its last call
locally, and stop before SMILES rewriting, padding and top-k normalization.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import FunctionType

import numpy as np

from scripts.discovery.direct_issue import _key
from scripts.discovery.live_inverse import SearchHit, _fp, _string

PIPELINE = "205469c9fce4626aa53f22286db32b4b79a0e573a007f611ec28ea017f983896"
FACTORISED = "4862c1b7fcdd2f50536a3537ebb0ad32ce3ecce727088029107784d8b592257b"
_QUERY_COLUMNS = {"query_neutral_mass", "query_adduct", "query_adducts"}
_POPCOUNT = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _vector(value, n, name):
    a = np.asarray(value)
    _require(a.shape == (n,) and a.dtype.kind == "f" and np.isfinite(a).all(), f"invalid {name}")
    return a


def _declared(c):
    # Producer-generated C3 rows can lack hypothesis tags. Catalogue rows
    # always pass tag_declared_candidate or carry an explicit alternate flag.
    alt = c.get("is_alt_precursor_hyp", 0 if c.get("is_c3") == 1 else None)
    _require(isinstance(alt, (int, np.integer)) and alt in (0, 1), "missing precursor hypothesis")
    kind = c.get("precursor_hyp_type", "declared")
    _require((kind == "declared") == (alt == 0), "inconsistent precursor hypothesis")
    return alt == 0


def _subset(raw, idx, n):
    out = {}
    for key, value in raw.items():
        if key in _QUERY_COLUMNS:
            out[key] = value
        else:
            a = np.asarray(value)
            _require(a.shape == (n,), f"unknown v32 prior axis {key}")
            out[key] = a[idx]
    return out


class _Complete(Exception):
    """Local early return at the last boundary before lossy formatting."""


def _bind(f, **deps):
    # Historical functions bind these dependencies as module globals.
    # A private namespace per invocation never patches a concurrent query.
    local = FunctionType(f.__code__, dict(f.__globals__, **deps), f.__name__, f.__defaults__, f.__closure__)
    local.__kwdefaults__ = f.__kwdefaults__
    return local


def _validate_peaks(packed, n):
    # The old E feature loader silently replaces NaN and infinity with zeros.
    mz = np.asarray(packed.get("peak_mz"))
    p = mz.size
    _require(p > 0, "no observed peaks")
    _vector(mz, p, "peak_mz")
    _vector(packed.get("peak_w_safe"), p, "peak_w_safe")
    adduct = np.asarray(packed.get("peak_adduct"))
    _require(adduct.shape == (p,) and adduct.dtype.kind in "iu", "invalid peak_adduct")
    for key in ("peak_feat", "peak_ll", "peak_explained", "peak_llr", "peak_matched"):
        a = np.asarray(packed.get(key))
        shape = (p, 10) if key == "peak_feat" else (n, p)
        _require(a.shape == shape and a.dtype.kind == "f" and np.isfinite(a).all(), f"invalid {key}")


class _Capture:
    def __init__(self, columns, fps, attach, factorised):
        self.names = tuple(_string(c["smiles"]) for c in columns)
        self.raw_keys = tuple(_string(c["metric_key"]) for c in columns)
        # The archived prior orders raw metric keys ascending before its
        # stable top-three reduction of tied catalogue E values.
        positions = np.flatnonzero([_declared(c) for c in columns])
        self.idx = positions[np.argsort(np.asarray(self.raw_keys)[positions])]
        _require(len(set(self.raw_keys)) == len(columns), "ambiguous v32 row keys")
        _require(all(s in fps for s in self.names), "missing drawing fingerprint")
        self.fp = np.stack([_fp(fps[s]) for s in self.names])
        self.attach = attach
        self.factorised = factorised
        self.evidence = None

    def channels(self, packed, **kwargs):
        n = len(self.names)
        _require(tuple(kwargs["cand_smiles"]) == self.names, "changed evidence drawing order")
        self.ppm = _vector(kwargs["log_p_ppm"], n, "log_p_ppm")
        self.iso = _vector(kwargs["log_p_iso"], n, "log_p_iso")
        # Reuse lookup bytes for the E network and returned SearchHit objects.
        pop = _POPCOUNT[self.fp].sum(axis=1, dtype=np.int16)
        self.evidence = self.attach(packed, **kwargs, cand_fp_u8=self.fp, cand_fp_pop=pop)
        return self.evidence

    def score(self, raw, *, metric_keys, smiles, params, evidence_ensemble, evidence_bag, amp_dtype):
        _require(
            self.evidence is not None
            and self.evidence is evidence_bag
            and evidence_ensemble is not None
            and params.is_v32
            and tuple(smiles) == self.names
            and len(metric_keys) == len(smiles),
            "missing or changed v32 evidence",
        )
        n = len(smiles)
        # In the archived drop-alt head, E was an independently scored full
        # slate. Excluding alternates only after the prior changes every
        # normalized logit and can even change primary ordering.
        likelihood, _ = evidence_ensemble.score_bag(evidence_bag, amp_dtype=amp_dtype)
        ll_e = _vector(likelihood, n, "log_L_E")
        idx = self.idx
        if not len(idx):
            raise _Complete(())
        keys = [_key(metric_keys[i]) for i in idx]
        _, _, diag = self.factorised(
            _subset(raw, idx, n),
            metric_keys=keys,
            smiles=[smiles[i] for i in idx],
            params=params,
            log_L_E=ll_e[idx],
        )
        _require(diag["used_evidence_net"] and np.array_equal(diag["log_L_E"], ll_e[idx]), "E fallback")
        logits = _vector(diag["row_scores"], len(idx), "row_scores")
        hits = tuple(
            SearchHit(
                key,
                self.raw_keys[i],
                self.names[i],
                self.fp[i].tobytes(),
                float(score),
                float(self.ppm[i]),
                float(self.iso[i]),
                float(ll_e[i]),
                0,
            )
            for key, i, score in zip(keys, idx, logits, strict=True)
        )
        raise _Complete(hits)


class V32Search:
    """Callback for LiveInverse.query using the original pre-finalization state.

    prepare(bag, scorer, encoding) returns the exact kwargs normally passed
    to _finalize_v32_query and a packed fingerprint mapping keyed by SMILES.
    No conversion to a second candidate schema, SQL join or owner lookup.
    The retained v32 producer modules must be staged alongside this adapter.
    """

    def __init__(self, prepare):
        from casmi.v32.pipeline import _finalize_v32_query

        self.prepare = prepare
        self.finalize = _finalize_v32_query
        env = self.finalize.__globals__
        self.attach = env["attach_v31_evidence_channels"]
        self.factorised = env["score_v31_factorised_slate"]
        for fn, pin in ((self.finalize, PIPELINE), (self.attach, FACTORISED), (self.factorised, FACTORISED)):
            source = Path(fn.__code__.co_filename)
            _require(hashlib.sha256(source.read_bytes()).hexdigest() == pin, "different v32 producer")

    @classmethod
    def from_serving(cls, fps, *, key_of, **assets):
        """Run native stage 1, Forward and stage 2 for exactly one fresh query.

        Supply the run_v32_serving assets and options, LiveFingerprints or
        a packed fingerprint mapping, and the serving key resolver. The caller
        retains control over ppm calibration and proposal settings. No CSV,
        fallback, training identities or separate acquisition encoder.
        """
        from casmi.v32.pipeline import run_v32_serving

        for name in ("forward_model", "evidence_ensemble", "retriever", "curated", "v32_params"):
            _require(assets.get(name) is not None, f"missing v32 serving asset {name}")
        reserved = {"bags", "output_csv", "strict_no_failsafe", "spec2fp_scorer", "forward_scores_fn"}
        _require(not reserved.intersection(assets), "cannot override v32 acquisition or evidence")

        def prepare(bag, scorer, encoding):
            class Encoded:
                def encode_clean_bags(self, batch):
                    _require(len(batch) == 1 and batch[0] is bag, "unexpected v32 query batch")
                    return [encoding]

                def __getattr__(self, name):
                    return getattr(scorer, name)

            def stop(query, **packet):
                _require(query is bag and packet["mk_fn"] is key_of, "different v32 query or resolver")
                resolve = getattr(fps, "for_candidates", None)
                bound = (
                    fps
                    if resolve is None
                    else resolve(packet["assembled"]["cands"], retriever=assets["retriever"])
                )
                raise _Complete((packet, bound))

            run = _bind(run_v32_serving, _finalize_v32_query=stop, cached_metric_key_fn=lambda: key_of)
            try:
                run(bags=(bag,), spec2fp_scorer=Encoded(), output_csv=None, strict_no_failsafe=True, **assets)
            except _Complete as event:
                return event.args[0]
            raise ValueError("v32 preparation did not reach finalization")

        return cls(prepare)

    def __call__(self, bag, scorer, encoding):
        kwargs, fps = self.prepare(bag, scorer, encoding)
        assembled = kwargs["assembled"]
        _require(
            encoding is not None and assembled.get("spec2fp_enc") is encoding, "different query encoding"
        )
        candidates = assembled["cands"]
        if not candidates:
            return ()
        packed = kwargs.get("packed_per_peak")
        model = kwargs.get("evidence_ensemble")
        _require(
            packed is not None and model is not None and model.cfg.cand_phys_dim == 16,
            "missing v32 E network or per-peak evidence",
        )
        n = len(candidates)
        _validate_peaks(packed, n)
        valid = np.asarray(packed.get("cand_valid"))
        _require(valid.dtype == bool and valid.shape == (n,) and valid.all(), "incomplete candidate mask")
        ll = _vector(kwargs["ll_fwd"], n, "ll_fwd")
        _require(
            np.array_equal(ll.astype(np.float32), _vector(packed.get("ll_fwd"), n, "packed ll_fwd")),
            "different Forward row order",
        )
        for field in ("fwd_ll_obs", "fwd_unmatched_mass", "fwd_smooth_log_m"):
            _vector(packed.get(field), n, field)
        capture = _Capture(candidates, fps, self.attach, self.factorised)
        canonical = kwargs["mk_fn"]
        # Native finalization silently falls back to the raw key. Direct
        # requires a verified canonical key even if the raw key looks valid.
        kwargs = dict(kwargs, mk_fn=lambda smiles: _key(canonical(smiles)))
        local = _bind(
            self.finalize,
            attach_v31_evidence_channels=capture.channels,
            score_v31_factorised_slate=capture.score,
        )
        try:
            local(bag, **kwargs)
        except _Complete as event:
            return event.args[0]
        raise ValueError("v32 finalizer did not issue primary evidence")
