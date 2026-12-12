"""Fresh joint measurements. Only the shared raw producer may seal a candidate array.

The first three C1 observations are direct visible-library comparisons. Neither
the separately fitted mirror calibration, library popularity nor the unverified
IsoRefine origin is admitted by this version. No C1 channel enters physics.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np

PROFILE = "fresh-v1"
# 36167 quarantined fold-1 aliases. 36198/36211 issued the paired global masks.
TRAIN_SCORER = "2452db5be85373324a692ae71cc788ea10ec91e28557dea600ccdc72896af95f"
SERVE_SCORER = "a602b816e79ea2bdfee2b03e4d7af2331ad67fdd062c1b425e644ab7b4eede6c"
REFERENCE = "63c3858e74e3d31f1113f78da06537cc88247782e4504d54e232a1697492154a"
TRAIN_INPUTS = {
    # Original signed roster, including coverage-v1 and declared-only variants.
    "d5dc0b00caba327c6b0b5c6feb4a3e30c389fc8cba7862ee6fc73050f7b2f091",
    "c9dcfc6a8bed66f73559a1878bbe63c24b9a8c5dbb885099b097e6a64a5f80da",
    "ffdfbe512b8ae284c6b2d5a5782ba2b6f027c08d987d6f1c47099fe0613aaca5",
}
MASKED_INPUTS = "453ac1de6a3daef5ca0c82b27c162b2f7b9bd737b10e5f4960fb9b01e16e666e"
GLOBAL_FIELDS = ("test_sha256", "exclusions_sha256", "catalogue_exclusions_sha256")
GUARD = "61a05afa6246aae0b265a18095d6ccc13542f6f74a5ffba76ddc4433ea446582"


def _require(ok, why):
    if not ok:
        raise ValueError(f"{PROFILE}: {why}")


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def file_sha(path: Path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_assets(spec, library, *, training):
    _require(spec and spec.is_file() and library and library.is_dir(), "missing measurement assets")
    expected = TRAIN_SCORER if training else SERVE_SCORER
    _require(file_sha(spec) == expected, "wrong Spec2FP checkpoint")
    hashes = {p.name: file_sha(p) for p in sorted(library.iterdir()) if p.is_file()}
    _require(digest(hashes) == REFERENCE, "wrong reference library")


def binding(provenance, *, training, disable_alt_hyps, scan_selection, precursor_physics=None):
    """Bind to the exact global inputs, or to label-free copy removal on raw inference."""
    _require(
        type(disable_alt_hyps) is bool and scan_selection in (None, "coverage-v1"),
        "unknown acquisition recipe",
    )
    from casmi.v33.precursor_policy import check_physics

    check_physics(precursor_physics, disabled=disable_alt_hyps)
    if training or "catalogue_exclusions_sha256" in provenance:
        fields = GLOBAL_FIELDS + (("checkpoint_sha256",) if training else ())
        inputs = digest({k: provenance.get(k) for k in fields})
        _require(inputs in TRAIN_INPUTS if training else inputs == MASKED_INPUTS, "unsigned global inputs")
    else:
        inputs = "query-copy-mask"
    return dict(
        profile=PROFILE,
        inputs=inputs,
        spec2fp=TRAIN_SCORER if training else SERVE_SCORER,
        reference=REFERENCE,
        disable_alt_hyps=disable_alt_hyps,
        **({"precursor_physics": precursor_physics} if precursor_physics else {}),
        scan_selection=scan_selection,
    )


def verify_export(receipt):
    prov = receipt["provenance"]
    policy = prov["policy"]
    expected = binding(
        prov,
        training=True,
        disable_alt_hyps=policy["disable_alt_hyps"],
        precursor_physics=policy.get("precursor_physics"),
        scan_selection=policy.get("scan_selection"),
    )
    _require(
        receipt.get("observations") == expected
        and receipt.get("precursor_physics") == expected.get("precursor_physics")
        and receipt.get("training_cache")
        and receipt["assembly_only"]
        and policy["pin_ppm_cal"]
        and policy["strict_no_failsafe"]
        and not policy["no_ema"]
        and policy["max_queries"] is None
        and "writer_offers_sha256" not in prov,
        "unverified observation export",
    )
    return expected


def verify_fit(binding, *, selection):
    _require(
        isinstance(binding, dict)
        and binding.get("profile") == PROFILE
        and binding.get("inputs") in TRAIN_INPUTS
        and binding.get("spec2fp") == TRAIN_SCORER
        and binding.get("reference") == REFERENCE
        and "scan_selection" in binding
        and binding["scan_selection"] == selection
        and selection in (None, "coverage-v1")
        and type(binding.get("disable_alt_hyps")) is bool,
        "unverified training observations",
    )
    from casmi.v33.precursor_policy import check_physics

    check_physics(binding.get("precursor_physics"), disabled=binding["disable_alt_hyps"])


def checkpoint(ck):
    """Require independently marked fit support and the weights' own mode bit."""
    policy = ck["joint_cfg"].get("observations")
    evidence = ck.get("observations")
    if policy is None:
        _require(evidence is None, "lost checkpoint policy")
        return None
    _require(policy == PROFILE, "missing training proof")
    verify_training_proof(evidence)
    _require(evidence["reach_manifest"] == ck.get("reach_manifest_sha256"), "changed fit lineage")
    return evidence


def verify_training_proof(evidence):
    """Verify the proof saved in the checkpoint and copied into raw replay reports."""
    _require(isinstance(evidence, dict), "missing training proof")
    b = evidence.get("binding")
    verify_fit(b, selection=b.get("scan_selection") if isinstance(b, dict) else None)
    _require(
        evidence.get("guard") == GUARD
        and isinstance(evidence.get("reach_manifest"), str)
        and re.fullmatch("[0-9a-f]{64}", evidence["reach_manifest"]),
        "changed fit lineage",
    )
    verify_support(evidence["nonzero"], b["disable_alt_hyps"])


def verify_recipe(proof, trained):
    _require(
        proof.get("precursor_physics") == trained["binding"].get("precursor_physics")
        and all(
            proof[k] == trained["binding"][k]
            for k in ("profile", "reference", "disable_alt_hyps", "scan_selection")
        ),
        "serving recipe differs from training",
    )


def runtime(args, checkpoint_meta, capture):
    """Opt in at assembly. During scoring only trained weights select this path."""
    training = bool(args.fresh_observations)
    trained = checkpoint_meta.get("observations")
    if not training and trained is None:
        return None
    _require(
        args.pin_ppm_cal
        and not args.no_ema
        and args.spec2fp_ckpt
        and args.reflib_v2
        and not args.analog_store
        and checkpoint_meta.get("used_ema") is True
        and checkpoint_meta["max_scans_per_bag"] == 4,
        "incomplete pinned scoring policy",
    )
    if training:
        _require(
            trained is None
            and capture is not None
            and capture.masked
            and capture.training_cache
            and checkpoint_meta.get("step") == 0
            and args.strict_no_failsafe
            and args.max_queries is None,
            "opt in only on a complete step-zero training export",
        )
    else:
        _require(
            args.training_export_cache is None and (checkpoint_meta.get("step") or 0) > 0,
            "require trained weights and isolated scoring",
        )
    proof = binding(
        capture.provenance if capture is not None else {},
        training=training,
        disable_alt_hyps=args.disable_alt_hyps,
        precursor_physics=getattr(args, "precursor_physics", None),
        scan_selection=args.scan_selection,
    )
    if trained:
        verify_recipe(proof, trained)
    check_assets(args.spec2fp_ckpt, args.reflib_v2, training=training)
    return proof


def complete_retrieval(cands, scorer, encoding, fps, probability):
    """C1 injected keys can lack a retrieval logit. A zero sentinel reveals origin."""
    _require(
        scorer is not None
        and encoding is not None
        and probability is not None
        and fps is not None
        and probability.shape == (2048,)
        and np.isfinite(probability).all()
        and fps.shape == (len(cands), 256)
        and fps.dtype == np.uint8
        and fps.any(axis=1).all(),
        "missing fingerprint or posterior",
    )
    missing = [i for i, c in enumerate(cands) if c.get("s_ret") is None]
    if missing:
        values = scorer.score_fp_u8(encoding, fps[missing])
        for i, value in zip(missing, values, strict=True):
            cands[i]["s_ret"] = float(value)
    for c in cands:
        _require(np.isfinite(float(c["s_ret"])), "invalid retrieval logit")
        if not c.get("is_c3"):
            _require(
                all(
                    k in c and np.isfinite(float(c[k])) for k in ("c1_sim_max", "c1_frag_max", "c1_n_matched")
                ),
                "missing reference comparisons",
            )
    return len(missing)


def _fingerprint(bag):
    h = hashlib.sha256()
    for arr in (bag.cand_mc_rows, bag.formula_ids, bag.is_gen, bag.cand_phys_extra, bag.ctx_feat):
        _require(isinstance(arr, np.ndarray) and not arr.dtype.hasobject, "unbound observation rows")
        h.update(str((arr.shape, arr.dtype.str)).encode())
        h.update(np.ascontiguousarray(arr).view(np.uint8))
    return h.hexdigest()


def seal(bag, proof):
    """Seal before any training labels are attached. Spectra and labels bind separately."""
    from casmi.v33.joint_forward_pairformer import ObservedBagSpec

    _require(
        bag.target == -1 and bag.fold_id == -1 and proof["profile"] == PROFILE, "expected anonymous raw bag"
    )
    if proof.get("inputs") in TRAIN_INPUTS:
        verify_fit(proof, selection=proof.get("scan_selection"))
    else:
        _require(
            proof.get("inputs") in ("query-copy-mask", MASKED_INPUTS)
            and proof.get("spec2fp") == SERVE_SCORER
            and proof.get("reference") == REFERENCE
            and type(proof.get("disable_alt_hyps")) is bool
            and "scan_selection" in proof
            and proof["scan_selection"] in (None, "coverage-v1"),
            "unknown producer",
        )
    n = len(bag.cand_mc_rows)
    extra, ctx, gen = bag.cand_phys_extra, bag.ctx_feat, bag.is_gen
    _require(
        n
        and extra.shape == (n, 12)
        and ctx.shape == (n, 24)
        and gen.shape == (n,)
        and gen.dtype == bool
        and extra.dtype == ctx.dtype == np.float32
        and np.isfinite(extra).all()
        and np.isfinite(ctx).all()
        and (extra[:, 2] < 0).all()
        and (extra[:, 3:8] >= 0).all()
        and (extra[:, 3:8] <= 1.00001).all()
        and np.array_equal(ctx[:, 0], gen)
        and not ctx[gen, 1:18].any()
        and (ctx[:, 12:15] >= 0).all()
        and (ctx[:, 12:14] <= 1).all()
        and np.array_equal(extra[:, 10:12], ctx[:, 12:14])
        and (ctx[:, 23] <= 0).all()
        and not (proof["disable_alt_hyps"] and ctx[:, 23].any()),
        "unsupported or misaligned candidate observations",
    )
    return ObservedBagSpec(**vars(bag), producer=digest(proof), observation_sha256=_fingerprint(bag))


def validate(bag, producer=None):
    _require(
        getattr(bag, "producer", None)
        and (producer is None or bag.producer == producer)
        and bag.observation_sha256 == _fingerprint(bag),
        "unsealed or changed measurements",
    )


def candidate_inputs(bag):
    """All measurements are constant over parameter updates. No decoder gradients."""
    validate(bag)
    extra = bag.cand_phys_extra[:, :9].copy()
    ret = extra[:, 8]
    # Leave-one-out comparisons clamp before subtraction. Center first to retain
    # useful differences even when the absolute inverse gauge is far outside +/-10.
    extra[:, 8] = np.arcsinh((ret - ret.max()) / 4.0)
    ctx = bag.ctx_feat.copy()
    ctx[:, 15:19] = 0
    return extra, ctx


def support(bag, producer):
    validate(bag, producer)
    retrieval = bag.cand_phys_extra[:, 8]
    return np.count_nonzero(
        np.column_stack(
            (
                bag.cand_phys_extra[:, 2:8],
                retrieval - retrieval.max(),
                bag.ctx_feat[:, 12:15],
                bag.ctx_feat[:, 23],
            )
        ),
        axis=0,
    )


def verify_support(counts, disable_alt_hyps):
    _require(
        len(counts) == 11
        and all(type(x) is int and x > 0 for x in counts[:10])
        and type(counts[10]) is int
        and (counts[10] == 0 if disable_alt_hyps else counts[10] > 0),
        "a requested channel lacks training support",
    )
