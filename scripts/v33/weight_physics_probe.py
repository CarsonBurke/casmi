"""Construct pair contrasts at the 35964 physical-head input and decompose their readout."""

from __future__ import annotations

import math

import torch
from torch.nn import functional as F

CASES = (
    "duplicate",
    "prior_only",
    "plus_one",
    "obs_llr",
    "obs_unique",
    "abs_fixed",
    "abs_coupled",
    "h2o",
    "nl64",
    "cuts",
    "entropy",
    "posterior_obs",
    "posterior_abs",
)
GROUPS = ("observed", "absent", "learned", "summary", "scalars")


def allocate(score, reference, treatment, widths):
    """Exact block Shapley values for a batch of deterministic per-row score contrasts."""
    n = len(widths)
    if reference.shape != treatment.shape or reference.ndim != 2 or sum(widths) != reference.shape[-1]:
        raise ValueError("Expected aligned row vectors and widths")
    bits = 1 << torch.arange(n)
    ids = torch.arange(1 << n)
    include = (ids[:, None] & bits[None, :]) != 0
    mask = torch.repeat_interleave(include, torch.tensor(widths), dim=1)
    mixed = torch.where(mask[None, :, :], treatment[:, None, :], reference[:, None, :])
    y = score(mixed).double()
    if y.shape != mixed.shape[:2] or not torch.isfinite(y).all():
        raise ValueError("Expected one finite score per coalition")
    # A predecessor set of size r occurs r!(n−1−r)! times in the n! permutations.
    w = torch.tensor([1 / (n * math.comb(n - 1, r)) for r in range(n)], dtype=torch.float64)
    sizes = include.sum(1)
    result = []
    for j in range(n):
        base = ids[~include[:, j]]
        result.append(((y[:, base + bits[j]] - y[:, base]) * w[sizes[base]]).sum(1))
    return torch.stack(result, dim=1)


def inputs(k, case, absence_weight, floor, *, template=False, adduct=6, llr_gain=3.0, edge=None):
    """Eight one-scan artificial contexts. Candidates 1..K-1 are identical controls.

    The isomers have identical mass, isotope, formula and input to every
    branch except those altered by 'case'. The absent panel is held fixed.
    The two supported adduct ids are 6 ([M+H]+) and 19 ([M-H]-).
    """
    if case not in CASES or k < 2:
        raise ValueError("Unknown contrast or missing rival")
    b, p = 8, 6
    ix = torch.arange(b)
    pmz = torch.where(ix % 2 == 0, 300.0, 480.0)[:, None]
    ce = torch.where(ix % 4 < 2, 0.15, 0.40)[:, None].expand(-1, p)
    mz = pmz * torch.tensor([0.28, 0.45, 0.62, 0.82, 0.33, 0.77])
    absent = (torch.arange(p) >= 4).expand(b, p)
    w = torch.tensor([0.10, 0.20, 0.30, 0.40, 0.0, 0.0]).repeat(b, 1)
    w[4:] = w[4:, [3, 2, 1, 0, 4, 5]]
    ir = w / w.amax(1, keepdim=True)
    static = torch.zeros(b, p, 15)
    static[..., 0] = mz / pmz
    static[..., 1] = 1 - mz / pmz
    static[..., 2] = ir
    static[..., 3] = torch.log1p(ir * 20) / 3
    static[..., 4] = ce
    static[..., 5] = 1.0
    static[..., 6] = absent
    static[..., 8] = pmz / 1000
    static[..., 9] = (pmz / 300).log()
    static[..., 11] = torch.log1p((mz - pmz).abs() / pmz * 1e4) / 10
    static[..., 12] = (mz - mz[:, :1]) / pmz
    pp = torch.tensor([0.05, 0.1, 0.08, 0.12, 0.02, 0.04]).repeat(b, k, 1)
    llr = torch.tensor([-1.0, 1.0, 2.0, 4.0, 0.0, 0.0]).repeat(b, k, 1)
    match = torch.ones_like(pp)
    match[..., 4:] = 0
    attr = torch.zeros(b, k, p, 6)
    attr[..., 4] = 1 / 3
    posterior = torch.zeros(b, k, p, 32)
    ctx = torch.zeros(b, k, 24)
    # Matched mass includes observable ions outside this small, selected peak grid.
    mass = torch.full((b, k), 0.55)
    if case == "prior_only":
        ctx[:, 0, 2] = 1.0
    elif case == "obs_llr":
        llr[:, 0, 0] = llr_gain
    elif case == "obs_unique":
        if edge is None:
            llr[:, 0, 0] = llr_gain
        else:
            pp[:, 0, 0], llr[:, :, :4] = edge[0], edge[1][:, None, :]
        pp[:, 1:, 0] = 0.0
        match[:, 1:, 0] = 0.0
        attr[:, 1:, 0] = 0.0
        llr[:, 1:, 0] = -15.0
        mass[:, 1:] -= pp[:, 0, 0][:, None]
    elif case.startswith("abs_"):
        pp[:, 0, 4] = 0.10
        if case == "abs_coupled":
            mass[:, 0] -= 0.08
    elif case in ("h2o", "nl64", "cuts", "entropy"):
        col = {"h2o": 2, "nl64": 3, "cuts": 4, "entropy": 5}[case]
        attr[:, 0, 0, col] = math.log(2) if col == 5 else 1.0
    elif case.startswith("posterior_"):
        slot = 0 if case == "posterior_obs" else 4
        # Equal-norm, mutually orthogonal directions from a discrete cosine basis.
        posterior[:, 0, slot] = (
            0.25 * math.sqrt(2) * torch.cos((ix[:, None] + 1) * (torch.arange(32) + 0.5) * math.pi / 32)
        )
    # Observed log likelihood, explained fraction, and attribution follow the
    # joint scorer's transformations, with a common noise log likelihood −8.
    gain = F.softplus(llr) * match
    ll = gain - 8
    ll[..., 4:] = torch.log1p(-pp[..., 4:])
    llr[..., 4:] = ll[..., 4:]
    log_range = (pmz + 2).log()[:, :, None]
    attr[..., :4, 0] = gain[..., :4] / log_range
    attr[..., :4, 1] = (w[:, None, :4].log() - pp[..., :4].clamp_min(1e-6).log()).clamp(-10, 10) * match[
        ..., :4
    ]
    attr[..., 4:, 0] = ll[..., 4:] / log_range
    attr[..., 4:, 1] = -pp[..., 4:].log()
    ll_obs = (w[:, None, :] * ll).sum(-1)
    smooth = (mass + math.exp(floor)).log() - math.log1p(math.exp(floor))
    ll_fwd = ll_obs + absence_weight * smooth
    phys = torch.zeros(b, k, 16)
    phys[..., :4] = torch.stack((ll_fwd / 10, ll_obs / 10, 1 - mass, smooth / 5), dim=-1)
    if case == "plus_one":
        # Interface intervention, fixing all duplicate scalar summary paths.
        ll_fwd[:, 0] += 1
    result = dict(
        peak_mz=mz,
        peak_feat=static,
        peak_w_safe=w,
        peak_adduct=torch.full_like(mz, adduct, dtype=torch.long),
        peak_instrument=torch.zeros_like(mz, dtype=torch.long),
        peak_ce_norm=ce,
        peak_has_ce=torch.ones_like(mz),
        peak_is_absent=absent,
        peak_ll=ll,
        peak_explained=llr.sigmoid() * match,
        peak_llr=llr,
        peak_matched=match,
        p_pred=pp,
        ll_fwd=ll_fwd,
        cand_valid=torch.ones(b, k, dtype=torch.bool),
        peak_valid=torch.ones_like(absent),
        same_formula=torch.ones(b, k, k, dtype=torch.bool),
        attrib=attr,
        frag_post=posterior,
        cand_phys_feat=phys,
        ctx_feat=ctx,
    )
    if template:
        # One aligned four-ion template. It is shared by all candidates.
        features = torch.zeros(b, 1, 4, 8)
        features[..., 0:4] = static[:, None, :4, :4]
        features[..., 4] = 0.8
        features[..., 5] = 1.0
        result.update(
            tmpl_mz=mz[:, None, :4],
            tmpl_peak_feat=features,
            tmpl_valid=torch.ones(b, 1, 4, dtype=torch.bool),
            tmpl_dpmz=torch.zeros(b, 1),
            cand_sketch=posterior,
        )
    return result


@torch.no_grad()
def measure(model, data):
    """Use the actual post-pool map including RMSNorm, GELU and tanh clipping."""
    fused = []

    def capture(_, xs):
        fused.append(xs[0][:, :2].clone())

    handle = model.head_norm.register_forward_pre_hook(capture)
    try:
        out = model(**data)
    finally:
        handle.remove()

    def readout(x):
        h = F.gelu(model.head_fc1(model.head_norm(x)))
        z = model.head_out(h).squeeze(-1)
        clip = model.cfg.residual_clip
        return clip * torch.tanh(z / clip) if clip > 0 else z

    hidden = model.cfg.d_model
    phi = allocate(readout, fused[0][:, 1], fused[0][:, 0], (hidden, hidden, hidden, 8, 48))

    def diff(x):
        return (x[:, 0] - x[:, 1]).double()

    residual = diff(out["delta_phys"])
    err = (residual - phi.sum(1)).abs().max()
    if not err < 2e-5:
        raise ValueError(f"Readout attribution failed to close: {err}")
    return dict(
        fwd=diff(data["ll_fwd"]),
        phys=diff(out["ll_phys"]),
        residual=residual,
        occ=diff(out["p_occ"][:, :, 4]),
        total=diff(out["ll_total"]),
        phi=phi,
        err=err,
    )


def describe(x):
    return {
        "median": float(x.quantile(0.5)),
        "min": float(x.min()),
        "max": float(x.max()),
        "positive": int((x > 1e-5).sum()),
        "negative": int((x < -1e-5).sum()),
    }


@torch.no_grad()
def contrast(model, data, intervention):
    """Test candidate-axis dependence and specific input channels at fixed scores."""
    # Layout in bilateral_pairformer.py: static 15, comparative 15, detector
    # 3, posterior attribution 6, projected state 32. Other inputs are untouched.
    groups = {
        "detector": slice(30, 33),
        "intensity": slice(34, 35),
        "comparative": slice(15, 30),
        "attrib": slice(33, 39),
    }

    def equalize(_, xs):
        x = xs[0].clone()
        ids = groups[intervention]
        x[:, 0, :, ids] = x[:, 1, :, ids]
        return (x,)

    handles = []
    try:
        if intervention == "candidate_axis":
            for layer in model.layers:
                handles.append(layer.cand_attn.register_forward_hook(lambda _, xs, out: xs[0]))
        elif intervention in groups:
            handles.append(model.in_proj.register_forward_pre_hook(equalize))
        elif intervention != "full":
            raise ValueError("Unknown intervention")
        y = model(**data)["ll_phys"]
        return (y[:, 0] - y[:, 1]).double()
    finally:
        for h in handles:
            h.remove()


def gaussian_edge(data, params, p, sigma_distance):
    """One candidate's four Gaussian edges using the measurement model in 35964."""
    from casmi.forward.data import MATCH_ABS, MATCH_PPM
    from casmi.forward.likelihood import measurement_log_density

    mz = data["peak_mz"][:, :4]
    pmz = data["peak_feat"][:, 0, 8] * 1000
    mode = (data["peak_adduct"][:, :4] == 6).long()
    offset = torch.tensor([params["offset_ppm"]])
    sigma_ppm = torch.tensor([params["sigma_ppm"]])
    sigma_abs = torch.tensor([params["sigma_abs"]])
    center = offset[0, mode] * mz * 1e-6
    sigma = torch.hypot(mz * sigma_ppm * 1e-6, sigma_abs)
    dmz = center.clone()
    dmz[:, 0] += torch.where(center[:, 0] > 0, -1.0, 1.0) * sigma[:, 0] * sigma_distance
    valid = (dmz.abs() <= (MATCH_PPM * 1e-6 * mz).clamp_min(MATCH_ABS)).all(1)
    y = measurement_log_density(
        mz, dmz, torch.zeros_like(mode), mode, offset, sigma_ppm.log(), sigma_abs.log()
    )
    pred = data["p_pred"][:, 0, :4].clone()
    pred[:, 0] = p
    # log sigmoid(t) − log_range = −8 exactly by construction.
    log_signal_gate = torch.log1p(-math.exp(-8) * (pmz + 2))
    return pred.log() + y + log_signal_gate[:, None] + 8, valid


def gaussian_sweep(model, report, adduct):
    args = (128, "obs_unique", report["absence_weight"], report["absence_floor"])
    base = inputs(*args, adduct=adduct)
    rows = []
    for distance in (0, 2, 4):
        for p in (0.001, 0.01, 0.05, 0.2):
            llr, keep = gaussian_edge(base, report["timstof"], p, distance)
            row = {"distance": distance, "p": p, "n": int(keep.sum())}
            if keep.any():
                raw = inputs(*args, adduct=adduct, edge=(p, llr))
                data = {key: x[keep] for key, x in raw.items()}
                margin = contrast(model, data, "full")
                # Only cases with a reversal require a second pass to count rescues.
                losing = margin < 0
                rescued = 0
                if losing.any():
                    y = contrast(model, {key: x[losing] for key, x in data.items()}, "intensity")
                    rescued = int((y > 0).sum())
                fwd = data["ll_fwd"]
                row.update(
                    llr=describe(llr[keep, 0].double()),
                    margin=describe(margin),
                    min_forward=float((fwd[:, 0] - fwd[:, 1]).min()),
                    rescued=rescued,
                )
            rows.append(row)
    return rows


def sensitivity(model, absence_weight, floor, adduct, scores):
    out = {}
    for case in ("obs_llr", "obs_unique", "abs_fixed"):
        data = inputs(128, case, absence_weight, floor, adduct=adduct)
        base = scores[case]
        rows = {"base": base.tolist()}
        for route in ("detector", "intensity", "comparative", "attrib", "candidate_axis"):
            y = contrast(model, data, route)
            rows[route] = {"change": describe(y - base), "margin": describe(y)}
        out[case] = rows
    out["unique_sweep"] = {
        gain: describe(
            scores["obs_unique"]
            if gain == 3
            else contrast(
                model, inputs(128, "obs_unique", absence_weight, floor, adduct=adduct, llr_gain=gain), "full"
            )
        )
        for gain in (-1, 1, 3, 6, 9, 12)
    }
    return out


def audit(model, ema, absence_weight, floor, adduct):
    if model.training or model.cfg.learn_fwd_scale:
        raise ValueError("Expected evaluation mode and a fixed Forward coefficient")

    def probe(k, case, t=False):
        return measure(model, inputs(k, case, absence_weight, floor, template=t, adduct=adduct))

    if ema is not None:
        if torch.count_nonzero(probe(2, "obs_unique")["residual"]):
            raise ValueError("Initialization has a nonzero physical residual")
        model.load_state_dict(ema, strict=True)
    report = {}
    scores = {}
    for case in CASES:
        pairs = {}
        for k, t in ((2, False), (16, False), (16, True), (128, False)):
            row = probe(k, case, t)
            if case in ("duplicate", "prior_only", "plus_one") and not row["residual"].abs().max() < 1e-5:
                raise ValueError(f"Physical null failed for {case}")
            pairs[k, t] = row
        small, wide = pairs[2, False], pairs[128, False]
        scores[case] = wide["phys"]
        report[case] = dict(
            phys_k2=describe(small["phys"]),
            phys_k128=describe(wide["phys"]),
            fwd=describe(wide["fwd"]),
            residual=describe(wide["residual"]),
            total=describe(wide["total"]),
            occ=describe(wide["occ"]),
            change_k=describe(wide["phys"] - small["phys"]),
            sign_flip=int(
                (
                    (wide["phys"] * small["phys"] < 0)
                    & (wide["phys"].abs() > 1e-5)
                    & (small["phys"].abs() > 1e-5)
                ).sum()
            ),
            template_k16=describe(pairs[16, True]["phys"] - pairs[16, False]["phys"]),
            mean_phi=dict(zip(GROUPS, wide["phi"].mean(0).tolist(), strict=True)),
            mean_residual=float(wide["residual"].mean()),
            max_error=max(float(p["err"]) for p in pairs.values()),
        )
    return {"profiles": report, "sensitivity": sensitivity(model, absence_weight, floor, adduct, scores)}
