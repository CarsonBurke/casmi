"""Freeze interventions on the deployed products-128 acquisition and chemical paths.

No answer source is used. Resolve all products positions under their own coherent
carrier profile before calculating any statistic of the competitors.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from casmi import usage
from casmi.inverse import cleavage, cleavage_environment, cleavage_features, ion_hazard
from scripts.discovery import cleavage_audit, cleavage_issue
from scripts.discovery import observed_event as event
from scripts.discovery import observed_physical_resolve as resolver
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_products_opportunity_20261212")
FIT = "ce88b2c304e79847750b618484cb70f4cdcfa06093660f595fc7d9f0bd808389"
CONTROL = "a10406d09a42577b323925895104ae74c3cbbdad60973e2d9747ff18b9750c6e"
MODEL = "ion_hazard_issue"
CHANGES = (
    "mix",
    "tempered_mix",
    "common_mix",
    "half",
    "double",
    "linear_rate",
    "saturated_rate",
    "saturated_cuts",
    "legacy_saturated_rate",
    "legacy_linear_rate",
    "legacy_saturated_cuts",
    "positive_only",
    "absence_only",
    "constant_rate",
    "constant_mark",
    "plain_rate",
    "plain_mark",
    "no_same",
    "no_other",
    "no_feedback",
    "ce40",
    "mean_intensity",
    "no_h",
    "no_h_mark",
    "perfect",
    "sharp_only",
    "mean_weight",
    "unit_weight",
    "dedup",
    "unit_alias",
    "no_rare",
    "no_common",
    "no_repeated",
    "no_loose",
)
FIELDS = (
    "native",
    "integral",
    "legacy_absence",
    "raw_count",
    "reliability",
    "cuts",
    "collapsed",
    "covered",
    "rare",
    "common",
    "repeated",
    "sharp",
    "events",
    "sensitivity",
    "foreground",
    "foreground_rare",
    "foreground_common",
    "foreground_repeated",
    "foreground_sharp",
    "foreground_high_ce",
    "foreground_low_intensity",
    "foreground_h_zero",
    "rare_weight",
    "repeat_weight",
    "high_ce_weight",
    "low_intensity_weight",
    "ms2_exposure",
    "ce_known",
    "intensity",
    "nscan",
    "logit_rate",
    "saturated_sites",
)
EXPOSURE = (
    "mz",
    "loss",
    "pmz",
    "ratio",
    "sqrt_fraction",
    "log_fraction",
    "log_intensity",
    "polar",
    "nce",
    "nscan",
    "ce",
    "precursor",
    "mz_defect",
    "loss_defect",
    "negative_loss",
    "small",
)
PEER = CHANGES[5:11]
DIRECT = tuple(k for k in CHANGES if k not in PEER)
COLUMNS = (*DIRECT, *FIELDS)
SCALES = (0.25, 0.5, 1.0, 2.0, 4.0)
PRIOR = (1, 4, 6, 4, 1)


def contract():
    run = event.trial(MODEL)
    return dict(
        schema="casmi.discovery.products-opportunity.v1",
        fit=FIT,
        paired_fit=event.observed_cleavage_issue.FIT,
        control=CONTROL,
        upstream=event.proof(run, FIT),
        motion=list(CHANGES),
        fields=list(FIELDS),
        issuer=data.digest(__file__),
        code={
            m.__name__: data.digest(m.__file__)
            for m in (
                resolver,
                cleavage,
                cleavage_issue,
                cleavage_environment,
                cleavage_features,
                ion_hazard,
                cleavage_audit,
            )
        },
        allow_promotion=False,
    )


def likelihood(mass, integral, weight):
    """Untempered event likelihood. Input mass has axes [owner, slot, ion]."""
    return (mass.log1p() * weight[:, None, :]).sum(2) - integral.log1p() * weight.sum(1, keepdim=True)


def integrated(mass, integral, weight, scans):
    """A single latent relative activity for this drawing and acquisition.
    Each atom of the prior changes all intensities including the opportunity
    denominator. The mark state and assignment feedback remain fixed.
    """
    scale = scans.float().clamp_min(1).rsqrt()[:, None]
    common = mass / integral[:, :, None].clamp_min(1e-12)
    observed = integral > 0
    inferred, absolute = [], []
    for gain in SCALES:
        inferred.append(likelihood(mass * gain, integral * gain, weight))
        odds = gain / 8.0
        absolute.append(likelihood(common * odds, observed.float() * odds, weight))

    def marginal(terms, correction):
        v = torch.stack([z * correction + math.log(p / 16.0) for z, p in zip(terms, PRIOR, strict=True)])
        return torch.where(observed, v.logsumexp(0), 0.0)

    return dict(
        mix=scale * marginal(inferred, 1.0),
        tempered_mix=marginal(inferred, scale),
        common_mix=scale * marginal(absolute, 1.0),
        half=scale * inferred[1],
        double=scale * inferred[3],
    )


def readout(net, old, inputs, peaks, environment, freq, offered):
    """Signed ion_hazard equation with explicit handles on its already fitted parameters."""
    b, s, m, scans, width, n = inputs
    size = len(scans) * width
    bound = 2 * b.edge + b.hit[:, 2].int()
    candidate = b.candidate[b.edge]
    key = candidate * n + b.hit[:, 0].int()
    location = (candidate // width) * n + b.hit[:, 0].int()
    ix = b.candidate

    def cuts(x):
        return cleavage.pool(ix, x, size).view(-1, width)

    def ions(x):
        return cleavage.pool(key, x, size * n).view(-1, width, n)

    def rates(state):
        z = net.rate(state).squeeze(1).float()
        rate = 0.004375 * (3 * (z / 3).tanh()).exp()
        return rate, cuts(rate.view(-1, 2).sum(1) * b.cut_live), z

    def response(path, rate):
        x = net.event(F.silu(path)).squeeze(1).float()
        return rate[bound] * b.hit_live * 64 * (5 * (x * 0.2).tanh()).exp()

    def message(path, rate):
        hidden = F.silu(path)
        z = net.event(hidden).squeeze(1).float()
        mass = rate[bound] * b.hit_live * 64 * (5 * (z * 0.2).tanh()).exp()
        total = ions(mass)
        belief = mass / (1 + total.flatten()[key])
        same, other = cleavage.neighbours(bound, net.send(hidden).float() * belief[:, None], len(rate))
        return total, same, other

    def aggregate(path, rate, same, other):
        z = net.receive(torch.cat((same, other), 1)).tanh()
        return response(path + z, rate)

    def replay(path, rate, ii):
        _, a, c = message(path, rate)
        return score(ions(aggregate(path, rate, a, c)), ii)

    def score(mass, ii):
        return ion_hazard.conditional(mass, ii, w, scans)

    typical, discount, _ = cleavage_audit.scan_context(peaks)
    state = net.states(s, environment)
    rate, integ, logit = rates(state)
    cnt = cuts(b.cut_live)
    base = net.context(state)[bound]
    obs = net.observation(m)
    path = base + obs
    first, same, other = message(path, rate)
    emission = aggregate(path, rate, same, other)
    mass = ions(emission)
    w = net.exposure(peaks)
    valid = peaks[:, :, 2] > 0
    npeak = valid.sum(1, keepdim=True).float()
    scans = scans.float().clamp_min(1)
    sqrt = scans.rsqrt()[:, None]
    weight = w.sum(1, keepdim=True)
    signed = score(mass, integ)
    pos = mass.log1p() * w[:, None, :] * sqrt[:, :, None]

    def amount(which):
        return (pos * which).sum(2)

    z = integrated(mass, integ, w, scans)
    z.update(
        positive_only=pos.sum(2),
        absence_only=-integ.log1p() * weight * sqrt,
        constant_rate=replay(
            path, (integ / (2 * cnt.clamp_min(1))).flatten()[ix].repeat_interleave(2), integ
        ),
        constant_mark=score(ions(rate[bound] * b.hit_live * 64), integ),
        no_same=score(ions(aggregate(path, rate, torch.zeros_like(same), other)), integ),
        no_other=score(ions(aggregate(path, rate, same, torch.zeros_like(other))), integ),
        no_feedback=score(first, integ),
    )
    plain = net.states(s, None)
    raw, raw_i, _ = rates(plain)
    z["plain_rate"] = replay(path, raw, raw_i)
    z["plain_mark"] = replay(obs + net.context(plain)[bound], rate, integ)
    for label in ("mean_intensity", "ce40", "no_h_mark", "perfect"):
        change = m.clone()
        if label == "mean_intensity":
            change[:, 10:13] = typical.reshape(-1, 3)[location]
        elif label == "ce40":
            change[:, 14], change[:, 15], change[:, 16] = 1 / 3, 0.8, 0.0
        elif label == "no_h_mark":
            change[:, :2], change[:, 2] = 0.0, 1.0
        else:
            change[:, 24::2], change[:, 25::2] = 0.0, 1.0
        z[label] = replay(base + net.observation(change), rate, integ)
    shifted = (b.hit[:, 3] & 7) != 4
    sharp = (m[:, 25] >= 0.5) | (m[:, 27] >= 0.5)
    multiplicity = ions(b.hit_live)
    # Reassigning a rate by event needs a separate event input. For the
    # coverage erasures hold the first message fixed and remove the final
    # signal only, including when several assignments explain one ion.
    h_free = ions(emission * (~shifted))
    z.update(
        no_h=score(h_free, integ),
        sharp_only=score(ions(emission * sharp), integ),
        unit_alias=score(mass / multiplicity.clamp_min(1.0), integ),
        mean_weight=ion_hazard.conditional(mass, integ, valid * (weight / npeak.clamp_min(1)), scans),
        unit_weight=ion_hazard.conditional(mass, integ, valid.float(), scans),
        dedup=ion_hazard.conditional(mass, integ, w * discount, scans),
    )
    # Use precomputed full-owner hit frequencies, never virtual-row peers.
    hit = multiplicity > 0
    rival = freq[:, None, :].int() - hit.int()
    peers = offered[:, None, None].int() - 1
    rare = (rival * 10 <= peers) & hit
    common = (rival * 2 >= peers) & hit & (peers > 0)
    repeated = (discount[:, None, :] < 1) & hit
    accurate = (ions(sharp & b.hit_live) > 0) & hit
    high = (peaks[:, :, 10:].sum(-1) >= peaks[:, :, 8] * 40) & (peaks[:, :, 8] > 0)
    faint = (peaks[:, :, 3] < 0.01) & valid
    z.update(
        no_rare=signed - amount(rare),
        no_common=signed - amount(common),
        no_repeated=signed - amount(repeated),
        no_loose=signed - amount(hit & ~accurate),
    )
    # The paired reference has the original integrated absence exposure.
    left, right = old.root(s).chunk(2, -1)
    old_state = F.silu(left + right.flip(1)).flatten(0, 1)
    old_rate = 0.035 * torch.exp(3.0 * torch.tanh(old.rate(old_state).squeeze(1).float() / 3.0))
    old_integral = cuts(old_rate.view(-1, 2).sum(1) * b.cut_live)

    def q(x):
        return x.expand(-1, width)

    pressure = (mass / (1.0 + mass) * w[:, None, :]).sum(2) - weight * integ / (1.0 + integ)
    z.update(
        native=signed,
        integral=integ,
        legacy_absence=old_integral * scans[:, None] * sqrt,
        raw_count=q(npeak),
        reliability=q(weight),
        cuts=cnt,
        collapsed=cuts(((s[:, :, 14] > 0).any(1) | (b.cut[:, 2] == b.cut[:, 3])) & b.cut_live),
        covered=hit.sum(2),
        rare=rare.sum(2),
        common=common.sum(2),
        repeated=repeated.sum(2),
        sharp=accurate.sum(2),
        events=multiplicity.sum(2),
        sensitivity=pressure * sqrt,
        foreground=pos.sum(2),
        foreground_rare=amount(rare),
        foreground_common=amount(common),
        foreground_repeated=amount(repeated),
        foreground_sharp=amount(accurate),
        foreground_high_ce=amount(high[:, None, :]),
        foreground_low_intensity=amount(faint[:, None, :]),
        foreground_h_zero=(h_free.log1p() * w[:, None, :]).sum(2) * sqrt,
        rare_weight=(rare * w[:, None, :]).sum(2),
        repeat_weight=(repeated * w[:, None, :]).sum(2),
        high_ce_weight=q((high * w).sum(1, keepdim=True)),
        low_intensity_weight=q((faint * w).sum(1, keepdim=True)),
        ms2_exposure=q((valid & (peaks[:, :, 1].abs() > 0.03)).sum(1, keepdim=True)),
        ce_known=q((peaks[:, :, 8] > 0).sum(1, keepdim=True)),
        intensity=(hit * peaks[:, None, :, 3]).sum(2),
        nscan=q(scans[:, None]),
        logit_rate=cuts(logit.view(-1, 2).sum(1) * b.cut_live),
        saturated_sites=cuts((logit.abs() > 3.0).view(-1, 2).sum(1) * b.cut_live),
    )
    return torch.stack([z[k] for k in COLUMNS])


def incidence(v):
    """Coverage on all offers for one acquisition, including other virtual carrier branches."""
    n, k = v.source.index.shape
    p = v.values.shape[1]
    pos = np.repeat(v.position.ravel(), np.diff(v.hit_off))
    require(np.all(pos >= 0) and np.all(v.hits[:, 0] < p), "unbound measured assignment")
    flag = np.zeros((n * k, p), bool)
    flag[pos, v.hits[:, 0]] = True
    return flag.reshape(n, k, p)


class Table(event.EventTable):
    def __init__(self, virtual):
        super().__init__(virtual)
        covered = incidence(virtual)
        offered = (virtual.source.index != 0).sum(1, dtype=np.int32)
        frequency = covered.sum(1, dtype=np.int32)
        self.offered = event.rel_reader_data.upload(offered[virtual.owner])
        self.frequency = event.rel_reader_data.upload(frequency[virtual.owner])
        self.flags = event.rel_reader_data.upload(covered)


def corrections(nets, table, ids, cap):
    inputs, peaks, env = nets["run"].TRAIN.context(table, ids, cap)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        scores = readout(
            nets["environment"], nets["old"], inputs, peaks, env, table.frequency[ids], table.offered[ids]
        )
    return scores, inputs[0].overflow


def peer(z, exposure, hit, valid):
    """Leave-one-out corrections. All candidates even on multi-carrier queries."""
    exposure = exposure.double() * valid
    z = z.double() * valid
    signal = z.sum(1, keepdim=True) - z
    other = exposure.sum(1, keepdim=True) - exposure
    n = valid.sum(1, keepdim=True) - 1
    ok = (other > 0) & (n > 0) & valid
    mean = other / n.clamp_min(1)
    linear = -(exposure - mean) * signal / other.clamp_min(1e-20)
    freq = hit.sum(1, keepdim=True).float() - hit.float()
    scale = 1 / n.clamp_min(1)
    x = (exposure / other.clamp_min(1e-20)).float()
    diff = torch.exp(-freq * scale[:, :, None]) - torch.exp(-freq * x[:, :, None])
    saturated = -diff.sum(2) * signal / freq.sum(2).clamp_min(1)
    return torch.where(ok, linear, 0.0).float(), torch.where(ok, saturated, 0.0).float()


def changes(values, ref, paired, flags, valid):
    v = dict(zip(COLUMNS, values, strict=True))
    rows = {k: v[k] - v["native"] for k in DIRECT}
    rows["linear_rate"], rows["saturated_rate"] = peer(ref, -v["absence_only"], flags, valid)
    _, rows["saturated_cuts"] = peer(ref, v["cuts"], flags, valid)
    rows["legacy_linear_rate"], rows["legacy_saturated_rate"] = peer(
        paired, v["legacy_absence"], flags, valid
    )
    _, rows["legacy_saturated_cuts"] = peer(paired, v["cuts"], flags, valid)
    return torch.stack([rows[k] for k in CHANGES])


def project(role, nets, menu, owner, ref, paired):
    from scripts.discovery import event_issue

    start = perf_counter()
    v = resolver.load(role)["products"]
    require(
        np.array_equal(v.source.sid[v.source.index], menu.sid)
        and data.sha(v.source.owners) == owner
        and ref.shape == paired.shape == menu.sid.shape,
        "misaligned event positions",
    )
    table = Table(v)
    trial = SimpleNamespace(TRAIN=nets["run"].TRAIN, ARMS=COLUMNS, corrections=corrections)
    torch.cuda.synchronize()
    t = perf_counter()
    x = v.restore(event_issue.increments(trial, nets, table))
    put = event.rel_reader_data.upload
    live = put(menu.sid >= 0)
    control = put(ref)
    require(torch.equal(x[COLUMNS.index("covered")], table.flags.sum(2).float()), "wrong foreground support")
    diff = (x[COLUMNS.index("native")] - control).abs()
    error = dict(maximum=float(diff.max()), over=float((diff > 5e-5).float().mean()))
    require(error["maximum"] < 0.01 and error["over"] < 0.001, f"control mismatch {error}")
    delta = changes(x, control, put(paired), table.flags, live)
    y = torch.cat((delta, x[len(DIRECT) :]), 0).cpu().numpy()
    event.physical.validate(y, menu.sid >= 0)
    report = dict(
        owners=owner,
        positions=data.sha(menu.sid),
        role=role,
        shape=list(y.shape),
        events=len(v.hits),
        virtual=len(v.index),
        setup=t - start,
        elapsed=perf_counter() - t,
        error=error,
        sha256=data.sha(y),
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        process=usage.process(),
    )
    return y, report


def weights(net):
    """Columns of the actual linear geometry, plus physical reliability coefficients."""
    arrays = {
        "rate": net.rate.weight.detach(),
        "event": net.event.weight.detach(),
        "context": net.context.weight.detach(),
        "feedback": net.receive.weight.detach(),
        "root": net.root.weight.detach(),
        "environment": net.root.weight.detach() @ net.chemical.weight.detach(),
        "marks": net.observation.weight.detach(),
        "exposure": net.exposure.rule[0].weight.detach(),
    }
    names = dict(
        root=cleavage_features.SIDE_FIELDS,
        environment=cleavage_environment.FIELDS,
        marks=cleavage_features.MARK_FIELDS,
        exposure=EXPOSURE,
    )

    def norm(key, x):
        vals = x.float().norm(dim=0).tolist()
        return dict(zip(names[key], vals, strict=True)) if key in names else vals

    return dict(
        l2={k: norm(k, v) for k, v in arrays.items()},
        exposure={k: v.float().cpu().tolist() for k, v in net.exposure.state_dict().items()},
        rate=net.rate.weight.detach().float().flatten().tolist(),
        rate_bias=float(net.rate.bias.item()),
        mark_bias=float(net.event.bias.item()),
    )


@torch.no_grad()
def publish(scope):
    require(not ROOT.exists() and not ROOT.is_symlink(), "already issued")
    start = perf_counter()
    from scripts.discovery import event_fit

    binding = contract()
    require(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8", "different CUDA configuration")
    event.refit_model.configure()
    torch.use_deterministic_algorithms(True)
    run = event.trial(MODEL)
    net = event_fit.models(run.TRAIN, FIT)["environment"]
    nets = dict(
        environment=net, old=cleavage_issue.models(event.observed_cleavage_issue.FIT)["paired"], run=run
    )
    effects, proof = event.load(run, FIT, CONTROL)
    paired, _ = event.observed_physical_products_issue.load(event.PAIRED)
    menus, doc = event.products.menus()
    records = {}
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        d = Path(tmp) / "posted"
        d.mkdir()
        for i, role in enumerate(event.ROLES):
            owner = doc["reports"][role]["owners"]
            info = proof["reports"][role]
            m = menus[role]["products"]
            require(
                owner == info["owners"]
                and info["rows"]["products"] == data.sha(m.sid)
                and np.array_equal(paired[role]["base"], m.scores),
                "changed product menu",
            )
            ref = effects[role]["products"][event.arms(run).index("environment")]
            old = (paired[role]["paired"] - m.scores).astype(np.float32)
            y, records[role] = project(role, nets, m, owner, ref, old)
            print("Profile", role, records[role], perf_counter() - start, flush=True)
            y.tofile(d / role)
            del y
            if not i:
                require(
                    perf_counter() - start + 2 * records[role]["elapsed"] < 25.0, "abnormal setup or replay"
                )
        require(binding == contract() and torch.are_deterministic_algorithms_enabled(), "unstable issuer")
        summary = dict(
            binding=binding,
            report=records,
            weights=weights(net),
            scope=scope.report(),
            usage=usage.process(),
            elapsed=perf_counter() - start,
            allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        )
        (d / "release.json").write_text(json.dumps(summary, allow_nan=False, indent=2) + "\n")
        d.rename(ROOT)
    print(
        "Issued", data.digest(ROOT / "release.json"), summary["usage"], summary["scope"], summary["elapsed"]
    )


def read(pin):
    require(
        ROOT.absolute() == ROOT.resolve() and data.digest(ROOT / "release.json") == pin, "unsigned release"
    )
    doc = json.loads((ROOT / "release.json").read_bytes())
    require(doc["binding"] == contract() and tuple(doc["report"]) == event.ROLES, "wrong experiment")
    out = {}
    for role, info in doc["report"].items():
        path = ROOT / role
        require(
            not path.is_symlink()
            and path.stat().st_nlink == 1
            and data.digest(path) == info["sha256"]
            and path.stat().st_size == np.prod(info["shape"]) * 4,
            "wrong tape",
        )
        out[role] = np.memmap(path, mode="r", dtype="<f4", shape=tuple(info["shape"]))
    return doc, out


if __name__ == "__main__":
    with usage.Scope() as scope:
        publish(scope)
