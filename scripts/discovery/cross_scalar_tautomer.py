"""Reprice extended tautomer competition, checking FP32 products against FP64 contraction."""

import argparse
import json

import numpy as np
import torch

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import cross_scalar_tail as source
from scripts.discovery.cross_scalar_tail import (
    PRIMARY,
    ROOT,
    digest,
    inputs,
    io,
    physical,
    prior,
    query,
    require,
    sha,
)


@torch.inference_mode()
def infer(pin):
    d = json.loads(checked(ROOT / "input.json", pin).read_bytes())
    require(d["program"] == digest(source.__file__) and d["primary"] == PRIMARY, "wrong source")
    x = io.load(ROOT / "input.npz", d["payload"])
    db, settings = inputs.catalogue("history")
    s = physical.load("w1", PRIMARY)
    physical.reader.refit_model.configure()
    torch.use_deterministic_algorithms(True)
    with query.reader() as engine:
        require(engine.proof["reports"]["history"]["owners"] == sha(s.owners), "incorrect query order")
        native = engine(x.bits, x.owner, x.mapping)
        embedded = engine.embed(torch.as_tensor(x.bits, device="cuda"))
        q = engine.query[torch.as_tensor(x.owner, device="cuda")].double()
        fp64 = (q * embedded[torch.as_tensor(x.mapping, device="cuda")].double()).sum(1).cpu().numpy()
        del embedded, q
    del engine
    net, params = physical.reader.state()
    require(params == settings, "different calibration")
    net.cuda()
    v, pair, marks, g = inputs.unpack(ROOT, "tail", d["tile"])
    require(np.array_equal(v.source.values, db.values[x.people]), "different measured ions")
    record, fields = physical.scans.columns("history")
    require(record["roster"] == sha(s.owners), "different scan order")
    pack = physical.device.Pack(v, pair, fields["features"].read()[0][x.people], marks, g)
    effects = pack.read(net, "combined", native_bf16=True)[x.inv, x.column]
    n = len(x.rep)
    common = (x.owner[n:], x.slot[n:])
    a = np.abs(native[n:] - s.native[common])
    b = np.abs(effects[n : len(native)] - s.absolute[common])
    checks = dict(n=len(a), native=float(a.max()), physical=float(b.max()), rms=float(np.sqrt(np.mean(b**2))))
    print("controls", checks, flush=True)
    checks.update(
        native64=float(np.abs(native - fp64).max()),
        control64=float(np.abs(s.native[common] - fp64[n:]).max()),
    )
    print("reference", checks, flush=True)
    require(
        np.allclose(native, fp64, atol=3.1e-5, rtol=1e-6)
        and np.allclose(native[n:], s.native[common], atol=3.1e-5, rtol=1e-6)
        and np.allclose(s.native[common], fp64[n:], atol=3.1e-5, rtol=1e-6)
        and not b.any(),
        "control drift",
    )
    base = prior.BETA * native.astype(float) + x.off + x.pub + x.graphprice + x.inc + x.density
    loc = (x.owner[:n], x.slot[:n])
    require(s.member[loc].all() and not s.eligible[loc].any(), "different support")
    mask = s.eligible.copy()
    mask[loc] = True
    groups = s.groups.copy()
    groups[loc] = x.group[:n]
    raw, total, absolute = s.native.copy(), s.base.copy(), s.absolute.copy()
    raw[loc], total[loc], absolute[loc] = native[:n], base[:n], effects[:n]
    literal = prior.price(groups, raw, total, absolute, settings)
    reference = raw.astype(float)
    reference[loc] = fp64[:n]
    total[loc] += prior.BETA * (fp64[:n] - native[:n])
    high = prior.price(groups, reference, total, absolute, settings)
    checks["scalar64"] = float(np.max(np.abs(high - literal)))
    checks["order64"] = int(
        np.sum(
            np.argsort(-np.where(mask, literal, -np.inf), axis=1, kind="stable")[:, :25]
            != np.argsort(-np.where(mask, high, -np.inf), axis=1, kind="stable")[:, :25]
        )
    )
    x.prev[~x.shared] = effects[len(native) :]
    raw[loc], total[loc], absolute[loc] = x.raw, x.base, x.prev
    canonical = prior.price(groups, raw, total, absolute, settings)
    require(np.isfinite(canonical).all() and np.isfinite(literal).all(), "nonfinite alternate")
    payload = io.save(
        ROOT / "prices.npz",
        owners=s.owners,
        eligible=mask,
        groups=groups,
        literal=literal,
        canonical=canonical,
    )
    return dict(
        program=digest(__file__),
        primary=PRIMARY,
        source=pin,
        audit=d["audit"],
        controls=checks,
        payload=payload,
        fit=physical.reader.FIT,
        native=query.WEIGHTS,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
    )


def load(pin):
    d = json.loads(checked(ROOT / "prices.json", pin).read_bytes())
    require(
        d["program"] == digest(__file__) and d["primary"] == PRIMARY and not d["promotion"], "bad sensitivity"
    )
    return io.load(ROOT / "prices.npz", d["payload"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pin")
    args = parser.parse_args()
    with usage.Scope() as scope:
        info = infer(args.pin)
        io.publish(ROOT / "prices.json", scope, **info)
