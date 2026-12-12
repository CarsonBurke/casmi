"""Close the held-site law while retaining the absolute price scale for each physical roster."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import rel_completion_branch_price as pilot
from scripts.discovery.refit_model_data import require

PREVIOUS = "0f3881959dfb9aa29729c02a1e206b6729a4d7c63370278446122e4f56e2a0ae"
FEATURES = "3552167c447ad7f9bc44ea767df189286194f5ecec9249406584419f426186ec"
ARMS = pilot.ARMS
ROOT = pilot.ROOT / "partition"
inputs = pilot.inputs


def binding():
    return dict(
        previous=PREVIOUS,
        features=FEATURES,
        producer=grammar.digest(__file__),
        pilot=pilot.binding(),
        allow_promotion=False,
        allow_evaluation=False,
    )


def read(pin):
    document = json.loads(checked(ROOT / "receipt.json", pin).read_bytes())
    require(document["binding"] == binding(), "unverified physical prices")
    return document


def load(pin):
    """Conditional log probability by exposed choice and ARMS, including deterministic rosters."""
    document = read(pin)
    with np.load(checked(ROOT / "questions.npz", document["questions"]), allow_pickle=False) as f:
        ptr = f["ptr"]
    logp = np.memmap(checked(ROOT / "logp", document["sha"]), mode="r", dtype="<f4").reshape(-1, len(ARMS))
    require(len(logp) == ptr[-1], "incomplete legal likelihoods")
    return document, ptr, logp


def partition(pin):
    """logsumexp by roster and ARMS. Empty sets are −inf and unpriced singletons NaN."""
    doc = read(pin)
    with np.load(checked(ROOT / "questions.npz", doc["questions"]), allow_pickle=False) as f:
        return f["logz"]


def normalize(z, n):
    """Return the conditional log probabilities, per-roster scale and largest closure error."""
    offsets = torch.cat((n.new_zeros(1), n.cumsum(0)))
    rows = torch.repeat_interleave(n, output_size=len(z))
    high = torch.segment_reduce(z, "max", offsets=offsets, unsafe=True)
    z -= high.index_select(0, rows)
    mass = torch.segment_reduce(z.exp(), "sum", offsets=offsets, unsafe=True).log()
    z -= mass.index_select(0, rows)
    residual = torch.segment_reduce(z.exp(), "sum", offsets=offsets, unsafe=True)
    return z, high + mass, (residual - 1).abs().max()


def gather(measurements, law, coeff):
    _, plan = inputs.schedule.load(inputs.saved.PLAN)
    _, reused = inputs.saved.load(inputs.CACHE)
    old = reused["select"]
    role = law.index_select(0, pilot.upload(plan["recipients"][old].astype(np.int64)))
    obs = pilot.upload(reused["obs"])
    original = pilot.score(obs[:, :6], obs[:, 6:], role, coeff)
    active = np.flatnonzero(plan["previous"] < 0)
    require(
        len(active) == len(measurements) and len(active) + len(old) == len(plan["previous"]),
        "incomplete measurement projection",
    )
    full = torch.empty((len(plan["previous"]) + 1, len(ARMS)), device=measurements.device)
    full[0] = 0
    full.index_copy_(0, pilot.upload(active + 1), measurements)
    full.index_copy_(0, pilot.upload(old.astype(np.int64) + 1), original)
    require(torch.isfinite(full).all().item(), "missing physical score")
    return full, plan["question"], plan["slot"]


def write(dst, prices, ptr, slot):
    path = dst / "logp"
    worst = prices.new_zeros(())
    offsets = np.full((len(ptr) - 1, len(ARMS)), -np.inf, np.float32)
    with path.open("xb") as f:
        for i in range(0, len(ptr) - 1, 65536):
            q = ptr[i : i + 65537]
            lo, hi = q[0], q[-1]
            if lo == hi:
                continue
            widths = np.diff(q)
            selected = np.flatnonzero(widths > 0)
            n = torch.as_tensor(widths[selected], dtype=torch.long, device=prices.device)
            positions = torch.as_tensor(slot[lo:hi].astype(np.int64) + 1, device=prices.device)
            z, logz, residual = normalize(prices.index_select(0, positions), n)
            offsets[i + selected] = logz.cpu().numpy()
            worst = torch.maximum(worst, residual)
            z.cpu().numpy().tofile(f)
    singleton = np.diff(ptr) == 1
    require(
        np.array_equal(np.flatnonzero(slot < 0), ptr[:-1][singleton]) and (offsets[singleton] == 0).all(),
        "unpriced nontrivial exposure",
    )
    offsets[singleton] = np.nan
    error = float(worst)
    require(error < 1e-5 and path.stat().st_size == int(ptr[-1]) * len(ARMS) * 4, "probability leakage")
    np.savez(dst / "questions.npz", ptr=ptr, logz=offsets)
    return dict(
        sha=grammar.digest(path),
        questions=grammar.digest(dst / "questions.npz"),
        positions=int(ptr[-1]),
        singletons=int(singleton.sum()),
        max_probability_residual=error,
    )


def restore(p, doc, prior, measurements):
    path = checked(pilot.ROOT / "profile" / "profile.npz", prior["sha"])
    with np.load(path, allow_pickle=False) as data:
        held, intervals = data["values"], data["spans"]
    positions = np.concatenate([np.arange(a, b) for a, b in intervals])
    require(
        len(positions) == len(held)
        and np.array_equal(
            np.sort(np.r_[inputs.metadata(p)["tile"], inputs.metadata(doc)["tile"]]),
            np.arange(p["total"]),
        ),
        "crossed or incomplete input tiles",
    )
    ix = pilot.upload(positions)
    require(bool(measurements.index_select(0, ix).isnan().all()), "repeated score")
    measurements.index_copy_(0, ix, pilot.upload(held))


@torch.inference_mode()
def issue(dst):
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    t = pilot.timing()
    profile = inputs.read("profile", pilot.PROFILE)
    axes = inputs.read_axes(profile)
    doc = inputs.read("remaining", FEATURES)
    prior = pilot.read("profile", PREVIOUS)
    require(
        prior["features"] == doc["previous"] == pilot.PROFILE and doc["axes"] == profile["axes"],
        "incompatible price inputs",
    )
    coeff = pilot.coefficients()
    q, route, labels, models, queries, reused = pilot.encode(axes, dst, prior)
    law = pilot.upload(labels)
    loaded = pilot.timing()
    measurements, spans, active, error = pilot.stream("remaining", doc, axes, q, route, models, law, coeff)
    issued = pilot.timing()
    require(error < 1e-4 and len(spans) == doc["selected"], "channel decomposition or tile drift")
    del models, q, axes
    restore(profile, doc, prior, measurements)
    prices, ptr, slot = gather(measurements, law, coeff)
    del measurements
    result = write(dst, prices, ptr, slot)
    return dict(
        **result,
        queries=queries,
        reused=reused,
        observations=doc["measurements"],
        projected=active,
        channel_error=error,
        setup_s=loaded - t,
        price_s=issued - loaded,
        finalize_s=perf_counter() - issued,
        allocated=torch.cuda.max_memory_allocated() / 2**30,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
    )


if __name__ == "__main__":
    require(not ROOT.exists(), "existing partition")
    with TemporaryDirectory(dir=ROOT.parent) as folder:
        root = Path(folder) / "release"
        root.mkdir()
        with usage.Scope() as scope:
            stats = issue(root)
        grammar.stamp(
            root / "receipt.json",
            dict(binding=binding(), **stats, scope=scope.report(), usage=usage.process()),
        )
        root.rename(ROOT)
    print(stats, usage.process(), scope.report())
