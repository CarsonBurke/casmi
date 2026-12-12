"""Non-fitted exposure adjustments to a single market of priced structure hypotheses."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.special import logit, logsumexp
from threadpoolctl import threadpool_limits

from casmi import usage
from casmi.inverse import analog_memory_odds as model
from casmi.inverse import completion_hazard
from scripts.discovery import analog_memory_convergence_release as convergence
from scripts.discovery import analog_memory_exchange_release as physical
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = convergence.issue.ROOT.parent / "odds"
ORDER = convergence.issue.ORDER
PREVIOUS = convergence.issue.source.PIN
SINGLE = ("flat", *model.LAWS, "contact_plus", "conditional", "low", "high")
BOTH = ("poisson", "geometric", "remote", "contact_plus")
ARMS = (*SINGLE, *("combined_" + k for k in BOTH))


def binding():
    return dict(
        order=PREVIOUS,
        convergence=convergence.PIN,
        exposures=physical.PINS,
        arms=list(ARMS),
        producer=data.digest(__file__),
        source={
            x.__name__: data.digest(x.__file__)
            for x in (model, ORDER, ORDER.projection, completion_hazard, convergence, physical)
        },
        promotion=False,
    )


def prices(role, fields, rows, after):
    p = physical.load(role)
    db = rows["db"]
    previous = rows["logits"][ORDER.ARMS.index("completion"), :, :128]
    current = rows["logits"][ORDER.ARMS.index("contact"), :, 128:]
    live = np.isfinite(current)
    require(
        np.array_equal(p["logits"], np.column_stack((db, current)))
        and np.array_equal(fields[:, :, 0][:, 128:] > 0, live),
        "unaligned convergence",
    )
    h = ORDER.projection.metadata(convergence.issue.source.H, role)
    require(
        np.array_equal(h["owners"], p["owners"]) and np.array_equal(rows["h"], h["slots"]),
        "changed private menu",
    )
    prior = logit(ORDER.PRIORS[0])
    prior_db = np.where(np.isfinite(db), db - p["effect"][:, :128], -np.inf)
    offset = logsumexp(prior_db, axis=1, keepdims=True)
    mask = rows["alias"][:, 128:]

    def law(name):
        price = h["before"][ORDER.projection.LAWS.index(name)] + prior + after + offset
        return np.where(live, price, -np.inf)

    expected = law("contact")
    require(
        np.allclose(expected[live], current[live], atol=2e-6, rtol=1e-7),
        "reconstructed policy did not match contact prices",
    )
    require((mask[live] >= 0).all(), "active denied slot")
    shift = model.centered(model.evidence(fields), db, live, p["group"])
    flat = law("flat")
    views = dict(flat=flat)
    views.update({k: flat + v for k, v in zip(model.LAWS, shift, strict=True)})
    views["contact_plus"] = current + shift[0]
    views["conditional"] = model.preserve(flat, views["poisson"])
    views["low"] = views["poisson"] + logit(0.005) - prior
    views["high"] = views["poisson"] + logit(0.15) - prior
    require(
        tuple(views) == SINGLE and all(np.array_equal(np.isfinite(x), live) for x in views.values()),
        "changed proposal support",
    )
    # Preserve one metric identity per market. Only the novel route changes
    # its price. A common answer in two proposal paths receives one entry.
    result = np.full((len(ARMS), *rows["alias"].shape), -np.inf)
    result[: len(views), :, 128:] = np.stack(list(views.values()))
    for name in BOTH:
        pair = np.column_stack((previous, views[name]))
        result[ARMS.index("combined_" + name)] = np.stack(
            [completion_hazard.distinct(x, a) for x, a in zip(pair, rows["alias"], strict=True)]
        )
    official = rows["logits"][ORDER.ARMS.index("flat"), :, 128:]
    stats = dict(
        rows=int(live.sum()),
        different_flat_mask=int((np.isfinite(official) != live).sum()),
        identity=data.sha(rows["alias"]),
        owners=data.sha(p["owners"]),
        peak=np.max(shift[:, live], axis=1).tolist(),
        sole={k: int((v.max(1) > db.max(1)).sum()) for k, v in views.items()},
    )
    return result, stats


def issue(scope):
    spec = binding()
    require(not ROOT.exists(), "repeated projection")
    fixed = ORDER.load(PREVIOUS)
    evidence = convergence.load()
    effects, doc = ORDER.pricing.load(ORDER.PRICES)
    require(
        evidence.order == PREVIOUS and doc["binding"]["projection"] == convergence.issue.source.H,
        "unmatched physical price",
    )
    data_out = {}
    stats = {}
    for role in ORDER.ROLES:
        rows = {k.removeprefix(role + "_"): v for k, v in fixed.items() if k.startswith(role + "_")}
        result, report = prices(role, evidence.values[convergence.ROLES[role]], rows, effects[role][0])
        data_out[role] = result
        stats[role] = report
        print(role, report, flush=True)
    require(binding() == spec, "changed recipe")
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        stage = Path(tmp) / "issue"
        stage.mkdir()
        np.savez(stage / "order.npz", **data_out)
        receipt = dict(
            header=spec,
            stats=stats,
            sha256=data.digest(stage / "order.npz"),
            process=usage.process(),
            scope=scope.report(),
        )
        (stage / "receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        stage.rename(ROOT)
    print(data.digest(ROOT / "receipt.json"))


def load(pin):
    require(
        ROOT.resolve() == Path.cwd() / ROOT
        and {p.name for p in ROOT.iterdir()} == {"receipt.json", "order.npz"}
        and all(p.is_file() and not p.is_symlink() and p.stat().st_nlink == 1 for p in ROOT.iterdir()),
        "unknown market",
    )
    raw = (ROOT / "receipt.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == pin, "different odds")
    doc = json.loads(raw)
    require(binding() == doc["header"], "modified law")
    with (ROOT / "order.npz").open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == doc["sha256"], "damaged market")
        f.seek(0)
        with np.load(f, allow_pickle=False) as z:
            return dict(z), doc["stats"]


if __name__ == "__main__":
    with usage.Scope() as scope, threadpool_limits(limits=1):
        issue(scope)
    print(usage.process(), scope.report())
