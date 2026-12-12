"""Commit the evidence-ranked prefix at its actual owner-local physical positions."""

from __future__ import annotations

import argparse
import io
import json
from dataclasses import dataclass

import numpy as np

from casmi import usage
from scripts.discovery import motif_raw as raw
from scripts.discovery import observed_issue_rank as rank
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

NAMES = raw.issue.NAMES
FIELDS = {k: rank.FIELDS[k] for k in ("sid", "positions", "groups", "scores", "native")}
ROOT = raw.ROOT / "order"


@dataclass(frozen=True)
class Menu:
    sid: np.ndarray
    positions: np.ndarray
    groups: np.ndarray
    scores: np.ndarray
    native: np.ndarray

    @property
    def valid(self):
        return self.sid >= 0


def proof(bank, fit, tape):
    return dict(
        schema="casmi.motif.raw-order.v1",
        source=rank.binding(raw.ROLE, raw.PINS[0], tape, bank),
        issuer=data.digest(__file__),
        scores=data.digest(raw.__file__),
        fit=fit,
        arms=list(NAMES),
        policy="evidence",
        depth=rank.DEPTH,
        allow_promotion=False,
    )


def order(bank, layout, scores, skeleton, *, depth=rank.DEPTH, resolve=rank.witnesses):
    n = len(bank.ids)
    require(scores.shape == (len(NAMES), layout.offsets[-1]) and scores.dtype == np.float32, "wrong tape")
    shape = (len(NAMES), n, depth)
    out = {k: np.full(shape, -1 if np.issubdtype(dt, np.integer) else 0, dt) for k, dt in FIELDS.items()}
    routes = bank.search.routes
    probability = routes.probability[layout.routes]
    visible = routes.visible[layout.routes]
    mass = np.bincount(layout.owner, weights=probability, minlength=n)
    require(
        np.allclose(mass, (np.diff(layout.offsets) > 0).astype(float), rtol=0, atol=1e-9)
        and np.array_equal(visible, np.diff(layout.slot))
        and (probability > 0).all(),
        "changed formula priors",
    )
    shifts = np.log(probability) - np.log(visible)
    blocked = {}
    pending = {i: list(range(len(NAMES))) for i in range(n)}
    while pending:
        for i, arms in pending.items():
            lo, hi = layout.route_off[i : i + 2]
            a, b = layout.offsets[i : i + 2]
            offset = np.repeat(shifts[lo:hi], visible[lo:hi])
            for j in arms:
                adjusted = scores[j, a:b] + offset
                require(np.isfinite(adjusted).all(), "nonfinite projection")
                p = rank.prefix(adjusted, depth, blocked.get((j, i), ()))
                position = p + a
                g = lo + np.searchsorted(layout.slot[lo + 1 : hi + 1], position, side="right")
                slots = layout.starts[g] + position - layout.slot[g]
                for key, val in (
                    ("sid", bank.sid[slots]),
                    ("positions", position),
                    ("groups", routes.group[layout.routes[g]]),
                    ("scores", adjusted[p]),
                    ("native", scores[j, position]),
                ):
                    out[key][j, i, : len(p)] = val
                    out[key][j, i, len(p) :] = -1 if key in ("sid", "positions", "groups") else 0
        pending = {}
        duplicates, _ = rank.repeats(out["sid"].reshape(-1, depth), skeleton, resolve)
        for row, k in duplicates:
            j, i = divmod(row, n)
            hit = int(out["positions"][j, i, k] - layout.offsets[i])
            veto = blocked.setdefault((j, i), set())
            require(hit >= 0 and hit not in veto, "repeated alias exclusion")
            veto.add(hit)
            pending.setdefault(i, set()).add(j)
    return out, dict(
        removed=sum(map(len, blocked.values())), selected=[int((r >= 0).sum()) for r in out["sid"]]
    )


def load(bank, fit, tape, pin):
    doc = json.loads(rank.rel_issue._read(ROOT / "receipt.json", pin, 65536))
    require(doc["binding"] == proof(bank, fit, tape), "changed prefix inputs")
    shape = (len(NAMES), len(bank.ids), rank.DEPTH)
    blob = rank.rel_issue._read(ROOT / "menu.npz", doc["sha256"], 48 * int(np.prod(shape)) + 65536)
    with np.load(io.BytesIO(blob), allow_pickle=False) as f:
        arrays = {k: f[k] for k in FIELDS}
    for k, v in arrays.items():
        require(v.shape == shape and v.dtype == FIELDS[k], "changed prefix dimensions")
        v.flags.writeable = False
    return {name: Menu(**{k: v[j] for k, v in arrays.items()}) for j, name in enumerate(NAMES)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", required=True)
    parser.add_argument("--issue", required=True)
    opts = parser.parse_args()
    with usage.Scope() as scope:
        bank, layout, values = raw.tape(opts.issue, opts.fit)
        key = proof(bank, opts.fit, opts.issue)
        for name, pin in rank.KEY_TABLES.items():
            require(rank.catalogue.sha(rank.catalogue.ISO / f"{name}.npy") == pin, "different identity table")
        arrays, stats = order(bank, layout, values, rank.catalogue._read("skel"))
        require(key == proof(bank, opts.fit, opts.issue), "changed release")
        print("Ordered", rank.publish(ROOT, key, arrays, stats, scope), stats)
    print(usage.process(), scope.report())


if __name__ == "__main__":
    main()
