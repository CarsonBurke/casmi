"""Freeze eight distinct guided offers per intervention before alias or label access."""

import argparse
import json

import numpy as np
from numba import njit

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import guided_fit_price as price
from scripts.discovery.refit_model_data import digest, require

ROOT = price.ROOT
io = price.io
ev = price.ev
EVIDENCE = "ede81e828b58fc9e059df3e95557d67752f19fff62ddc70ef0030ed80f2ef3b0"
KEEP = 8


@njit(cache=True)
def rank(ptr, rows, eq, native, evidence):
    chosen = np.full((len(ptr) - 1, KEEP), -1, np.int32)
    control = chosen.copy()
    combined = np.full(len(rows), -np.inf, np.float32)
    witness = np.zeros(len(rows), np.uint8)
    for j in range(len(chosen)):
        a, b = ptr[j], ptr[j + 1]
        position = {}
        last = {}
        unique = []
        for k in range(a, b):
            r = rows[k]
            if r not in position:
                position[r] = k
                last[r] = eq[k]
                unique.append(k)
                witness[k] = 1
            elif last[r] != eq[k]:
                last[r] = eq[k]
                witness[position[r]] += 1
        for k in unique:
            v = evidence[k]
            combined[k] = native[k] + 4.0 * (v[0] + v[1] + 0.4 * (v[2] + v[3])) + np.log(float(witness[k]))
        for arm in range(2):
            value = np.empty(len(unique), np.float32)
            for i, k in enumerate(unique):
                value[i] = -(combined[k] if arm == 0 else native[k])
            order = np.argsort(value, kind="mergesort")
            for n in range(min(KEEP, len(order))):
                k = unique[order[n]]
                if arm == 0:
                    chosen[j, n] = k
                else:
                    control[j, n] = k
    return chosen, control, combined, witness


def load(pin):
    doc = json.loads(checked(ROOT / "rank.json", pin).read_bytes())
    require(
        doc["program"] == digest(__file__) and doc["evidence"] == EVIDENCE and not doc["promotion"],
        "foreign rank",
    )
    return io.load(ROOT / "rank.npz", doc["payload"])


def issue(scope, pin):
    proof = json.loads(checked(ROOT / "prices.json", pin).read_bytes())
    doc = json.loads(checked(ROOT / "evidence.json", EVIDENCE).read_bytes())
    require(
        doc["program"] == digest(ev.__file__)
        and doc["products"] == ev.bits.PIN
        and not doc["promotion"]
        and proof["fit"] == price.teacher.OOF
        and proof["program"] == digest(price.__file__)
        and not proof["promotion"],
        "foreign teachers",
    )
    p = io.load(ROOT / "prices.npz", proof["payload"])
    e = io.load(ROOT / "evidence.npz", doc["payload"])
    x = ev.bits.products()
    ptr, rows = ev.incidence(x)
    require(
        all(np.array_equal(z.ptr, ptr) and np.array_equal(z.rows, rows) for z in (p, e)),
        "foreign product incidence",
    )
    ids = x.index.ravel()
    eq = np.repeat(np.arange(len(ids), dtype=np.int32) % 12, np.diff(x.ptr)[ids])
    chosen, control, combined, witness = rank(ptr, rows, eq, p.scores, e.evidence)
    take = chosen.reshape(-1, 2 * KEEP)
    live = take >= 0
    summary = {}
    for name, i in (("raw", control), ("coupled", chosen)):
        k = i[i >= 0]
        summary[name] = dict(
            offers=len(k),
            distinct=len(np.unique(rows[k])),
            native=float(p.scores[k].mean()),
            evidence=e.evidence[k].mean(0, dtype=np.float64).tolist(),
            consensus=int((witness[k] > 1).sum()),
        )
    summary["changed"] = int((chosen[:, 0] != control[:, 0]).sum())
    print(summary, flush=True)
    payload = io.save(
        ROOT / "rank.npz",
        product=np.where(live, rows[take], -1),
        native=np.where(live, p.scores[take], 0.0),
        combined=np.where(live, combined[take], 0.0),
        witness=np.where(live, witness[take], 0),
        equation=np.where(live, eq[take], -1),
        evidence=np.where(live[:, :, None], e.evidence[take], 0.0),
        control=np.where(control >= 0, rows[control], -1),
    )
    io.publish(
        ROOT / "rank.json",
        scope,
        program=digest(__file__),
        evidence=EVIDENCE,
        prices=pin,
        summary=summary,
        payload=payload,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pin")
    with usage.Scope() as scope:
        issue(scope, parser.parse_args().pin)
