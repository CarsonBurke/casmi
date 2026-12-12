"""Export and verify the NumPy-only prior packet without opening any grade.

All joins, component recovery and assignment of frozen coefficient rows
happen here, outside the live scorer. Run under cpujob from the repo root.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import process_time

import numpy as np
import polars as pl

from casmi.eval.transfer import checked
from casmi.metric import place
from casmi.usage import Scope, process
from scripts.discovery import arbitrate, choice_inputs, choice_observations, direct_issue
from scripts.posterior import prepare
from scripts.v34 import slate_judge_inputs
from scripts.v34 import slate_prior as prior
from scripts.v34 import slate_prior_inputs as archive
from scripts.v34 import slate_prior_route as stripped
from scripts.v34.slate_prior import require, sha
from scripts.v35 import prior_packet as live

ROOT = Path("data/tmp/v35_prior_packet_20261211")
PRIOR = "e1b477c981dcf444223bc7ff10d2451b9b55b800482afeea90fa260fe2a614d6"
ROUTE = "fbbbedfa021b6f728b81e8dbdb46bd64a3e549405424f7113a44229f7ce2ad6d"
SCHEMA = "casmi.v35.prior-packet-verification.v1"


def projection():
    """Recover only the named raw metadata for the original winning drawings."""
    meta, data = prior.load_with_receipt(PRIOR)
    ref = stripped.load(ROUTE)
    require(
        stripped.PARENT == PRIOR
        and tuple(prepare.PRIOR) == live.CATALOGUE
        and (*live.ROUTE, stripped.SEED) == stripped.ROUTE
        and prior.SOURCES == live.CHANNELS
        and list(archive.LIBRARIES) == meta["libraries"],
        "prior feature or selector order changed",
    )
    ids, _, _, table, _ = choice_inputs.inputs()
    require(
        choice_observations.slot_hash(table["uid"], table["mk"]) == meta["slots"]
        and sha("\n".join(ids).encode()) == meta["owners"]
        and ids.gather(data["owner"]).equals(table["uid"]),
        "changed drawing or owner order",
    )
    panel = slate_judge_inputs.panel_folds(ids)
    library = archive.library_folds(ids)
    for k, a in (("panel", panel), ("libraries", library)):
        require(prior.array_sha(a) == meta["selectors"][k], "changed coefficient selector")
    path = f"{prepare.SPLIT}/{prepare.TEST}/assembled_candidates.parquet"
    fields = [*live.CATALOGUE, *live.ROUTE]
    key = ["query_id", "metric_key"]
    raw = pl.read_parquet(
        checked(Path("data/tmp") / path, meta["inputs"][path]),
        columns=[*key, "route", "is_c3", *fields, stripped.SEED],
    )
    rows = table.select("metric_key", query_id="uid").join(
        raw, on=key, how="left", validate="m:1", maintain_order="left"
    )
    search = data["is_search"]
    require(
        np.array_equal(rows["route"].is_not_null().to_numpy(), search)
        and np.array_equal(rows["is_c3"].fill_null(1).to_numpy(), data["generated"]),
        "wrong proposal origin",
    )
    for k in (*fields, stripped.SEED):
        require(np.array_equal(rows[k].is_not_null().to_numpy(), search), f"missing {k}")
    columns = {k: rows[k].fill_null(0).to_numpy() for k in fields}
    columns["in_guided"] = np.maximum(
        columns["in_guided"], (rows["route"] == "guided").fill_null(False).to_numpy()
    )
    c, r = live.project(data["generated"], data["channel"], columns)
    seed = rows[stripped.SEED].fill_null(0).to_numpy()
    targets = {k: data[k] if k in data else ref[k] for k in live.CONTROLS}
    return data, targets, table["mk"].to_numpy(), panel, library, c, r, seed, meta["slots"]


def recover(x, value, *, generated):
    """Refine the exact residual equations on active curation columns to machine precision."""
    drop = stripped.ROUTE.index(stripped.SEED) if generated else None
    beta, proof = stripped.solve_coefficients(x, value, drop)
    require(proof["rank"] == x.shape[1], "rank-deficient prior")
    if generated:
        return np.delete(beta, drop)
    # Generated logits were published with rounded coefficients. Catalogue
    # logits retained the original binary64 values. No target is involved.
    active = beta != 0
    a = x[:, active]
    best = np.max(np.abs(value - x @ beta))
    for _ in range(5):
        candidate = beta.copy()
        candidate[active] += np.linalg.lstsq(a, value - x @ beta, rcond=None)[0]
        if np.array_equal(candidate, beta):
            break
        error = np.max(np.abs(value - x @ candidate))
        if error > best:
            break
        beta, best = candidate, error
    require(best < 1e-13, "catalogue precision lost")
    return beta


def packet(data, panel, c, r, seed):
    catalogue, route = [], []
    rows = panel[data["owner"]]
    for fold in range(5):
        db = (rows == fold) & ~data["generated"]
        gen = (rows == fold) & data["generated"] & data["is_search"]
        catalogue.append(recover(c[db], data["log_pi"][db], generated=False))
        route.append(recover(np.column_stack((r[gen], seed[gen])), data["log_pi"][gen], generated=True))
    sources = []
    for axis in ("panel", "libraries"):
        path = arbitrate.ROOT / "direct_issue" / f"full_{axis}.json"
        raw = path.read_bytes()
        require(sha(raw) == prior.PACKETS[axis], "source packet mismatch")
        doc = json.loads(raw)
        require(tuple(doc["features"]) == direct_issue.DIRECT, "wrong source feature order")
        cols = [doc["features"].index(k) for k in ("shared", "writer")]
        sources.append(np.asarray(doc["direct"])[:, cols])
    return live.pack(catalogue, route, *sources)


def issue(payload, data, panel, library, c, r, *, reverse=False):
    """The scorer sees one coherent coefficient model, never a per-slot fold column."""
    pin = sha(payload)
    results = {k: np.empty(len(c)) for k in live.CONTROLS}
    owner = data["owner"]
    elapsed = 0.0
    batches = 0
    for p, lib in np.unique(np.stack((panel, library), axis=1), axis=0):
        model = live.PriorIssuer(payload, pin, panel=int(p), library=int(lib))
        take = np.flatnonzero(((panel == p) & (library == lib))[owner])
        start = np.flatnonzero(np.r_[True, np.diff(owner[take]) != 0])
        if reverse:
            width = np.diff(np.r_[start, len(take)])
            take = take[np.repeat(2 * start + width - 1, width) - np.arange(len(take))]
        args = start, data["generated"][take], data["channel"][take], c[take], r[take]
        t = process_time()
        got = model.score(*args)
        elapsed += process_time() - t
        batches += 1
        for name in results:
            results[name][take] = got[name]
    return results, dict(cpu_s=elapsed, batches=batches)


def compare(data, keys, ref, got, c, r):
    """All within-owner metric placements and deterministic score-then-key orders."""
    owner = data["owner"]
    report = {}
    for name in live.CONTROLS:
        old, new = ref[name], got[name]
        err = float(np.max(np.abs(old - new)))
        require(err < 1e-10, f"prior discrepancy {name} {err}")
        if name in ("flat", "source", "source_library"):
            require(prior.array_sha(old) == prior.array_sha(new), f"source precision lost for {name}")
        a = np.lexsort((keys, -old, owner))
        b = np.lexsort((keys, -new, owner))
        i, j = a[a != b], b[a != b]
        if len(i):
            # Check the sole admissible exception independently of the
            # metric's wider tolerance. The live scorer cannot distinguish
            # equal inputs by the old BLAS row position.
            require(
                name in ("catalogue", "route", "balanced_route")
                and np.array_equal(owner[i], owner[j])
                and not data["generated"][i].any()
                and not data["generated"][j].any()
                and np.array_equal(c[i], c[j])
                and np.array_equal(r[i], r[j])
                and np.array_equal(new[i], new[j])
                and (np.nextafter(old[i], old[j]) == old[j]).all(),
                f"unexplained literal order difference in {name}",
            )
        changed = 0
        start = data["start"]
        for lo, hi in zip(start, np.r_[start[1:], len(owner)], strict=True):
            x, y = old[lo:hi], new[lo:hi]
            above, tie = place(x, x[:, None])
            new_above, new_tie = place(y, y[:, None])
            changed += int(np.count_nonzero((above != new_above) | (tie != new_tie)))
        report[name] = dict(
            max_abs=err,
            equal=int(np.count_nonzero(old == new)),
            placements_changed=changed,
            ordered_slots_changed=len(i),
            ordered_owners_changed=int(len(np.unique(owner[i]))),
            archived_order=prior.array_sha(a),
            order=prior.array_sha(b),
            prediction=prior.array_sha(new),
        )
    return report


def run():
    data, ref, keys, panel, library, c, r, seed, slots = projection()
    payload = packet(data, panel, c, r, seed)
    got, cost = issue(payload, data, panel, library, c, r)
    other, reverse_cost = issue(payload, data, panel, library, c, r, reverse=True)
    for name in live.CONTROLS:
        require(prior.array_sha(got[name]) == prior.array_sha(other[name]), f"{name} changes under reversal")
    summary = dict(
        schema=SCHEMA,
        issuer=sha(Path(live.__file__).read_bytes()),
        exporter=sha(Path(__file__).read_bytes()),
        packet=sha(payload),
        prior=PRIOR,
        route=ROUTE,
        slots=slots,
        owners=len(panel),
        keys=len(keys),
        direction="higher",
        allow_promotion=False,
        portable_live_average_graded=False,
        comparison=compare(data, keys, ref, got, c, r),
        bitwise_reversal=True,
    )
    for name, values in summary["comparison"].items():
        require(not values["placements_changed"], f"metric placements changed for {name}")
    return payload, summary, dict(issue=cost, reverse=reverse_cost)


def main(verify):
    with Scope() as scope:
        payload, summary, usage = run()
    if verify:
        raw = (ROOT / "receipt.json").read_bytes()
        require(sha(raw) == verify, "changed verification receipt")
        require(json.loads(raw)["contract"] == summary, "changed differential")
        require((ROOT / "prior.json").read_bytes() == payload, "changed prior packet")
    else:
        require(not ROOT.exists(), "already published")
        with TemporaryDirectory(dir=ROOT.parent) as tmp:
            stage = Path(tmp) / "sealed"
            stage.mkdir()
            (stage / "prior.json").write_bytes(payload)
            raw = (
                json.dumps(
                    dict(contract=summary, timing=usage, process=process(), scope=scope.report()),
                    indent=2,
                    sort_keys=True,
                    allow_nan=False,
                ).encode()
                + b"\n"
            )
            (stage / "receipt.json").write_bytes(raw)
            os.rename(stage, ROOT)
    print(json.dumps(dict(receipt=sha(raw), bytes=len(payload), **summary, timing=usage, process=process())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", help="Expected receipt SHA256 for read-only replay")
    main(parser.parse_args().verify)
