"""Paired negative and positive reference decisions on the exposed v13 archive."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import incumbent_transfer as archive
from scripts.discovery import observed_context_grade as common
from scripts.discovery import reference_v13 as prior
from scripts.discovery import v13_scalar_audit as audit
from scripts.discovery import writer_balanced as io
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.v33.masked_policy import opaque

ROOT = Path("data/tmp/discovery_reference_veto_20261212")
ARMS = ("base", "uniform", "product", "negative", "positive", "signed")
PAIRS = tuple((a, "base") for a in ARMS[1:])
measured = prior.measured


def offers(owners):
    panel = pl.read_parquet(
        checked(audit.hist.ROOT / "ledger.parquet", audit.hist.SHA), columns=["qid", "uid"]
    )
    mapping = {opaque(u): q for q, u in panel.iter_rows()}
    require(len(mapping) == len(owners) == 845 and set(mapping) == set(owners), "wrong owners")
    data = (
        pl.scan_parquet(checked(archive.ROOT / "v13_slates.parquet", archive.SLATES))
        .filter((pl.col("variant") == "ship_raw") & pl.col("qid").is_in(panel["qid"].implode()))
        .select("qid", "score", "ik14", "mk")
        .sort(["qid", "score", "ik14"], descending=[False, True, False])
        .collect()
    )
    require(not data["mk"].null_count() and data["score"].is_finite().all(), "incomplete offers")
    require((data["mk"].str.len_bytes() == 14).all(), "unexpected key length")
    ctl = pl.read_parquet(checked(archive.ROOT / "v13_issued.parquet", archive.ISSUED)).filter(
        pl.col("variant") == "ship_raw"
    )
    issued = dict(ctl.select("qid", "issued").iter_rows())
    counts = data.group_by("qid", maintain_order=True).len()
    starts = np.r_[0, counts["len"].to_numpy().cumsum(dtype=np.int64)]
    sl = {q: slice(starts[i], starts[i + 1]) for i, q in enumerate(counts["qid"])}
    score = np.full((len(owners), counts["len"].max()), -np.inf)
    keys = np.zeros(score.shape, "S14")
    words, values = data["mk"].to_numpy().astype("S14"), data["score"].to_numpy()
    for i, owner in enumerate(owners):
        q = mapping[owner]
        s = sl.get(q, slice(0, 0))
        row = words[s]
        require(
            row[:25].astype(str).tolist() == issued.get(q, []) and len(np.unique(row)) == len(row),
            "different release",
        )
        score[i, : len(row)] = values[s]
        keys[i, : len(row)] = row
    return score, keys


def measure(x, search, keys):
    q = prior.raw.match.acquisitions("history", search)
    n = prior.join(keys, x, q)
    near = np.abs(x.pmz[n.ri] - q.pmz[n.qi]) <= 1.0e-5 * q.pmz[n.qi]
    n.qi, n.ri, n.link = (a[near] for a in (n.qi, n.ri, n.link))
    relevant = np.bincount(n.link, minlength=len(n.owner)) > 0
    use = relevant[n.full_link]
    n.full_link, n.all_rows = n.full_link[use], n.all_rows[use]
    chosen = np.unique(n.all_rows)
    peaks = prior.raw.source._arrays(prior.metadata.panel_spectra.LIBRARY, prior.raw.source.PHYSICAL)
    old = SimpleNamespace(off=peaks.peak_off, mz=peaks.mz, power=peaks.intensity)
    off, x.mz, x.power = measured.packed(old, x.row[chosen])
    length = np.zeros(len(x.row), np.int64)
    length[chosen] = np.diff(off)
    x.off = np.r_[np.int64(0), length.cumsum()]
    denied, alignment = measured.evaluate(x, q, n)
    keep = denied[n.link] == 0
    s, r = n.qi[keep], n.ri[keep]
    active, link = np.unique(n.link[keep], return_inverse=True)
    values = np.empty((len(r), 6), np.float32)
    values[:, :4] = alignment[keep]
    values[:, 4] = (x.pmz[r] / q.pmz[s] - 1.0) * 1.0e6
    values[:, 5] = x.adduct[r] == q.adduct[s]
    require((values[:, :2] < 0.950001).all(), "copy survived")
    features = measured.model.encode(link, s, r, values, np.diff(q.native[0])[s], length[r])
    require(len(active) + np.count_nonzero(denied) == relevant.sum(), "missing contact")
    return dict(owner=n.owner[active], col=n.key[active], features=features), dict(
        cells=int(relevant.sum()), veto=int(np.count_nonzero(denied)), pairs=len(s)
    )


def policies(base, owner, col, features, weight):
    raw = features @ weight
    lr, _ = measured.model.access(owner, raw, len(base))
    yield base
    for power in (0.0, 1.0):
        yield prior.update(base, owner, col, lr, power)
    negative = np.clip(raw * 0.5, -2, 0) * (features[:, 19] > 0)
    positive = np.clip(raw * 0.5, 0, 2)
    for correction in (negative, positive, negative + positive):
        out = base.copy()
        out[owner, col] += correction
        yield out


def release():
    ROOT.mkdir(exist_ok=True)
    bands, reports = prior.load()
    search = prior.source.observed_search.load("history", prior.raw.release.PINS["history"][0])
    require(sha(search.ids) == reports["history"]["owners"], "wrong archive roster")
    base, keys = offers(search.ids)
    x, report = measure(bands["history"], search, keys)
    law = prior.source.control.issue.old
    weight = law.fit.load(law.FIT)["all_sources"]
    orders = []
    for values in policies(base, **x, weight=weight):
        require(np.array_equal(np.isfinite(values), keys != b""), "broken prices")
        idx = np.argsort(-values, kind="stable", axis=1)[:, :25]
        orders.append(np.take_along_axis(keys, idx, axis=1))
    payload = io.save(ROOT / "offers.npz", owners=search.ids, keys=keys, order=np.stack(orders), **x)
    print(report, int(np.isfinite(base).sum()), flush=True)
    return dict(
        payload=payload,
        report=report,
        profile=prior.PROFILE,
        archive=archive.SLATES,
        law=law.FIT,
        program=digest(__file__),
        arms=ARMS,
        positions=int(np.isfinite(base).sum()),
    )


def rr(hit):
    return np.where(hit.any(-1), 1 / (hit.argmax(-1) + 1), 0)


def grade(pin):
    doc = json.loads(checked(ROOT / "release.json", pin).read_bytes())
    require(doc["program"] == digest(__file__) and tuple(doc["arms"]) == ARMS, "different treatments")
    z = io.load(ROOT / "offers.npz", doc["payload"])
    d = audit.align(z.owners)
    truth = d["truth_key"].to_numpy().astype("S14")
    values = dict(zip(ARMS, rr(z.order == truth[None, :, None]), strict=True))
    require(np.array_equal(values["base"], d["v13_raw_window"].to_numpy()), "different v13 score")
    hit = z.keys == truth[:, None]
    valid = np.zeros_like(hit)
    valid[z.owner, z.col] = True
    covered = (valid & hit).any(1)
    rejection = rr(hit & ((~valid | hit).cumsum(1) <= 25))  # check compacted position below
    rank = 1 + np.sum((~valid) & (hit.cumsum(1) == 0), axis=1)
    require(np.array_equal(rejection > 0, hit.any(1) & (rank <= 25)), "broken replacement")
    reject = np.where(hit.any(1) & (rank <= 25), 1 / rank, 0)
    ceilings = dict(
        promote=np.where(covered, 1.0, values["base"]), reject=reject, both=np.where(covered, 1.0, reject)
    )
    masks = audit.cells(d)
    require(not (covered & ~masks["C1"]).any(), "unapproved positive")
    points, ci = common.intervals("history", d["merged_family"].to_numpy(), masks, values, PAIRS)
    w = np.where(masks["c3"], 0.15 / 238, 0.85 / 607)
    detail = {}
    for key, m in dict(
        all=masks["all"],
        C1=masks["C1"],
        C2=masks["C2"],
        c3=masks["c3"],
        supported=covered,
        leader=valid[:, 0],
        wrong_leader=valid[:, 0] & ~hit[:, 0],
    ).items():
        if m.any():
            detail[key] = dict(
                n=int(m.sum()),
                supported=int((m & covered).sum()),
                scores={k: float(v[m].mean()) for k, v in (values | ceilings).items()},
                changes={
                    k: [int((v[m] > values["base"][m]).sum()), int((v[m] < values["base"][m]).sum())]
                    for k, v in values.items()
                },
            )
    maxes = {k: float(w @ v) for k, v in ceilings.items()}
    print(points, maxes, flush=True)
    return dict(lock=pin, scores=points, ceilings=maxes, detail=detail, ci=ci)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pin")
    args = parser.parse_args()
    with usage.Scope() as scope, threadpool_limits(limits=1):
        if args.pin:
            io.publish(ROOT / "grade.json", scope, **grade(args.pin))
        else:
            io.publish(ROOT / "release.json", scope, **release())
