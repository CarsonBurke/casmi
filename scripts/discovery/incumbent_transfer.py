"""Literal, canonical fixed-support transfers from the historical W1 issuer.

Development diagnostics only. Run with cpujob from the repository root.
The interventions consume scores and proposal metadata. Truth and the exposed
family mask enter only the external grader, after every order has been fixed.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.replay import paired, require, roster
from casmi.eval.screen import PINS, anchors
from casmi.eval.transfer import checked
from casmi.receipt import file_digest
from casmi.usage import process
from scripts.discovery import arbitrate as arb
from scripts.discovery.arbitrate_sensitivity import PRIMARY, exclusion
from scripts.discovery.verify_arbiter import reconstruct
from scripts.posterior.domains import _design

ROOT = arb.DATA / "tmp/reach_vs_order_20261211"
SLOTS = arb.DATA / "tmp/kaggle_v8_composition_20261128/w1-refit-v2/writer-cpu/factorial/work"
LANES = (
    "508ea529714b835d94bd636b90ccb2fab9af7af720971dc3d6a1e649718d2a0e",
    "212d1de93c05c28fe74c42800cd9ef9fcb833d4e920b450164b699f40ea015ca",
    "54d3ff7c1832fb7bbfd7083dd0efbcd14e1acdf2a3fb0dc581be94773e7f2aab",
    "bd991d8c706d69adc93b2e51efa46310049b6d70938cb9ff564373a69740e246",
    "265491dcd72eeae7f096f263a9ee29a8de3a53124ca1243179c89008e61937c5",
    "a3b33ba508ac2f436af70da918866f1ba550318d691eafdca2eedcc4dc406c50",
    "dc018ae0974ad8d9ea9ee9fc22590f3fcb40f75e784975b85729859ea8860721",
)
BUNDLE = "d1679ad58d1d2b970c0a7cd47a8636f53707d23de3bf1e33ef807ce1bc8b3d99"
SLATES = "d32a5a1b8f1f7f44a57e4150acd731ecda9466af4cacfbe96b42c920abb7a40f"
ISSUED = "6536aa3185dd415cf4e40f8f641f2097caa4f6ee9e30907deb880296aea6396f"
VARIANTS = {"v13_raw_window": ("ship_raw", "ship_raw"), "v13_oracle": ("ship", "ship_oracle")}
SWITCH = ("base", "pattern", "hyp", "pattern_hyp", "member", "pattern_member", "within", "full")
CHANNELS = ("odds", "equal", "without_f0", "only_f0")
COMPONENTS = ("f0", "aprime", "q", "pmi")
K = 25


@dataclass
class Donor:
    order: list[str]
    hyp: set[str]
    evidence: dict[str, tuple[float, ...]]
    odds: float | None
    f0_term: float
    duplicates: int


def donor(rows, issued, f0_weight):
    """Read in descending score, ik14 ascending. Normalize before alias removal."""
    order, seen, hyp, evidence = [], set(), set(), {}
    mass, leader, dup = [0.0, 0.0], [None, None], 0
    count = [0, 0]
    for key, score, h, f0, a, q, pmi in rows:
        require(h is not None and math.isfinite(score), "invalid v13 row")
        if count[h] == 0:
            leader[h] = f0
        if count[h] < K:
            mass[h] += math.exp(score)
        count[h] += 1
        if not key:
            continue
        if key in seen:
            dup += 1
            continue
        seen.add(key)
        order.append(key)
        if h:
            hyp.add(key)
            evidence[key] = (f0, a, q, pmi)
    require(order[:K] == issued, "v13 literal top-25 mismatch")
    odds, term = None, 0.0
    if min(count) > 0:
        require(abs(sum(mass) - 1) < 1e-10 and min(mass) > 0, "v13 head mass invalid")
        odds = math.log(mass[1] / mass[0])
        if all(_finite(x) for x in leader):
            term = f0_weight * min(3.0, max(-3.0, (leader[1] - leader[0]) / 5))
    return Donor(order, hyp, evidence, odds, term, dup)


def _finite(x):
    return x is not None and math.isfinite(x)


def switches(base, historical):
    """Each switch changes one decision on the same shared slots, including the tail."""
    b = set(base)
    shared = [k for k in historical.order if k in b]
    pool = set(shared)
    pos = [i for i, k in enumerate(base) if k in pool]
    require(len(b) == len(base) and len(pos) == len(shared), "duplicate canonical key")
    sequences = [[base[i] for i in pos], shared]
    patterns = [[k in historical.hyp for k in seq] for seq in sequences]
    by_channel = [
        [[k for k in seq if (k in historical.hyp) == h] for h in (False, True)] for seq in sequences
    ]
    orders = {}
    for i, name in enumerate(SWITCH):
        queues = [iter(by_channel[(i >> 2) & 1][0]), iter(by_channel[(i >> 1) & 1][1])]
        order = base.copy()
        for idx, h in zip(pos, patterns[i & 1], strict=True):
            order[idx] = next(queues[h])
        orders[name] = order
    return orders


def component_orders(base, historical):
    """The same slots for each measured column. Missing evidence keeps the original rank."""
    evidence = historical.evidence
    ranks = {k: i for i, k in enumerate(historical.order)}
    measured = [i for i, k in enumerate(base) if k in evidence and _finite(evidence[k][0])]
    matched = [i for i in measured if all(_finite(x) for x in evidence[base[i]])]
    orders = {}
    for name, ix in [("f0_all", measured), ("v13_all", measured), ("v13_matched", matched)] + [
        (c, matched) for c in COMPONENTS
    ]:
        order = base.copy()
        selected = [base[i] for i in ix]
        if name.startswith("v13"):
            selected.sort(key=ranks.__getitem__)
        else:
            j = 0 if name == "f0_all" else COMPONENTS.index(name)
            # Stable sort so tied evidence preserves the recipient order.
            selected.sort(key=lambda key: -evidence[key][j])
        for i, key in zip(ix, selected, strict=True):
            order[i] = key
        orders[name] = order
    return orders, measured, matched


def price_orders(base, scores, db, historical):
    """Transplant four scalar log odds onto the recipient's own two channel distributions."""
    h = np.array([k not in db for k in base])
    if historical.odds is None or not h.any() or h.all():
        return dict.fromkeys(CHANNELS, base), False
    require(len(scores) == len(base) and (np.diff(scores) <= 0).all(), "invalid score order")
    offset = np.logaddexp.reduce(scores[h][:K]) - np.logaddexp.reduce(scores[~h][:K])
    result = {}
    for name, target in zip(
        CHANNELS,
        (historical.odds, 0.0, historical.odds - historical.f0_term, historical.f0_term),
        strict=True,
    ):
        # Stable across channels on ties. In-channel order is invariant.
        result[name] = [base[i] for i in np.argsort(-(scores + h * (target - offset)), kind="stable")]
    return result, True


def marginals(rr):
    """Two convex mixtures per Shapley contrast, preserving paired resampling."""
    contrasts = []
    for j, label in enumerate(("pattern", "hyp", "member")):
        active, inactive = f"on_{label}", f"off_{label}"
        arms = [(i, 1 / 6 if i.bit_count() == 1 else 1 / 3) for i in range(8) if not (i & (1 << j))]
        rr[active] = sum(p * rr[SWITCH[i | (1 << j)]] for i, p in arms)
        rr[inactive] = sum(p * rr[SWITCH[i]] for i, p in arms)
        contrasts.append((active, inactive))
    require(
        np.allclose(sum(rr[a] - rr[b] for a, b in contrasts), rr["full"] - rr["base"], atol=1e-14),
        "switches do not close",
    )
    return contrasts


def rr25(order, key):
    head = order[:K]
    return 1 / (1 + head.index(key)) if key in head else 0.0


def archive(qids):
    join = ["qid", "lane", "ik14", "member", "written"]
    ids = pl.Series(qids, dtype=pl.Int64).implode()
    bundle = checked(Path("configs/v13_v8contract_cleanlib_bundle.json"), BUNDLE)
    cfg = json.loads(bundle.read_bytes())["arm2_cross_channel"]
    require(cfg["channel_norm_k"] == K, "wrong odds denominator")
    weight = cfg["pi_weights"][cfg["pi_feature_names"].index("f0_hm_gap")]
    parts = []
    for lane, digest in enumerate(LANES):
        slot = checked(SLOTS / f"lane{lane}-v7fix_oof-actual/slot_fill.parquet", digest)
        parts.append(
            pl.scan_parquet(slot)
            .filter(pl.col("qid").is_in(ids))
            .with_columns(lane=pl.lit(lane, pl.Int8), pmi=pl.col("q") - pl.col("prior"), found=pl.lit(True))
            .select(*join, "f0", "a", "q", "pmi", "found")
            .collect()
        )
    features = pl.concat(parts)
    path = checked(ROOT / "v13_slates.parquet", SLATES)
    issued = pl.read_parquet(checked(ROOT / "v13_issued.parquet", ISSUED)).filter(pl.col("qid").is_in(ids))
    for label, (source, release) in VARIANTS.items():
        rows = (
            pl.scan_parquet(path)
            .filter((pl.col("variant") == source) & pl.col("qid").is_in(ids))
            .select(*join, "score", "mk")
            .collect()
            .join(features, on=join, how="left", validate="1:1")
            .sort(["qid", "score", "ik14"], descending=[False, True, False], nulls_last=True)
        )
        require(rows["found"].null_count() == 0, "missing v13 slot")
        tab = issued.filter(pl.col("variant") == release)
        verify = dict(tab.select("qid", "issued").iter_rows())
        require(len(verify) == tab.height, "duplicate receipt")
        rows = rows.select(
            "qid", "mk", "score", (~pl.col("member") | pl.col("written")).alias("h"), "f0", "a", "q", "pmi"
        )
        bounds = rows.group_by("qid", maintain_order=True).len()
        rows = rows.drop("qid")
        offset, donors = 0, {}
        for qid, size in bounds.iter_rows():
            require(qid in verify, "missing issued receipt")
            donors[qid] = donor(rows.slice(offset, size).iter_rows(), verify[qid], weight)
            offset += size
        # Empty post-window slates have no scored rows and cannot donate any rank.
        for qid in set(qids) - donors.keys():
            donors[qid] = donor((), verify.get(qid, []), weight)
        yield label, [donors[q] for q in qids]


def modern(ids, folds, primary):
    search = (
        pl.scan_parquet(checked(ROOT / "v32_rows.parquet", PINS["issued_keys"]))
        .filter((pl.col("is_alt_precursor_hyp") == 0) & pl.col("uid").is_in(ids.implode()))
        .select("uid", "mk", "score", "is_c3")
        .collect()
    )
    require(set(search["is_c3"].unique()) == {0, 1}, "invalid modern provenance")
    # A retrieved catalogue alias takes precedence over later generated aliases.
    by_uid = search.filter(pl.col("is_c3") == 0).group_by("uid").agg("mk")
    retrieved = {uid: set(keys) for uid, keys in by_uid.iter_rows()}
    keys, d = arb.design(ids, search.drop("is_c3"), arb.read_writer(ids))
    require(len(keys) == primary["n_keys"], "changed modern census")
    scores = reconstruct("global", d, primary["fits"], folds)
    require(np.isfinite(scores).all(), "unscored union")
    out = defaultdict(list)
    for lo, hi, uid in zip(d.start, np.r_[d.start[1:], len(keys)], ids, strict=True):
        for name, val in [("global", scores), ("v32", d.base), ("writer", d.writer)]:
            values = val[lo:hi]
            keep = np.flatnonzero(np.isfinite(values))
            idx = keep[np.lexsort((keys[lo:hi][keep], -values[keep]))]
            out[name].append((keys[lo:hi][idx].tolist(), values[idx], retrieved.get(uid, set())))
    return out


def grade(recipients, donors, truth):
    scores, events = defaultdict(list), defaultdict(list)
    for (keys, values, db), hist, answer in zip(recipients, donors, truth, strict=True):
        orders = switches(keys, hist)
        prices, active = price_orders(keys, values, db, hist)
        parts, measured, matched = component_orders(keys, hist)
        orders.update(prices, **parts)
        orders["v13"] = hist.order
        for name, order in orders.items():
            scores[name].append(rr25(order, answer))

        shared = set(keys).intersection(hist.order)
        events["shared_count"].append(len(shared))
        events["shared_hyp"].append(len(shared & hist.hyp))
        events["aliases"].append(hist.duplicates)
        events["active_price"].append(active)
        events["mixed_archive"].append(hist.odds is not None)
        events["f0_change"].append(active and hist.f0_term != 0)
        events["f0_choices"].append(len(measured) >= 2)
        events["matched_choices"].append(len(matched) >= 2)
        events["f0_answer"].append(len(measured) >= 2 and answer in {keys[i] for i in measured})
        events["matched_answer"].append(len(matched) >= 2 and answer in {keys[i] for i in matched})
        events["recipient"].append(answer in keys)
        events["donor"].append(answer in hist.order)
        events["shared_hyp_answer"].append(answer in shared and answer in hist.hyp)
    return {k: np.array(v) for k, v in scores.items()}, {k: np.array(v) for k, v in events.items()}


def decomposition(rr, events, mask):
    """On shared answers this residual measures the unshared distractors and their positions."""
    base, donor = events["recipient"], events["donor"]
    cells = {
        "shared": base & donor,
        "recipient_only": base & ~donor,
        "donor_only": ~base & donor,
        "neither": ~base & ~donor,
    }
    total = int(mask.sum())
    residual = rr["v13"] - rr["full"]
    data = {}
    for name, cell in cells.items():
        m = mask & cell
        data[name] = dict(
            n=int(m.sum()),
            base_sum=float(rr["base"][m].sum()),
            donor_sum=float(rr["v13"][m].sum()),
            residual=float(residual[m].sum() / total),
        )
    for name, flags in events.items():
        data[name] = int(flags[mask].sum())
    return data


def compare(recipients, donors, truth, families, cells, remove, anchors_):
    rr, events = grade(recipients, donors, truth)
    for k, expected in anchors_.items():
        require(np.allclose(rr[k], expected, atol=1e-12, rtol=0), f"changed {k} anchor")
    contrasts = marginals(rr)
    contrasts += [
        (k, "base")
        for k in (
            "v13",
            "full",
            "pattern",
            "hyp",
            "member",
            "within",
            *CHANNELS,
            *COMPONENTS,
            "v13_matched",
            "f0_all",
            "v13_all",
        )
    ]
    contrasts += [
        ("v13", "full"),
        ("odds", "equal"),
        ("odds", "without_f0"),
        ("only_f0", "equal"),
        ("aprime", "q"),
        ("v13_all", "f0_all"),
    ]
    result = paired(families, cells, rr, contrasts, draws=8192)
    result["support"] = {k: decomposition(rr, events, cells[k]) for k in ("v13_C1C2", "c3")}
    clean = {k: cells[k] & ~remove for k in ("v13_C1C2", "c3")}
    excluded = {k: {a: float(x[m].mean()) for a, x in rr.items()} for k, m in clean.items()}
    excluded["exact"] = {a: 0.85 * excluded["v13_C1C2"][a] + 0.15 * excluded["c3"][a] for a in rr}
    result["excluding_exposure_families"] = dict(
        n={k: int(v.sum()) for k, v in clean.items()}, scores=excluded
    )
    return result


def run():
    primary = json.loads(checked(arb.ROOT / "arbiter.json", PRIMARY).read_bytes())
    checked(Path(arb.__file__), primary["program"]["sha256"])
    require(primary["writer_release"] == arb.RELEASE, "changed writer")
    panel, masks = roster(arb.DATA)
    frame, qids = _design(arb.DATA, panel, masks)
    exact = masks["v13_C1C2"] | masks["c3"]
    rows = panel.filter(pl.Series(exact))
    families = frame[qids]["family"].to_numpy()
    require(len(rows) == 845 and len(set(families)) == 581, "changed owner population")
    ids = rows["uid"]
    path = arb.DATA / "tmp/v32_full_run_20261211/slates/eval_1012_v13cond/panel_meta.json"
    meta = json.loads(checked(path, PINS["panel_meta"]).read_bytes())
    folds = np.array([meta["uid_to_fold"][u] for u in ids])
    lists = modern(ids, folds, primary)
    truth = rows["truth_key"].to_list()
    refs = {k: v[exact] for k, v in anchors(arb.DATA, panel).items()}
    cells = {k: masks[k][exact] for k in ("v13_C1C2", "c3", "v13_C1", "v13_C2", "pub", "e180", "v13_C3")}
    anchors_ = {}
    for label, proposals in lists.items():
        arr = np.array([rr25(o, y) for (o, _, _), y in zip(proposals, truth, strict=True)])
        for k in ("v13_C1", "v13_C2", "v13_C1C2", "c3", "v13_C3"):
            mask = cells[k]
            require(abs(arr[mask].mean() - primary["scores"][k][label]) < 1e-12, f"changed {label} on {k}")
        anchors_[label] = arr
    require(np.allclose(anchors_["v32"], refs["v32"], rtol=0, atol=1e-12), "v32 issue mismatch")
    remove = exclusion(ids, families)
    report = dict(
        allow_promotion=False,
        program=file_digest(Path(__file__)),
        arbiter=PRIMARY,
        writer_release=arb.RELEASE,
        anchors={k: {name: float(a[m].mean()) for name, a in anchors_.items()} for k, m in cells.items()},
    )
    for variant, donors in archive(qids):
        report[variant] = {
            name: compare(
                lists[name],
                donors,
                truth,
                families,
                cells,
                remove,
                {"base": anchors_[name], "v13": refs[variant]},
            )
            for name in ("global", "v32")
        }
    report["usage"] = process()
    return report


if __name__ == "__main__":
    result = run()
    with (arb.ROOT / "incumbent_transfer.json").open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
    for variant in VARIANTS:
        for recipient in ("global", "v32"):
            scores = result[variant][recipient]["scores"]
            print(variant, recipient, "base, full, v13")
            for k in ("v13_C1C2", "c3", "exact"):
                print(k, [round(scores[k][name], 6) for name in ("base", "full", "v13")])
    print(result["usage"])
