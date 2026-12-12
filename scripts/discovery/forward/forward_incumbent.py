"""Reprice a fixed share of v13 Forward with signed historical peak and ensemble channels."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import atom_local_two_grade as exposed
from scripts.discovery import observed_context_grade as context
from scripts.discovery import v13_weights_replay as w1
from scripts.discovery import writer_balanced as archive
from scripts.discovery.refit_model_data import digest, require

TMP = Path("data/tmp")
ROOT = TMP / "discovery_forward_incumbent_20261212"
PEAK = TMP / "casreadout_v1_20261127"
ENS = TMP / "ideate_system_20261128/forward-ensemble-v81"
LANES = TMP / "kaggle_v8_composition_20261128/w1-features-fwdens"
FWD = "fwd_v13_family"
KEYS = ["qid", "ik14"]
PINS = {
    "w1": (
        "5ff6cc6646171d786902a7de867ccaad40c933fab14114be46c02b6ec18259eb",
        "5fbdb484a4fc88598ea283854ccaadf4d8fcd895e70547122636d8f3430990b0",
        "3594ffe593190bfc82a17fab9fa2f2e82de84edf7bc6e26281bf86449af5dc6d",
        "d94feefe0df72132ed12d230b8daeea2e7413bda37db064ba95518cd6d59d3f2",
    ),
    "h1": (
        "9534e80c36216131130ac9f9b23a280e4fb2c4e28f979b9eb6cbd628ab68990e",
        "c2b2efa90c84de940c6e985c5dfd445b62221777148907e94bbff5977e02b3cf",
        "0cb1fd54cc347fc70e44861ac0a046a0c866f4ba60711cc353d8b20ce1c3313a",
    ),
    "np500": (
        "e3bccab8f2fad762eaf6840ea65241e76f165a4e9bb76b9fb43705fd514f3527",
        "319d9c827a46d1f5aefbb049d5603d77cb9b94b54440e812191b2b68a1734472",
        "cc4695836d44877d4fc31cdf37a719f3b19ff3a83ca68aa4c2b42fead8dd42ed",
    ),
}
ARMS = ("stock", "rich", "minor", "paired", "ensemble")


def attach(role, slots):
    pins = PINS[role]
    panel = "w1_oof" if role == "w1" else role + "-k128"
    name = panel + "_readout.parquet"
    rich = pl.read_parquet(checked(PEAK / "stage1b" / name, pins[0]))
    minor = pl.read_parquet(checked(PEAK / "stage1c_minor" / name, pins[1]))
    require(rich.select(*KEYS, "fwd_ll").equals(minor.select(*KEYS, "fwd_ll")), "different peak order")
    peaks = rich.select(*KEYS, stock="fwd_ll", rich="ro_v40_rich_posonly").with_columns(
        minor=minor["ro_v40_minor_log_posonly"]
    )
    paths = (
        [LANES / f"lane-{i}/fwd_ens_ll.parquet" for i in (0, 2)]
        if role == "w1"
        else [ENS / f"{panel}-features.parquet"]
    )
    z = pl.concat(
        [
            pl.read_parquet(checked(path, pin), columns=KEYS + ["fwd_v4_stock_ll", "fwd_ens_ll"])
            for path, pin in zip(paths, pins[2:], strict=True)
        ]
    ).select(*KEYS, paired="fwd_v4_stock_ll", ensemble="fwd_ens_ll")
    for table in (peaks, z):
        slots = slots.join(
            table.cast({"qid": slots.schema["qid"]}),
            on=KEYS,
            how="left",
            validate="m:1",
            maintain_order="left",
        )
    for arm, ref in (("rich", "stock"), ("minor", "stock"), ("ensemble", "paired")):
        require(np.array_equal(np.isfinite(slots[arm].to_numpy()), np.isfinite(slots[ref].to_numpy())), arm)
    return slots


def blend(work, group, arm):
    """Preserve coverage and finite-overlap mean exactly. Match native sample standard deviation."""
    ok = pl.col(FWD).is_finite() & pl.col(arm).is_finite()
    x, y = (pl.when(ok).then(pl.col(k)) for k in (FWD, arm))
    sx, sy = (z.std().over(group) for z in (x, y))
    scaled = x.mean().over(group) + (y - y.mean().over(group)) * (sx / sy)
    return work.with_columns(
        pl.when(ok & (sx > 1e-10) & (sy > 1e-10))
        .then(0.65 * x + 0.35 * scaled)
        .otherwise(pl.col(FWD))
        .alias(FWD)
    )


def inputs(role):
    if role == "w1":
        panel = w1.load_panel()
        qid = panel["qid"].to_numpy()
        slots, saved = w1.offers(qid)
        c3 = panel["masked_c3"].to_numpy()
        cells = dict(all=np.ones(len(c3), bool), c3=c3, v13_C1C2=~c3)
        family = panel["merged_family"].to_numpy()
        owner = np.searchsorted(qid, slots["qid"].to_numpy())
        key = saved["mk"].to_numpy().astype("S14")
        expected = saved["score"].to_numpy()
    else:
        x = exposed.local.incumbent(role)
        panel, family, _ = exposed.labels(role, x)
        cells = {}
        slots = exposed.prefix.features(role)
        require(
            slots.select(exposed.prefix.literal.slots(role).columns).equals(
                exposed.prefix.literal.slots(role)
            ),
            "panel",
        )
        slots = slots.drop("smiles")
        owner, key, expected = x.owner, x.key, x.score
        require(np.array_equal(slots["qid"].to_numpy(), x.qid[owner]), "wrong owners")
    truth = panel["truth_key"].to_numpy().astype("S14")
    return slots, owner, key, truth, family, cells, expected


def diagnostic(slots, owner, key, truth, native, results, names):
    """Compare truth and hardest covered v13 competitor in the same formula and origin."""
    baseline = results["base"]
    ok = np.isfinite(slots[names[0]].to_numpy()) & np.isfinite(native) & ~slots["written"].to_numpy()
    idx = np.flatnonzero(ok)
    group = slots.select(pl.struct("qid", "formula", "member").rank("dense")).to_series().to_numpy()
    ordered = idx[np.lexsort((idx, -baseline[idx], owner[idx]))]
    hit = key[ordered] == truth[owner[ordered]]
    positive = ordered[hit]
    _, first = np.unique(owner[positive], return_index=True)
    positive = positive[first]
    rivals = ordered[~hit]
    best = np.full(len(slots) + 1, -1)
    _, first = np.unique(group[rivals], return_index=True)
    best[group[rivals[first]]] = rivals[first]
    other = best[group[positive]]
    found = other >= 0
    a, b = positive[found], other[found]
    require(len(a) > 0 and np.array_equal(owner[a], owner[b]), "no rivals")
    gap = baseline[a] - baseline[b]
    near = np.abs(gap) <= np.log(3)
    out = dict(
        covered=len(idx),
        owners=len(np.unique(owner[idx])),
        truth=len(positive),
        pairs=len(a),
        near=int(near.sum()),
        near_base_wins=int((near & (gap > 0)).sum()),
    )
    for name, score in {
        "native": native,
        "base": baseline,
        **{k: slots[k].to_numpy() for k in names},
    }.items():
        d = score[a] - score[b]
        after = results.get(name, baseline)
        shift = after[a] - after[b] - gap
        out[name] = dict(
            wins=int((d > 0).sum()),
            ties=int((d == 0).sum()),
            near_wins=int((near & (d > 0)).sum()),
            novel=int(((gap < 0) & (d > 0)).sum()),
            contradict=int(((gap > 0) & (d < 0)).sum()),
            near_shift=float(shift[near].mean()) if near.any() else None,
            native_r=float(np.corrcoef(native[a] - native[b], d)[0, 1]),
        )
    return out


def run(role, module, bundle, weights):
    slots, owner, key, truth, family, cells, expected = inputs(role)
    stage = attach(role, slots)
    tie = slots["ik14"].to_numpy().astype("S14")
    original = module.add_bilat_forward_column
    native = original(stage, group=["qid", "formula"])[FWD].to_numpy()
    scores, rr, moves = {}, {}, {}
    challenge = exposed.challenge
    before = challenge.ordered(owner, key, tie, expected)

    def evaluate(frame):
        if role == "w1":
            return module.score_bundle(frame, bundle, weights, arm="arm2")[0]
        return exposed.prefix.v13_replay.score_by_owner(module, frame, bundle, weights)[0]

    for name in ("base", *ARMS):
        if name == "base":
            score = evaluate(slots)
        else:

            def upgraded(df, *, group, arm=name, **kwargs):
                return blend(original(df, group=group, **kwargs), group, arm)

            with patch.object(module, "add_bilat_forward_column", upgraded):
                score = evaluate(stage)
        require(np.isfinite(score).all(), "nonfinite")
        order = challenge.ordered(owner, key, tie, score)
        if name == "base":
            require(np.array_equal(order, before) and np.max(abs(score - expected)) < 1e-8, "baseline")
        scores[name] = score
        rr[name] = challenge.credit(challenge.rank_of(owner, key, truth, order))
        moves[name] = dict(
            rescue=int(((rr["base"] < 1) & (rr[name] == 1)).sum()),
            spoil=int(((rr["base"] == 1) & (rr[name] < 1)).sum()),
            changed=int((rr["base"] != rr[name]).sum()),
        )
        print(role, name, round(float(rr[name].mean()), 6), moves[name], flush=True)
    contrasts = [(a, "base") for a in ARMS] + [
        ("minor", "stock"),
        ("rich", "stock"),
        ("minor", "rich"),
        ("ensemble", "paired"),
    ]
    points, ci = context.intervals("history" if role == "w1" else "prospective", family, cells, rr, contrasts)
    return dict(
        points=points,
        ci=ci,
        moves=moves,
        owners=len(truth),
        slots=len(stage),
        peaks=diagnostic(stage, owner, key, truth, native, scores, ARMS[:3]),
        ensemble=diagnostic(stage, owner, key, truth, native, scores, ARMS[3:]),
    )


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    with usage.Scope() as scope, threadpool_limits(limits=1):
        (module, bundle), _, weights = exposed.prefix.legacy.readers()
        reports = {r: run(r, module, bundle, weights) for r in PINS}
    archive.publish(
        ROOT / "grade.json",
        scope,
        code=digest(__file__),
        pins=PINS,
        reports=reports,
        allow_evaluation=False,
        allow_promotion=False,
    )
