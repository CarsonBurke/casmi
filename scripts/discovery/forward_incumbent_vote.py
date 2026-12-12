"""Answer-free peak and Forward consensus challenge on archived v13 leaders."""

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from scripts.discovery import forward_incumbent as f

PINS = dict(
    w1="6746bd7cad5a5232903c8b47ee9a242c7ab0ce3ab69c7533f292fbc4e6505793",
    h1="255a7b284495d7bc59cd04ffac9ed4c5040263f642bf223722f243c4eff2405a",
    np500="5506faa30f0efb4a1e3053d50cd8d727c7c75d6ed0a5e09f97726c85b7d60d80",
)
ISO = f.TMP / "isodiff_v3_fwd6v2_20261206/eval_clean_k16_v4/isodiff_scores"
COLS = ["fwd45_eff", "fwd5_eff", "fwd6_eff"]


def votes(slots, role, module):
    frame = module.add_bilat_forward_column(slots.filter(~pl.col("written")), group=["qid", "formula"])
    votes = {}
    listed = np.flatnonzero(~slots["written"].to_numpy())
    for name in [*COLS, f.FWD]:
        z = module.z_within_group(frame, name, clip_val=4.5)
        z = np.where(np.isfinite(frame[name].to_numpy()), z, np.nan)
        votes[name] = np.full(len(slots), np.nan)
        votes[name][listed] = z
    y = pl.read_parquet(f.checked(ISO / (role + ".parquet"), PINS[role]))
    iso = slots.select(*f.KEYS).join(
        y.cast({"qid": slots.schema["qid"]}), on=f.KEYS, how="left", validate="m:1", maintain_order="left"
    )
    votes["iso"] = np.where(
        iso["isodiff_v3_gate"].to_numpy() > 0, 0.35 * iso["isodiff_v3_delta"].to_numpy(), np.nan
    )
    return votes


def challenge(owner, key, tie, score, group, listed, evidence):
    ranked = f.exposed.challenge.ordered(owner, key, tie, score)
    sizes = np.bincount(owner[ranked])
    start = sizes.cumsum() - sizes
    head = ranked[np.arange(len(ranked)) - start[owner[ranked]] < 15]
    keep = head[listed[head]]
    _, first, axis = np.unique(group[keep], return_index=True, return_inverse=True)
    a = keep[first[axis]]
    b = keep
    valid = (a != b) & (score[a] > score[b])
    a, b = a[valid], b[valid]
    diffs = {name: z[b] - z[a] for name, z in evidence.items()}
    triple = np.minimum.reduce([diffs[k] for k in COLS])
    majority = np.where(np.isfinite(triple), diffs[f.FWD], np.nan)
    arms = dict(
        native=majority, triple=triple, iso=diffs["iso"], confirmed=np.where(diffs["iso"] > 0, triple, np.nan)
    )
    result, counts = {}, {}
    for name, advantage in arms.items():
        surplus = advantage - (score[a] - score[b])
        accept = np.flatnonzero(surplus > 1e-10)
        by_strength = accept[np.argsort(-surplus[accept], kind="stable")]
        _, idx = np.unique(a[by_strength], return_index=True)
        chosen = by_strength[idx]
        p, q = a[chosen], b[chosen]
        out = score.copy()
        out[p], out[q] = score[q], score[p]
        result[name] = out
        counts[name] = dict(
            pairs=int(np.isfinite(advantage).sum()),
            swaps=len(chosen),
            owners=len(np.unique(owner[p])),
            first=int((p == ranked[start[owner[p]]]).sum()),
        )
    return result, counts


def run(role, module):
    slots, owner, key, truth, family, cells, base = f.inputs(role)
    tie = slots["ik14"].to_numpy().astype("S14")
    group = slots.select(pl.struct("qid", "formula", "member").rank("dense")).to_series().to_numpy()
    result, counts = challenge(
        owner, key, tie, base, group, ~slots["written"].to_numpy(), votes(slots, role, module)
    )
    grade = f.exposed.challenge
    rr = {}
    for name, score in {"base": base, **result}.items():
        order = grade.ordered(owner, key, tie, score)
        rr[name] = grade.credit(grade.rank_of(owner, key, truth, order))
        if name in counts:
            counts[name].update(
                rescue=int(((rr["base"] < 1) & (rr[name] == 1)).sum()),
                spoil=int(((rr["base"] == 1) & (rr[name] < 1)).sum()),
            )
    pairs = [(k, "base") for k in result] + [("triple", "native"), ("confirmed", "triple")]
    points, ci = f.context.intervals("history" if role == "w1" else "prospective", family, cells, rr, pairs)
    print(role, points, counts, flush=True)
    return dict(points=points, ci=ci, counts=counts)


if __name__ == "__main__":
    with f.usage.Scope() as scope, threadpool_limits(limits=1):
        (module, _), _, _ = f.exposed.prefix.legacy.readers()
        reports = {r: run(r, module) for r in PINS}
    f.archive.publish(
        f.ROOT / "vote.json",
        scope,
        code=f.digest(__file__),
        base=f.digest(f.__file__),
        pins=PINS,
        reports=reports,
        allow_evaluation=False,
        allow_promotion=False,
    )
