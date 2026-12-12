"""Independent fixed-ranking judge for the Direct and assembly development policies.

Authenticate the whole menu, signed owner axis and both incumbent rankings
before opening any answers. Emit aggregates only. No fitting or promotion.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.replay import require
from casmi.usage import Scope, process

POLICY = Path("data/tmp/discovery_system_policy_20261211")
ASSEMBLY = Path("data/tmp/discovery_system_assembly_20261211")
OUTPUT = Path("data/tmp/discovery_system_grade_20261211")
SCHEMA = "casmi.discovery.system.v1"
PRIOR = "e1b477c981dcf444223bc7ff10d2451b9b55b800482afeea90fa260fe2a614d6"
OBSERVATIONS = "bff0a7d0724de333a5fec112258e70df6c05ee443d8d8be71a2d4627e147c51d"
SLOTS = "1cf1dad892570a00198bd3e2438dae51bab089320c4846d6294d7433569f224c"
OWNERS = "c5d032dfa86217f31fb9e7053628bb9932bdaa80b95baaefa83b2f5e0335f52e"
ASSEMBLY_SOURCES = dict(
    order_sha256="a3e26f59e7a3cf978eaf7d5e9309be54b4f668dc3b240e8fa14d3f60a30af051",
    query="527e90bf7f1462c9aab735eee377608f2a2b5bff9b8db4fa5d405f1666d14a8e",
    masks="63d2ead3ec12c34a8ccab1a0f992de1dfd257d17b689feb4d0439a460d1ffe77",
)
N, DEPTH, DRAWS = 845, 25, 8192
CONTROLS = ("direct", "direct_library")
ARMS = (*CONTROLS, "assembly", "mixture", "mixture_library", "confirm", "new_only", "tail", "interleave")
V13 = "v13_raw_window"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def verified_bytes(path, expected):
    raw = path.read_bytes()
    require(sha(raw) == expected, f"changed source {path}")
    return raw


def unique(pairs):
    require(len(pairs) == len(dict(pairs)), "repeated receipt field")
    return dict(pairs)


def validate_rankings(keys, n):
    require(keys.dtype.kind == "U" and keys.shape == (n, DEPTH), "wrong ranking shape or dtype")
    blank = keys == ""
    require(not (blank[:, :-1] & ~blank[:, 1:]).any(), "interior null rank")
    sort = np.sort(keys, axis=1)
    require(not ((sort[:, 1:] == sort[:, :-1]) & (sort[:, 1:] != "")).any(), "repeated canonical key")
    require(all(re.fullmatch("[A-Z]{14}", k) for k in np.unique(keys[~blank])), "invalid metric key")


def unpack(meta, blob, n=N, owners=OWNERS):
    arms = meta["arms"]
    require(
        meta["schema"] == SCHEMA and meta["allow_promotion"] is False and meta["slots"] == SLOTS,
        "wrong system receipt",
    )
    require(
        arms == list(ARMS)
        and meta["assembly_file"] == "top25"
        and re.fullmatch("[0-9a-f]{64}", meta["assembly"]),
        "unbound arms",
    )
    require(sha(blob) == meta["predictions"], "prediction checksum mismatch")
    with np.load(io.BytesIO(blob), allow_pickle=False) as data:
        require(data.files == ["uid", *arms], "unordered, missing or extra predictions")
        uid = data["uid"]
        require(
            uid.shape == (n,)
            and uid.dtype.kind == "U"
            and uid.tolist() == sorted(set(uid))
            and sha("\n".join(uid).encode()) == owners,
            "wrong owner axis",
        )
        predictions = {k: data[k] for k in arms}
    for keys in predictions.values():
        validate_rankings(keys, n)
    return uid, predictions


def read_release(digest):
    require(re.fullmatch("[0-9a-f]{64}", digest), "invalid receipt digest")
    raw = (POLICY / "receipt.json").read_bytes()
    require(sha(raw) == digest, "unknown release")
    meta = json.loads(raw, object_pairs_hook=unique)
    uid, arms = unpack(meta, (POLICY / "predictions.npz").read_bytes())
    return meta, uid, arms


def order(start, keys, score):
    """Use the portable tie convention on every retained key before taking rank 25."""
    require(
        start.ndim == 1
        and start.dtype.kind == "i"
        and score.dtype.kind == "f"
        and keys.ndim == 1
        and len(start) > 0
        and start[0] == 0
        and start[-1] < len(keys)
        and (start[1:] > start[:-1]).all()
        and score.shape == keys.shape
        and np.isfinite(score).all(),
        "invalid incumbent slots",
    )
    result = np.full((len(start), DEPTH), "", dtype="U14")
    for i, (a, b) in enumerate(zip(start, np.r_[start[1:], len(keys)], strict=True)):
        row = keys[a:b]
        require(
            len(set(row)) == len(row) and all(re.fullmatch("[A-Z]{14}", k) for k in row),
            "invalid Direct support",
        )
        chosen = np.lexsort((row, -score[a:b]))[:DEPTH]
        result[i, : len(chosen)] = row[chosen]
    return result


def check_controls(uid, rankings):
    # This branch depends on historical proposals and signed logits only.
    from scripts.discovery import choice_observations as observed
    from scripts.v34 import slate_prior
    from scripts.v34.slate_judge_reference import _proposals

    ids = pl.Series("uid", uid)
    keys, union, _, generated, slots = _proposals(ids)
    d = slate_prior.load(PRIOR)
    with np.load(io.BytesIO(verified_bytes(observed.TARGET, OBSERVATIONS)), allow_pickle=False) as signed:
        require(slots == SLOTS == signed["slots"].item(), "changed retained slot order")
    keys = keys[union.retain]
    owner = union.owner[union.retain]
    require(
        np.array_equal(owner, d["owner"])
        and np.array_equal(generated, d["generated"])
        and observed.slot_hash(ids.gather(owner), keys) == SLOTS,
        "different original candidates",
    )
    for k in CONTROLS:
        require(np.array_equal(rankings[k], order(d["start"], keys, d[k])), f"incorrect {k} positions")
    return d, keys


def assembly_positions(ids, tape):
    """Return both the compact policy and the original charged proposal positions."""
    require(len(set(ids)) == len(ids) and tape.height == len(ids) * DEPTH, "assembly roster mismatch")
    perm = np.argsort(ids)
    require(
        np.array_equal(tape["molecule_id"].to_numpy(), np.repeat(np.asarray(ids)[perm], DEPTH))
        and tape["rank"].dtype.is_integer()
        and np.array_equal(tape["rank"].to_numpy(), np.tile(np.arange(1, DEPTH + 1), len(ids))),
        "different assembly owner or rank order",
    )
    raw = tape["mk"].to_list()
    require(all(key is None or re.fullmatch("[A-Z]{14}", key) for key in raw), "invalid assembly key")
    out = np.full((len(ids), DEPTH), "", dtype="U14")
    charged = out.copy()
    for k, i in enumerate(perm):
        entries = raw[DEPTH * k : DEPTH * (k + 1)]
        charged[i] = [key or "" for key in entries]
        row = list(dict.fromkeys(key for key in entries if key is not None))
        out[i, : len(row)] = row
    return out, charged


def assembly_ranking(ids, tape):
    """Return the compact first-appearance order in Direct UID order."""
    return assembly_positions(ids, tape)[0]


def check_sources(meta, receipt):
    """Bind the declared primary policy to the registered acquisition and donor projections."""
    require(
        meta.get("primary") == ["mixture", "direct"]
        and meta.get("reserve") == 0.05
        and meta.get("prior") == PRIOR
        and receipt.get("allow_promotion") is False
        and all(meta.get(k) == receipt.get(k) == v for k, v in ASSEMBLY_SOURCES.items())
        and isinstance(meta.get("binding"), dict)
        and meta["binding"] == receipt.get("outputs", {}).get("top25.parquet"),
        "different policy or assembly inputs",
    )


def support_counts(start, keys, rankings, assembly):
    require(np.array_equal(rankings["assembly"], assembly), "changed assembly order")
    support = [set(row) for row in np.split(keys, start[1:])]
    proposals = [set(row) - {""} for row in assembly]
    results = {}
    for label, matrix in rankings.items():
        replacements = []
        for row, old, new in zip(matrix, support, proposals, strict=True):
            other = set(row) - {""} - old
            require(other <= new, f"unsupported key in {label}")
            replacements.append(len(other))
        results[label] = dict(
            positions=int(np.count_nonzero(matrix != "")),
            outside_retained=sum(replacements),
            owners_with_new_keys=int(np.count_nonzero(replacements)),
            changed_head=int(np.sum(rankings["direct"][:, 0] != matrix[:, 0])),
            changed_order=int(np.sum(np.any(rankings["direct"] != matrix, axis=1))),
        )
    return results


def verify_policy(meta, uid, d, keys, rankings, tape):
    """Replay the signed issuer on independently reconstructed inputs before reading any answers."""
    from scripts.discovery import system_policy

    verified_bytes(Path(system_policy.__file__), meta.get("policy"))
    verified_bytes(Path(__file__).with_name("system_incumbent.py"), meta.get("incumbent"))
    require(
        meta.get("numpy") == np.__version__ and meta["incumbent"] == system_policy.INCUMBENT,
        "different policy runtime",
    )
    data = dict(uid=uid, mk=keys, start=d["start"], direct=d["direct"], direct_library=d["direct_library"])
    projected = system_policy.project(data, tape)
    require(tuple(projected) == tuple(rankings) == ARMS, "different policy menu")
    for name in ARMS:
        require(np.array_equal(projected[name], rankings[name]), f"different policy positions for {name}")


def verify_assembly(meta, uid, d, keys, rankings):
    from scripts.v33.masked_policy import opaque

    receipt = json.loads(
        verified_bytes(ASSEMBLY / "release.json", meta["assembly"]), object_pairs_hook=unique
    )
    check_sources(meta, receipt)
    output = receipt["outputs"]["top25.parquet"]
    raw = (ASSEMBLY / "top25.parquet").read_bytes()
    require(len(raw) == output["bytes"] and sha(raw) == output["sha256"], "changed assembly output")
    tape = pl.read_parquet(io.BytesIO(raw), columns=["molecule_id", "rank", "mk", "joint"])
    assembly, charged = assembly_positions([opaque(uid_i) for uid_i in uid], tape)
    verify_policy(meta, uid, d, keys, rankings, tape)
    return dict(
        receipt=meta["assembly"],
        file=output["sha256"],
        nulls=int(np.count_nonzero(charged == "")),
        duplicates=int(np.count_nonzero(charged != "") - np.count_nonzero(assembly != "")),
        coverage=support_counts(d["start"], keys, rankings, assembly),
    ), charged


def paid(predicted, truth):
    require(
        truth.shape == (len(predicted),) and all(re.fullmatch("[A-Z]{14}", k) for k in truth),
        "invalid answer roster",
    )
    matches = predicted == truth[:, None]
    return np.where(matches.any(1), 1.0 / (1 + matches.argmax(1)), 0.0)


def intervals(family, cells, scores, pairs, draws=DRAWS):
    """Family bootstrap shared by all arms and subsets. Small cells receive points only."""
    names = list(scores)
    matrix = np.column_stack(list(scores.values()))
    require(
        np.isfinite(matrix).all()
        and matrix.min() >= 0
        and matrix.max() <= 1
        and len(family) == len(matrix)
        and len(set(pairs)) == len(pairs),
        "invalid bootstrap scope",
    )
    groups, idx = np.unique(family, return_inverse=True)
    n = len(groups)
    counts = np.random.default_rng(20261211).multinomial(n, np.full(n, 1 / n), size=draws).astype(float)
    left, right = np.array([(names.index(a), names.index(b)) for a, b in pairs]).T
    labels = [f"{a} - {b}" for a, b in pairs]
    effects = {k: {} for k in labels}
    point, axes, base = {}, {}, {}

    def record(key, value, sampled):
        point[key] = dict(zip(names, value.tolist(), strict=True))
        delta = value[left] - value[right]
        for k, d in zip(labels, delta, strict=True):
            effects[k][key] = dict(delta=float(d))
        if sampled is None:
            return
        diff = sampled[:, left] - sampled[:, right]
        ci = np.quantile(diff, [0.025, 0.975], axis=0)
        for k, limits in zip(labels, ci.T, strict=True):
            effects[k][key]["ci95"] = limits.tolist()
        if key == "exact":
            err = diff - delta
            sd = err.std(axis=0, ddof=1)
            sd[sd < 1.0e-14] = 0.0
            normalized = np.divide(err, sd, where=sd > 0, out=np.zeros_like(err))
            crit = float(np.quantile(np.abs(normalized).max(1), 0.95))
            for k, d, s in zip(labels, delta, sd, strict=True):
                effects[k][key].update(se=float(s), simultaneous95=[float(d - crit * s), float(d + crit * s)])
            return crit

    for key, mask in cells.items():
        require(
            mask.dtype == bool and mask.shape == family.shape and mask.any(),
            "empty or invalid reporting cell",
        )
        block = np.zeros((n, len(names) + 1))
        np.add.at(block, idx[mask], np.c_[matrix[mask], np.ones(mask.sum())])
        use = block[:, -1] > 0
        axes[key] = dict(n=int(mask.sum()), families=int(use.sum()))
        value = matrix[mask].mean(0)
        sample = None
        if use.sum() >= 20:
            sums = counts[:, use] @ block[use]
            require((sums[:, -1] > 0).all(), "empty bootstrap cell")
            sample = sums[:, :-1] / sums[:, [-1]]
        record(key, value, sample)
        if key in ("v13_C1C2", "c3"):
            require(sample is not None, "missing primary bootstrap")
            base[key] = (value, sample)
    require(np.array_equal(cells["v13_C1C2"], ~cells["c3"]), "invalid exact mixture")
    critical = record(
        "exact", *(0.85 * a + 0.15 * b for a, b in zip(base["v13_C1C2"], base["c3"], strict=True))
    )
    return dict(draws=draws, n_families=n, critical=critical, scores=point, counts=axes, contrasts=effects)


def reach(score, control, weights, retained, available, v13):
    """Credit changes sum to the exact RR movement on this unaltered population."""
    hit, old = score > 0, control > 0
    add, drop = hit & ~old, old & ~hit
    delta = score - control
    require(np.all(~old | retained) and np.all(~retained | available), "broken proposal nesting")

    def credit(x):
        return float(weights @ x)

    recovered = credit(score * add)
    lost = credit(control * drop)
    ordering = credit(delta * (old & hit))
    require(abs(recovered - lost + ordering - credit(delta)) < 1e-11, "unattributed rank credit")
    return dict(
        n=len(score),
        score=credit(score),
        baseline=credit(control),
        baseline_misses=int((~old).sum()),
        outside_retained=int((~retained).sum()),
        outside_union=int((~available).sum()),
        hits=int(hit.sum()),
        head=int((score == 1).sum()),
        misses=int((~hit).sum()),
        wins=int((delta > 0).sum()),
        losses=int((delta < 0).sum()),
        head_rescued=int(((score == 1) & (control < 1)).sum()),
        head_spoiled=int(((score < 1) & (control == 1)).sum()),
        gain=credit(np.maximum(delta, 0)),
        cost=credit(np.maximum(-delta, 0)),
        delta=credit(delta),
        new_hits=int(add.sum()),
        lost_hits=int(drop.sum()),
        both_hit=int((hit & old).sum()),
        both_miss=int((~hit & ~old).sum()),
        new_credit=recovered,
        lost_credit=lost,
        order_credit=ordering,
        new_from_retained=int((add & retained).sum()),
        new_pruned=int((add & ~retained & available).sum()),
        new_unproposed=int((add & ~available).sum()),
        outside_retained_credit=credit(score * add * ~retained),
        outside_union_credit=credit(score * add * ~available),
        missed_by_both_and_v13=int((~hit & ~old & (v13 == 0)).sum()),
        new_also_missed_by_v13=int((add & (v13 == 0)).sum()),
        missed_with_v13=int((~hit & (v13 == 0)).sum()),
        v13_only=int((~hit & (v13 > 0)).sum()),
        policy_only_v13=int((hit & (v13 == 0)).sum()),
    )


def slices(cells):
    wanted = {
        "v13_C1C2",
        "c3",
        "v13_C1",
        "v13_C2",
        "v13_C2_np",
        "v13_C2_nonnp",
        "writer_add",
        "shared_with_writer",
        "no_strict_copy_flag",
        "heavy550_notwin",
        "within_10ppm",
        "abs_ppm_gt10",
    }
    prefixes = (
        "library/",
        "np250/",
        "np_lowlit/",
        "np_highlit/",
        "pub/",
        "e180/",
        "masked_writer/",
        "scans/",
        "polarity/",
        "instrument/",
        "mass_",
    )
    return {k: v for k, v in cells.items() if v.any() and (k in wanted or k.startswith(prefixes))}


def analyze(meta, uid, rankings):
    d, keys = check_controls(uid, rankings)
    assembly, charged = verify_assembly(meta, uid, d, keys, rankings)
    from scripts.discovery import loss_atlas

    capture = {}
    pop, cells, family, methods, grades, _, available, _ = loss_atlas.load(capture=capture)
    truth = pop["truth_key"].to_numpy()
    require(
        np.array_equal(uid, pop["uid"].to_numpy())
        and len(np.unique(truth)) == N
        and len(np.unique(family)) == 581
        and cells["v13_C1C2"].sum() == 607
        and cells["c3"].sum() == 238,
        "wrong exact development census",
    )
    scores = {k: paid(arr, truth) for k, arr in rankings.items()}
    charged_rr = paid(charged, truth)
    require(
        np.array_equal(charged_rr > 0, scores["assembly"] > 0) and (charged_rr <= scores["assembly"]).all(),
        "compaction changed answer set or lowered rank",
    )
    assembly["changed_rr"] = int(np.count_nonzero(charged_rr != scores["assembly"]))
    for k, original in zip(CONTROLS, ("direct", "transfer_direct"), strict=True):
        start, target, generated, raw = capture[original]
        require(
            np.array_equal(start, d["start"])
            and np.array_equal(generated, d["generated"])
            and np.array_equal(target, keys == truth[d["owner"]]),
            "incompatible original incumbent",
        )
        np.testing.assert_allclose(d[k], raw, atol=1.0e-11, rtol=0)
        require(
            np.array_equal(order(start, keys, raw), rankings[k]), "archive reconstruction changed positions"
        )
        np.testing.assert_allclose(scores[k], grades[original], atol=1.0e-12, rtol=0)
    v13 = grades[V13]
    retained = methods["direct"]["support"]
    views = slices(cells)
    views.update(retained=retained, pruned=~retained & available, unproposed=~available)
    views = {k: v for k, v in views.items() if v.any()}
    pairs = [("direct_library", "direct")]
    pairs.extend((arm, ref) for arm in rankings if arm not in CONTROLS for ref in CONTROLS)
    paired = intervals(family, views, {**scores, V13: v13, "assembly_charged": charged_rr}, pairs)
    weight = 0.85 * cells["v13_C1C2"] / 607 + 0.15 * cells["c3"] / 238
    detail = {}
    for a, b in pairs:
        key = f"{a} - {b}"
        row = detail[key] = {"exact": reach(scores[a], scores[b], weight, retained, available, v13)}
        require(
            abs(row["exact"]["delta"] - paired["contrasts"][key]["exact"]["delta"]) < 1.0e-11,
            "weighted outcome mismatch",
        )
        for label, mask in views.items():
            if label in (
                "v13_C1C2",
                "c3",
                "v13_C1",
                "v13_C2",
                "no_strict_copy_flag",
                "np250/c3",
                "e180/c3",
                "library/enveda-180/c3",
                "library/enveda-np-examples/c3",
            ):
                row[label] = reach(
                    scores[a][mask],
                    scores[b][mask],
                    np.full(mask.sum(), 1.0 / mask.sum()),
                    retained[mask],
                    available[mask],
                    v13[mask],
                )
    return dict(
        primary="mixture - direct",
        companion="mixture_library - direct_library",
        assembly=assembly,
        paired=paired,
        changes=detail,
        roster=dict(
            anchors=loss_atlas.ANCHOR_SHA,
            choice=loss_atlas.attr.PRIMARY,
            slots=SLOTS,
            owners=OWNERS,
            prior=PRIOR,
            observations=OBSERVATIONS,
        ),
        interpretation="Repeated historical development only. v13 raw-window is retrospective.",
        policy=meta["predictions"],
        arms=meta["arms"],
        allow_promotion=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sha", required=True, help="Signed system receipt SHA256")
    args = parser.parse_args()
    with Scope() as scope:
        meta, uid, rankings = read_release(args.sha)
        path = OUTPUT / f"grade_{args.sha}.json"
        require(not path.exists(), "already graded")
        report = analyze(meta, uid, rankings)
    report.update(
        receipt=args.sha, judge=sha(Path(__file__).read_bytes()), usage=process(), scope=scope.report()
    )
    OUTPUT.mkdir(exist_ok=True)
    with path.open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)
        f.write("\n")
    print(path, sha(path.read_bytes()), report["usage"])
    print("scores", report["paired"]["scores"]["exact"])
    for label, items in report["paired"]["contrasts"].items():
        print(label, items["exact"], report["changes"][label]["exact"])


if __name__ == "__main__":
    main()
