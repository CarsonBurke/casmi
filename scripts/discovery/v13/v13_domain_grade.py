"""Price the first references and formula handoff before any guided edit."""

import argparse
import json

import numpy as np
import polars as pl

from casmi import usage

from .v13_domain_data import ROOT, check, publish, sha

SUPPORT = "cfa1192d98dc921200814dd223329d93f8e0cdfe7d115588ac1acf4e4ee04988"
INPUTS = {
    "profile": "bf9b706cfa313d2da8231f61a69b1d85d3ac2ead674965bce6f6b0b8d0e211ba",
    "full": "b05b1551e07cc02491c6b168f12b51382a2b3e3787215452b759dfd57a53b8eb",
}
KEYS = ["qid", "ik14"]


def read_support():
    doc = json.loads(check(ROOT / "support.json", SUPPORT).read_text())
    return (pl.read_parquet(check(ROOT / f"{name}.parquet", doc[name])) for name in ("truth", "prior"))


def owner(scores, true, formula):
    best = np.argsort(-scores, kind="stable")
    n = min(500, len(best))
    k = min(5, len(best))
    hits = np.flatnonzero(true[best])
    pos = int(hits[0] + 1) if len(hits) else 0
    return dict(
        rank=pos,
        rr=1 / pos if 1 <= pos <= 25 else 0.0,
        hit1=int(pos == 1),
        hit5=int(1 <= pos <= 5),
        hit500=int(1 <= pos <= 500),
        formula1=int(formula[best[0]]),
        formula5=int(formula[best[:k]].any()),
        tie5=int(len(best) > k and scores[best[k]] == scores[best[k - 1]]),
        best=best[:n],
    )


def samples(fam):
    _, idx = np.unique(fam, return_inverse=True)
    m = idx.max() + 1
    draws = np.random.default_rng(41929).multinomial(m, np.ones(m) / m, size=8192)[:, idx]
    return draws / draws.sum(1, keepdims=True)


def paired(a, b, draws):
    delta = b - a
    low, high = np.quantile(draws @ delta, [0.025, 0.975])
    return dict(
        base=float(a.mean()),
        arm=float(b.mean()),
        delta=float(delta.mean()),
        lo=float(low),
        hi=float(high),
        wins=int((delta > 0).sum()),
        losses=int((delta < 0).sum()),
    )


def summary(rows):
    outputs = {}
    for key, frame in rows.group_by("pool", "cls", "engine", "arm"):
        draws = samples(frame["merged_family"].to_numpy())
        metrics = {
            k: paired(frame["native_" + k].to_numpy(), frame[k].to_numpy(), draws)
            for k in ("rr", "hit1", "hit5", "hit500", "formula1", "formula5")
        }
        outputs["/".join(key)] = dict(
            n=len(frame),
            families=frame["merged_family"].n_unique(),
            changed5=frame["changed5"].sum(),
            changed1=frame["changed1"].sum(),
            additional5=frame["added5"].sum(),
            additional500=frame["added500"].sum(),
            ties5=frame["tie5"].sum(),
            native_ties5=frame["native_tie5"].sum(),
            **metrics,
        )
    return outputs


def assess(block, truth, mode):
    results = []
    for qids, t in block.group_by("qid", maintain_order=True):
        qid = qids[0]
        row = truth[qid]
        hit = t["ik14"].is_in(row["first"] or []).to_numpy()
        assert hit.sum() == len(row["first"] or [])
        formula = (t["formula"] == row["truth_formula"]).fill_null(False).to_numpy()
        for engine in ("held", "all") if mode == "rank" else ("inv_mean", "joint_mean"):
            base = owner(t[engine + "_own"].to_numpy(), hit, formula)
            for arm in ("archive", "qtof", "mid", "translation") if mode == "rank" else ("archive", "qtof"):
                change = owner(t[engine + "_" + arm].to_numpy(), hit, formula)
                b = base["best"]
                d = change.pop("best")
                add = len(np.setdiff1d(d[:5], b[:5], assume_unique=True))
                results.append(
                    dict(
                        qid=qid,
                        pool=row["pool"],
                        cls=row["cls"],
                        merged_family=row["merged_family"],
                        engine=engine,
                        arm=arm,
                        changed1=int(b[0] != d[0]),
                        changed5=int(add > 0),
                        added5=add,
                        added500=len(np.setdiff1d(d, b, assume_unique=True)),
                        native_refs=t["ik14"].gather(b[:5]).to_list(),
                        refs=t["ik14"].gather(d[:5]).to_list(),
                        **change,
                        **{"native_" + k: v for k, v in base.items() if k != "best"},
                    )
                )
    return results


def read(mode):
    truth, prior = read_support()
    lookup = {r["qid"]: r for r in truth.to_dicts()}
    rows = []
    common = []
    inputs = {}
    errors = []
    for part, pin in INPUTS.items():
        src = ROOT / f"{part}.json"
        if mode == "rank":
            src = ROOT / f"rank-{part}.json"
            pin = sha(src)
        inputs[part] = pin
        for info in json.loads(check(src, pin).read_text())["results"]:
            start = info["offset"]
            path = ROOT / f"{'rank' if mode == 'rank' else 'domain'}-{start:03d}.parquet"
            scores = pl.read_parquet(check(path, info["sha"]))
            subset = pl.col("qid").is_between(scores["qid"][0], scores["qid"][-1])
            base = pl.scan_parquet(ROOT / "pool.parquet").filter(subset).select(*KEYS, "formula").collect()
            assert scores.select(KEYS).equals(base.select(KEYS))
            if mode == "standalone":
                native = (
                    pl.scan_parquet(ROOT / "native.parquet")
                    .filter(subset)
                    .select(*KEYS, pl.col("inv_mean", "joint_mean").name.suffix("_archive"))
                    .collect()
                )
                scores = scores.join(native, on=KEYS, how="left", maintain_order="left", validate="1:1")
                assert scores["inv_mean_archive"].null_count() == 0
                errors.append(np.abs((scores["inv_mean_own"] - scores["inv_mean_archive"]).to_numpy()))
                common.append(
                    scores.select(
                        *KEYS, (pl.col("inv_mean_qtof") - pl.col("inv_mean_own")).alias("shift")
                    ).join(prior, on=KEYS)
                )
            rows.extend(assess(scores.hstack(base.select("formula")), lookup, mode))
    df = pl.DataFrame(rows)
    assert df["qid"].n_unique() == 337
    report = summary(df)
    stats = {}
    if common:
        x = pl.concat(common).join(truth.select("qid", "pool", "cls"), on="qid")
        for key, t in x.group_by("pool", "cls"):
            a, b = (
                t.select(pl.col(k) - pl.col(k).mean().over("qid") for k in ["a_u_other", "shift"])
                .to_numpy()
                .T
            )
            stats["/".join(key)] = dict(
                rows=len(a),
                owners=t["qid"].n_unique(),
                r=float(np.corrcoef(a, b)[0, 1]),
                slope=float(a @ b / (a @ a)),
            )
        stats["abs_inv_mean"] = np.quantile(np.concatenate(errors), [0.5, 0.99, 1]).tolist()
    path = ROOT / f"{mode}-grade.parquet"
    df.write_parquet(path)
    return dict(summary=report, axis=stats, inputs=inputs, rows=sha(path), code=sha(__file__))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["standalone", "rank"])
    mode = p.parse_args().mode
    with usage.Scope() as scope:
        result = read(mode)
    publish(ROOT / f"{mode}-grade.json", scope, **result)
