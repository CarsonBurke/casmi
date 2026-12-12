"""Replay route coverage on the signed 36937 lists without rebuilding chemistry."""

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.chem import MetricKeys
from scripts.discovery import route_policy
from scripts.discovery.assembly_union import LIMIT, ROLES, merge
from scripts.discovery.assembly_union_attribution import GRADE
from scripts.discovery.assembly_union_judge import ISSUED, paid
from scripts.discovery.assembly_union_run import ARMS, DEST, ISSUER, LOCKS, ROOT
from scripts.discovery.far_panel_replay import BUNDLE, RELEASE
from scripts.discovery.far_proposer_grammar import require, sha

OUT = Path("data/tmp/discovery_coverage_read_20261211")


def signed(path, digest):
    require(not path.is_symlink() and sha(path) == digest, f"signature drift {path}")
    return path


def issue(frame):
    result = []
    for rows, baseline in zip(frame.select(*ROLES).iter_rows(), frame["union"].to_list(), strict=True):
        require(all(len(row) == LIMIT for row in rows), "component budget")
        require(merge(rows)["union"] == baseline, "union drift")
        trial = route_policy.select(rows)
        require(trial[0] == baseline[0] and trial.count(None) == baseline.count(None), "budget drift")
        require(len(set(trial) - {None}) == LIMIT - trial.count(None), "duplicate spelling")
        require(set(trial) <= set().union(*rows), "off-log proposal")
        result.append(trial)
    return result


def compare(old, new, logged, swaps, selected, draws, groups):
    before, after = old > 0, new > 0
    require(not ((before | after) & ~logged).any(), "unlogged answer")
    diff = new - old
    change = after.astype(float) - before
    totals = np.zeros((draws.shape[1], 3))
    np.add.at(totals, groups[selected], np.column_stack((diff, change, np.ones(len(old))))[selected])
    boot = draws @ totals
    boot = boot[boot[:, 2] > 0]
    ci = np.quantile(boot[:, :2] / boot[:, 2:], [0.025, 0.975], axis=0)

    def count(mask):
        return int((selected & mask).sum())

    result = {
        "n": int(selected.sum()),
        "swaps": int(swaps[selected].sum()),
        "changed_sets": count(swaps > 0),
        "logged": count(logged),
        "union": count(before),
        "trial": count(after),
        "remaining": count(logged & ~after),
        "rr": float(new[selected].mean()),
        "delta": float(diff[selected].mean()),
        "rr_ci": ci[:, 0].tolist(),
        "reach_delta": float(change[selected].mean()),
        "reach_ci": ci[:, 1].tolist(),
    }
    for name, mask in {"won": after & ~before, "lost": before & ~after, "shared": before & after}.items():
        result[name] = count(mask)
        result[name + "_rr"] = float((diff * mask)[selected].mean())
    return result


def main():
    scope = usage.Scope()
    proof = json.loads(signed(DEST / "issue.json", ISSUED).read_bytes())
    require(proof["locks"] == LOCKS and proof["release"] == RELEASE, "source policy drift")
    require(proof["ranker"] == sha(ISSUER), "union ranker drift")
    frames, trials = {}, {}
    for arm in ARMS:
        path = signed(DEST / f"{arm}.parquet", proof["arms"][arm]["output"])
        frame = frames[arm] = pl.read_parquet(path, columns=["molecule_id", *ROLES, "union"])
        require(frame.height == frame["molecule_id"].n_unique() == 739, "roster drift")
        trials[arm] = issue(frame)
    OUT.mkdir(exist_ok=False)
    lock = OUT / "issue.json"
    receipt.write(
        lock,
        {
            "source": ISSUED,
            "policy": sha(Path(route_policy.__file__)),
            "reader": sha(Path(__file__)),
            "outputs": {a: hashlib.sha256(json.dumps(v).encode()).hexdigest() for a, v in trials.items()},
        },
    )
    print("issue", sha(lock), flush=True)

    grade = json.loads(signed(ROOT / "grade.json", GRADE).read_bytes())
    require(grade["issued"] == ISSUED, "wrong grade")
    release = json.loads(signed(BUNDLE / "release.json", RELEASE).read_bytes())
    name = "judge/targets.parquet"
    panel = pl.read_parquet(signed(BUNDLE / name, release["outputs"][name]["sha256"]))
    require(all(f["molecule_id"].equals(panel["opaque"]) for f in frames.values()), "wrong order")
    truth = panel["truth_key"].to_numpy().astype("S14")
    require((truth != b"").all(), "empty target")
    # 36937 cached all possible matches. Never compute missing keys or use cache presence in ranking.
    spells = sorted({s for f in frames.values() for r in ROLES for s in f[r].explode() if s})
    held = dict(MetricKeys().held(pl.Series("smiles", spells)).iter_rows())
    _, groups = np.unique(panel["family"].to_numpy(), return_inverse=True)
    k = int(groups.max()) + 1
    require(k == 599, "family drift")
    draws = np.random.default_rng(20261211).multinomial(k, np.full(k, 1 / k), size=4096)
    natural = panel["naturally_absent"].to_numpy()
    masked = (panel["regime"] == "C3").to_numpy()
    masks = {
        "all": np.ones(len(panel), bool),
        "natural": natural,
        "deleted": masked & ~natural,
        "controls": ~masked,
    }
    results = {}
    for arm, frame in frames.items():
        answers = [
            {s for row in rows for s in row if s and held.get(s) == key}
            for rows, key in zip(frame.select(*ROLES).iter_rows(), truth, strict=True)
        ]
        logged = np.array(list(map(bool, answers)))
        scores = {r: paid(frame[r].to_list(), answers)[0] for r in (*ROLES, "union")}
        trial = trials[arm]
        new = paid(trial, answers)[0]
        swaps = np.array([len(set(t) - set(b)) for t, b in zip(trial, frame["union"].to_list(), strict=True)])
        results[arm] = {}
        for label, mask in masks.items():
            for role, values in scores.items():
                ref = grade["scores"][arm][role][label]
                require(
                    (values[mask] > 0).sum() == ref["hit"]
                    and abs(values[mask].mean() - ref["mrr25"]) < 1e-12,
                    "canonical replay mismatch",
                )
            require(logged[mask].sum() == grade["coverage"][arm][label]["logged_any"], "log mismatch")
            results[arm][label] = compare(scores["union"], new, logged, swaps, mask, draws, groups)
    report = OUT / "read.json"
    receipt.write(
        report,
        {
            "issue": sha(lock),
            "grade": GRADE,
            "results": results,
            "process": usage.process(),
            "usage": scope.report(),
        },
    )
    print(sha(report), report.read_text())


if __name__ == "__main__":
    main()
