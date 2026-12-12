"""External owner and pathway stratification of the frozen repaired G contrast.

Only this judge sees exposure masks and answer roles. All release hashes were
fixed before reading pathway differences. This tool never changes model scores.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import chem
from casmi.eval.replay import paired, require
from casmi.eval.transfer import checked
from casmi.metric import grouped_rr
from casmi.usage import process
from scripts.posterior import domains, prepare
from scripts.posterior import route_audit_inputs as upstream
from scripts.posterior.proposal_intervention import ARM, base_probabilities
from scripts.posterior.protocol import TENSORS, bind_slots, verify_inputs
from scripts.posterior.repair import ROOT, verify_repair
from scripts.posterior.repair_grade import REPAIRED, bind_panel

CENSUS = "79fd97ccffa67e348e5a743ed142e8d3fca394d7592d1f33c37145ea9bd5ee29"
GRADE = "91c121175f1f1c9eb01b9a9276e3cb3e1e7926a040291975cf4bff180b347c05"
PURITY = "34081092513d4545fc0f778c817cd68c91f537781130c9fe58879a0d33af64fb"
DRAWS = 16384
CONTROL = "source_open"


def synthetic_matches(rows):
    """Distinguish raw IK filtering from a match after canonicalization."""
    path = upstream.DISTILL / "meta.parquet"
    meta = pl.read_parquet(
        checked(path, upstream.PINS[str(path)]), columns=["smiles", "ik14", "formula_group_id"]
    )
    keys = chem.keys_sharing(meta["smiles"], rows["smiles"].unique(), workers=3)
    raw = meta["ik14"].to_numpy()
    canonical = keys.astype("U14")
    eligible = meta["formula_group_id"].is_duplicated().to_numpy()
    audit = rows.select("uid", "truth_key", "truth_ik14").with_columns(
        raw_truth=pl.col("truth_key").is_in(pl.Series(raw, dtype=pl.String).implode()),
        raw_ik=pl.col("truth_ik14").is_in(pl.Series(raw, dtype=pl.String).implode()),
        canonical=pl.col("truth_key").is_in(pl.Series(canonical).implode()),
        canonical_with_rival=pl.col("truth_key").is_in(pl.Series(canonical[eligible]).implode()),
    )
    return audit.select("uid", "raw_truth", "raw_ik", "canonical", "canonical_with_rival")


def sample_summary(values, families, mask):
    """Paired changes and family intervals, with descriptives for small cells."""
    labels, g = np.unique(families[mask], return_inverse=True)
    n = len(labels)
    out = {"n": int(mask.sum()), "n_families": n}
    if not n:
        return out
    x = np.column_stack([col[mask] for col in values.values()])
    require(np.isfinite(x).all(), "invalid contrast")
    out["mean"] = dict(zip(values, x.mean(0).tolist(), strict=True))
    if n >= 10:
        block = np.zeros((n, x.shape[1] + 1))
        np.add.at(block, g, np.column_stack((x, np.ones(len(g)))))
        rng = np.random.default_rng(20261211)
        draws = []
        for _ in range(DRAWS // 1024):
            z = rng.multinomial(n, np.full(n, 1 / n), size=1024) @ block
            draws.append(z[:, :-1] / z[:, -1:])
        ci = np.quantile(np.vstack(draws), [0.025, 0.975], axis=0).T
        out["ci95"] = dict(zip(values, ci.tolist(), strict=True))
    return out


def sensitivity(families, cells, values, remove):
    """Apply one owner exclusion to both arms. Preserve misses."""
    exposed = remove.astype(bool)
    active = {k: cells[k] & ~exposed for k in ("v13_C1C2", "c3", "v13_C3")}
    keep = active["v13_C1C2"] | active["c3"]
    # v13_C3 is required by paired. On this exact-only population it is C3.
    active["v13_C3"] = active["c3"]
    report = paired(
        families[keep],
        {k: v[keep] for k, v in active.items()},
        {k: values[k][keep] for k in (ARM, CONTROL)},
        [(ARM, CONTROL)],
        draws=DRAWS,
    )
    return {k: report[k] for k in ("n_families", "counts", "scores", "contrasts")}


def metrics(scores, miss, owner, generated, truth, starts):
    """All-query RR, source probability and generated-only placement."""
    n = len(starts)
    p, z = base_probabilities(scores, miss, generated, owner)
    both = np.isfinite(z).all(1)
    odds = np.zeros(n)
    odds[both] = z[both, 1] - z[both, 0]
    genuine = generated & truth
    cond = np.zeros(n)
    cond[owner[genuine]] = scores[genuine] - z[owner[genuine], 1]
    within = np.zeros(n)
    if generated.any():
        idx = owner[generated]
        begin = np.flatnonzero(np.r_[True, np.diff(idx) != 0])
        within[idx[begin]] = np.nan_to_num(grouped_rr(begin, truth[generated], scores[generated]), nan=0)
    return dict(
        rr=np.nan_to_num(grouped_rr(starts, truth, scores), nan=0),
        pgen=p[:, 1],
        odds=odds,
        both=both,
        log_conditional=cond,
        conditional=np.exp(cond),
        generated_rr=within,
    )


def pathway_ids(data, root, slots, gen, truth, owner, n):
    path = f"{prepare.SPLIT}/{prepare.TEST}/assembled_candidates.parquet"
    rows = pl.read_parquet(
        checked(data / "tmp" / path, prepare.INPUTS[path]),
        columns=[*prepare.KEY, "is_c3", "route", "in_isorefine"],
    )
    ledger = pl.read_parquet(checked(root / "rows.parquet", TENSORS["rows.parquet"]))
    bound = (
        ledger[slots]
        .select(prepare.KEY)
        .join(rows, on=prepare.KEY, how="left", validate="1:1", maintain_order="left")
    )
    require(
        bound["is_c3"].null_count() == 0 and np.array_equal(bound["is_c3"].to_numpy(), gen),
        "different generator assignment",
    )
    iso = (bound["in_isorefine"].to_numpy() == 1) & gen
    exclusive = (bound["route"].to_numpy() == "isorefine") & gen
    require((iso[exclusive]).all(), "unmarked decoder route")
    classification = {"exclusive": exclusive, "mixed": iso & ~exclusive, "other": gen & ~iso}
    masks = {}
    census = {}
    for k, g in classification.items():
        masks[k] = np.bincount(owner[g & truth], minlength=n) > 0
        census[k] = dict(
            rows=int(g.sum()), truths=int((g & truth).sum()), questions=int(len(np.unique(owner[g])))
        )
    purity = json.loads(checked(root / "proposal_purity.json", PURITY).read_bytes())["audit"]
    require(
        census["exclusive"]["rows"] == purity["zero"]["rows"]
        and int(iso.sum()) == purity["all"]["with_decoder"]
        and int((iso & truth).sum()) == purity["truth"]["with_decoder"],
        "changed mixed route census",
    )
    return masks, census


def grade(root=ROOT, data=Path("data")):
    census = json.loads(checked(root / "route_owners.json", CENSUS).read_bytes())
    require(
        census["source_sha256"] == prepare.digest(Path(upstream.__file__))
        and census["files"] == upstream.PINS,
        "changed owner audit",
    )
    _, receipt = verify_inputs(root)
    run = root / "repaired"
    checked(run / "train.json", REPAIRED)
    verify_repair(run, receipt)
    previous = json.loads(checked(run / "report.json", GRADE).read_bytes())
    panel, cells, judge, rep, _, misses = bind_panel(data, root)
    members, masked = cells["v13_C1C2"], cells["c3"]
    keep = members | masked
    n = len(panel)
    frame, ix = domains._design(data, panel, cells)
    fam = np.full(n, -1)
    _, families = np.unique(frame["family"].to_numpy()[ix], return_inverse=True)
    fam[keep] = families
    require(len(np.unique(fam[keep])) == 581, "changed family closure")
    with np.load(checked(root / "test.npz", TENSORS["test.npz"]), allow_pickle=False) as z:
        valid = z["valid"]
        gen = z["gen"][valid]
        owner = np.nonzero(valid)[0]
        slots = z["slots"][valid]
    starts = np.flatnonzero(np.r_[True, np.diff(owner) != 0])
    truth = judge.truth[slots]
    require(
        np.array_equal(np.add.reduceat(truth.astype(int), starts), (~misses).astype(int)), "wrong answers"
    )
    with np.load(run / "scores.npz", allow_pickle=False) as tape:
        require(np.array_equal(slots, tape["slots"]), "different slot order")
        bind_slots(slots, tape["questions"], rep, judge.starts)
        g, b = [
            metrics(tape[k].astype(float), tape[k + "_miss"].astype(float), owner, gen, truth, starts)
            for k in (ARM, CONTROL)
        ]
    for key, result in ((ARM, g), (CONTROL, b)):
        for cell in ("v13_C1C2", "c3", "all"):
            require(
                abs(result["rr"][cells[cell]].mean() - previous["scores"][cell][key]) < 1.0e-12,
                "changed rank result",
            )
    route, inventory = pathway_ids(data, root, slots, gen, truth, owner, n)
    ids = panel["uid"].to_numpy()
    records = census["owners"]["identities"]
    exposure = {k: np.isin(ids, v) for k, v in records.items()}
    exposure["copies"] = np.isin(ids, [x["uid"] for x in census["copies"]["matches"]])
    exposure["union"] = exposure["broad"] | exposure["copies"]
    exposure["families"] = np.isin(fam, np.unique(fam[keep & exposure["union"]])) & keep
    clean = ~exposure["union"]
    reached = masked & ~misses
    require(
        np.array_equal(masked & (route["exclusive"] | route["mixed"] | route["other"]), reached),
        "truth route mismatch",
    )
    audits = synthetic_matches(
        pl.read_parquet(
            checked(data / "tmp" / prepare.PANEL, prepare.INPUTS[prepare.PANEL]),
            columns=["uid", "truth_key", "truth_ik14", "smiles"],
        ).sort("uid")
    )
    require(audits["uid"].equals(panel["uid"]), "wrong chemistry order")
    values = {ARM: g["rr"], CONTROL: b["rr"], "delta": g["rr"] - b["rr"], "delta_pgen": g["pgen"] - b["pgen"]}
    calibration = {k: g[k] - b[k] for k in ("generated_rr", "conditional", "log_conditional")}
    masks = {
        "members": members,
        "masked": masked,
        "masked_supported": reached,
        "masked_exposed": masked & ~clean,
        "masked_clean": masked & clean,
        "masked_clean_supported": reached & clean,
        "masked_family_clean_supported": reached & ~exposure["families"],
        "masked_clean_no_decoder_truth": masked & clean & ~(route["exclusive"] | route["mixed"]),
    }
    for name, role in route.items():
        masks["masked_" + name] = masked & role
        masks["masked_clean_" + name] = masked & role & clean
    results = {}
    for name, mask in masks.items():
        row = sample_summary(values, fam, mask)
        row["log_odds_gen_vs_db"] = sample_summary(
            {"change": g["odds"] - b["odds"]}, fam, mask & g["both"] & b["both"]
        )
        if name.startswith("masked"):
            row["generated_only"] = sample_summary(calibration, fam, mask & reached)
        row["sum_delta"] = float(values["delta"][mask].sum())
        row["wins"] = int((values["delta"][mask] > 0).sum())
        row["losses"] = int((values["delta"][mask] < 0).sum())
        results[name] = row
    complete = np.ones(n, bool)

    def counts(v):
        return {
            k: int((v & rows).sum())
            for k, rows in (
                ("all", complete),
                ("members", members),
                ("masked", masked),
                ("masked_supported", reached),
            )
        }

    exposed = masked & ~clean
    result = dict(
        allow_promotion=False,
        scope="Known eligible owner and matched acquisition sensitivities. No sample log or independent release certification.",
        original_grade=GRADE,
        fit_sha256=REPAIRED,
        owner_census=CENSUS,
        source_sha256=prepare.digest(Path(__file__)),
        exposure={k: counts(v) for k, v in exposure.items()},
        source_audit={k: counts(audits[k].to_numpy()) for k in audits.columns if k != "uid"},
        exposure_uids=ids[keep & ~clean].tolist(),
        masked_exposed={
            str(uid): dict(
                supported=bool(reached[i]),
                delta=float(values["delta"][i]),
                route=next((k for k, v in route.items() if v[i]), "absent"),
            )
            for i, uid in enumerate(ids)
            if exposed[i]
        },
        mask_upper_bound=float((exposed & reached).sum() / masked.sum()),
        masked_observed_contribution=float(values["delta"][exposed].sum() / masked.sum()),
        routes=inventory,
        strata=results,
        sensitivity={
            k: sensitivity(fam, cells, values, v)
            for k, v in {
                "all": ~complete,
                "direct": exposure["direct"],
                "union": ~clean,
                "families": exposure["families"],
            }.items()
        },
    )
    result["usage"] = process()
    return result


if __name__ == "__main__":
    report = grade()
    with (ROOT / "route_audit.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(report["usage"], report["exposure"], report["source_audit"], report["masked_exposed"])
    for key, sub in report["strata"].items():
        print(key, sub["n"], sub["sum_delta"], sub.get("mean", {}).get("delta"))
