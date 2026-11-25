"""Cross-fit a separate catalogue prior and compare fixed-slate ranking systems."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.absent.posterior import fit_catalogue_prior, fit_inverse_temperature
from casmi.compile_cache import grant
from scripts.bayes_posterior.beam_read import PackedScores, pack_scores, physical_rows
from scripts.bayes_posterior.prior_inputs import PriorInputs, load
from scripts.iso_unified.evaluate import expected_rr, paired

PRIORS = ("bounded_prior", "aggressive_popularity")
TEST_PANELS = ("h1", "np500")
PROXY_WEIGHTS = {0: .75, 1: .11, 2: .14}


@dataclass(frozen=True)
class PackedPrior:
    queries: pl.DataFrame
    rows: pl.DataFrame
    spectral: PackedScores
    features: np.ndarray


def pack(panel: PriorInputs) -> PackedPrior:
    queries = panel.queries.sort("qid")
    rows = physical_rows(queries, panel.rows)
    spectral = pack_scores(queries["qid"].to_numpy(), rows)
    features = np.zeros((*spectral.scores.shape, 2))
    features[spectral.query, spectral.slot] = np.column_stack((
        -np.expm1(-rows["log1p_pc_synonyms"].to_numpy() / np.log(10.)),
        rows["np_registry"].to_numpy(),
    ))
    return PackedPrior(queries, rows, spectral, features)


def transfer_guard(data: Path, w1: pl.DataFrame, held: pl.DataFrame) -> pl.DataFrame:
    """Remove whole W1 fit families touching either external comparison panel."""
    from casmi.e2s.isomers import IsomerStore
    from casmi.prior2.families import FamilyIndex
    from scripts.setrank.prep_cv import structures

    roles = ["truth_key", "truth_formula", "truth_smiles"]
    fit = w1.select(*roles)
    test = held.select(*roles)
    together = pl.concat([fit, test]).rename({"truth_smiles": "smiles"})
    if any(together[c].null_count() for c in together.columns):
        raise ValueError("signed prior panel families have incomplete truth structure identities")
    fp, scaffold = structures(together, IsomerStore.open(data / "e2s/isomers", unmasked=True))
    if not fp.any(axis=1).all():
        raise ValueError("a signed prior panel truth lacked a canonical family fingerprint")
    n = len(fit)
    shared_exact = np.isin(fit["truth_key"].to_numpy(), test["truth_key"].to_numpy())
    shared_formula = np.isin(fit["truth_formula"].to_numpy(), test["truth_formula"].to_numpy())
    shared_scaffold = (scaffold[:n] != "") & np.isin(scaffold[:n], scaffold[n:])
    related = FamilyIndex.build(fp[n:]).excludes(fp[:n], grant())
    seeds = shared_exact | shared_formula | shared_scaffold | related
    families = w1["family"].to_numpy()
    veto = np.isin(families, families[seeds])
    return w1.select("qid", "family").with_columns(
        shared_key=pl.Series(shared_exact), shared_formula=pl.Series(shared_formula),
        shared_scaffold=pl.Series(shared_scaffold), morgan_ge_07=pl.Series(related), veto=pl.Series(veto),
    )


def _fit(view: PackedPrior, train: np.ndarray) -> tuple[float, np.ndarray, dict]:
    q = view.queries
    scores, truth = view.spectral.scores, view.spectral.truth
    truth_ok = (np.isfinite(scores) & truth).any(axis=1)
    fit = q["guarded"].to_numpy() & train & truth_ok
    pools = q["pool"].to_numpy()
    member = q["member"].to_numpy()
    bands = (fit & (pools == "np") & ~member,
             fit & (pools == "pub") & ~member,
             fit & np.isin(pools, ("np", "pub")) & member)
    counts = dict(zip(("np_nonmember", "pub_nonmember", "np_pub_member"),
                      (int(x.sum()) for x in bands), strict=True))
    if not all(counts.values()):
        raise ValueError("board-safe prior training lost a fixed population cell")
    weights = np.zeros(len(q))
    for mask, share in zip(bands, (.50, .25, .25), strict=True):
        weights[mask] = share / mask.sum()
    use = weights > 0
    beta = fit_inverse_temperature(scores[use], truth[use], weights[use])
    coefs = fit_catalogue_prior(scores[use] * beta, truth[use], view.features[use], weights[use])
    return beta, coefs, {"beta_spectral": beta, "prior_weights": coefs.tolist(), "fit": counts,
                         "guarded_training_queries": int((q["guarded"].to_numpy() & train).sum())}


def _scores(view: PackedPrior, partitions: list[tuple[np.ndarray, float, np.ndarray]]) -> pl.DataFrame:
    scores = view.spectral.scores.copy()
    for mask, beta, prior in partitions:
        scores[mask] = view.spectral.scores[mask] + (view.features[mask] @ prior) / beta
    return view.rows.with_columns(
        bounded_prior=pl.Series(view.spectral.unpack(scores)),
        aggressive_popularity=pl.col("score") + 4. * pl.col("log1p_pc_synonyms").cast(pl.Float64),
    )


def _group_report(per: pl.DataFrame, arms: tuple[str, ...]) -> dict:
    if per.is_empty():
        return {"queries": 0}
    family = per["family"].to_numpy()
    base = per["score"].to_numpy()
    return {
        "queries": len(per),
        "mrr_at_25": {arm: per[arm].mean() for arm in arms},
        "delta_vs_spectral": {arm: paired(per[arm].to_numpy() - base, family) for arm in arms if arm != "score"},
    } | ({
        "paired_vs_lightgbm": {a: paired(per[a].to_numpy() - per["lightgbm"].to_numpy(), family)
                                for a in ("score", *PRIORS)},
    } if "lightgbm" in arms else {})


def _proxy(per: pl.DataFrame, arms: tuple[str, ...]) -> dict:
    from scripts.ranker.lab import cluster_boot

    bands = [
        per.filter((pl.col("pool") == "np") & ~pl.col("member")),
        per.filter((pl.col("pool") == "pub") & ~pl.col("member")),
        per.filter(pl.col("pool") == "e180"),
    ]
    joined = pl.concat([q.with_columns(pl.lit(i).alias("cell")) for i, q in enumerate(bands)])
    comparisons = [arm for arm in arms if arm != "score"]
    margins = np.column_stack([(joined[arm] - joined["score"]).to_numpy() for arm in comparisons])
    samples = cluster_boot(margins, joined["cell"].to_numpy(), joined["family"].to_numpy(), PROXY_WEIGHTS)
    limits = np.quantile(samples, (.025, .975), axis=0)
    return {
        "queries": [len(q) for q in bands],
        "pool_weights": {"np_nonmember": .75, "pub_nonmember": .11, "e180": .14},
        "mrr_at_25": {arm: sum(PROXY_WEIGHTS[i] * q[arm].mean() for i, q in enumerate(bands)) for arm in arms},
        "delta_ci_vs_spectral": {a: limits[:, i].tolist() for i, a in enumerate(comparisons)},
    }


def _report(panel: PriorInputs, view: PackedPrior, scores: pl.DataFrame, name: str) -> tuple[pl.DataFrame, dict]:
    comparators = ("lightgbm", "lightgbm_raw") if panel.benchmark else ("kin2",)
    arms = ("score", *PRIORS, *comparators)
    for arm in comparators:
        if arm not in scores.columns or not scores[arm].is_finite().fill_null(False).any():
            raise ValueError(f"{name} baseline {arm} is unavailable on the signed slate")
    per = expected_rr(view.queries, scores, arms).filter("guarded")
    groups = {"all": _group_report(per, arms)}
    if name == "w1":
        for pool in ("np", "pub"):
            for flag in (False, True):
                group = per.filter((pl.col("pool") == pool) & (pl.col("member") == flag))
                groups[f"{pool}_{'member' if flag else 'nonmember'}"] = _group_report(group, arms)
        groups["nonmember_pool_mix"] = _proxy(per, arms)
    else:
        groups["near_isomers"] = _group_report(per.filter(pl.col("nn_tanimoto") >= .8), arms)
    return per, {
        "benchmark": panel.benchmark, "missing_baselines": panel.missing_baselines,
        "support": int(per["bag_has_truth"].sum()),
        "catalogue_metadata": {"rows": len(scores), "synonym_count_measured": scores["pc_synonyms"].len()
                               - scores["pc_synonyms"].null_count(), "positive_registry": int(scores["np_registry"].sum())},
        "rank": groups,
    }


def run(data: Path, out: Path) -> None:
    with usage.Scope() as scope:
        panels = {panel: load(data, panel) for panel in ("w1", *TEST_PANELS)}
        packed = {panel: pack(values) for panel, values in panels.items()}
        w1 = packed["w1"]
        if w1.queries.group_by("family").agg(pl.col("fold_family").n_unique())["fold_family"].max() != 1:
            raise ValueError("frozen W1 prior folds split a family")
        if w1.queries.group_by("truth_key").agg(pl.col("fold_family").n_unique())["fold_family"].max() != 1:
            raise ValueError("frozen W1 prior folds split a truth key")
        folds = w1.queries["fold_family"].to_numpy()
        partition, fit_reports = [], {}
        for fold in sorted(set(folds)):
            beta, prior, note = _fit(w1, folds != fold)
            partition.append((folds == fold, beta, prior))
            fit_reports[str(fold)] = note
        truth_columns = ("truth_key", "truth_formula", "truth_smiles")
        held = pl.concat([panels[n].queries.select(truth_columns) for n in TEST_PANELS])
        veto = transfer_guard(data, w1.queries, held)
        beta, prior, transfer = _fit(w1, ~veto["veto"].to_numpy())
        transfer["veto"] = {name: int(veto[name].sum()) for name in veto.columns if name not in ("qid", "family")}
        out.mkdir(parents=True, exist_ok=True)
        veto.write_parquet(out / "transfer-veto.parquet")
        outputs = {"transfer-veto.parquet": receipt.file_digest(out / "transfer-veto.parquet")}
        summaries, sources = {}, {}
        for name, values in panels.items():
            view = packed[name]
            recipe = partition if name == "w1" else [(np.ones(len(view.queries), bool), beta, prior)]
            scores = _scores(view, recipe)
            table, summaries[name] = _report(values, view, scores, name)
            target = out / f"{name}-per-query.parquet"
            table.drop("truth_key", "truth_smiles").write_parquet(target)
            outputs[target.name] = receipt.file_digest(target)
            sources.update({f"{name}/{k}": v for k, v in values.sources.items()})
        report = receipt.receipt(sources, {
            "panels": summaries,
            "w1_fit": fit_reports,
            "transfer_fit": transfer,
            "clean_z": {"missing": "no complete admissible Stage 3 and released LightGBM live score tapes"},
            "usage": scope.report(),
        })
        report["outputs"] = outputs
        receipt.write(out / "read.json", report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.out)


if __name__ == "__main__":
    main()
