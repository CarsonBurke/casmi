"""Reallocate source mass while preserving the single network's conditional odds."""

from __future__ import annotations

import json

import numpy as np

from casmi import cache, usage
from casmi.structure.digests import DigestStore
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import unified_grade as grade
from scripts.discovery import unified_parity as parity
from scripts.discovery import unified_writer as issue
from scripts.discovery.frontier_real import require

PRIORS = {"population": 446 / 18038, "illustrative": 0.15}
PIN = "6d37ec0be4f577a998c8ce716cd684c116aa0212862c746df9107771e126cff1"


def normalize(values):
    """Separate the within-set log odds from its search-sensitive log partition."""
    scores = np.asarray(values, dtype=np.float64)
    require(scores.ndim == 1 and np.isfinite(scores).all(), "invalid scores")
    if not len(scores):
        return scores, -np.inf
    centered = scores - scores.max()
    scale = np.log(np.exp(centered).sum())
    return centered - scale, scores.max() + scale


def conditional(catalogue, novel, p):
    """KL projection. Catalogue and novel contain *normalized* disjoint log scores."""
    require(len(catalogue) and 0 < p < 1, "invalid source support")
    if not len(novel):
        return catalogue.copy()
    return np.concatenate((catalogue + np.log1p(-p), novel + np.log(p)))


def evaluate():
    root = issue.ROOT
    signed = json.loads(grade.verified(root / "grade.json", parity.GRADE).read_bytes())
    require(
        signed["issue"] == PIN
        and signed["fit"] == grade.FIT == issue.FIT
        and signed["database"] == grade.DB == issue.DB
        and signed["grade"] == grammar.digest(grade.__file__)
        and signed["writer"] == grammar.digest(issue.__file__)
        and signed["allow_promotion"] is False,
        "changed scoring or grade",
    )
    with np.load(grade.verified(root / "decisions.npz", signed["decisions"]), allow_pickle=False) as f:
        ref = dict(f)
    menu, prices = issue.issued(PIN)
    bank, layout = grade.catalogue.open_bank(grade.catalogue.RECEIPT_SHA)
    tape, baseline, _ = grade.controls(bank, layout)
    answers, _, families = grade.catalogue.receiver(bank)
    ids = grade.sample(bank.owners, answers < 0)
    require(
        np.array_equal(bank.owners[ids], ref["owners"])
        and np.array_equal(ref["owners"], menu["owners"])
        and np.array_equal(families[ids], ref["family"])
        and np.array_equal(answers[ids] < 0, ref["missing"])
        and np.array_equal(baseline[ids], ref["counts"][:, 0])
        and ((answers < 0).mean() == PRIORS["population"]),
        "changed evaluation axes",
    )
    labels = grade.panel_targets.load()
    truth_rows = labels.rows[labels.indices(menu["owners"])]
    columns = grammar.model.store_columns()
    archive = DigestStore()
    archive.check()
    identity = archive.identity
    codes = grade.database.digests(menu["exact"])
    counts = np.zeros((len(ids), len(PRIORS), 2), np.int32)
    # Probability allocated to a generated answer outside the catalogue.
    exposure = np.zeros((len(ids), 2 + len(PRIORS)), float)
    for i, j in enumerate(ids):
        sl = slice(*menu["ptr"][i : i + 2])
        slots = menu["slots"][sl]
        db = tape[layout.scores[j] : layout.scores[j + 1]]
        start = bank.rep_start[bank.group[j]]
        repeats, _ = parity.contacts(codes[slots], identity[start : start + len(db)], ref["audit"][i, 2])
        offered = prices[sl][~repeats]
        log_db, z_db = normalize(db)
        log_new, z_new = normalize(offered)
        projected = [conditional(log_db, log_new, p) for p in PRIORS.values()]
        # Only after fixing both orders reveal the labels. Reproduce raw decisions
        # including targets seen in more than one drawing.
        graph = grammar.graph_arrays(columns, truth_rows[i])
        target = grade.certificates.key(graph)
        hits = grade.certificates.grade.locate(menu["exact"][slots], target)
        address = -1 if answers[j] < 0 else answers[j] - layout.starts[j]
        raw = grade.compare(db, address, prices[sl], hits, repeats)
        require(
            np.array_equal(raw, ref["counts"][i]) and hits.sum() == ref["audit"][i, 3],
            "changed raw or catalogue decisions",
        )
        correct = np.r_[np.arange(len(db)) == address, hits[~repeats]]
        for k, log_q in enumerate(projected):
            counts[i, k] = grade.rank(log_q, correct)
        exposure[i, 0] = address < 0 and hits.any()
        exposure[i, 1] = np.exp(z_new - np.logaddexp(z_new, z_db))
        if len(offered):
            exposure[i, 2:] = list(PRIORS.values())
        if i % 128 == 127:
            cache.release_random()
    cache.release_random()
    return ref, counts, exposure, grade.credit(baseline)


def endpoints(delta, draws):
    """Fixed-policy break-even when varying the population frequency of absent owners."""

    def threshold(values):
        indexed, absent = values[..., 0], values[..., 1]
        gap = absent - indexed
        # If the measured missing gain vanishes then no positive shift is possible
        # below 100%. If both improvements are zero then no cost at any mix.
        ratio = np.divide(-indexed, gap, out=np.ones_like(gap), where=gap > 0)
        return np.where(indexed >= 0, 0.0, ratio)

    return dict(
        point=float(threshold(delta)),
        ci95=np.quantile(threshold(draws), [0.025, 0.975]).tolist(),
        zero_absent_draws=int((draws[:, 1] <= 0).sum()),
    )


def summarize(ref, counts, exposure, baseline):
    old, raw = grade.credit(ref["counts"][:, [0, 2]]).transpose(1, 0, 2)
    values = grade.credit(counts)
    missing = ref["missing"]
    indexed = ~missing
    # Reuse paired family choices across target mixes and contrasts.
    delta = np.stack((values - old[:, None], values - raw[:, None]), axis=2)
    point = np.stack([delta[indexed].mean(0), delta[missing].mean(0)])
    draws = grade.resample(delta.reshape(len(missing), -1), missing, ref["family"])
    draws = draws.reshape((len(draws), *point.shape))
    weights = np.asarray([[1 - p, p] for p in PRIORS.values()])
    center = np.einsum("ps,spcm->pcm", weights, point)
    boot = np.einsum("ps,dspcm->dpcm", weights, draws)
    sd = boot[:, :, 0, 0].std(0, ddof=1)
    z = np.divide(
        np.abs(boot[:, :, 0, 0] - center[None, :, 0, 0]), sd, out=np.zeros(boot.shape[:2]), where=sd > 1e-13
    )
    maxerr = sd * np.quantile(z.max(1), 0.95)
    out = {}
    for k, (name, p) in enumerate(PRIORS.items()):
        whole = center[k, 0]
        before = baseline.mean(0) * (1 - p) / (1 - PRIORS["population"])
        estimate = before + whole
        mass = exposure[:, [0, 1, k + 2]]
        error = (mass[:, 1:] - mass[:, 0:1]) ** 2

        def average(x, p=p):
            return ((1 - p) * x[indexed].mean(0) + p * x[missing].mean(0)).tolist()

        groups = {}
        for s, (label, mask) in enumerate((("indexed", indexed), ("missing", missing))):
            shift = delta[mask, k, 0]
            groups[label] = dict(
                n=int(mask.sum()),
                scores=values[mask, k].mean(0).tolist(),
                totals=values[mask, k].sum(0).tolist(),
                delta=point[s, k, 0].tolist(),
                ci95=np.quantile(draws[:, s, k, 0], [0.025, 0.975], axis=0).T.tolist(),
                higher=(shift > 0).sum(0).tolist(),
                lower=(shift < 0).sum(0).tolist(),
            )
        out[name] = dict(
            prior=p,
            groups=groups,
            anchor=before.tolist(),
            estimate=estimate.tolist(),
            delta=whole.tolist(),
            ci95=np.quantile(boot[:, k, 0], [0.025, 0.975], axis=0).T.tolist(),
            simultaneous95_rr=[float(whole[0] - maxerr[k]), float(whole[0] + maxerr[k])],
            vs_raw=center[k, 1].tolist(),
            vs_raw_ci95=np.quantile(boot[:, k, 1], [0.025, 0.975], axis=0).T.tolist(),
            break_even=endpoints(point[:, k, 0, 0], draws[:, :, k, 0, 0]),
            mass_observed_raw_projected=average(mass),
            brier_raw_projected=average(error),
            relevant_ties=int(((counts[:, k, 1] > 0) & (counts[:, k, 0] < grade.metric.MAX_RANK)).sum()),
        )
    return out


def main():
    with usage.Scope() as scope:
        report = summarize(*evaluate())
    doc = dict(
        grades=report,
        fit=grade.FIT,
        issuance=PIN,
        source_grade=parity.GRADE,
        code=grammar.digest(__file__),
        joins=grammar.digest(parity.__file__),
        allow_promotion=False,
        metrics=grade.METRICS,
        draws=grade.DRAWS,
        usage=usage.process(),
        scope=scope.report(),
    )
    grammar.stamp(issue.ROOT / "conditional.json", doc)
    print(doc)


if __name__ == "__main__":
    main()
