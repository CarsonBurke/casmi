"""Paired family and held-library assessment of conditional source supervision."""

import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.special import logit

from casmi import cache, usage
from casmi.structure.digests import DigestStore
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import panel_allowlist as allowed
from scripts.discovery import unified_conditional as base
from scripts.discovery import unified_conditional_ceiling as ceiling
from scripts.discovery import unified_grade as grade
from scripts.discovery import unified_opportunity as head
from scripts.discovery import unified_parity as parity
from scripts.discovery import unified_writer as issue
from scripts.discovery.frontier_real import require

ROOT = issue.ROOT
ARMS = ("db", "fixed", *head.ARMS)
PAIRS = ((2, 0), (2, 1), (3, 0), (3, 1), (3, 2))


def signatures(owners):
    roster = allowed.Allowlist()
    pairs = roster.pairs[np.isin(roster.pairs[:, 1], owners)]
    path = grade.verified(Path("data/corpus/spectra_store/meta.parquet"), allowed.METADATA_SHA)
    meta = (
        pl.scan_parquet(path)
        .with_row_index("scan")
        .filter(pl.col("scan").is_in(pl.Series(pairs[:, 0]).implode()))
        .select("scan", "mol_id", "lib")
        .collect()
        .sort("scan")
    )
    scans, ids = (meta[k].to_numpy() for k in ("scan", "mol_id"))
    roster.require_pairs(
        scans, ids, metadata_sha256=allowed.METADATA_SHA, structures_sha256=allowed.STRUCTURES_SHA
    )
    require(
        np.array_equal(pairs, np.column_stack((scans, ids))) and not meta["lib"].null_count(),
        "bad library roster",
    )
    grouped = {int(v): set() for v in owners}
    for i, lib in zip(ids, meta["lib"], strict=True):
        name = str(lib).lower()
        name = next((key for key in ("gnps", "enveda") if key in name), name)
        grouped[int(i)].add(name)
    return [tuple(sorted(grouped[int(v)])) for v in owners]


def project():
    parent = json.loads(grade.verified(ROOT / "conditional.json", ceiling.PARENT).read_bytes())
    require(
        parent["code"] == grammar.digest(base.__file__)
        and parent["issuance"] == base.PIN
        and parent["source_grade"] == parity.GRADE
        and not parent["allow_promotion"],
        "unmatched policy",
    )
    signed = json.loads(grade.verified(ROOT / "grade.json", parity.GRADE).read_bytes())
    require(
        signed["grade"] == grammar.digest(grade.__file__)
        and signed["writer"] == grammar.digest(issue.__file__)
        and signed["issue"] == base.PIN
        and not signed["allow_promotion"],
        "incompatible prior decision",
    )
    with np.load(grade.verified(ROOT / "decisions.npz", signed["decisions"]), allow_pickle=False) as f:
        ref = dict(f)
    menu, prices = issue.issued(base.PIN)
    bank, layout = grade.catalogue.open_bank(grade.catalogue.RECEIPT_SHA)
    tape, baseline, _ = grade.controls(bank, layout)
    answers, _, families = grade.catalogue.receiver(bank)
    ids = grade.sample(bank.owners, answers < 0)
    require(
        np.array_equal(bank.owners[ids], ref["owners"])
        and np.array_equal(menu["owners"], ref["owners"])
        and np.array_equal(ref["family"], families[ids])
        and np.array_equal(answers[ids] < 0, ref["missing"])
        and np.array_equal(baseline[ids], ref["counts"][:, 0]),
        "altered owner roles",
    )
    libs = signatures(menu["owners"])
    archive = DigestStore()
    archive.check()
    codes = grade.database.digests(menu["exact"])
    labels = grade.panel_targets.load()
    rows = labels.rows[labels.indices(menu["owners"])]
    columns = grammar.model.store_columns()
    offers, design, choices = [], [], []
    for i, j in enumerate(ids):
        sl = slice(*menu["ptr"][i : i + 2])
        slots = menu["slots"][sl]
        db = tape[layout.scores[j] : layout.scores[j + 1]]
        start = bank.rep_start[bank.group[j]]
        repeats, _ = parity.contacts(
            codes[slots], archive.identity[start : start + len(db)], ref["audit"][i, 2]
        )
        d, g, x = head.features(db, prices[sl], repeats)
        design.append(x)
        graph = grammar.graph_arrays(columns, rows[i])
        hits = grade.certificates.grade.locate(menu["exact"][slots], grade.certificates.key(graph))
        answer = -1 if answers[j] < 0 else answers[j] - layout.starts[j]
        counted = grade.compare(db, answer, prices[sl], hits, repeats)
        require(np.array_equal(counted, ref["counts"][i]), "raw decision drift")
        truth = np.r_[np.arange(len(d)) == answer, hits[~repeats]]
        offers.append((d, g, truth))
        choices.append(head.cells(d, g, truth))
        if i % 128 == 127:
            cache.release_random()
    cache.release_random()
    data = head.Training.from_rows(design, ref["missing"], choices)
    return data, offers, libs, ref, parent


def grade_scores(offers, ref, parent, predictions):
    scores = np.zeros((len(ref["owners"]), len(base.PRIORS), len(predictions), len(ARMS), 3))
    scores[:, :, :, 0] = grade.credit(ref["counts"][:, 0])[:, None, None, :]
    ties = 0
    for i, (d, g, hits) in enumerate(offers):
        for k, p in enumerate(base.PRIORS.values()):
            fixed = np.array(grade.rank(head.merge(d, g, logit(p)), hits))
            scores[i, k, :, 1] = grade.credit(fixed)
            for j, output in enumerate(predictions.values()):
                for a, odds in enumerate(output[i, k]):
                    counts = grade.rank(head.merge(d, g, odds), hits)
                    scores[i, k, j, 2 + a] = grade.credit(np.array(counts))
                    ties += int(counts[0] < head.K and counts[1] > 0)
    for k, name in enumerate(base.PRIORS):
        for status, mask in (("indexed", ~ref["missing"]), ("missing", ref["missing"])):
            fixed = parent["grades"][name]["groups"][status]["scores"]
            require(
                np.allclose(scores[mask, k, 0, 1].mean(0), fixed, rtol=0, atol=1e-12),
                "conditional decision drift",
            )
    return scores, ties


def compare(scores, ref, names):
    missing = ref["missing"]
    means = np.stack([scores[~missing].mean(0), scores[missing].mean(0)])
    w = np.array([[1 - p, p] for p in base.PRIORS.values()])
    center = np.einsum("ks,skjam->kjam", w, means)
    # One joint set of family draws spans all hypotheses and both scenarios.
    draws = grade.resample(scores.reshape(len(scores), -1), missing, ref["family"])
    boot = np.einsum("ks,dskjam->dkjam", w, draws.reshape((len(draws), *means.shape)))
    left, right = zip(*PAIRS, strict=True)
    changes = center[:, :, left, :] - center[:, :, right, :]
    shifts = boot[:, :, :, left, :] - boot[:, :, :, right, :]
    sd = shifts[..., 0].std(0, ddof=1)
    z = np.divide(
        np.abs(shifts[..., 0] - changes[..., 0]), sd, out=np.zeros_like(shifts[..., 0]), where=sd > 1e-13
    )
    radius = sd * np.quantile(z.max((1, 2, 3)), 0.95)
    out = {}
    for k, prior in enumerate(base.PRIORS):
        for j, split in enumerate(names):
            policies = {}
            for a, name in enumerate(ARMS):
                diff = scores[:, k, j, a] - scores[:, k, j, 0]
                details = {}
                for group, m in (("indexed", ~missing), ("missing", missing)):
                    details[group] = dict(
                        mean=means[int(group == "missing"), k, j, a].tolist(),
                        gains=(diff[m] > 0).sum(0).tolist(),
                        losses=(diff[m] < 0).sum(0).tolist(),
                    )
                policies[name] = dict(weighted=center[k, j, a].tolist(), **details)
            contrasts = {}
            for t, (a, b) in enumerate(PAIRS):
                v = changes[k, j, t]
                e = radius[k, j, t]
                contrasts[ARMS[a] + "-" + ARMS[b]] = dict(
                    delta=v.tolist(),
                    interval95=np.quantile(shifts[:, k, j, t], [0.025, 0.975], axis=0).T.tolist(),
                    simultaneous95_rr=[float(v[0] - e), float(v[0] + e)],
                )
            out[f"{prior}/{split}"] = dict(policies=policies, contrasts=contrasts)
    return out


def run():
    data, offers, libs, ref, parent = project()
    predictions, roles = head.crossfit(data, ref["family"], libs)
    scores, ties = grade_scores(offers, ref, parent, predictions)
    report = compare(scores, ref, tuple(predictions))
    file = ROOT / "opportunity.npz"
    with file.open("xb") as f:
        np.savez_compressed(
            f,
            owners=ref["owners"],
            features=data.x,
            scores=scores,
            roles=np.array(json.dumps(roles, allow_nan=False)),
            **predictions,
        )
    return dict(
        results=report,
        shapes=list(scores.shape),
        output=grammar.digest(file),
        metrics=grade.METRICS,
        features=head.NAMES,
        priors=base.PRIORS,
        arms=ARMS,
        splits=list(predictions),
        ties=ties,
        n_cells=len(data.cost),
        n_contributing=len(np.unique(data.owner)),
        positive=int(data.target.sum()),
        roles=[(r["split"], r["key"], len(r["test"]), r["training"]["population"]["sources"]) for r in roles],
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = run()
    doc.update(
        parent=ceiling.PARENT,
        grade=grammar.digest(__file__),
        model=grammar.digest(head.__file__),
        roster=allowed.LOCK,
        usage=usage.process(),
        scope=scope.report(),
        allow_promotion=False,
    )
    grammar.stamp(ROOT / "opportunity.json", doc)
    print(doc["usage"], doc["scope"], doc["roles"])
