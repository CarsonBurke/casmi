"""Paired family uncertainty and matched comparisons for the frozen incidence reporter."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.special import expit

from casmi import receipt, usage
from casmi.eval.transfer import checked
from scripts.discovery import natural_incidence as ni
from scripts.discovery.far_panel_replay import RELEASE, bound
from scripts.discovery.lineage_core import check
from scripts.discovery.natural_incidence_issue import ARM, RAW

FITTED = "0b2af70c171ba5f53d091a0243c0976970854402ec35b2ded01ea59b34e9d90e"
SIGNED = {
    "query": "6cd3ca03a405ed4cc211e0c48fa2ab1e0740571649655d422704445998bee7bc",
    "placebo": "c538c0206aacb44aa8c33fcda24516d3e4c59bf2f1ac44788a91b08f2b4aa8dd",
}
DOMAINS = Path("data/tmp/discovery_far_proposer_20261211/sources")
ROLES = "2c523d9e081b34ada2e6035f8efcbc01a642ab5b2153d0d65992f664b18f03ed"


def read_predictions():
    fit = json.loads(checked(ni.ROOT / "fit.json", FITTED).read_bytes())
    packet = fit["packet"]["sha256"]
    params = json.loads(checked(ni.ROOT / "reporter.json", packet).read_bytes())
    check(params["physical_code"] == receipt.file_digest(Path(ni.__file__)), "changed reporter")
    answers = {}
    for name, digest in SIGNED.items():
        info = json.loads(checked(ni.ROOT / f"{name}.json", digest).read_bytes())
        check(
            info["code"] == receipt.file_digest(Path(__file__).with_name("natural_incidence_issue.py"))
            and info["arm"] == name
            and info["input"] == ARM[name]
            and info["packet"] == packet,
            "wrong response or fit",
        )
        answers[name] = pl.read_parquet(checked(ni.ROOT / f"{name}.parquet", info["scores"]["sha256"]))
    first, other = answers["query"], answers["placebo"]
    check(
        first["id"].equals(other["id"]) and len(first) == first["id"].n_unique() == 739, "incomplete answer"
    )
    expected = {f"{source}_{arm}" for source in ni.SCOPES for arm in ni.ARMS}
    check(set(first.columns) == set(other.columns) == {"id", *expected}, "unexpected scoring arm")
    values = {}
    for scope in ni.SCOPES:
        for arm in ni.ARMS:
            col = f"{scope}_{arm}"
            if arm != "full":
                check(first[col].equals(other[col]), "non-spectral response to shuffled intensities")
            values[col] = first[col].to_numpy()
        values[scope + "_placebo"] = other[scope + "_full"].to_numpy()
        p = params["models"][scope]
        check(np.allclose(expit(values[scope + "_constant"]), p["positive"] / p["n"]), "wrong baseline")
    check(all(np.isfinite(v).all() for v in values.values()), "invalid score")
    return first["id"], values


def population(ids):
    inventory = bound()
    check(
        all(inventory["outputs"][f"{k}/test.parquet"]["sha256"] == v for k, v in ARM.items()), "wrong release"
    )
    roles = json.loads(checked(DOMAINS / "roles.json", ROLES).read_bytes())
    check(roles["release"] == RELEASE, "foreign source roster")
    domain = pl.read_parquet(checked(DOMAINS / "domains.parquet", roles["labels"])).head(len(ids))
    targets = pl.read_parquet(
        RAW / "judge/targets.parquet",
        columns=["opaque", "regime", "naturally_absent", "multi_scan", "family"],
    )
    raw = pl.read_parquet(RAW / "query/test.parquet", columns=["molecule_id", "adduct", "precursor_mz"])
    heads = raw.unique(subset="molecule_id", maintain_order=True, keep="first")
    check(
        ids.equals(targets["opaque"])
        and ids.equals(domain["molecule_id"])
        and ids.equals(heads["molecule_id"]),
        "foreign owner or order",
    )
    mass, _ = ni.measured_masses(heads["precursor_mz"].to_numpy(), heads["adduct"])
    gnps = domain["source"].list.contains("gnps").to_numpy()
    multiplex = domain["lib"].list.contains("gnps-multiplex_ext").to_numpy()
    orbitrap = (
        domain["instrument_type"]
        .list.eval(pl.element().str.to_lowercase().str.contains("orbitrap"))
        .list.any()
        .to_numpy()
    )
    multi = targets["multi_scan"].to_numpy()
    strata = (mass // 100).astype(int) * 8 + multiplex * 4 + orbitrap * 2 + multi
    y = targets["naturally_absent"].to_numpy()
    hidden = (targets["regime"] == "C3").to_numpy()
    family = targets["family"].to_numpy()
    check((gnps.sum(), y.sum(), hidden.sum(), (gnps & y).sum()) == (384, 159, 483, 159), "status drift")
    check((multiplex & y).sum() == 82 and (orbitrap & y).sum() == 142, "source drift")
    return y, hidden, family, gnps, strata


def matched_pairs(y, labels):
    """Lists of positive and negative owners within each jointly supported stratum."""
    groups = []
    for cell in np.unique(labels):
        here = labels == cell
        yes = np.flatnonzero(y & here)
        no = np.flatnonzero(~y & here)
        if len(yes) and len(no):
            groups.append((yes, no))
    check(bool(groups), "no comparable pairs")
    return groups


def pair_auc(score, pairs, weights):
    """Strictly greater wins, ties split. Row 0 contains the observed owner weights."""
    numerator = np.zeros(len(weights))
    denominator = np.zeros(len(weights))
    for pos, neg in pairs:
        ordered = neg[np.argsort(score[neg])]
        cumulative = np.zeros((len(weights), len(neg) + 1))
        np.cumsum(weights[:, ordered], axis=1, out=cumulative[:, 1:])
        left = np.searchsorted(score[ordered], score[pos])
        right = np.searchsorted(score[ordered], score[pos], side="right")
        hits = 0.5 * (cumulative[:, left] + cumulative[:, right])
        numerator += np.einsum("ij,ij->i", weights[:, pos], hits)
        denominator += weights[:, pos].sum(axis=1) * cumulative[:, -1]
    return np.divide(numerator, denominator, out=np.full(len(weights), np.nan), where=denominator > 0)


def interval(samples):
    check(np.isfinite(samples[0]), "undefined observed metric")
    return [float(samples[0]), *np.nanquantile(samples[1:], [0.025, 0.975]).tolist()]


def report(y, groups, scores, draws, strata=None, artificial=False):
    labels = np.zeros(len(y), int) if strata is None else strata
    pairs = matched_pairs(y, labels)
    n_pos, n_neg = [sum(len(group[i]) for group in pairs) for i in (0, 1)]
    results = {
        "n": len(y),
        "positive": int(y.sum()),
        "families": len(np.unique(groups)),
        "pairs": sum(len(a) * len(b) for a, b in pairs),
        "comparable_positive": n_pos,
        "comparable_negative": n_neg,
        "mixed_cells": len(pairs),
        "all_cells": len(np.unique(labels)),
    }
    w = draws[:, groups]
    curves = {}
    metrics = {}
    for scope in ni.SCOPES:
        prior = scores[scope + "_constant"]
        for arm in [*ni.ARMS, "placebo"]:
            name = scope + "_" + arm
            s = scores[name]
            curves[name] = pair_auc(s, pairs, w) if arm != "constant" else np.full(len(w), 0.5)
            metrics[name] = {"auc": interval(curves[name])}
            if strata is None and not artificial:
                sign = np.where(y, -1.0, 1.0)
                balanced = np.logaddexp(0, sign * (s - prior))
                metrics[name].update(
                    expected=float(expit(s).sum()),
                    predicted_on_missing=float(expit(s[y]).mean()),
                    predicted_on_member=float(expit(s[~y]).mean()),
                    loss=float(np.logaddexp(0, sign * s).mean()),
                    balanced_loss=float(0.5 * (balanced[y].mean() + balanced[~y].mean())),
                )
    base = curves["outside_gnps_full"]
    results["valid_draws"] = int(np.isfinite(base[1:]).sum())
    results["auc_delta"] = {k: interval(base - v) for k, v in curves.items() if k != "outside_gnps_full"}
    results["metrics"] = metrics
    return results


def grade():
    scope = usage.Scope()
    ids, scores = read_predictions()
    y, hidden, family, gnps, strata = population(ids)
    _, groups = np.unique(family, return_inverse=True)
    k = int(groups.max()) + 1
    check(k == 599, "family roster")
    sample = np.random.default_rng(20261211).multinomial(k, np.full(k, 1 / k), size=4096)
    draws = np.vstack((np.ones(k), sample))
    del sample
    cohorts = {
        "gnps": (gnps, y),
        "all": (np.ones_like(y), y),
        "gnps_c3": (gnps & hidden, y),
        "c3": (hidden, y),
        "gnps_matched": (gnps, y),
        "artificial": (~y, hidden),
        "artificial_gnps": (gnps & ~y, hidden),
    }
    results = {}
    for name, (mask, status) in cohorts.items():
        matched = strata[mask] if name == "gnps_matched" else None
        results[name] = report(
            status[mask],
            groups[mask],
            {n: v[mask] for n, v in scores.items()},
            draws,
            matched,
            name.startswith("artificial"),
        )
        print(
            name, results[name]["n"], results[name]["positive"], results[name]["metrics"]["outside_gnps_full"]
        )
    audit = {
        "fit": FITTED,
        "inputs": SIGNED,
        "release": RELEASE,
        "domains": ROLES,
        "code": receipt.file_digest(Path(__file__)),
        "results": results,
        "process": usage.process(),
        "usage": scope.report(),
    }
    path = ni.ROOT / "grade.json"
    check(not path.exists(), "already graded")
    receipt.write(path, audit)
    print(receipt.file_digest(path), audit["process"])


if __name__ == "__main__":
    grade()
