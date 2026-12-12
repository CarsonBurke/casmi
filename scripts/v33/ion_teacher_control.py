"""Exploratory counts control and shared-abundance probe for the frozen local diagnostic."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from numba import njit

from casmi.cache import random_access, release_random
from casmi.compile_cache import grant
from casmi.e2s.kpack import PackedSpectra
from casmi.eval.replay import require
from casmi.forward.data import MATCH_ABS, MATCH_PPM
from casmi.molstore import MolStore, mol_cache
from casmi.usage import Scope, process
from scripts.v33 import ion_teacher as primary
from scripts.v33.blind_split import _sha
from scripts.v33.ion_pairs import OUT, SPECTRA
from scripts.v33.ion_teacher_features import EVIDENCE, graph_evidence, observations, presence_labels

ORIGINAL = "913c3e63097398dd9064e4de4847ba8ac834cfe0c6f1c76613ac8fdfb19dfb28"
REPORT = OUT / "teacher_control.json"


@njit(cache=True)
def own_log_weight(ids, peaks, offset, mz, off, w):
    """Only the query's observed packed weight, before top-48 renormalization."""
    own = np.empty(len(peaks), np.float32)
    for j, s in enumerate(ids):
        p = off[s]
        for i in range(offset[j], offset[j + 1]):
            while p < off[s + 1] and (mz[p] < peaks[i] or w[p] == 0):
                p += 1
            if p == off[s + 1] or mz[p] != peaks[i]:
                raise ValueError("selected ion absent from its own scan")
            own[i] = np.log(w[p])
            p += 1
    return own


@njit(cache=True)
def training_targets(ids, peaks, offset, mz, off, w, own, fit_shared):
    """Two measured log weights. No second weight is read for any held question."""
    target = np.empty((len(peaks), 2), np.float32)
    for j in range(len(ids)):
        s = ids[j ^ 1]
        lo = off[s]
        for i in range(offset[j], offset[j + 1]):
            if not fit_shared[i]:
                continue
            p = peaks[i]
            tol = max(MATCH_ABS, p * MATCH_PPM * 1e-6)
            while lo < off[s + 1] and mz[lo] < p - tol:
                lo += 1
            k = lo
            top = 0.0
            while k < off[s + 1] and mz[k] <= p + tol:
                top = max(top, w[k])
                k += 1
            if top <= 0:
                raise ValueError("missing paired abundance")
            target[i, j % 2] = own[i]
            target[i, 1 - j % 2] = np.log(top)
    return target[fit_shared]


def ion_coordinates(context):
    # This head must predict both amplitudes without seeing the observed one or scan richness.
    inputs = context.clone()
    inputs[:, 4:6] = 0
    return inputs


def gaussian(output):
    return output[:, :2] - 4, 4 * torch.tanh(output[:, 2] / 4)


def fit_abundance(evidence, context, targets):
    model = primary.Differential(len(EVIDENCE))
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    records = []
    for _ in range(5):
        total = 0.0
        for i in torch.randperm(len(evidence)).split(primary.BATCH):
            mean, log_var = gaussian(model(evidence.index_select(0, i), context.index_select(0, i)))
            error = (mean - targets[i]).square().mean(1)
            loss = 0.5 * (error * (-log_var).exp() + log_var).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item() * len(i)
        records.append(total / len(evidence))
    return model.eval(), records


@torch.no_grad()
def log_ratio(model, evidence, context, observed):
    odds = []
    for i in torch.arange(len(observed)).split(primary.BATCH):
        mean, log_var = gaussian(model(evidence.index_select(0, i), context.index_select(0, i)))
        distance = (observed[i, None] - mean).square()
        odds.append(0.5 * (distance[:, 1] - distance[:, 0]) * (-log_var).exp())
    return torch.cat(odds).double().numpy()


def allocate(prob, llr):
    x = prob[:, 0] + prob[:, 2] * np.exp(-np.logaddexp(0, -llr))
    y = prob[:, 1] + prob[:, 2] * np.exp(-np.logaddexp(0, llr))
    return np.log(x) - np.log(y)


def contrast(rows, counts, cluster, mask):
    def half_tie(m):
        return {**m, "single": m["single"] + 0.5 * m["ties"]}

    return primary.paired(half_tie(rows), half_tie(counts), cluster, mask)


def evaluate(test, pairs, lengths, prob, counts, llr, y, w):
    held = pairs.filter(pairs["fold"] == 0)
    n = len(held)
    q = np.repeat(np.arange(n * 2), lengths)
    weight = w[test]
    label = y[test]
    cluster = held["component"].to_numpy()
    full = primary.measurements(prob, q, label, weight, 2 * n)
    coarse = primary.measurements(counts, q, label, weight, 2 * n)
    amp = primary.measurements(allocate(prob, llr), q, label, weight, 2 * n)
    shared = label == 2
    shared_nll = np.logaddexp(0, np.where(q % 2 == 0, -llr, llr))
    results = {}
    for name, mask in {"all": np.ones(n, bool), "near": held["similarity"].to_numpy() >= 0.5}.items():
        eligible = shared & mask[q // 2]
        change = contrast({**full, **amp}, full, cluster, mask)
        results[name] = {
            "pairs": int(mask.sum()),
            "counts": primary.summarize(coarse, mask),
            "full": primary.summarize(full, mask),
            "abundance": primary.summarize(amp, mask),
            "full_minus_counts": contrast(full, coarse, cluster, mask),
            "abundance_minus_full": {key: change[key] for key in ("single", "both", "exchange")},
            "shared_direction_nll": float(np.average(shared_nll[eligible], weights=weight[eligible])),
            "shared_observations": int(eligible.sum()),
        }
    return results


def run():
    torch.set_num_threads(grant())
    require(_sha(primary.REPORT) == ORIGINAL, "unexpected primary")
    receipt = json.loads(primary.REPORT.read_bytes())
    require(_sha(primary.PARAMETERS) == receipt["parameters"], "wrong teacher")
    pairs, ids, rows, metadata = primary.roster()
    require(all(receipt["inputs"][key] == value for key, value in metadata.items()), "roster or code changed")
    sp = PackedSpectra.load(SPECTRA)
    for values in [sp.mz, sp.w, sp.off, sp.charge, sp.precursor_mz, sp.ce]:
        random_access(values)
    peaks = observations(sp, ids)
    labels = presence_labels(ids, peaks.off, peaks.mz, sp.off, sp.mz, sp.w)
    lengths = np.diff(peaks.off)
    held = np.repeat(pairs["fold"].to_numpy() == 0, 2)
    judge = np.repeat(held, lengths)
    train, test = np.flatnonzero(~judge), np.flatnonzero(judge)
    fit_shared = ~judge & (labels == 2)
    own = own_log_weight(ids, peaks.mz, peaks.off, sp.mz, sp.off, sp.w)
    targets = training_targets(ids, peaks.mz, peaks.off, sp.mz, sp.off, sp.w, own, fit_shared)
    release_random()
    store = MolStore(mol_cache())
    require(store.root.name == receipt["inputs"]["store"], "fragment store changed")
    x = graph_evidence(store, rows, sp, ids, peaks)
    release_random()
    print("ions", len(test), "shared training", len(targets), process(), flush=True)
    context = torch.from_numpy(peaks.context)
    reference = primary.Differential(len(EVIDENCE))
    with np.load(primary.PARAMETERS) as params:
        reference.load_state_dict({k: torch.from_numpy(params["full." + k]) for k in reference.state_dict()})
    prob = primary.predict(reference.eval(), torch.from_numpy(x), context, test)
    small = torch.from_numpy(np.ascontiguousarray(x[:, :, :9]))
    control, trace = primary.fit(
        small, context, torch.from_numpy(labels), torch.from_numpy(peaks.weight), train
    )
    counts = primary.predict(control, small, context, test)
    del small
    torch.manual_seed(132)
    clean = ion_coordinates(context)
    model, amp_trace = fit_abundance(
        torch.from_numpy(x[fit_shared]), clean[fit_shared], torch.from_numpy(targets)
    )
    llr = log_ratio(model, torch.from_numpy(x[test]), clean[test], torch.from_numpy(own[test]))
    results = evaluate(test, pairs, lengths[held], prob, counts, llr, labels, peaks.weight)
    for name in results:
        require(results[name]["full"] == receipt["results"][name]["full"], "exact readback failed")
    return dict(
        primary=ORIGINAL,
        source=_sha(Path(__file__)),
        columns=EVIDENCE[:9],
        single_intervals="ties half credit",
        counts_trace=trace,
        amplitude_trace=amp_trace,
        training_shared=len(targets),
        results=results,
    )


if __name__ == "__main__":
    require(not REPORT.exists(), "report already issued")
    with Scope() as scope:
        report = run()
    report.update(process=process(), usage=scope.report())
    with REPORT.open("x") as dst:
        json.dump(report, dst, indent=2, allow_nan=False)
        dst.write("\n")
    print(_sha(REPORT), report)
