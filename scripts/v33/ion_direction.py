"""Fit exclusive-sign predictors on the training-only paired ion study.

Run via cpujob. No inference function receives the alternate spectrum.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from casmi.cache import random_access, release_random
from casmi.compile_cache import grant
from casmi.e2s.kpack import PackedSpectra
from casmi.eval.replay import require
from casmi.molstore import MolStore, mol_cache
from casmi.usage import Scope, process
from scripts.v33 import ion_direction_paths as paths
from scripts.v33 import ion_direction_read as judge
from scripts.v33 import ion_teacher as primary
from scripts.v33.blind_split import _sha
from scripts.v33.ion_pairs import OUT, SPECTRA
from scripts.v33.ion_teacher_control import ORIGINAL
from scripts.v33.ion_teacher_features import CONTEXT, EVIDENCE, graph_evidence, observations, presence_labels

REPORT = OUT / "direction.json"
PARAMETERS = OUT / "direction.npz"
CONTROL = OUT / "teacher_control.json"
CHECK = "c594a2591cf9095eadc8093fae3a1c74e545123abde0465a3e1c078d54f8d8b0"
ARMS = {
    "one_cut": paths.columns((0,)),
    "without_two": paths.columns((0, 2)),
    "local": paths.columns(linked=False),
    "paths": paths.columns(),
}


class Direction(nn.Module):
    """Antisymmetric log odds conditional on only one scan recording the ion."""

    def __init__(self, width: int):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(2 * width + len(CONTEXT), 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 1)
        )

    def forward(self, evidence, context):
        left, right = evidence.unbind(1)
        a, b = self.score(
            torch.cat([torch.cat([left, right, context], 1), torch.cat([right, left, context], 1)])
        ).chunk(2)
        return (a - b).flatten()


def exclusive_weights(labels, lengths, judge_mask):
    train = (~judge_mask) & (labels < 2)
    q = np.repeat(np.arange(len(lengths)), lengths)
    counts = np.bincount(q[train], minlength=len(lengths))
    w = np.zeros(len(train), np.float32)
    w[train] = 1.0 / counts[q[train]]
    return np.flatnonzero(train), torch.from_numpy(w)


def fit_direction(x, q, labels, selected, weights):
    torch.manual_seed(132)
    model = Direction(x.shape[-1])
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    idx = torch.from_numpy(selected)
    target = (labels == 0).float()
    rng = torch.Generator().manual_seed(48)
    trace = []
    for _ in range(5):
        total = 0.0
        for i in idx[torch.randperm(len(idx), generator=rng)].split(primary.BATCH):
            logit = model(x.index_select(0, i), q.index_select(0, i))
            w = weights[i]
            score = nn.functional.binary_cross_entropy_with_logits(
                logit, target[i], weight=w, reduction="sum"
            )
            opt.zero_grad(set_to_none=True)
            (score / w.sum()).backward()
            opt.step()
            total += score.item()
        trace.append(total / float(weights[idx].sum()))
    return model.eval(), trace


@torch.no_grad()
def infer(model, x, q, test):
    out = [
        model(x.index_select(0, i), q.index_select(0, i)) for i in torch.from_numpy(test).split(primary.BATCH)
    ]
    return torch.cat(out).double().numpy()


def checked_inputs():
    require(_sha(primary.REPORT) == ORIGINAL and _sha(CONTROL) == CHECK, "unexpected frozen teacher")
    receipt = json.loads(primary.REPORT.read_bytes())
    require(_sha(primary.PARAMETERS) == receipt["parameters"], "wrong teacher parameters")
    pairs, ids, rows, metadata = primary.roster()
    sp = PackedSpectra.load(SPECTRA)
    for a in [sp.mz, sp.w, sp.off, sp.charge, sp.precursor_mz, sp.ce]:
        random_access(a)
    peaks = observations(sp, ids)
    ok = np.diff(peaks.mz) >= 0
    ok[peaks.off[1:-1] - 1] = True
    require(ok.all() and len(peaks.mz) == 1_475_125, "peak order or selection changed")
    y = presence_labels(ids, peaks.off, peaks.mz, sp.off, sp.mz, sp.w)
    if not all(receipt["inputs"][k] == v for k, v in metadata.items()):
        # The peak-selection fix requires a bytewise proof against the issued observations.
        from scripts.v33.ion_teacher_parity import verify_features

        verify_features(receipt["inputs"], metadata, peaks, y)
    release_random()
    store = MolStore(mol_cache())
    require(store.root.name == receipt["inputs"]["store"], "changed molstore")
    return pairs, ids, rows, sp, peaks, y, store


def frozen(x, q, labels, weights, train, test):
    """Matched counts replay plus frozen full logits for comparison."""
    model = primary.Differential(len(EVIDENCE))
    with np.load(primary.PARAMETERS) as ckpt:
        model.load_state_dict({k: torch.from_numpy(ckpt["full." + k]) for k in model.state_dict()})
    teacher = primary.predict(model.eval(), x, q, test)
    count_x = x[:, :, :9].contiguous()
    counts, _ = primary.fit(count_x, q, labels, weights, train)
    return {"teacher": teacher, "counts": primary.predict(counts, count_x, q, test)}, counts


def state(model):
    return {k: v.detach().numpy() for k, v in model.state_dict().items()}


def run():
    torch.set_num_threads(grant())
    pairs, ids, rows, sp, peaks, y, store = checked_inputs()
    held = pairs["fold"].to_numpy() == 0
    n = np.diff(peaks.off)
    judge_mask = np.repeat(np.repeat(held, 2), n)
    train, test = np.flatnonzero(~judge_mask), np.flatnonzero(judge_mask)
    train_excl, ew = exclusive_weights(y, n, judge_mask)
    lengths = n[np.repeat(held, 2)]
    tested = pairs.filter(held)
    groups = judge.strata(tested, store)
    evidence = graph_evidence(store, rows, sp, ids, peaks)
    release_random()
    print(
        "exclusive training",
        len(train_excl),
        "peaks",
        len(y),
        "groups",
        {k: int(v.sum()) for k, v in groups.items()},
        process(),
        flush=True,
    )
    q = torch.from_numpy(peaks.context)
    labels = torch.from_numpy(y)
    weight = peaks.weight[test]
    x = torch.from_numpy(evidence)
    baseline, counts = frozen(x, q, labels, torch.from_numpy(peaks.weight), train, test)
    records = {}
    models = {"counts": state(counts)}
    traces = {}

    def record(name, conditional, votes, primary_weight):
        pooling = weight if primary_weight else np.repeat(1.0 / lengths, lengths)
        scores = judge.scores(votes, lengths, pooling)
        records[name] = judge.measure(conditional, scores, lengths, y[test], weight)
        print(
            name,
            [round(float(records[name]["single"][groups[k]].mean()), 5) for k in groups],
            process(),
            flush=True,
        )

    controls = json.loads(CONTROL.read_bytes())["results"]
    for key, prob in baseline.items():
        conditional = np.log(prob[:, 0]) - np.log(prob[:, 1])
        votes = primary.margins(prob)
        record(key, conditional, votes, True)
        for g in ("all", "near"):
            ref = controls[g]["full" if key == "teacher" else key]
            mask = groups[g]
            require(records[key]["strict"][mask].mean() == ref["single"], "changed accuracy")
            require(
                abs(records[key]["nll"][mask].mean() / 2 - ref["direction_nll"]) < 1e-10,
                "changed conditional NLL",
            )
        record(key + "_uniform", conditional, votes, False)
    print("controls verified", flush=True)

    def treatment(name, data):
        net, trace = fit_direction(data, q, labels, train_excl, ew)
        traces[name] = trace
        models[name] = state(net)
        logits = infer(net, data, q, test)
        record(name, logits, logits, False)
        record(name + "_weighted", logits, logits, True)

    treatment("pool", x)
    old_counts = evidence[:, :, 5:9].copy()
    del x, evidence
    features = paths.pathways(store, rows, sp, ids, peaks)
    release_random()
    old_counts[:, :, 1] = np.log1p(np.expm1(old_counts[:, :, 0]) + np.expm1(old_counts[:, :, 1]))
    require(
        np.allclose(features[:, :, : paths.LOCAL : paths.WIDTH], old_counts[:, :, 1:], atol=2e-6),
        "mass join or cut counts differ",
    )
    require(np.isfinite(features).all(), "nonfinite paths")
    print("matched physical pathways", features.shape, process(), flush=True)
    del old_counts
    for key, idx in ARMS.items():
        data = features if key == "paths" else np.take(features, idx, axis=2)
        treatment(key, torch.from_numpy(data))
        del data
    del features
    results = {k: judge.group_result(records, tested["component"].to_numpy(), v) for k, v in groups.items()}
    with PARAMETERS.open("xb") as file:
        np.savez(file, **{arm + "." + k: v for arm, net in models.items() for k, v in net.items()})
    return {
        "teacher": ORIGINAL,
        "control": CHECK,
        "learner": _sha(Path(__file__)),
        "paths": _sha(Path(paths.__file__)),
        "read": _sha(Path(judge.__file__)),
        "model_sha": _sha(PARAMETERS),
        "train_exclusive": len(train_excl),
        "traces": traces,
        "results": results,
    }


def main():
    require(not REPORT.exists() and not PARAMETERS.exists(), "diagnostic already issued")
    with Scope() as scope:
        report = run()
    report.update(process=process(), scope=scope.report())
    with REPORT.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(_sha(REPORT), report["process"], report["scope"])
    for group in ("near", "one_end"):
        print(group, report["results"][group]["paths"])


if __name__ == "__main__":
    main()
