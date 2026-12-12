"""Direct paired intervals for the final one-spectrum scores. No fitting or acquisition labels."""

from __future__ import annotations

import json

import numpy as np
import polars as pl
import torch

from casmi.cache import random_access, release_random
from casmi.compile_cache import grant
from casmi.e2s.kpack import PackedSpectra
from casmi.eval.replay import require
from casmi.molstore import MolStore, mol_cache
from casmi.usage import Scope, process
from scripts.v33 import ion_direction as base
from scripts.v33 import ion_teacher as teacher
from scripts.v33.blind_split import _sha
from scripts.v33.ion_direction_score import IonDirectionScorer, contracts, single_inputs
from scripts.v33.ion_pairs import OUT, SPECTRA
from scripts.v33.ion_teacher_features import EVIDENCE, graph_evidence


def metrics(x):
    z = teacher.assignment(x)
    return np.stack([z["single"] + 0.5 * z["ties"], z["both"], z["exchange"]], axis=1)


def differences(treatment, control, component):
    d = treatment - control
    _, g = np.unique(component, return_inverse=True)
    data = np.stack([np.bincount(g), *(np.bincount(g, col) for col in d.T)], axis=1)
    rng = np.random.default_rng(412)
    samples = []
    for _ in range(16):
        totals = data[rng.integers(0, len(data), (128, len(data)))].sum(1)
        samples.append(totals[:, 1:] / totals[:, :1])
    values = np.stack([d.mean(0), *np.quantile(np.concatenate(samples), [0.025, 0.975], axis=0)], axis=1)
    return dict(
        net=2 * d[:, 0].sum(),
        better=int((d[:, 0] > 0).sum()),
        worse=int((d[:, 0] < 0).sum()),
        delta_single_both_exchange=values.tolist(),
    )


def controls(sp, scans, rows, store):
    obs = single_inputs(sp, scans)
    x = graph_evidence(store, rows.ravel(), sp, np.repeat(scans, 2), obs)
    q = torch.from_numpy(obs.context)
    outputs = {}
    for key, width, path, prefix in [
        ("counts", 9, base.PARAMETERS, "counts"),
        ("teacher", len(EVIDENCE), teacher.PARAMETERS, "full"),
    ]:
        model = teacher.Differential(width)
        with np.load(path) as ckpt:
            model.load_state_dict({k: torch.from_numpy(ckpt[prefix + "." + k]) for k in model.state_dict()})
        probs = teacher.predict(model.eval(), torch.from_numpy(x[:, :, :width]), q, np.arange(len(x)))
        outputs[key] = metrics(base.judge.scores(teacher.margins(probs), np.diff(obs.off[::2]), obs.weight))
    return outputs


def run():
    torch.set_num_threads(grant())
    first, second = contracts()
    require(
        _sha(teacher.PARAMETERS) == json.loads(teacher.REPORT.read_bytes())["parameters"], "teacher drift"
    )
    file = OUT / "pairs.parquet"
    require(_sha(file) == teacher.PAIR_SHA, "study roster drift")
    p = pl.read_parquet(file).filter(pl.col("fold") == 0)
    sp = PackedSpectra.load(SPECTRA)
    store = MolStore(mol_cache())
    for col in (sp.off, sp.w, sp.mz, sp.ce, sp.charge, sp.precursor_mz):
        random_access(col)
    ids = p.select("s", "t").to_numpy().astype(np.int64).ravel()
    rows = np.repeat(p.select("row_x", "row_y").to_numpy().astype(np.int64), 2, axis=0)
    scores = controls(sp, ids, rows, store)
    release_random()
    new = IonDirectionScorer.load().score_pairs(store, rows, sp, ids)
    scores["query"] = metrics(new["local_query"])
    groups = base.judge.strata(p, store)
    release_random()
    for g, mask in groups.items():
        for name, data in scores.items():
            expected = (
                second["results"][g]["local"]["query"] if name == "query" else first["results"][g][name]
            )
            require(
                np.array_equal(data[mask].mean(0), [expected[k] for k in ("single", "both", "exchange")]),
                "score drift",
            )
        for name in ("teacher", "counts"):
            print(
                g,
                name,
                json.dumps(
                    differences(scores["query"][mask], scores[name][mask], p["component"].to_numpy()[mask])
                ),
            )


if __name__ == "__main__":
    with Scope() as scope:
        run()
    print(process(), scope.report())
