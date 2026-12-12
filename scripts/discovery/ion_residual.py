"""Test conditional signed ion odds on exactly the previously issued pairs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from casmi.compile_cache import grant
from casmi.eval.replay import require, roster
from casmi.eval.screen import PINS
from casmi.eval.transfer import checked
from casmi.metric import grouped_rr
from casmi.molstore import MolStore, mol_cache
from casmi.usage import Scope, process
from scripts.discovery import choice, choice_attribution
from scripts.discovery import ion_residual_fit as fitted
from scripts.discovery import ion_residual_oracle as bound
from scripts.discovery import ion_transfer as audit
from scripts.discovery import ion_transfer_policy as policy
from scripts.discovery import ion_transfer_score as scorer
from scripts.discovery.ion_transfer_sources import checked_source
from scripts.posterior.domains import _design
from scripts.v33 import ion_direction_score as adapter
from scripts.v33.blind_split import _sha

ROOT = Path("data/tmp/ion_residual_20261211")
OUT = ROOT / "report.json"
SCORES_SHA = "09389a76d576e96dfd787bf9b442c36aeb42c30766f2b04cf7c53da64a335411"


def replay():
    """Recompute only previously used inputs and verify every old breakdown."""
    previous = json.loads(checked(audit.RESULT, SCORES_SHA).read_bytes())
    for name, sha in previous["sources"].items():
        checked_source(Path(__file__).with_name(name), sha)
    result = previous["report"]
    checked_source(Path(scorer.__file__), result["study"])
    checked(Path(adapter.__file__), result["adapter"])
    require(result["trained"] == adapter.FIT_SHA and result["checkpoint"] == "local_query", "wrong arm")
    support = json.loads(checked(audit.AUDIT, result["support"]).read_bytes())["report"]
    current, state = audit.project()
    require(current == support, "changed support")
    d, selected, duels, weight, menu, score, truth, prior, generated, masked = state
    pairs = duels[selected]
    rows = d["rows"][selected]
    idx = pairs[:, 0]
    torch.set_num_threads(grant())
    store = MolStore(mol_cache())
    model = adapter.IonDirectionScorer.load()
    margin, size, conflicts = scorer.votes(model, store, rows, d["packed"], idx, d["query_index"], d["valid"])
    require(size.sum() == 1326 and len(margin) == 536, "wrong vote count")
    route = generated[selected]
    cells = dict(
        member=~masked[idx],
        masked=masked[idx],
        catalogue=~route,
        generated=route,
        single=size == 1,
        multi=size > 1,
        multi_conflict=conflicts,
        **scorer.geometry(store, rows),
    )
    new, parts = scorer.readout(menu.start, score, truth, prior, pairs, margin, weight, cells)
    require(parts == result["breakdown"], "reconstructed decisions changed")
    np.testing.assert_allclose(weight @ new, result["paired"]["scores"]["exact"]["ion"], atol=1e-12)
    forced = policy.swapped(score, pairs, np.ones(len(pairs), bool))
    diff = np.nan_to_num(grouped_rr(menu.start, truth, forced), nan=0.0) - prior
    value = (weight * diff)[idx] * (truth[pairs[:, 1]] | truth[pairs[:, 2]])
    gap = score[pairs[:, 1]] - score[pairs[:, 2]]
    np.testing.assert_allclose(value[margin < 0].sum(), parts["all"]["net"], atol=1e-12)
    return d["family"], pairs, margin, route, weight, menu, score, truth, masked, gap, value


def axes(family, masked):
    panel, views = roster(policy.DATA)
    frame, ix = _design(policy.DATA, panel, views)
    exact = panel.filter(views["v13_C1C2"] | views["c3"])
    require(
        np.array_equal(frame[ix]["family"].to_numpy(), family)
        and np.array_equal(exact["masked_c3"].to_numpy(), masked),
        "changed panel",
    )
    path = policy.DATA / "tmp/v32_full_run_20261211/slates/eval_1012_v13cond/panel_meta.json"
    meta = json.loads(checked(path, PINS["panel_meta"]).read_bytes())
    return {
        "libraries": frame[ix]["library"].to_numpy(),
        "panel": np.asarray([meta["uid_to_fold"][u] for u in exact["uid"]]),
    }


def measure():
    family, pairs, ion, route, weight, menu, score, truth, masked, gap, value = replay()
    archive = json.loads(checked(choice.base.ROOT / "choice.json", choice_attribution.PRIMARY).read_bytes())[
        "full"
    ]
    comparison = {}
    for key, axis in axes(family, masked).items():
        fit = fitted.crossfit(menu, pairs, ion, truth, family, axis, archive["fits"][key])
        read = fitted.evaluate(menu, pairs, ion, truth, family, masked, weight, fit)
        baseline = "direct" if key == "panel" else "transfer_direct"
        if key == "panel":
            np.testing.assert_allclose(fit[0], score, rtol=0, atol=1e-10)
        np.testing.assert_allclose(
            read["paired"]["scores"]["exact"]["direct"],
            archive["scores"]["exact"][baseline],
            rtol=0,
            atol=1e-12,
        )
        comparison[key] = read
    # Label searches are isolated from the already completed crossfits.
    oracle = {
        "linear": bound.linear(gap, ion, value),
        "monotone": bound.monotone(gap, ion, value),
        "permuted_linear": bound.shuffled(gap, ion, value, route),
    }
    require(
        oracle["linear"]["max_gain"] - 1e-12
        <= oracle["monotone"]
        <= value[(ion < 0) & (value > 0)].sum() + 1e-12,
        "impossible oracle utility",
    )
    return {
        "replayed": SCORES_SHA,
        "signed_margins": hashlib.sha256(ion.astype("<f8").tobytes()).hexdigest(),
        "choice": choice_attribution.PRIMARY,
        "oracle_only": oracle,
        "conditional_crossfit": comparison,
    }


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    require(not OUT.exists(), "already issued")
    with Scope() as usage:
        report = measure()
    receipt = {
        "report": report,
        "scope": usage.report(),
        "process": process(),
        "allow_promotion": False,
        "sources": {p.name: _sha(p) for p in map(Path, [__file__, bound.__file__, fitted.__file__])},
    }
    with OUT.open("x") as f:
        f.write(json.dumps(receipt, allow_nan=False, indent=2) + "\n")
    print(_sha(OUT), report["oracle_only"], receipt["process"], receipt["scope"])
    for key, read in report["conditional_crossfit"].items():
        print(key, read["diagnostic"], read["paired"]["contrasts"]["signed - control"])
