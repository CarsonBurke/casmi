"""Validate the three supplied reference responses before any label access."""

from __future__ import annotations

import json

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import precision_path_issue as trial
from scripts.discovery import rel_live_inputs, residual_background_issue, yield_reissue
from scripts.discovery.refit_model_data import require


FIT = "bf04fb76261cb14033b614f9aec5d17cb5f31a7e8947d510525159f3db6334fb"
ISSUES = {
    "receiver": "286425b0813d0b58d52fb19723243f35a5d2d7b9930488e9117353e52969f861",
    "historical": "d1122240eebb5954a706902019dc7e43578116b36c5463358fbf603b59fba3cf",
}
CHEMISTRY = {
    "receiver": "d2a380006470e270e5b93e247a3e0dd4c56236f8c5bf5676c59cc2c214d457ac",
    "historical": "0375323e80d6605eaf0ce85c9010ad7b04828e1a33024e7b0a0570ef04cba04d",
}
SCAN = {
    "receiver": "5796fa5a334c87fc34e02991b3962d1c95dc19315a69da9588633c727e821a5b",
    "historical": "81143d41c99ec3bdf4b316be7310efdcd2739baf5d4671ac3815979cfc17ee9c",
}


def compare(prior, new, keys, lexical):
    require(prior.menu == new.menu, "changed menu")
    n, width = new.logits.shape[1:]
    # Mark every owner unobserved. The common helper checks the paid prefix,
    # ordered and unordered, even with zero observed answers.
    absent = np.full(n, width, dtype=np.int64)
    result = {}
    for label in keys:
        for key in (label, label + "_joint"):
            i, j = prior.arms.index(key), new.arms.index(key)
            d = yield_reissue.positions(prior.logits[i], new.logits[j], absent, lexical)
            fields = ("changed", "maximum", "rms", "first_changes", "top25_sets", "top25_orders")
            result[key] = {k: d[k] for k in fields}
            result[key]["miss_max"] = float(np.abs(prior.miss[i] - new.miss[j]).max())
    return result


def run(role):
    new = trial.load(ISSUES[role], FIT, role)
    lexical = None
    if role == "historical":
        h = rel_live_inputs.load(new.menu)
        lexical = h.keys[h.selected()]
        del h
    chemistry = residual_background_issue.load(CHEMISTRY[role], trial.RESIDUAL, role)
    checks = compare(chemistry, new, ("chemistry",), lexical)
    del chemistry
    scan = trial.parent.load(SCAN[role], trial.PARENT, role)
    checks.update(compare(scan, new, ("complete", "quality"), lexical))
    return checks


if __name__ == "__main__":
    with usage.Scope() as scope, threadpool_limits(limits=1):
        result = {role: run(role) for role in ISSUES}
    print(json.dumps(result, allow_nan=False))
    print(usage.process(), scope.report())
    require(not any(d["first_changes"] for role in result.values() for d in role.values()), "changed first")
