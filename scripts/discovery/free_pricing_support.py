"""Recount positive support on the exact pricing folds, without computing any scores."""

import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from scripts.discovery import free_pricing as pricing

DIGEST = "e1f117d5d3895a2b1bc317df493f1c687c37bbcf9404f73a7f9c1f72349b045c"


def census():
    archive = json.loads(checked(pricing.OUT, DIGEST).read_bytes())
    checked(Path(pricing.__file__), archive["source"]["runner"]["sha256"])
    for module in (
        pricing.choice,
        pricing.choice.base,
        pricing.choice.audit,
        pricing.domains,
        pricing.free_grade,
    ):
        checked(Path(module.__file__), archive["source"]["scripts"][module.__name__]["sha256"])
    ids, keys, menu = pricing.choice.numerical_menu()
    _, _, group, axes, populations, cells = pricing.population(ids, keys, menu)
    positive = cells["writer_only"] | cells["member_writer_only"]
    result = {}
    for roster, active in populations.items():
        splits = result[roster] = {}
        for name, axis in axes.items():
            table = splits[name] = {}
            fits = archive["trials"][roster][name]["fits"]
            for partition in np.unique(axis[active]):
                held = active & (axis == partition)
                train = active & ~np.isin(group, group[held])
                purged = active & ~held & ~train
                declared = fits[str(partition)]
                for role, mask in (("test", held), ("train", train), ("purged", purged)):
                    require(declared[role] == mask.sum(), "receipt count drift")
                good = train & positive
                table[str(partition)] = dict(
                    positives=int(good.sum()),
                    families=len(np.unique(group[good])),
                    receiving=int((held & positive).sum()),
                    purged=int((purged & positive).sum()),
                    enveda_receiving=int((held & cells["e180_writer_only"]).sum()),
                )
    return result


if __name__ == "__main__":
    with usage.Scope() as scope, threadpool_limits(limits=1, user_api="blas"):
        summary = census()
    print(json.dumps(dict(report=summary, process=usage.process(), scope=scope.report())))
