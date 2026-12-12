"""Freeze the 37044 model's numerical sensitivity to the uniform held physical path."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.usage import Scope, process
from scripts.v33.physical_correction_fit import digest
from scripts.v33.response_tree import publish
from scripts.v34 import nomination_hold_judge as reference
from scripts.v34 import nomination_model as old
from scripts.v35 import hold

ROOT = Path("data/tmp/v35_hold_controls_20261211")
TAPE = ROOT / "controls.npz"
RECEIPT = ROOT / "receipt.json"
FIT = Path("data/tmp/v34_nomination_20261211/fit.json")


def issue(sha):
    require(not TAPE.exists() and not RECEIPT.exists(), "controls already sealed")
    old_issue = json.loads(checked(hold.anonymous.RECEIPT, reference.SEALED).read_bytes())
    fit = old.load(FIT, old_issue["fit"])
    require(
        old_issue["model"] == old.sha(old.__file__)
        and old_issue["issuer"] == digest(Path(hold.anonymous.__file__)),
        "V34 reference source changed",
    )
    source = hold._source(True, hold._resolve(True, sha))
    out, checks = hold.anonymous.check(fit, source)
    for key in ("queries", "positions"):
        require(checks[key] == old_issue["checks"][key], "wrong held layout")
    canonical = {k: hold.restore(out[k]) for k in ("raw", "complete")}
    require(np.array_equal(canonical["raw"], source["global"][:, 0]), "raw direction drift")
    for second in (False, True):
        data = hold.held(second=second, uniform=True, grid_sha=sha)
        require(
            all(v.flags.writeable and v.flags.c_contiguous for v in data.values()), "unsafe anonymous arrays"
        )
        recovered = hold.restore(data["global"][:, 0].astype(float), second=second)
        require(np.array_equal(recovered, canonical["raw"]), "permutation drift")
        del data
    ROOT.mkdir(exist_ok=True)
    with TAPE.open("xb") as out:
        np.savez(out, **canonical)
    return dict(
        reference=reference.SEALED,
        grid=sha,
        checks=checks,
        script=digest(Path(__file__)),
        reader=digest(Path(hold.__file__)),
        tape=digest(TAPE),
    )


def load(sha, grid_sha):
    r = json.loads(checked(RECEIPT, sha).read_bytes())
    require(
        r["reference"] == reference.SEALED
        and r["grid"] == grid_sha
        and r["script"] == digest(Path(__file__))
        and r["reader"] == digest(Path(hold.__file__)),
        "control drift",
    )
    with np.load(checked(TAPE, r["tape"]), allow_pickle=False) as tape:
        return {k: tape[k] for k in ("raw", "complete")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sha")
    with Scope() as scope:
        stats = issue(parser.parse_args().sha)
    stats.update(usage=process(), scope=scope.report())
    print(json.dumps(dict(receipt=publish(RECEIPT, stats), **stats), allow_nan=False))
