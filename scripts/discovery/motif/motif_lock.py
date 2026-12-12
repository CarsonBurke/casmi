"""Commit the exact receiver order before opening any receiver answer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from casmi import usage
from scripts.discovery import motif_issue as issue
from scripts.discovery import round_grade as lab
from scripts.discovery.refit_model_data import require

ROOT = issue.ROOT / "order"


def lock(pin, fit):
    current, proof = issue.tape(pin, fit)
    bank, layout = issue.kernel.open_bank()
    n = len(bank.owners)
    require(
        current.shape == (2, 88_171_434) and n == 18038 and proof["arms"] == list(issue.NAMES),
        "unexpected roster",
    )
    hidden = np.full(n, -1, np.int64)
    expected = np.stack(
        [
            lab.rank_row(
                np.asarray(row),
                bank.group,
                bank.rep_start,
                layout.scores,
                layout.order,
                layout.query_off,
                hidden,
                np.arange(n),
            )[1]
            for row in current
        ]
    )
    require(expected.shape == (2, n, 25) and (expected[:, :, 0] >= 0).all(), "incomplete order")
    return expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--issue", required=True)
    parser.add_argument("--fit", required=True)
    args = parser.parse_args()
    require(not ROOT.exists() and not ROOT.is_symlink(), "existing order")
    with usage.Scope() as scope:
        order = lock(args.issue, args.fit)
        with TemporaryDirectory(dir=issue.ROOT) as tmp:
            stage = Path(tmp) / "order"
            stage.mkdir()
            file = stage / "order.i32"
            order.tofile(file)
            pin = lab.data.digest(file)
            require(pin == lab.data.sha(order), "order changed")
            doc = dict(
                schema="casmi.motif.order.v1",
                issuer=lab.data.digest(__file__),
                fit=args.fit,
                issue=args.issue,
                order=pin,
                shape=list(order.shape),
                evaluator=lab.data.digest(lab.__file__),
                usage=usage.process(),
                scope=scope.report(),
                allow_promotion=False,
            )
            (stage / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
            stage.rename(ROOT)
    print("Order", lab.data.digest(ROOT / "receipt.json"), usage.process(), scope.report())


if __name__ == "__main__":
    main()
