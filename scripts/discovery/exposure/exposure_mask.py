"""Judge-only export of the three previously audited acquisition exposures."""

import hashlib
import json
from pathlib import Path

import numpy as np

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.receipt import file_digest
from casmi.usage import process
from scripts.discovery.writer_uniform import RAW_SHA, REF_SHA, ROOT, Inputs, fit_matches, input_order


def build():
    digest = "cbdf8262384a138aa537ef9329d168b29b4b36fa5a40dfdfce39de5e8d32ada1"
    grade = json.loads(checked(ROOT / "raw-v5-grade.json", digest).read_bytes())
    query, views = input_order()
    mask, evidence = fit_matches(Inputs(), query["id"])
    require(
        evidence == grade["exposure"] and mask.sum() == 3 and not mask[views["c3"]].any(),
        "exposure mask disagreement",
    )
    out = ROOT / "judge-only"
    out.mkdir()
    np.save(out / "exposure.npy", mask)
    record = dict(
        version=1,
        role="external exclusion only",
        grade=digest,
        test=RAW_SHA,
        references=REF_SHA,
        ordered_ids=hashlib.sha256("\n".join(query["id"]).encode()).hexdigest(),
        mask=file_digest(out / "exposure.npy"),
        evidence=evidence,
        source=file_digest(Path(__file__)),
        usage=process(),
    )
    (out / "receipt.json").write_text(json.dumps(record, indent=2))
    print(record["mask"], file_digest(out / "receipt.json"), process())


if __name__ == "__main__":
    build()
