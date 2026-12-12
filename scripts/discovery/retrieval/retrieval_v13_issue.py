"""Independently issue every literal W1 structural price before seeing v13 scores."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.inverse import refit
from scripts.discovery import observed_search, observed_writer_score, refit_model
from scripts.discovery import retrieval_production_issue as raw
from scripts.discovery import retrieval_v13 as drawings
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

FIT = "ee3aa6a5294897c51b74cb4c816eca518c7ad5d42693435ec8abe81684f3eeeb"
ISSUE = "60839d43654439236ecb0082c6e3dc82df77240ab5011e59ac176d8021ad6fd1"
PACK = "ace69f8325d6d0025a529e6c731e2b63ce90f63701b2c559b65c821ff4227157"
ROOT = drawings.ROOT / "issue"


def proof():
    return dict(
        fit=FIT,
        issue=ISSUE,
        pack=PACK,
        producer=digest(__file__),
        scorer=digest(observed_writer_score.__file__),
        drawings=digest(drawings.__file__),
        allow_promotion=False,
    )


def load(pin):
    doc = read_receipt(ROOT / "receipt.json", pin)
    path = ROOT / "native.f32"
    require(
        doc["proof"] == proof()
        and not path.is_symlink()
        and not path.stat().st_mode & 0o222
        and path.stat().st_size == 421417 * 4
        and digest(path) == doc["sha256"],
        "changed W1 prices",
    )
    return np.fromfile(path, dtype="<f4")


@torch.inference_mode()
def run():
    refit_model.configure()
    ids, slots, _, index, packed = drawings.load(PACK)
    signed = raw.receipt("history", FIT, ISSUE)
    search = observed_search.load("history", signed["axes"]["history"]["search"])
    require(np.array_equal(ids, search.ids), "different history owner order")
    query = torch.tensor(raw.read(signed, "history", "query"), device="cuda")
    model = raw.train.load(FIT)
    engine = observed_writer_score.Structure(model, query, refit.unpack)
    owner = slots["owner"].to_numpy()
    first = index < observed_writer_score.TILE
    values = np.empty(len(slots), dtype="<f4")
    begin = perf_counter()
    values[first] = engine(packed[: observed_writer_score.TILE], owner[first], index[first])
    print("First tile", perf_counter() - begin, flush=True)
    values[~first] = engine(
        packed[observed_writer_score.TILE :], owner[~first], index[~first] - observed_writer_score.TILE
    )
    require(np.isfinite(values).all(), "nonfinite prices")
    print("All tiles", perf_counter() - begin, flush=True)
    with TemporaryDirectory(dir=drawings.ROOT) as tmp:
        stage = Path(tmp)
        path = stage / "native.f32"
        values.tofile(path)
        path.chmod(0o400)
        (stage / "receipt.json").write_text(json.dumps(dict(proof=proof(), sha256=digest(path)), indent=2))
        require(not ROOT.exists(), "occupied release")
        stage.rename(ROOT)
    print("Frozen", digest(ROOT / "receipt.json"))


if __name__ == "__main__":
    with usage.Scope() as scope:
        run()
    print(usage.process(), scope.report(), torch.cuda.max_memory_reserved() / 2**30)
