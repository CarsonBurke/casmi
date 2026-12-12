"""Seal physical prices before top-k filtering or reading any outcome."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import polars as pl

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import observed_early_apply as apply
from scripts.discovery import observed_early_stream as stream
from scripts.discovery import observed_early_table as basis
from scripts.discovery import observed_issue_rank as rank
from scripts.discovery import observed_issue_release, transfer_prior_history
from scripts.discovery import refit_model_data as data
from scripts.discovery import transfer_prior_lookup as lookup
from scripts.discovery.refit_model_data import require

ROOT = basis.ROOT / "sweep"
ASSETS = Path("data/tmp/discovery_observed_bundle_20261212/bundle")
PINS = {
    "graph": "4c2ea090e11b6388e4d6b27b10d51f591d1345c97d74aa7c2210741d47f9975b",
    "identity": "38fb15b8ba6c68c9c40d0369623042b3dd142ab5b80eb474d568fda3b90f8591",
}
TABLE = "6404f877d94b8248ba197ff52fb55673182a8a70ee001859759bb5bc7cc9ff91"


def binding():
    return dict(
        schema="observed.full.transfer.1",
        table=TABLE,
        basis=basis.proof(),
        assets=PINS,
        public=lookup.provenance(True),
        raw={k: list(x) for k, x in observed_issue_release.PINS.items()},
        sources={
            m.__name__: data.digest(m.__file__)
            for m in (
                stream,
                stream.observed_sites,
                stream.observed_bundle,
                stream.rel_sites,
                apply,
                rank,
                transfer_prior_history,
            )
        },
        issuer=data.digest(__file__),
        allow_promotion=False,
    )


def assert_history(sid):
    """The public archive is reusable only when all removed annotations are invisible."""
    blocked, deleted = lookup.mask_rows()
    proof = lookup.provenance(True)
    path = lookup.ISO / "ik14.npy"
    require(
        data.digest(path) == proof["ik14"] and data.digest(lookup.CURATED) == proof["curated"],
        "changed historical public sources",
    )
    words = np.load(path, mmap_mode="r", allow_pickle=False)
    frame = pl.read_parquet(lookup.CURATED, columns=["ik14"])
    lost = np.unique(frame["ik14"].gather(deleted).to_numpy().astype("S14"))
    rows = transfer_prior_history.matches(lost, words)[1] if len(lost) else np.empty(0, np.int64)
    exclude = np.union1d(rows, blocked).astype(sid.dtype)
    require(
        not np.any(sid[np.minimum(np.searchsorted(sid, exclude), len(sid) - 1)] == exclude),
        "removed physical or curated row appears in history",
    )
    return dict(blocked=len(blocked), curated=len(deleted), affected=len(rows), intersection=0)


def axis(role):
    bank, layout, _, _ = rank.open_all(role, *observed_issue_release.PINS[role])
    return apply.Axis(bank.sid, layout, basis.load(role, TABLE, bank.ids))


def publish(scope):
    require(not ROOT.exists() and not ROOT.is_symlink(), "existing price tape")
    proof = binding()
    axes = {}
    for role in proof["raw"]:
        axes[role] = axis(role)
        print(role, len(axes[role].sid), axes[role].layout.offsets[-1], flush=True)
    history = assert_history(axes["history"].sid)
    print("history", history, flush=True)
    start = perf_counter()
    scores, public, report = apply.project(axes, basis.load_weights()[-12:], ASSETS, PINS, workers=grant())
    report["elapsed"] = perf_counter() - start
    print("projection", report, flush=True)
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        stage = Path(tmp) / "prices"
        stage.mkdir()
        files = {}
        for k, x in dict(scores, public=public).items():
            path = stage / f"{k}.npy"
            np.save(path, x, allow_pickle=False)
            files[k] = dict(sha256=data.digest(path), length=len(x), bytes=path.stat().st_size)
        require(binding() == proof, "changed issuer configuration")
        doc = dict(
            binding=proof,
            history=history,
            report=report,
            files=files,
            usage=usage.process(),
            scope=scope.report(),
        )
        (stage / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False))
        stage.rename(ROOT)
    print("sweep", data.digest(ROOT / "receipt.json"), doc["usage"], doc["scope"], flush=True)


def load(pin):
    require(ROOT.resolve() == Path.cwd() / ROOT and not ROOT.is_symlink(), "unsafe tape path")
    blob = ROOT / "receipt.json"
    require(data.digest(blob) == pin, "wrong unrestricted price tape")
    doc = json.loads(blob.read_bytes())
    proof = binding()
    require(
        doc["binding"] == proof and set(doc["files"]) == {*proof["raw"], "public"},
        "different prices or raw support",
    )
    result = {}
    for k, desc in doc["files"].items():
        path = ROOT / f"{k}.npy"
        require(not path.is_symlink() and data.digest(path) == desc["sha256"], "changed price tape")
        x = np.load(path, mmap_mode="r", allow_pickle=False)
        require(x.shape == (desc["length"],) and x.dtype == np.float32, "wrong price shape")
        result[k] = x
    return result


if __name__ == "__main__":
    with usage.Scope() as scope:
        publish(scope)
