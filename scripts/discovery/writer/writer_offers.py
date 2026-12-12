"""Label-free archive of measured-formula Writer V5 proposals for physical W1 scans.

Build from the root via cpujob with python -m scripts.discovery.writer_offers.
Historical coverage varies. Empty responses do not establish that a fresh decode
would produce no offers. Neither support nor its size is a model input.
"""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from casmi.chem import ELECTRON, formula_mass, parse_formula
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.receipt import file_digest
from casmi.usage import process

DATA = Path("data")
DEFAULT = DATA / "tmp/discovery_20261211/w1-offers"
ORIGIN = "tmp/writer_v5_v4_20261128/"
W1 = "splits/queries.parquet"
TAPE = "tmp/ranker_union_20261128/formula-picker-panels/score/w1/"
PINS = {
    ORIGIN + "outer-issue/issue.json": "dca095f63af61418210e2f49c63ad867376c172dd541397fe47a67d2b7243255",
    W1: "28d45e3df1e434f293e58b2c51777d6841a1dffe3e23f1822efa5a43cf876e6f",
}
FORMAT = "casmi.discovery.orders.v1"
COUNT_COLUMNS = {"scan_hash": pl.String, "count": pl.UInt16}
COLUMNS = {
    "scan_hash": pl.String,
    "rank": pl.UInt16,
    "metric_key": pl.String,
    "smiles": pl.String,
    "formula": pl.String,
    "exact_mass": pl.Float64,
}


def scan_hash(scans: Sequence[int]) -> str:
    rows = np.asarray(scans)
    require(
        rows.ndim == 1
        and len(rows) > 0
        and rows.dtype.kind in "iu"
        and np.all(rows >= 0)
        and np.all(rows <= np.iinfo(np.int64).max)
        and len(np.unique(rows)) == len(rows),
        "invalid ordered scans",
    )
    return hashlib.sha256(rows.astype("<i8", copy=False).tobytes()).hexdigest()


def exact_mass(formula: str) -> float:
    """From the cached as-drawn formula, matching casmi.chem.mol_formula_and_mass."""
    match = re.search(r"([+-])(\d*)$", formula)
    charge = 0 if match is None else (1 if match[1] == "+" else -1) * int(match[2] or 1)
    return formula_mass(parse_formula(formula)) - charge * ELECTRON


@dataclass(frozen=True, slots=True)
class Offer:
    rank: int
    metric_key: str
    smiles: str
    formula: str
    exact_mass: float


def _validate(counts, offers):
    require(dict(counts.schema) == COUNT_COLUMNS and dict(offers.schema) == COLUMNS, "unexpected columns")
    require(not any(counts.null_count().row(0)) and not any(offers.null_count().row(0)), "missing value")
    require(
        counts["scan_hash"].n_unique() == len(counts)
        and counts["scan_hash"].str.contains("^[0-9a-f]{64}$").all(),
        "duplicate or invalid acquisition",
    )
    require(
        offers["metric_key"].str.contains("^[A-Z]{14}$").all()
        and (offers["smiles"].str.len_bytes() > 0).all()
        and (offers["formula"].str.len_bytes() > 0).all()
        and offers["exact_mass"].is_finite().all()
        and (offers["exact_mass"] > 0).all(),
        "invalid chemical record",
    )
    require(not offers.select("scan_hash", "metric_key").is_duplicated().any(), "duplicate candidate")
    n = counts["count"].to_numpy().astype(np.int64)
    require(np.all(n <= 48) and int(n.sum()) == len(offers), "incorrect offer counts")
    require(
        np.array_equal(np.repeat(counts["scan_hash"].to_numpy(), n), offers["scan_hash"].to_numpy()),
        "wrong acquisition order",
    )
    ranks = np.arange(1, len(offers) + 1) - np.repeat(n.cumsum() - n, n)
    require(np.array_equal(offers["rank"].to_numpy(), ranks), "unexpected native rank")


class WriterOffers:
    """One ordered scan lookup. Never falls back to a different acquisition."""

    def __init__(self, counts, offers):
        _validate(counts, offers)
        self._rows = {}
        it = offers.drop("scan_hash").iter_rows()
        for h, n in counts.iter_rows():
            self._rows[h] = tuple(Offer(*next(it)) for _ in range(n))

    @classmethod
    def load(cls, folder: Path = DEFAULT, *, expected_sha256: str | None = None):
        path = folder / "receipt.json"
        if expected_sha256 is not None:
            checked(path, expected_sha256)
        receipt = json.loads(path.read_bytes())
        require(
            receipt["format"] == FORMAT and receipt["pins"] == PINS and receipt["n"] == 2750,
            "unregistered release",
        )
        frames = []
        for name in ("counts.parquet", "offers.parquet"):
            frames.append(pl.read_parquet(checked(folder / name, receipt["outputs"][name]["sha256"])))
        require(len(frames[0]) == receipt["n"] and len(frames[1]) == receipt["offers"], "incomplete release")
        return cls(*frames)

    def lookup(self, ordered_scan_ids: Sequence[int]) -> tuple[Offer, ...]:
        return self._rows[scan_hash(ordered_scan_ids)]


class Inputs:
    def __init__(self):
        self.hashes = dict(PINS)
        self.issue = self.record(ORIGIN + "outer-issue/issue.json")
        self.decode = self.record(ORIGIN + "outer-decode/decode.json", self.issue["decode"])
        fit = self.record(ORIGIN + "fit/fit.json", self.issue["fit"])
        roles = self.record(ORIGIN + "roles-fit/roles.json", fit["inputs"]["roles"])
        self.roles = roles
        self.guard = self.record(
            ORIGIN + "roles-fit/pack/fit_guard.json", roles["outputs"]["pack/fit_guard.json"]
        )
        require(
            self.issue["checkpoint"] == self.decode["checkpoint"] == fit["outputs"]["generator_checkpoint"]
            and self.issue["fit"] == self.decode["fit"]
            and fit["inputs"]["writer_pack"] == roles["outputs"]["pack/fit_guard.json"]
            and roles["zero_exposure"] is True
            and self.decode["route_draws"] == [320, 128, 64]
            and self.decode["formula_policy"]
            == "clean FormulaHead over measured 15 ppm/5 mDa public formula window with nearest-mass fallback",
            "different checkpoint, fit, guard or decode policy",
        )

    def bind(self, name, entry=None):
        if entry is not None:
            require(self.hashes.setdefault(name, entry["sha256"]) == entry["sha256"], "conflicting input")
        path = checked(DATA / name, self.hashes[name])
        if entry is not None:
            require(path.stat().st_size == entry["bytes"], "size mismatch")
        return path

    def record(self, name, entry=None):
        return json.loads(self.bind(name, entry).read_bytes())

    def table(self, role, name, columns=None):
        release = self.issue if role == "issue" else self.decode
        file = "w1/" + name + ".parquet"
        return pl.read_parquet(
            self.bind(ORIGIN + "outer-" + role + "/" + file, release["outputs"][file]), columns=columns
        )


def _signed(inputs, path):
    (entry,) = [item for p, item in inputs.items() if p.endswith(path)]
    return entry


def physical(inputs):
    full = (
        pl.read_parquet(inputs.bind(W1), columns=["spectra"])
        .with_row_index("qid")
        .with_columns(pl.col("qid").cast(pl.Int64))
    )
    signed = pl.read_parquet(
        inputs.bind(TAPE + "queries.parquet", _signed(inputs.decode["inputs"], TAPE + "queries.parquet"))
    )
    issued = inputs.table("issue", "queries", ["qid", "bag_id", "offered", "formulas"])
    require(
        len(full) == 2750
        and len(signed) == 1713
        and signed.select("qid", "bag_id").sort("qid").equals(issued.select("qid", "bag_id").sort("qid")),
        "different W1 rosters",
    )
    aligned = signed.join(full, on="qid", validate="1:1")
    require(
        len(aligned) == len(signed) and aligned["spectra"].equals(aligned["spectra_right"]),
        "physical scan mismatch",
    )
    return full, issued


def guard_inputs(inputs, full):
    """Check the fit and nominated analog sources without reading query labels."""
    base = ORIGIN + "roles-fit/"

    def projected(name):
        return inputs.bind(base + "pack/" + name, inputs.guard["overlays"][name])

    def overlay(name):
        return inputs.bind(base + name, inputs.roles["outputs"][name])

    spectra = pl.read_parquet(
        inputs.bind(
            base + "pack/spectra.parquet",
            _signed(inputs.roles["inputs"], "wpack2_p128_guarded/spectra.parquet"),
        ),
        columns=["spec_id", "mol"],
    )
    molecules = pl.read_parquet(projected("molecules.parquet"), columns=["train", "key"])
    fit = (np.load(projected("s_role.npy")) & 1) != 0
    ids = spectra["spec_id"].to_numpy()
    owners = spectra["mol"].to_numpy()
    donor = np.load(overlay("donor_rows.npy"))
    forbidden = np.load(overlay("forbidden_keys.npy"))
    blocked = "tmp/omni_np_v4_20261125/corpus/blocked-copy-scans.npy"
    block = np.load(inputs.bind(blocked, _signed(inputs.roles["inputs"], blocked)))
    queries = full["spectra"].explode(empty_as_null=False).to_numpy()
    train = molecules["train"].to_numpy()
    require(
        len(fit) == len(ids)
        and fit.sum() == inputs.roles["counts"]["fit_scans"]
        and np.array_equal(train, np.bincount(owners[fit], minlength=len(molecules)) > 0),
        "fit membership",
    )
    require(
        not np.isin(molecules["key"].filter(molecules["train"]).to_numpy().astype("S14"), forbidden).any(),
        "fit embargo",
    )
    require(not np.isin(ids[fit], block).any() and not np.isin(queries, ids[fit]).any(), "fit scans")
    require(donor.min() >= 0 and donor.max() < len(fit) and fit[donor].all(), "inadmissible donor rows")
    candidates = inputs.table("decode", "donors", ["qid", "donor_owner"])
    nominations = candidates["donor_owner"].explode(empty_as_null=False).to_numpy()
    used = nominations[nominations >= 0]
    require(
        len(candidates) == candidates["qid"].n_unique() == 1713
        and np.isin(used, np.unique(owners[donor])).all(),
        "inadmissible nomination",
    )
    return {
        "fit_scans": int(fit.sum()),
        "physical_scans": len(queries),
        "physical_in_blocked_copy_scans": int(np.isin(queries, block).sum()),
        "nominations": len(used),
        "distinct_donors": int(np.unique(used).size),
    }


def assemble(full, issued, offers):
    index = full.select("qid").with_columns(scan_hash=pl.Series([scan_hash(s) for s in full["spectra"]]))
    checked_offers = offers.join(issued.select("qid", "formulas"), on="qid", validate="m:1")
    require(len(checked_offers) == len(offers), "out-of-roster offer")
    compatible = {
        k: parse_formula(k) for k in set(offers["formula"]) | set(issued["formulas"].explode().drop_nulls())
    }
    require(
        all(
            any(compatible[f] == compatible[alt] for alt in menu or [])
            for f, menu in checked_offers.select("formula", "formulas").iter_rows()
        ),
        "offer outside measured formula menu",
    )
    count = (
        index.join(issued.select("qid", "offered"), on="qid", how="left", validate="1:1")
        .select("scan_hash", count=pl.col("offered").fill_null(0))
        .sort("scan_hash")
    )
    formula = offers.select("formula").unique()
    masses = formula.with_columns(exact_mass=pl.Series([exact_mass(f) for f in formula["formula"]]))
    rows = (
        offers.join(index, on="qid", validate="m:1")
        .join(masses, on="formula", validate="m:1")
        .rename({"source_rank": "rank"})
        .select(*COLUMNS)
        .sort("scan_hash", "rank")
    )
    _validate(count, rows)
    return count, rows


def build():
    inputs = Inputs()
    full, issued = physical(inputs)
    guard = guard_inputs(inputs, full)
    offers = inputs.table("issue", "offers", ["qid", "metric_key", "smiles", "formula", "source_rank"])
    counts, rows = assemble(full, issued, offers)
    require(not DEFAULT.exists(), "release already present")
    DEFAULT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DEFAULT.parent) as folder:
        root = Path(folder)
        outputs = {}
        for name, df in (("offers.parquet", rows), ("counts.parquet", counts)):
            df.write_parquet(root / name)
            outputs[name] = file_digest(root / name)
        receipt = dict(
            format=FORMAT,
            n=len(counts),
            offers=len(rows),
            inputs=inputs.hashes,
            pins=PINS,
            outputs=outputs,
            guard=guard,
            checkpoint=inputs.issue["checkpoint"],
            builder=file_digest(Path(__file__)),
            usage=process(),
        )
        (root / "receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False))
        WriterOffers.load(root)
        root.rename(DEFAULT)
    print(guard, len(rows), len(counts), outputs, process(), file_digest(DEFAULT / "receipt.json"))


if __name__ == "__main__":
    build()
