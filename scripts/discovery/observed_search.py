"""Production and replay input for the inverse. No molecular answer columns are loaded.

All IDs are opaque. Use from_parquet for fresh measurements or load(role, pin)
for an immutable projection. Formula branches reference the physical catalogue
representatives via [start, start+size), removing the globally banned rows.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass, fields, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import polars as pl

from casmi import chem, usage
from casmi.inverse import observed_search as search
from casmi.physics import precursor_iso_ppm
from casmi.v33 import live_writer
from scripts.discovery import inverse_live, panel_spectra, refit_spectra_features, rel_ions_encode
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_observed_search_20261212")
CATALOGUE = Path("data/e2s/isomers")
HISTORY = Path("data/tmp/v33_masked_20261211/inputs/test.parquet")
TEST = Path("data/raw/competition/test.parquet")
MASK = HISTORY.with_name("catalogue.json")
MASK_SHA = "701d07a6beaff50040b18312e723a5a8146fac656841cfd259c435bf3bdd9f63"
DATA = {
    "history": (HISTORY, "5dc3249ff6d79ea3a84676e20cbc040b19e3ec06a0ed3c131ca6382b32d55d92"),
    "test": (TEST, "2fa29c4aa06e93b48e0cd6619fd2de3f4e956f0019d242141678b7287f2b43e0"),
}
PINS = {
    "mass": "57b1a95e26b7379ce9723445263d67caa7ec372e78fc775a47134f2162c3e6c8",
    "formula": "5c7d699c0fce59f4822199d808a610e75eac439edadd096dd9aaaf6aa87a1e9a",
    "off": "0c2483c4cb15b61a5f3b50ba96d9138a063e10f3f657908773434f8cbef2f6b3",
    "rep": "3638b3e733bd6a202c7044066d5d4835911c49c6aa93085ad581be2209a431f6",
}


def catalogue(root=CATALOGUE):
    arrays = []
    for name, digest in PINS.items():
        path = root / f"group_{name}.npy"
        require(data.digest(path) == digest, "changed physical formula index")
        arrays.append(np.load(path, mmap_mode="r", allow_pickle=False))
    return search.Inventory(*arrays)


def removed(role):
    if role != "history":
        return []
    require(data.digest(MASK) == MASK_SHA, "historical exclusion mismatch")
    mask = json.loads(MASK.read_bytes())
    require(mask["sha256"]["test_pq"] == DATA[role][1], "historical observations mismatch")
    return mask["isomer_rows"]


def exclusions(role):
    return search.exclusions(removed(role))


def arrays_as_ions(values):
    return rel_ions_encode.Ions(
        np.arange(len(values), dtype=np.uint32), values, values[..., 0] > 0, data.sha(values)
    )


@dataclass(frozen=True, slots=True, eq=False)
class Projection:
    ids: np.ndarray
    observed: np.ndarray
    unsupported: np.ndarray
    sparse: tuple[np.ndarray, np.ndarray, np.ndarray]
    ions: rel_ions_encode.Ions
    routes: search.Routes
    banned: np.ndarray
    raw: Path | None = None
    physical: panel_spectra.TrainingBatch | None = None
    sha256: str = ""
    binding: dict | None = None

    def __len__(self):
        return len(self.ids)

    @property
    def batch(self):
        """Only usable monomer acquisitions, in order of nonempty owner rows."""
        if self.physical is not None:
            return self.physical
        if self.raw is None or self.binding is None:
            return None
        require(data.digest(self.raw) == self.binding["raw"], "different raw file")
        ids, observed, unsupported, batch = read(self.raw)
        require(
            np.array_equal(ids, self.ids)
            and np.array_equal(observed, self.observed)
            and np.array_equal(unsupported, self.unsupported),
            "changed acquisition order",
        )
        return batch

    def arrays(self):
        ptr, idx, val = self.sparse
        return dict(
            ids=self.ids,
            observed=self.observed,
            unsupported=self.unsupported,
            indptr=ptr,
            indices=idx,
            values=val,
            ions=self.ions.values,
            banned=self.banned,
            **{f.name: getattr(self.routes, f.name) for f in fields(search.Routes)},
        )

    def validate(self):
        n = len(self.ids)
        ptr, idx, val = self.sparse
        require(
            n > 0
            and self.ids.dtype.kind == "U"
            and np.unique(self.ids).size == n
            and (self.ids != "").all()
            and self.observed.shape == self.unsupported.shape == (n,)
            and (self.observed >= 0).all()
            and (self.unsupported >= 0).all()
            and (self.observed + self.unsupported > 0).all()
            and ptr.dtype == np.int64
            and ptr.shape == (n + 1,)
            and ptr[0] == 0
            and (np.diff(ptr) >= 0).all()
            and (np.diff(ptr) <= refit_spectra_features.MAX_TOKENS).all()
            and idx.shape == val.shape == (ptr[-1],)
            and idx.dtype == np.int32
            and val.dtype == np.float32
            and (idx >= 0).all()
            and (idx < refit_spectra_features.WIDTH).all()
            and np.isfinite(val).all()
            and self.ions.values.shape == (n, 96, 16)
            and np.isfinite(self.ions.values).all()
            and np.array_equal(np.diff(ptr) > 0, self.observed > 0)
            and np.array_equal(self.ions.valid.any(1), self.observed > 0)
            and np.array_equal(self.ions.values[:, 0, 9], self.observed)
            and np.all(np.diff(self.banned) > 0)
            and np.all(self.banned >= 0),
            "misaligned projection",
        )
        self.routes.check(n)
        require(np.all(self.observed[self.routes.owner] > 0), "owner with no measurements has a route")
        return self


def read(path, vocab=None):
    """Restrict to actual acquisition columns before materializing any rows."""
    vocab = inverse_live.adducts() if vocab is None else tuple(vocab)
    require(
        hashlib.sha256("\n".join(vocab).encode()).hexdigest() == panel_spectra.ADDUCTS_SHA,
        "different adduct vocabulary",
    )
    raw = pl.read_parquet(path, columns=sorted(live_writer._RAW))
    require(
        raw.height
        and raw["spectrum_id"].n_unique() == raw.height
        and raw["spectrum_id"].null_count() == raw["molecule_id"].null_count() == 0
        and raw["spectrum_id"].dtype == raw["molecule_id"].dtype == pl.String,
        "invalid query or scan identity",
    )
    roster = raw.group_by("molecule_id", maintain_order=True).len()
    ids = np.asarray(roster["molecule_id"].to_list())
    supported = raw.filter(
        pl.col("adduct").is_in(vocab) & pl.col("precursor_mz").is_finite() & (pl.col("precursor_mz") > 0)
    )
    groups = supported.partition_by("molecule_id", as_dict=True)
    observed = np.array([len(groups[(k,)]) if (k,) in groups else 0 for k in ids], np.int32)
    unsupported = roster["len"].to_numpy().astype(np.int32) - observed
    compact = [groups[(k,)].to_dicts() for k in ids if (k,) in groups]
    batch = inverse_live.acquisitions(compact, vocab) if compact else None
    return ids, observed, unsupported, batch


def project(ids, observed, unsupported, batch, grid, banned):
    # Preserve the original owner axis even when no supported carrier was measured.
    live = np.flatnonzero(observed)
    n = len(ids)
    values = np.zeros((n, 96, 16), np.float32)
    counts = np.zeros(n, np.int64)
    if batch is not None:
        require(np.array_equal(observed[live], np.diff(batch.owner_offsets)), "different scan counts")
        ptr, idx, val = inverse_live.observations(batch)
        counts[live] = np.diff(ptr)
        values[live] = rel_ions_encode._select(
            batch.owner_offsets,
            batch.peak_off,
            np.asarray(batch.precursor_mz, np.float64),
            np.array([(i, 1 if k.endswith("+") else -1) for i, k in enumerate(batch._vocab)], np.int32)[
                batch.adduct_id
            ],
            batch.ce,
            np.asarray(batch.mz, np.float64),
            batch.intensity,
        )
        routes = search.enumerate_routes(batch, grid, banned)
        unknown = np.ones(n, bool)
        unknown[live] = routes.unknown
        routes = replace(routes, owner=live[routes.owner].astype(np.int32), unknown=unknown)
    else:
        idx, val = np.empty(0, np.int32), np.empty(0, np.float32)
        routes = search.Routes(
            *(
                np.empty(0, dtype)
                for dtype in (
                    np.int32,
                    np.int32,
                    np.int64,
                    np.int32,
                    np.int32,
                    np.float64,
                    np.float64,
                    bool,
                    bool,
                    np.float64,
                    np.uint16,
                )
            ),
            np.ones(n, bool),
        )
    return Projection(
        ids,
        observed,
        unsupported,
        (np.r_[np.int64(0), counts.cumsum()], idx, val),
        arrays_as_ions(values),
        routes,
        banned,
        physical=batch,
    ).validate()


def from_batch(batch, ids, *, grid=None, banned=None):
    names = tuple(batch._vocab)
    require(
        hashlib.sha256("\n".join(names).encode()).hexdigest() == panel_spectra.ADDUCTS_SHA,
        "different adduct vocabulary",
    )
    return project(
        np.asarray(ids),
        np.diff(batch.owner_offsets).astype(np.int32),
        np.zeros(len(ids), np.int32),
        batch,
        grid if grid is not None else catalogue(),
        search.exclusions([] if banned is None else banned),
    )


def from_parquet(path, *, grid=None, banned=None, vocab=None):
    return project(
        *read(path, vocab=vocab),
        grid if grid is not None else catalogue(),
        search.exclusions([] if banned is None else banned),
    )


def provenance(role, raw):
    require(role in (*DATA, "prospective") and len(raw) == 64, "invalid raw role")
    if role in DATA:
        require(raw == DATA[role][1], "unapproved query population")
    return dict(
        schema="casmi.discovery.observed.v1",
        role=role,
        raw=raw,
        mask=MASK_SHA if role == "history" else None,
        index=PINS,
        vocabulary=panel_spectra.ADDUCTS_SHA,
        issuer=data.digest(__file__),
        source={
            m.__name__: data.digest(m.__file__)
            for m in (
                search,
                chem,
                precursor_iso_ppm,
                inverse_live,
                refit_spectra_features,
                rel_ions_encode,
                live_writer,
            )
        },
        allow_promotion=False,
    )


def publish(role, path, raw, scope):
    proof = provenance(role, raw)
    require(not (ROOT / role).exists() and data.digest(path) == raw, "already issued or changed raw input")
    start = perf_counter()
    panel = from_parquet(path, banned=removed(role))
    require(np.array_equal(panel.banned, exclusions(role)), "different production and verification mask")
    require(data.digest(path) == raw and proof == provenance(role, raw), "input changed during issuance")
    ROOT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "release"
        stage.mkdir()
        blob = stage / "projection.npz"
        np.savez(blob, **panel.arrays())
        routes = panel.routes
        doc = dict(
            binding=proof,
            path=str(path),
            sha256=data.digest(blob),
            n=len(panel),
            owners=data.sha(panel.ids),
            branches=len(routes.owner),
            positions=int(routes.visible.sum()),
            observed=int(panel.observed.sum()),
            unsupported=int(panel.unsupported.sum()),
            unscored=int(routes.unknown.sum()),
            elapsed_s=perf_counter() - start,
            usage=usage.process(),
            scope=scope.report(),
        )
        (stage / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        stage.rename(ROOT / role)
    print(role, data.digest(ROOT / role / "receipt.json"), doc, flush=True)


def load(role, pin):
    require(role in (*DATA, "prospective"), "unknown roster")
    root = ROOT / role
    require(
        root.resolve() == Path.cwd() / root
        and {p.name for p in root.iterdir()} == {"projection.npz", "receipt.json"}
        and all(p.is_file() and not p.is_symlink() and p.stat().st_nlink == 1 for p in root.iterdir()),
        "untrusted files",
    )
    raw = (root / "receipt.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == pin, "wrong roster receipt")
    doc = json.loads(raw)
    proof = doc["binding"]
    require(proof == provenance(role, proof["raw"]), "wrong observation or catalogue binding")
    path = root / "projection.npz"
    require(data.digest(path) == doc["sha256"], "changed observation bytes")
    with np.load(path, allow_pickle=False) as z:
        value = Projection(
            z["ids"],
            z["observed"],
            z["unsupported"],
            (z["indptr"], z["indices"], z["values"]),
            arrays_as_ions(z["ions"]),
            search.Routes(**{f.name: z[f.name] for f in fields(search.Routes)}),
            z["banned"],
            raw=Path(doc["path"]),
            sha256=pin,
            binding=proof,
        ).validate()
    require(
        len(value) == doc["n"]
        and data.sha(value.ids) == doc["owners"]
        and np.array_equal(value.banned, exclusions(role))
        and value.routes.visible.sum() == doc["positions"],
        "different roster or exclusions",
    )
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=(*DATA, "prospective"))
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--sha")
    args = parser.parse_args()
    if args.role in DATA:
        require(args.raw is None and args.sha is None, "cannot replace pinned inputs")
        path, pin = DATA[args.role]
    else:
        require(args.raw and args.sha, "prospective projection needs independent path and pin")
        path, pin = args.raw, args.sha
    with usage.Scope() as scope:
        publish(args.role, path, pin, scope)


if __name__ == "__main__":
    main()
