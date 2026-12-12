"""Production-only atom training measurements. Preserve all 39714 owners in 39766 order."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scripts.discovery import atom_measurement_store as store
from scripts.discovery import deployment_inputs as source
from scripts.discovery import deployment_release, deployment_targets, refit_spectra, refit_spectra_features
from scripts.discovery.atom_measurement_store import require

ROOT = Path("data/tmp/discovery_atom_measurement_deployment_20261212")
MENU = Path("data/tmp/discovery_deployment_menu_20261212")
SPARSE = "537801742aa0c43e7aea4a4d9d1b735f70703cd53a203ad37dca4b76c9de8fc8"
SIGN = "3898c4e9ddc0e241fdeca49c138c2194c6cfcabca330391c217b43c6be8f51d9"
N = 70_662
NNZ = 36_428_080
FINE = 49_152


@dataclass(frozen=True, slots=True, eq=False)
class Decoder:
    owners: np.ndarray
    indptr: np.ndarray
    indices: np.ndarray
    values: np.ndarray
    width = refit_spectra.WIDTH
    sha256 = SPARSE


def binding():
    return dict(
        **source.ROLE,
        allow_inference=False,
        allow_protected_comparison=False,
        schema="casmi.deployment.atom.measurement.v1",
        physical=deployment_release.SHA,
        polarity=SIGN,
        decoder=SPARSE,
        menu=deployment_targets.MENU,
        assignments=deployment_targets.SHA,
        adapter=store.digest(Path(__file__)),
        modules={
            m.__name__: store.digest(Path(m.__file__))
            for m in (store, source, deployment_release, refit_spectra, refit_spectra_features)
        },
    )


def receipt(root, pin):
    return json.loads(source.read(root / "receipt.json", pin))


def authority():
    physical = receipt(source.ROOT, deployment_release.SHA)
    sparse = receipt(MENU / "observations", SPARSE)
    menu = receipt(MENU / "ordered", deployment_targets.MENU)
    targets = receipt(deployment_targets.deployment_answers.ROOT, deployment_targets.SHA)
    require(
        physical["polarity"] == SIGN
        and physical["geometry"] == [N, 383119, 65575616]
        and physical["policy"] == source.ROLE
        and targets["policy"] == dict(source.ROLE, post_menu=True, allow_inference=False)
        and all(role[k] == v for role in (sparse["binding"], menu["binding"]) for k, v in source.ROLE.items())
        and deployment_release.SHA == sparse["binding"]["measured"] == targets["measurements"]
        and targets["menu"] == deployment_targets.MENU
        and menu["binding"]["observations"] == SPARSE
        and sparse["files"]["owners"] == menu["binding"]["owners"] == targets["files"]["owners"]
        and all(targets["files"][k] == physical["files"][k] for k in ("owner_offsets", "formula"))
        and sparse["owners"] == menu["report"]["owners"] == N
        and sparse["nnz"] == NNZ
        and sparse["binding"]["sources"][refit_spectra_features.__name__]
        == store.digest(Path(refit_spectra_features.__file__)),
        "different deployment observation ancestry",
    )
    return sparse["files"]


def physical(acquired):
    b = acquired.batch
    charges = refit_spectra_features._adducts(b._vocab)[:, 0].astype(np.int32)
    require(
        len(b.mz) < 2**31 and np.array_equal(charges[b.adduct_id], acquired.polarity),
        "unverified acquisition signs",
    )

    def ordinal(x):
        return source.frozen(x.astype(np.int32, copy=False))

    return store.validate(
        store.Measurements(
            owners=source.frozen(acquired.owners),
            scan=ordinal(b.scan),
            owner_offsets=ordinal(b.owner_offsets),
            peak_off=ordinal(b.peak_off),
            mz=b.mz,
            intensity=b.intensity,
            pmz=b.precursor_mz,
            adduct=ordinal(b.adduct_id),
            charge=source.frozen(charges[b.adduct_id]),
            ce=b.ce,
            sha256=acquired.sha256,
        )
    )


def decoder(owners, files):
    require(
        owners.dtype == np.uint32
        and owners.shape == (N,)
        and hashlib.sha256(owners).hexdigest() == files["owners"],
        "wrong decoder owners",
    )

    def read(k, n):
        dtype = np.dtype("<i8" if k == "indptr" else "<i4" if k == "indices" else "<f4")
        return np.frombuffer(source.read(MENU / "observations" / k, files[k], dtype.itemsize * n), dtype)

    x = Decoder(owners, read("indptr", N + 1), read("indices", NNZ), read("values", NNZ))
    refit_spectra._validate_csr(x.indptr, x.indices, x.values, len(owners))
    require((x.indices[x.indptr[:-1]] < FINE).all(), "empty fine target")
    return x


def load():
    from scripts.discovery.atom_measurement_deployment_release import PIN

    proof = receipt(ROOT, PIN)
    require(proof["binding"] == binding(), "changed deployment-only adapter")
    files = authority()
    x = physical(deployment_release.load())
    require(files["owners"] == proof["owners"], "different issued owners")
    return x, decoder(x.owners, files)
