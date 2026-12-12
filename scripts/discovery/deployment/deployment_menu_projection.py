"""Freeze spectra and supplied-composition inventories independently of their labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from casmi import usage
from scripts.discovery import deployment_inputs, rel_issue
from scripts.discovery import deployment_menu as menu
from scripts.discovery import deployment_menu_input as source
from scripts.discovery import deployment_menu_score as score
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = source.ROOT / "observations"
COLUMNS = dict(owners="<u4", group="<i4", indptr="<i8", indices="<i4", values="<f4", peaks="<f4")


def binding(pin):
    require(isinstance(pin, str) and len(pin) == 64, "missing approved measurement digest")
    return dict(
        **source.POLICY,
        schema="casmi.deployment.observation.v1",
        measured=pin,
        catalogue=source.observed_bank_release.SHA,
        adducts=source.panel_spectra.ADDUCTS_SHA,
        columns=COLUMNS,
        producer=data.digest(__file__),
        sources={
            module.__name__: data.digest(module.__file__)
            for module in (
                deployment_inputs,
                source,
                source.branch,
                source.observed_bank,
                source.observed_search,
                source.rel_ions_encode,
                source.refit_spectra,
                source.refit_spectra_features,
                source.panel_spectra,
                source.catalogue,
            )
        },
    )


def publish(inputs, summary, pin, scope):
    require(not ROOT.exists() and not ROOT.is_symlink(), "already issued")
    inputs.check()
    source.ROOT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=source.ROOT) as tmp:
        stage = Path(tmp) / "observations"
        stage.mkdir()
        files = {}
        for key, dtype in COLUMNS.items():
            column = getattr(inputs, key)
            require(column.dtype == np.dtype(dtype), "unexpected observation dtype")
            with (stage / key).open("xb") as out:
                column.tofile(out)
            files[key] = data.sha(column)
        proof = dict(
            binding=binding(pin),
            files=files,
            coverage=summary,
            owners=len(inputs.owners),
            nnz=len(inputs.indices),
            usage=usage.process(),
            scope=scope.report(),
        )
        (stage / "receipt.json").write_text(json.dumps(proof, indent=2, allow_nan=False) + "\n")
        stage.rename(ROOT)
    return data.digest(ROOT / "receipt.json")


def load(pin, *, scores=True):
    require(ROOT.resolve() == ROOT.absolute() and not ROOT.is_symlink(), "unexpected physical release")
    doc = json.loads(rel_issue._read(ROOT / "receipt.json", pin, 65536))
    require(
        doc["binding"] == binding(doc["binding"]["measured"])
        and set(doc["files"]) == set(COLUMNS)
        and doc["coverage"]["owners"] == doc["owners"],
        "observation provenance changed",
    )
    n = doc["owners"]
    sizes = dict(
        owners=n,
        group=n,
        indptr=n + 1,
        indices=doc["nnz"],
        values=doc["nnz"],
        peaks=n * source.rel_ions_encode.PEAKS * source.rel_ions_encode.FEATURES,
    )
    arrays = {}
    for key, dtype in COLUMNS.items():
        if not scores and key in {"indptr", "indices", "values"}:
            continue
        size = sizes[key] * np.dtype(dtype).itemsize
        blob = rel_issue._read(ROOT / key, doc["files"][key], size)
        require(len(blob) == size, "truncated projection")
        arrays[key] = np.frombuffer(blob, dtype)
    arrays["peaks"] = arrays["peaks"].reshape(
        n, source.rel_ions_encode.PEAKS, source.rel_ions_encode.FEATURES
    )
    if not scores:
        # A signed menu has already consumed all sparse values. No downstream
        # model or custody reader needs another copy of the spectrum encoding.
        peaks = arrays["peaks"]
        ions = source.rel_ions_encode.Ions(arrays["owners"], peaks, peaks[:, :, 0] > 0, pin)
        return SimpleNamespace(**arrays, ions=ions, sha256=pin)
    inputs = source.Measured(**arrays, sha256=pin)
    inputs.check()
    return inputs


def project(measurements, scope):
    from scripts.discovery import deployment_release

    approved = deployment_release.load()
    require(
        approved.sha256 == measurements and np.array_equal(approved.owners, approved.batch.owners),
        "changed acquisition authority",
    )
    inputs, summary = source.encode(approved.batch, approved.formula)
    require(np.array_equal(approved.owners, inputs.owners), "changed owner order")
    print("Measured", publish(inputs, summary, measurements, scope), summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("project").add_argument("--measurements", required=True)
    for mode in ("profile", "score", "order"):
        command = modes.add_parser(mode)
        command.add_argument("--inputs", required=True)
        if mode == "order":
            command.add_argument("--tape", required=True)
    args = parser.parse_args()
    with usage.Scope() as scope:
        if args.mode == "project":
            project(args.measurements, scope)
        else:
            x = load(args.inputs)
            if args.mode == "order":
                print("Ordered", menu.publish(x, args.tape, scope), flush=True)
            else:
                bank = x.bank()
                score.score(x, bank, score.Layout(bank), args.mode == "profile", scope)
    print(usage.process(), scope.report())


if __name__ == "__main__":
    main()
