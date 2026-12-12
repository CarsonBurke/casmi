"""CPU integration verifier for a staged package. Only synthetic spectra and structures."""

from __future__ import annotations

import argparse
import ast
import json
import os
import subprocess
import sys
import tempfile
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import polars as pl

ISOMERS = ("CCCCCC(=O)O", "CCCC(=O)OCC", "CCC(=O)OCCC")


def fixtures():
    def scan(owner, instrument, energy, *, negative=False, peaks=True):
        return {
            "molecule_id": owner,
            "instrument_type": instrument,
            "precursor_mz": 115.07645 if negative else 117.091,
            "adduct": "[M-H]-" if negative else "[M+H]+",
            "collision_energy_ev": energy,
            "ms2_mzs": [27.023, 43.018, 57.034, 71.05, 73.029, 89.06, 99.08] if peaks else [],
            "ms2_normalized_intensities": [0.1, 1.0, 0.2, 0.15, 0.31, 0.42, 0.17] if peaks else [],
        }

    a = scan("multi", "timsTOF", 20.0)
    scans = pl.DataFrame(
        [
            a,
            scan("other", "QTOF", 25.0, negative=True),
            scan("multi", "Orbitrap", 30.0),
            a,
            scan("single", "Orbitrap", 20.0),
            scan("empty", "timsTOF", 25.0, peaks=False),
        ]
    )
    roster = pl.DataFrame(
        {
            "molecule_id": ["other", "multi", "empty", "multi", "other", "multi", "single", "multi"],
            "smiles": [ISOMERS[i] for i in (2, 1, 1, 2, 0, 0, 2, 1)],
        }
    )
    return scans, roster


def pair_reference(reader, grid, spectra, store, slots, names):
    """Scalar reference using only the pre-existing pair issuer plus signed sums."""
    from casmi.forward.serve_scorer import _map_domain_name

    expected_domains = [_map_domain_name(i) for i in ("timsTOF", "Orbitrap", "QTOF", "Orbitrap")]
    np.testing.assert_array_equal(spectra.domain_id, expected_domains)
    np.testing.assert_array_equal(spectra.lib_id, 0)
    assert len(set(expected_domains)) >= 2
    queries = {"multi": [0, 1], "other": [2], "single": [3], "empty": []}
    rows = {s: i for i, s in enumerate(sorted(ISOMERS))}
    expected = {(sid, rows[smi]) for owner, smi in slots.iter_rows() for sid in queries[owner]}
    assert len(grid.rows) == len(expected) == 9
    assert set(zip(grid.scan_ids, grid.rows, strict=True)) == expected
    pairs = []
    for sid in range(len(spectra.kept)):
        nodes = sorted(row for scan, row in expected if scan == sid)
        for left, right in combinations(nodes, 2):
            pairs.append((sid, left, right, len(nodes)))
    ids, left, right, sizes = np.array(pairs, dtype=np.int64).T
    drawings = np.column_stack([left, right])
    margins = reader.issuer.score_grid(grid, ids, drawings)
    issued = reader.issuer.issue(reader.model, store, spectra, ids, drawings, reader.device)
    repacked_error = {}
    for name in names:
        np.testing.assert_allclose(margins[name], issued[name], rtol=0, atol=1e-4)
        repacked_error[name] = float(np.max(np.abs(margins[name] - issued[name])))
    result = {}
    for name in names:
        score = dict.fromkeys(expected, 0.0)
        for (sid, i, j, _), value in zip(pairs, margins[name] / sizes, strict=True):
            score[sid, i] += value
            score[sid, j] -= value
        result[name] = np.array(
            [
                np.mean([score[sid, rows[smi]] for sid in queries[owner]]) if queries[owner] else np.nan
                for owner, smi in slots.iter_rows()
            ]
        )
    result["n_scans"] = np.array([len(queries[owner]) for owner in slots["molecule_id"]])
    return result, repacked_error


def run(package, identity, temp):
    sys.path.insert(0, str(package))
    os.environ["CASMI_CACHE_ROOT"] = str(temp)
    os.environ["NUMBA_CACHE_DIR"] = str(temp / "numba")
    import raw_reader

    start = time.perf_counter()
    reader = raw_reader.RawReader(identity)
    from casmi.usage import Scope, process

    scope = Scope(whole=True)
    loaded = time.perf_counter()
    obs, roster = fixtures()
    spectra, candidates = temp / "spectra.parquet", temp / "roster.parquet"
    obs.write_parquet(spectra)
    roster.write_parquet(candidates)
    captured = []
    original = reader._score_unique

    def save_grid(model, store, packed, ids, rows, device, **kwargs):
        assert kwargs == {"graph_first": True, "instances": 511, "fragments": 131071}
        grid = original(model, store, packed, ids, rows, device, **kwargs)
        captured.append((grid, packed, store))
        return grid

    reader._score_unique = save_grid
    scores = reader.score(spectra, candidates, temp / "graphs")
    scored = time.perf_counter()
    [(grid, packed, store)] = captured
    reference, repacked = pair_reference(reader, grid, packed, store, roster, raw_reader.SCORES)
    errors = {}
    for col, values in reference.items():
        actual = scores[col].to_numpy()
        np.testing.assert_allclose(actual, values, rtol=0, atol=1e-9, equal_nan=True)
        errors[col] = float(np.nanmax(np.abs(actual - values)))
    assert scores["raw"].max() > 0 and scores["raw"].min() < 0
    assert scores["conditional"].null_count() == 1
    # Run the actual CLI from an empty cwd after injecting irrelevant columns and
    # reversing a roster with repeated structures, interleaved queries and a singleton.
    roster.reverse().with_columns(
        source=pl.lit("irrelevant"), is_true=pl.lit(True), ll_fwd=pl.lit(float("nan"))
    ).write_parquet(candidates)
    obs.with_columns(smiles=pl.lit("irrelevant"), prior=pl.lit(99)).write_parquet(spectra)
    output = temp / "scores.parquet"
    proc = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            str(package / "raw_reader.py"),
            "--manifest-sha256",
            identity,
            "--spectra",
            str(spectra),
            "--roster",
            str(candidates),
            "--cache",
            str(temp),
            "--output",
            str(output),
        ],
        cwd=temp,
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    result = pl.read_parquet(output)
    assert result.drop("slot").equals(scores.reverse().drop("slot"))
    assert result["slot"].to_list() == list(range(len(roster)))
    assert json.loads(proc.stdout) == {"slots": 8, "unsupported": 1}
    raw_reader.verify(package, identity)
    used = {}
    for name, module in list(sys.modules.items()):
        if name.split(".")[0] in ("casmi", "scripts") and getattr(module, "__file__", None):
            path = Path(module.__file__).resolve()
            used[name] = str(path.relative_to(package))
    direct = set()
    for file in [*used.values(), "raw_reader.py"]:
        for node in ast.walk(ast.parse((package / file).read_bytes())):
            if isinstance(node, ast.Import):
                direct.update(item.name.split(".")[0] for item in node.names)
            if isinstance(node, ast.ImportFrom) and not node.level and node.module:
                direct.add(node.module.split(".")[0])
    external = sorted((direct & sys.modules.keys()) - sys.stdlib_module_names - {"casmi", "scripts"})
    scope.stop()
    print(
        json.dumps(
            {
                "slots": len(scores),
                "keys": len(grid.rows),
                "pair_error": errors,
                "repacked_margin_error": repacked,
                "runtime": {name: getattr(sys.modules[name], "__version__", None) for name in external},
                "usage": scope.report(),
                "main_process": process(),
                "imported_local": len(used),
                "load_s": loaded - start,
                "first_score_s": scored - loaded,
                "raw": scores["raw"].to_list(),
                "conditional": scores["conditional"].to_list(),
                "elapsed_s": time.perf_counter() - start,
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("identity")
    args = parser.parse_args()
    package = args.package.resolve()
    with tempfile.TemporaryDirectory(dir=package.parent) as work:
        os.chdir(work)
        run(package, args.identity, Path(work))
