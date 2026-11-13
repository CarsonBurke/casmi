import copy
import json
from pathlib import Path

import pytest

from casmi.studies import chimera_iteration2_report as report


def result(delta):
    return {"nboot": 2000, "headline": .6, "delta": delta, "delta_ci90": [-.01, .02],
            "lb_mix": {"delta": delta, "delta_ci90": [-.02, .03]},
            "cells": {cell: {"delta": delta, "delta_ci90": [-.03, .04]} for cell in report.CELLS}}


@pytest.fixture
def paths(tmp_path):
    bound = tmp_path / "scores.npy"
    bound.write_bytes(b"frozen saved OOF ranks")
    paired = tmp_path / "control_paired.json"
    paired.write_text(json.dumps({"bindings": {}, "outputs": report.bind([bound])}))
    core = {"scope": "original unchanged scope", "bindings": report.bind([paired]),
            "protocols": {protocol: {key: result(.001 if key != "generator_increment" else -.002)
                                      for key in report.COMPARISONS} for protocol in ("full", "route_free")}}
    restored, no_readout = tmp_path / "restored.json", tmp_path / "no_readout.json"
    restored.write_text(json.dumps(core | {"restored_readout": True}))
    no_readout.write_text(json.dumps(core | {"restored_readout": False}))
    failure, legacy, inverse = [tmp_path / f"{name}.json" for name in ("f9_failed", "legacy_failed", "inverse")]
    for path in (failure, legacy):
        path.write_text(json.dumps({"complete": True, "status": "fail-LL-envelope", "passed": False,
                                    "pooled": {"rows": 96, "normalized_error": {"median": .002}}}))
    return restored, no_readout, failure, legacy, inverse


def test_explicit_override_preserves_failed_gates_and_all_core_numbers(paths):
    before = report.bind(path for path in paths if path.exists())
    original = json.loads(paths[0].read_text())
    snapshot = copy.deepcopy(original)
    sidecar = report.build(*paths)
    assert sidecar["authorization"]["compatibility_not_asserted"] is True
    assert sidecar["parity_facts"]["current_forward"]["passed"] is False
    assert sidecar["parity_facts"]["archived_forward_probe"]["acceptance_gate"] is False
    assert sidecar["parity_facts"]["current_inverse"]["status"] == "not_available"
    for policy in sidecar["policies"].values():
        for protocol in policy["protocols"].values():
            assert protocol["generator_increment"]["delta"] == -.002
            assert "new-only neural-producer drift" in protocol["generator_increment"]["interpretation"]
            assert protocol["generator_increment"]["cells"] == snapshot["protocols"]["full"]["generator_increment"]["cells"]
    report.verify(before)
    assert json.loads(paths[0].read_text()) == snapshot


def test_sidecar_requires_both_complete_policy_protocols(paths):
    restored = json.loads(paths[0].read_text())
    restored["protocols"].pop("route_free")
    paths[0].write_text(json.dumps(restored))
    with pytest.raises(ValueError, match="both complete mandatory"):
        report.build(*paths)


@pytest.mark.parametrize("bad", ["draws", "cell", "interval", "policy"])
def test_readout_contract_is_validated_without_using_parity_as_gate(paths, bad):
    restored = json.loads(paths[0].read_text())
    item = restored["protocols"]["full"]["generator_increment"]
    if bad == "draws":
        item["nboot"] = 4000
    elif bad == "cell":
        item["cells"].pop("np/C1")
    elif bad == "interval":
        item["lb_mix"]["delta_ci90"] = [0.]
    else:
        restored["restored_readout"] = False
    paths[0].write_text(json.dumps(restored))
    with pytest.raises(ValueError):
        report.build(*paths)


def test_stale_oof_outputs_are_rejected(paths):
    bindings = json.loads(paths[0].read_text())["bindings"]
    paired = json.loads(Path(next(iter(bindings))).read_text())
    source = Path(next(iter(paired["outputs"])))
    source.write_bytes(b"changed saved ranks")
    with pytest.raises(ValueError, match="changed core report"):
        report.build(*paths)


def test_output_cannot_overwrite_transitively_bound_core_artifacts(paths, tmp_path):
    paired_path = Path(next(iter(json.loads(paths[0].read_text())["bindings"])))
    paired = json.loads(paired_path.read_text())
    oof = Path(next(iter(paired["outputs"])))
    preparation = tmp_path / "preparation.json"
    preparation.write_text(json.dumps({"bindings": report.bind([oof]), "outputs": {}}))
    paired["bindings"].update(report.bind([preparation]))
    paired_path.write_text(json.dumps(paired))
    for path in (paths[0], paired_path, preparation, oof):
        with pytest.raises(ValueError, match="never overwrite a core provenance"):
            report.protect_sources(path, paths)
    report.protect_sources(tmp_path / "iteration2_conditional_report.json", paths)


def test_atomic_temporary_path_is_protected_too(paths, tmp_path):
    old = tmp_path / "summary.tmp.json"
    old.write_text(json.dumps({"old_control": True}))
    paired_path = Path(next(iter(json.loads(paths[0].read_text())["bindings"])))
    paired = json.loads(paired_path.read_text())
    paired["outputs"].update(report.bind([old]))
    paired_path.write_text(json.dumps(paired))
    with pytest.raises(ValueError, match="temporary file"):
        report.protect_sources(tmp_path / "summary.json", paths)
    assert json.loads(old.read_text()) == {"old_control": True}
