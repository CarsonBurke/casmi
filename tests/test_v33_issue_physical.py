"""Contract checks for inference-only physical calibration and the live CPU route."""

import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from test_joint_forward_pairformer_v33 import _make_joint_model
from test_joint_forward_pairformer_v33 import toy_world as toy_world
from test_v33_physical_correction import example

from scripts.v33 import issue_physical as issue
from scripts.v33 import physical_correction as pc
from scripts.v33.physical_correction_judge import scores_and_removals


def fixture_arrays():
    obs, g, off = example()
    return obs.astype(np.float32), g.astype(np.float32), off.astype(np.int64)


@pytest.fixture()
def parameters(monkeypatch):
    """Bind a small locally generated archive instead of any stored spectra."""
    names, _, _ = pc.features(*fixture_arrays())
    rng = np.random.default_rng(36744)
    scale = rng.uniform(0.1, 2, len(names)).tolist()
    arms = {k: {"beta": rng.normal(size=pc.arm_indices(names, k).sum()).tolist()} for k in pc.ARMS}
    archive = dict(
        columns=list(names),
        scale=scale,
        arms=arms,
        bindings={"forward": issue.FORWARD},
        incidence={"omit": 1},
    )
    mask = pc.arm_indices(names, "conditional")
    package = dict(
        columns=np.array(names)[mask].tolist(),
        scale=np.array(scale)[mask].tolist(),
        beta=arms["conditional"]["beta"],
        schema=issue.SCHEMA,
        forward=issue.FORWARD,
    )
    payload = json.dumps(archive).encode()
    compact = json.dumps(package, sort_keys=True, separators=(",", ":")).encode()
    monkeypatch.setattr(issue, "FROZEN", hashlib.sha256(payload).hexdigest())
    monkeypatch.setattr(issue, "PACKAGE", hashlib.sha256(compact).hexdigest())
    return issue.PhysicalIssuer(payload), archive


def test_no_training_or_evaluation_dependencies_in_runtime():
    module = ast.parse(Path(issue.__file__).read_text())
    imports = set()
    for node in ast.walk(module):
        if isinstance(node, ast.ImportFrom):
            imports.add(node.module)
        elif isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
    assert imports <= {"__future__", "numpy", "json", "hashlib", "pathlib", "scripts.v33.physical_grid"}


def test_stripped_package_matches_original_for_shared_and_conditional(parameters, tmp_path):
    issuer, reference = parameters
    path = tmp_path / "conditional.json"
    path.write_bytes(issuer.package)
    assert set(json.loads(issuer.package)) == {"schema", "forward", "scale", "columns", "beta"}
    assert issuer.shared.sum() == 80 and len(issuer.beta) == 100
    portable = issue.PhysicalIssuer.load(path)
    obs, g, off = fixture_arrays()
    names, x, _ = pc.features(obs, g, off)
    control = scores_and_removals(reference, names, x)
    score = portable.score(obs, g, off)
    for k, v in score.items():
        expected = control["drop_unique" if k == "shared" else k]
        np.testing.assert_array_equal(v, expected)
        np.testing.assert_allclose(portable.score(obs[:, ::-1], g[:, ::-1], off)[k], -expected, atol=1e-13)
        for i in range(len(g)):
            lo, hi = off[i : i + 2]
            single = portable.score(obs[lo:hi], g[i : i + 1], np.array([0, hi - lo]))
            assert single[k][0] == pytest.approx(v[i], abs=1e-13)
    with pytest.raises(ValueError, match="unregistered"):
        issue.PhysicalIssuer(issuer.package + b" ")


def test_shared_control_excludes_only_unique_residuals(parameters):
    issuer, _ = parameters
    obs, g, off = fixture_arrays()
    before = issuer.score(obs, g, off)
    obs[0, 0, 9] += 5
    after = issuer.score(obs, g, off)
    np.testing.assert_array_equal(before["shared"], after["shared"])
    assert before["conditional"][0] != after["conditional"][0]
    obs[3, 0, 9] += 3
    updated = issuer.score(obs, g, off)
    assert after["shared"][1] != updated["shared"][1]


def test_reject_crossed_or_malformed_acquisitions(parameters):
    issuer, _ = parameters
    obs, g, off = fixture_arrays()
    with pytest.raises(ValueError, match="mixed"):
        issuer.score(obs, g[::-1], off)
    with pytest.raises(ValueError, match="offsets"):
        issuer.score(obs, g, off[:-1])
    with pytest.raises(ValueError, match="float32"):
        issuer.score(obs.astype(float), g, off)
    obs[0, 1, 7] += 1
    with pytest.raises(ValueError, match="different observation"):
        issuer.score(obs, g, off)
    obs[0, 1, 7] = obs[0, 0, 7]
    obs[0, 0, 6] = 1
    with pytest.raises(ValueError, match="support"):
        issuer.score(obs, g, off)
    obs[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        issuer.score(obs, g, off)


def test_live_cpu_deduplicates_and_swap_flips_sign(parameters, toy_world):
    issuer, _ = parameters
    ms, sp = toy_world["ms"], toy_world["packed"]
    model = _make_joint_model(len(toy_world["adducts"])).forward_model.eval().requires_grad_(False)
    a, b = toy_world["bags"][0].scan_ids
    ids = np.array([a, b, a, b, a])
    rows = np.array([[0, 1], [1, 2], [1, 0], [1, 2], [1, 1]])
    scores = issuer.issue(model, ms, sp, ids, rows, "cpu")
    for v in scores.values():
        assert np.isfinite(v).all()
        assert v[0] == pytest.approx(-v[2], abs=1e-13)
        assert v[1] == v[3]
        assert v[4] == 0
    with pytest.raises(ValueError, match="lookup"):
        issuer.issue(model, ms, sp, ids, -rows, "cpu")
    with pytest.raises(ValueError, match="frozen"):
        issuer.issue(model.train(), ms, sp, ids, rows, "cpu")
