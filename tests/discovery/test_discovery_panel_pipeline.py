"""Synthetic TRAIN to private judge, with no substituted producer or issue verifier."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from rdkit import Chem
from test_discovery_panel_spectra import stores as stores

from casmi.chem import metric_key_mol, mol_formula_and_mass
from casmi.structure.drawing import mol_morgan
from casmi.v33.live_writer import Proposal
from scripts.discovery import (
    direct_issue,
    live_inverse,
    panel_allowlist,
    panel_ancestry,
    panel_grade,
    panel_issue,
    panel_once,
    panel_opportunity,
    panel_spectra,
    panel_training,
)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _fit(steps):
    """Fit intensity against m/z on physically admitted peaks only."""
    batches = [step.batch for step in steps]
    assert [b.scan.tolist() for b in batches] == [[1, 4], [3]]
    x = np.concatenate([b.mz for b in batches])
    y = np.concatenate([b.intensity for b in batches])
    np.testing.assert_array_equal(x, [2, 3, 8, 9, 6, 7])
    coef, *_ = np.linalg.lstsq(np.column_stack([x, np.ones_like(x)]), y, rcond=None)
    np.testing.assert_allclose(coef, [1.0, 0.5])

    def write(stream):
        stream.write(json.dumps(coef.tolist()).encode())

    return write


def _models():
    # The real store fixture redirects TRAIN constants to two tiny synthetic
    # inventories. Keep all producer files inside the private working tree.
    source = Path("driver.py")
    source.write_bytes(Path(__file__).read_bytes())
    recipe = dict(
        producer=source,
        roles={"fit": (panel_allowlist.ROOT / panel_allowlist.PAIRS).relative_to(Path.cwd())},
        parents={},
        output=Path("calibration"),
        receipt=Path("calibration.json"),
        schedule=("fit",),
    )
    plan = panel_training.plan_sha256(**recipe)
    base = panel_training.fit(**recipe, expected_plan_sha256=plan, train=_fit)
    sources = panel_spectra.observed_sources()
    parents = {}
    for role in panel_issue.ROLES:
        output = Path(role)
        run = panel_ancestry.preflight(
            producer=source, output=output, roles={}, parents={"calibration": base}, **sources
        )
        slope, bias = json.loads(base.artifact.read_bytes())
        if role == "direct":
            weights = np.zeros((5, len(direct_issue.DIRECT)))
            weights[:, :3] = [slope, bias, -4 * slope]
            weights[:, 6] = bias / 10
            output.write_bytes(direct_issue.pack_weights(weights, weights[:, :6]))
        else:
            output.write_text(json.dumps({role: slope, "bias": bias}))
        parents[role] = run.seal(Path(f"{role}.json"))
    hashes = panel_ancestry.verify(parents, **sources)
    artifacts = {role: ref.artifact.read_bytes() for role, ref in parents.items()}
    assert hashes == {role: _sha(raw) for role, raw in artifacts.items()}
    return sources, parents, base, artifacts


def _proposal(smiles):
    mol = Chem.MolFromSmiles(smiles)
    formula, mass = mol_formula_and_mass(mol)
    return Proposal(metric_key_mol(mol), smiles, formula, mass, mol_morgan(mol))


def _panel(candidates):
    """Freeze the private join separately from the measurement-only callbacks."""
    n = panel_grade.OWNERS
    scans = panel_grade.SCANS
    owner = np.array([f"{i:020x}" for i in range(n)])
    count = scans // n + (np.arange(n) < scans % n)
    start = np.r_[0, count.cumsum()]
    ids = iter(f"{i + n:020x}" for i in range(scans))
    groups = tuple(
        panel_issue.Group(name, tuple(next(ids) for _ in range(k)))
        for name, k in zip(owner.tolist(), count, strict=True)
    )
    # One no-offer bag and one with no accepted physical scan.
    signal = np.linspace(0.5, 1.5, scans, dtype="<f8")
    signal[: start[1]] = -1.0
    signal[start[1] : start[2]] = 0.0
    measured = dict(zip(owner, np.add.reduceat(signal, start[:-1]) / count, strict=True))
    custody = panel_grade.Custody(_sha(signal.tobytes()), panel_issue.grouping(groups))
    target = np.array(["Q" * 11 + "".join(chr(65 + i // (26**j) % 26) for j in range(3)) for i in range(n)])
    target[2], target[-1], target[1] = [p.key for p in candidates]
    family = np.arange(n)
    private = panel_grade.Targets(owner, family, family >= panel_grade.MEMBERS, target, count)
    return groups, measured, private, custody


def _callbacks(artifacts, candidates, signal):
    models = {k: json.loads(raw) for k, raw in artifacts.items() if k != "direct"}
    search = models["search"]["search"]
    inverse = models["spec2fp"]
    latent = np.zeros((2048, 256), dtype=np.float32)
    latent[:, 0] = inverse["spec2fp"]
    latent[::2, 1] = inverse["bias"]
    projection = direct_issue.InverseProjection(latent, np.zeros(256, np.float32), inverse["spec2fp"], 0.1)
    bits = np.linspace(-0.1, 0.1, 2048, dtype=np.float32)
    a, b, c = candidates

    # Search prefers a. Removing the prior switches the winner to b.
    def primary(p, ll, prior):
        hit = live_inverse.SearchHit(p.key, p.key, p.smiles, p.fp, ll + prior, 0.0, 0.0, ll, 0)
        return panel_issue.Primary(hit, ll, 0.0, prior, 0.0)

    search_hits = (primary(a, -search, 0.0), primary(b, 0.0, -2 * search))
    offers = (b, c) if models["writer"]["writer"] > 0 else (c, b)

    def propose(group):
        q = signal[group.owner]
        z = np.zeros(256, dtype=np.float32)
        z[:2] = np.cos(q), np.sin(q)
        encoding = SimpleNamespace(z_spec=z, z_rank=bits)
        return panel_issue.Proposals(
            group, search_hits if q >= 0 else (), offers if q >= 0 else (), projection, encoding
        )

    def reader(groups, slots):
        counts = {g.owner: len(g.scans) if signal[g.owner] > 0 else 0 for g in groups}
        support = np.array([counts[s.owner] for s in slots])
        gain = models["reader"]["reader"]
        bias = models["forward"]["bias"]
        scores = np.array([gain * (s.key == b.key) * (4 + bias * signal[s.owner]) for s in slots])
        scores[support == 0] = np.nan
        return panel_issue.Response(groups, slots, support, scores)

    catalog = {p.smiles: (p.key, p.formula) for p in candidates}
    return dict(
        propose=propose,
        reader=reader,
        lookup=lambda names: {s: catalog[s] for s in names},
        index_sha256=_sha(json.dumps(catalog, sort_keys=True).encode()),
        packet=artifacts["direct"],
    )


@pytest.mark.usefixtures("stores")
def test_train_to_blind_grade_with_interruption_and_parent_substitution(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sources, parents, base, artifacts = _models()
    candidates = tuple(map(_proposal, ("CCCO", "CC(C)O", "COCC")))
    groups, measured, private, custody = _panel(candidates)
    target_sha = panel_grade.target_digest(private, custody)
    ledger = Path("judge")
    plan_sha = panel_once.preregister(ledger, custody=custody, target_sha=target_sha)
    issue_args = dict(
        groups=groups,
        grouping_sha256=custody.grouping,
        acquisitions_sha256=custody.acquisitions,
        parents=parents,
        sources=sources,
        **_callbacks(artifacts, candidates, measured),
    )
    path = Path("release")

    def interrupted(group):
        if group == groups[3]:
            raise InterruptedError("producer stopped between acquisition groups")
        return issue_args["propose"](group)

    with pytest.raises(InterruptedError, match="between acquisition groups"):
        panel_issue.publish(path, **(issue_args | {"propose": interrupted}))
    assert not path.exists()
    pin = panel_issue.publish(path, **issue_args)
    base.artifact.write_bytes(b"substituted ancestor")
    with pytest.raises(ValueError, match="wrong ancestry"):
        panel_issue.publish(Path("changed"), **issue_args)
    assert not Path("changed").exists()
    with pytest.raises(ValueError, match="wrong issue receipt"):
        panel_issue.load(path, "0" * 64)

    # The closed issue must be portable after the producer tree changes.
    issued = panel_issue.load(path, pin)
    np.testing.assert_array_equal(issued.origin.reshape(-1, 3), np.tile([0, 1, 2], (2599, 1)))
    assert issued.fallback.sum() == 2
    assert issued.direct[3] > issued.direct[4] and issued.direct_cleared[3] < issued.direct_cleared[4]
    assert issued.treatment[3] < issued.treatment[4]
    np.testing.assert_array_equal(issued.direct_cleared, issued.treatment_cleared)
    blind = panel_opportunity.get_bounds(issued, issue_sha=pin).blind(panel_grade.ABSENT)
    assert blind["movable"] == {"full": 2598, "cleared": 0}
    reads = []

    def read_private():
        reads.append(pin)
        return private

    args = dict(plan_sha=plan_sha, issue=issued, issue_sha=pin, read_private=read_private)
    payload = panel_once.grade_once(ledger, **args)
    assert panel_once.grade_once(ledger, **args) == payload
    assert reads == [pin]
    report = json.loads(payload)
    assert report["all"]["offered"] == 3 and report["all"]["missing_nonempty"] == 2596
    full = report["all"]["priors"]["full"]
    assert full["wins"] == full["losses"] == 1
    assert full["direct"] == pytest.approx((1 + 0.5 + 1 / 3) / 2600)
    for w in (0.15, 0.39):
        result = report["weighted"][str(w)]
        assert result["full"]["delta"] == pytest.approx(w * 0.5 / 262 - (1 - w) * 0.5 / 2338)
        assert result["cleared"]["ci95"] == [0.0, 0.0]
    assert not report["all_four_positive"] and not report["allow_promotion"]
