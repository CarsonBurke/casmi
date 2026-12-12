"""All proposals and measurements are synthetic. No trained asset or holdout is opened."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from scripts.discovery import panel_issue as p

A, B = "A" * 14, "B" * 14
PACKET = p.direct_issue.pack_weights(np.ones((5, 16)), np.ones((5, 6)))
FP = bytes([1]) * 256
ENC = SimpleNamespace(z_spec=None, z_rank=None)


class _SyntheticProjection:
    def evidence(self, slate, fps, physical, **_):
        assert set(slate.keys) == set(fps)
        return {
            key: p.direct_issue.Evidence(0.0, 0.0, 0.0, 0.0, *physical.get(key, ())) for key in slate.keys
        }


def _hit(k, drawing, full, clear, *, raw=None, alt=0):
    hit = p.live_inverse.SearchHit(k, raw or k, drawing, FP, full, 1.0, 2.0, 3.0, alt)
    return p.Primary(hit, clear, 0.0, full - clear, 0.0)


def _proposal(hits=(), writer=(), group=None):
    return p.Proposals(group, tuple(hits), tuple(writer), _SyntheticProjection(), ENC)


def _propose(group):
    if int(group.owner, 16) == 0:
        return _proposal(group=group)
    return _proposal((_hit(A, "COC", 2.0, 0.0), _hit(B, "CCO", 0.0, 2.0)), group=group)


def _reader(groups, slots):
    active = np.asarray([int(s.owner, 16) != 1 for s in slots])
    values = np.where(active, [5.0 if s.key == B else 0.0 for s in slots], np.nan)
    return p.Response(groups, slots, active.astype(np.int64), values)


def _groups(n=4, scans=6):
    ids = iter(f"{n + j:020x}" for j in range(scans))
    return tuple(
        p.Group(f"{i:020x}", tuple(next(ids) for _ in range(scans // n + (i < scans % n)))) for i in range(n)
    )


def synthetic(root, n=4, scans=6, **options):
    """Publish a signed fixture. Empty owner 0, unsupported 1, two isomers thereafter."""
    group = _groups(n, scans)
    parents = {
        role: p.panel_ancestry.Parent(Path(role), Path(role + ".json"), f"{i + 1:064x}")
        for i, role in enumerate(p.ROLES)
    }
    supplied = dict(
        groups=group,
        grouping_sha256=p.grouping(group),
        acquisitions_sha256="a" * 64,
        index_sha256="b" * 64,
        parents=parents,
        sources={},
        packet=PACKET,
        propose=_propose,
        reader=_reader,
        lookup=lambda _: {"CCO": (B, "C2H6O"), "COC": (A, "C2H6O")},
    )
    verified = {k: hashlib.sha256(k.encode()).hexdigest() for k in parents}
    verified["direct"] = hashlib.sha256(PACKET).hexdigest()
    with patch.object(p.panel_ancestry, "verify", return_value=verified):
        return p.publish(root, **(supplied | options))


def test_roundtrip_portable_and_canonical(tmp_path):
    first, second = tmp_path / "one", tmp_path / "two"
    digest = synthetic(first)
    assert digest == synthetic(second)
    assert {f.name: f.read_bytes() for f in first.iterdir()} == {
        f.name: f.read_bytes() for f in second.iterdir()
    }
    receipt = json.loads((first / "receipt.json").read_bytes())
    assert not receipt["allow_evaluation"] and not receipt["allow_promotion"]
    assert set(receipt["lineage"]["parents"]) == set(p.ROLES)
    x = p.load(second, digest)
    p.validate(x, digest)
    np.testing.assert_array_equal(x.start, [0, 0, 2, 4, 6])
    np.testing.assert_array_equal(x.scan_count, [2, 2, 1, 1])
    np.testing.assert_array_equal(x.keys, [A, B] * 3)
    assert x.drawings == ("COC", "CCO") * 3
    np.testing.assert_array_equal(x.fallback, [True, True, False, False])
    np.testing.assert_array_equal(x.direct, [2.0, 0.0] * 3)
    np.testing.assert_array_equal(x.direct_cleared, [0.0, 2.0] * 3)
    np.testing.assert_array_equal(x.treatment, [2.0, 0.0, 0.0, 2.0, 0.0, 2.0])
    np.testing.assert_array_equal(x.treatment_cleared, x.direct_cleared)
    for col in (x.start, x.keys, x.owner, x.supported, x.treatment, x.treatment_cleared):
        with pytest.raises(ValueError):
            col.setflags(write=True)
    with pytest.raises(ValueError, match="already exists"):
        synthetic(first)


def test_all_empty_and_no_scoring(tmp_path):
    def forbidden(*_):
        pytest.fail("no scoring for empty contests")

    digest = synthetic(
        tmp_path / "x", propose=lambda g: _proposal(group=g), reader=forbidden, lookup=forbidden
    )
    issue = p.load(tmp_path / "x", digest)
    p.validate(issue, digest)
    assert len(issue.keys) == 0 and len(issue.owner) == 4 and issue.fallback.all()


@pytest.mark.parametrize(
    "file",
    [
        "roster.json",
        "direct.bin",
        "treatment.bin",
        "direct_cleared.bin",
        "treatment_cleared.bin",
        "fallback.bin",
        "conditional.bin",
        "origin.bin",
    ],
)
def test_tamper_file(tmp_path, file):
    root = tmp_path / "x"
    digest = synthetic(root)
    path = root / file
    body = path.read_bytes()
    path.write_bytes(body[:-1] + bytes([body[-1] ^ 1]))
    with pytest.raises(ValueError, match="payload"):
        p.load(root, digest)


def test_closed_directory_and_external_pin(tmp_path):
    root = tmp_path / "x"
    digest = synthetic(root)
    for bad in (None, "", "f" * 64, digest.upper(), digest[:-1]):
        with pytest.raises(ValueError):
            p.load(root, bad)
    stray = root / "targets.txt"
    stray.write_text("forbidden")
    with pytest.raises(ValueError, match="inventory"):
        p.load(root, digest)
    stray.unlink()
    old = root / "direct.bin"
    outside = tmp_path / "other"
    old.rename(outside)
    old.symlink_to(outside)
    with pytest.raises(ValueError, match="inventory"):
        p.load(root, digest)


def test_even_readonly_forgery_needs_external_pin(tmp_path):
    root = tmp_path / "x"
    sha = synthetic(root)
    x = p.load(root, sha)
    lineage = json.loads(x.lineage)
    lineage["parents"]["forward"]["artifact"] = "e" * 64
    for modified in (
        replace(x, lineage=p._json(lineage)),
        replace(x, drawings=("OCC", *x.drawings[1:])),
        replace(x, treatment=x.direct),
        replace(x, direct=x.direct_cleared),
        replace(x, keys=x.keys[::-1]),
        replace(x, scans=x.scans[::-1]),
    ):
        with pytest.raises(ValueError, match="changed issue"):
            p.validate(modified, sha)


def test_grouping_and_producers_checked_before_calls(tmp_path):
    root = tmp_path / "x"
    g = _groups()

    def forbidden(*_):
        pytest.fail("should fail before inference")

    for changed in (
        g[1:],
        g[::-1],
        g + g[:1],
        (g[0]._replace(scans=g[1].scans), *g[1:]),
        (g[0]._replace(scans=g[0].scans[::-1]), *g[1:]),
    ):
        with pytest.raises(ValueError):
            synthetic(root, groups=changed, propose=forbidden)
    with pytest.raises(ValueError, match="Direct packet"):
        synthetic(root, packet=PACKET + b" ", propose=forbidden)
    with pytest.raises(ValueError, match="parent role"):
        synthetic(root, parents={}, propose=forbidden)
    assert not root.exists()


def test_source_proof_changes_digest_even_when_scores_do_not(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    sha = synthetic(a)
    parents = {name: p.panel_ancestry.Parent(Path(name), Path(name + ".json"), "a" * 64) for name in p.ROLES}
    changed = synthetic(b, parents=parents)
    assert sha != changed
    assert (a / "treatment.bin").read_bytes() == (b / "treatment.bin").read_bytes()
    with pytest.raises(ValueError, match="receipt"):
        p.load(b, sha)


def test_exact_winning_drawing_and_outside_rank():
    # Winner of shared key B changes under the cleared *scalar* rule.
    # A wholly different drawing supplies the cleared maximum outside the slate.
    primary = [_hit(chr(65 + i) * 14, f"S{i}", 100 - i, 0, raw=f"raw{i}") for i in range(26)]
    primary.append(_hit(B, "alternate", 0, 5, raw="other"))
    other = "ZA" * 7
    primary.append(_hit(other, "outside", -1, 8))
    primary.append(_hit(A, "wrong precursor", 9999, 9999, raw="alt", alt=1))
    writer = [SimpleNamespace(key=B, smiles="writer spelling", fp=FP)]
    result, full, clear, source = p._controls(_proposal(primary, writer), p.direct_issue.DirectIssuer(PACKET))
    assert result.drawings[B] == "S1" and result.drawings[A] == "S0"
    assert other not in result.slate.keys and len(result.slate.keys) == 26
    assert source[1] == 1 and source.sum() == 1
    assert full[1] == pytest.approx(-np.log(2.0) - np.log1p(1.0) + 1.0)
    # All retained inverse and physical rows are identical. Only rank/gap can move.
    assert clear[1] == pytest.approx(-np.log(2.0) - np.log1p(3.0) + 1.0)
    assert clear[0] == pytest.approx(-np.log(15.0) - np.log1p(8.0))
    assert result.slate.search_score[1] == 99.0 and result.slate.search_rank[1] == 2.0


def test_shared_search_rank_27_writer_only_and_broken_components():
    hits = [_hit(chr(65 + i) * 14, f"S{i}", 30 - i, 30 - i) for i in range(26)]
    shared = "BA" * 7
    hits += [_hit(shared, "last", 0, 0)]
    offer = SimpleNamespace(key=shared, smiles="writer", fp=FP)
    issuer = p.direct_issue.DirectIssuer(PACKET)
    result, _, _, _ = p._controls(_proposal(hits, [offer]), issuer)
    assert result.slate.search_rank[-1] == 27 and result.drawings[shared] == "last"
    result, full, clear, source = p._controls(_proposal([], [offer]), issuer)
    assert result.drawings[shared] == "writer" and source[0] == 2
    assert full[0] == clear[0] == 1.0
    with pytest.raises(ValueError, match="decomposition"):
        p._controls(_proposal([hits[0]._replace(log_pi=4.0)]), issuer)


def test_exact_drawing_key_check_before_reader(tmp_path):
    def forbidden(_):
        pytest.fail("reader must not consume a mismatched spelling")

    with pytest.raises(ValueError, match="canonical drawing"):
        synthetic(tmp_path / "x", lookup=lambda _: {"COC": (B, "C2H6O")}, reader=forbidden)


@pytest.mark.parametrize("failure", ["order", "count", "score", "shape", "support", "group"])
def test_bad_reader(tmp_path, failure):
    def faulty(groups, slots):
        obs = _reader(groups, slots)
        if failure == "group":
            return obs._replace(groups=groups[::-1])
        if failure == "order":
            return obs._replace(slots=obs.slots[::-1])
        if failure == "count":
            obs.n_scans[-1] = 80
        if failure == "score":
            obs.conditional[-1] = np.nan
        if failure == "shape":
            return obs._replace(conditional=obs.conditional.astype(np.float32))
        if failure == "support":
            obs.conditional[0] = 1.0
        return obs

    with pytest.raises(ValueError):
        synthetic(tmp_path / "x", reader=faulty)


def test_supported_partial_exchange_and_metric_ties(tmp_path):
    from casmi.metric import TIE_RTOL, place

    base = np.arange(27, 0, -1, dtype=float)
    # A 25/26 near-tie must remain a metric tie after swapping neighboring scores.
    base[25] = base[24] - TIE_RTOL / 2
    start = np.array([0, 27])
    keys = [chr(65 + j // 26) + chr(65 + j % 26) * 13 for j in range(27)]
    supported = np.ones(len(keys), bool)
    supported[2] = False
    state = p.slate_response.Partition(supported, np.zeros(len(keys), int))
    scores = p._exchange(start, keys, base, -3 * base, supported, state)
    np.testing.assert_array_equal(np.sort(base), np.sort(scores))
    assert scores[2] == base[2] and scores[-1] == base[0]
    higher, tied = place(scores, base[24])
    assert higher.sum() == 24 and tied.sum() == 2


def test_wrong_proposal_owner(tmp_path):
    with pytest.raises(ValueError, match="wrong proposal group"):
        synthetic(tmp_path / "wrong", propose=lambda _: _propose(_groups()[2]))


def test_recursive_parent_recheck_on_generated_files(tmp_path, monkeypatch):
    from scripts.discovery import panel_allowlist as train
    from scripts.discovery import panel_spectra as spectra

    monkeypatch.chdir(tmp_path)
    axis = Path("synthetic")
    axis.mkdir()
    fit = np.array([[3, 9], [5, 9]], dtype="<u4")
    monkeypatch.setattr(train, "ROOT", axis)
    monkeypatch.setattr(train, "SCANS", 2)
    monkeypatch.setattr(train, "OWNERS", 1)
    monkeypatch.setattr(train, "PAIRS_SHA", p._sha(fit.tobytes()))
    (axis / train.PAIRS).write_bytes(fit.tobytes())
    (axis / train.RECEIPT).write_bytes(train._receipt())
    measurements = Path("measurements")
    measurements.write_bytes(b"synthetic measurements")
    monkeypatch.setattr(spectra, "RELEASE", measurements)
    monkeypatch.setattr(spectra, "RECEIPT_SHA", p._sha(measurements.read_bytes()))
    source, roles = Path("fit.py"), Path("inputs")
    source.write_text("fixture()")
    roles.write_bytes(fit.tobytes())
    sources = dict(metadata_sha256=train.METADATA_SHA, structures_sha256=train.STRUCTURES_SHA)

    def seal(role, parents):
        out = Path(role)
        prefit = p.panel_ancestry.preflight(
            producer=source,
            output=out,
            roles={"fit": roles},
            parents=parents,
            **sources,
        )
        prefit.require_pairs("fit", *fit.T)
        out.write_bytes(PACKET if role == "direct" else role.encode())
        return prefit.seal(Path(role + ".json"))

    base = seal("teacher", {})
    parents = {name: seal(name, {"teacher": base}) for name in p.ROLES}
    groups = _groups()
    args = dict(
        groups=groups,
        grouping_sha256=p.grouping(groups),
        acquisitions_sha256="c" * 64,
        index_sha256="d" * 64,
        parents=parents,
        sources=sources,
        packet=PACKET,
        propose=_propose,
        reader=_reader,
        lookup=lambda _: {"COC": (A, "C2H6O"), "CCO": (B, "C2H6O")},
    )
    digest = p.publish(Path("signed"), **args)
    base.artifact.write_bytes(b"wrong teacher")
    with pytest.raises(ValueError, match="wrong ancestry"):
        p.publish(Path("next"), **args)
    # Portable judge depends only on the already signed issue and externally frozen digest.
    p.validate(p.load(Path("signed"), digest), digest)
