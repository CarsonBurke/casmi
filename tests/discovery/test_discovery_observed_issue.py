"""Sparse inventory accounting, joint projection and independent tape authority."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from casmi.inverse import isomer, refit
from scripts.discovery import observed_issue as issue


def fixture():
    ids = np.array(["b", "q", "x", "y", "d"])
    routes = SimpleNamespace(
        owner=np.array([0, 0, 0, 1, 3, 3, 3, 4], np.int32),
        group=np.array([1, 3, 8, 2, 1, 2, 3, 4], np.int32),
        visible=np.array([2, 1, 0, 5, 2, 5, 1, 3], np.int32),
        probability=np.array([0.5, 0.5, 0, 1, 0.25, 0.5, 0.25, 1]),
    )
    routes.active = routes.visible > 0
    return SimpleNamespace(
        ids=ids,
        search=SimpleNamespace(ids=ids, routes=routes),
        selected=routes.active.copy(),
        group=np.arange(1, 5, dtype=np.int32),
        off=np.array([0, 2, 7, 8, 11]),
        sid=np.arange(11, dtype=np.int32) * 3,
        bits=torch.arange(22, dtype=torch.uint8).reshape(-1, 2),
    )


@pytest.mark.parametrize("block", [1, 3, 6, 14])
@torch.inference_mode()
def test_live_and_streaming_intersecting_inventories(block):
    bank = fixture()
    layout = issue.Layout(bank)
    assert layout.offsets.tolist() == [0, 3, 8, 8, 16, 19]
    expected = [[0, 1, 7], [2, 3, 4, 5, 6], [], list(range(8)), [8, 9, 10]]
    model = isomer.Isomer("catalogue", width=8, hidden=8, channels=(4, 4, 4, 4)).eval()
    query = torch.randn(5, 24)

    def read(a, b):
        for lo, hi, span in layout.tiles(a, b, block=block):
            yield lo, hi, span, bank.bits[lo:hi]

    reader = SimpleNamespace(read=read, read_seconds=0.0)
    z, profile = issue.sweep(query, model, reader, layout, [(0, 11)], block=block)
    assert profile[0]["rectangle"] >= z.shape[1]
    code = model.candidate(refit.unpack(bank.bits, torch.arange(7, -1, -1).byte()).float())
    for i, slots in enumerate(expected):
        rows, actual = layout.positions(i)
        np.testing.assert_array_equal(actual, slots)
        assert (bank.search.routes.owner[rows] == i).all()
        np.testing.assert_array_equal(
            bank.search.routes.group[rows], np.searchsorted(bank.off, slots, side="right")
        )
        portions = (slice(None), slice(0, 16), slice(16, None))
        target = torch.stack([(query[i, p] * code[slots, p]).sum(1) for p in portions])
        torch.testing.assert_close(z[:, layout.offsets[i] : layout.offsets[i + 1]], target)
    part, _ = issue.sweep(query, model, reader, layout, [(1, 3), (5, 10)], block=block)
    pos = np.concatenate(expected)
    mask = ((pos >= 1) & (pos < 3)) | ((pos >= 5) & (pos < 10))
    assert np.array_equal(part.isfinite().all(0).numpy(), mask)
    torch.testing.assert_close(part[:, mask], z[:, mask])
    with pytest.raises(ValueError, match="overlapping"):
        issue.sweep(query, model, reader, layout, [(1, 3), (2, 7)], block=block)


@pytest.mark.parametrize("breakage", ["duplicate", "wrong_count", "false_offer", "reordered"])
def test_fail_closed(breakage):
    bank = fixture()
    if breakage == "duplicate":
        bank.sid[-1] = bank.sid[-2]
    if breakage == "wrong_count":
        bank.search.routes.visible[4] = 3
    if breakage == "false_offer":
        bank.selected[2] = True
    if breakage == "reordered":
        bank.search.routes.group[4:6] = [2, 1]
    with pytest.raises(ValueError):
        issue.Layout(bank)


def test_tape_authority(tmp_path):
    root = tmp_path / "issue"
    z = torch.arange(30, dtype=torch.float32).view(3, 10)
    proof = dict(role="test", shape=list(z.shape))
    pin = issue.publish(root, z, dict(binding=proof), SimpleNamespace(report=lambda: {}))
    np.testing.assert_array_equal(issue.round_grade_issue.open_prices(root, pin, proof), z.numpy())
    with pytest.raises(ValueError):
        issue.round_grade_issue.open_prices(root, pin, dict(proof, role="history"))
    (root / "scores.f32").write_bytes(b"\0" * 120)
    with pytest.raises(ValueError):
        issue.round_grade_issue.open_prices(root, pin, proof)


def test_partition_function_and_calibrated_odds():
    from scripts.discovery import observed_issue_rank as rank

    score = np.array([-5, 0, 1, 2, 3, 1000], np.float32)
    size = np.array([2, 3, 1], np.int32)
    p = np.array([0.3, 0.6, 0.1])
    a, b, c = rank.policies(score, size, p)
    np.testing.assert_array_equal(a, score)
    np.testing.assert_allclose(b - score, np.repeat(np.log(p / size), size))
    np.testing.assert_allclose(np.add.reduceat(np.exp(c), [0, 2, 5]), p)
    for mask in ([0, 1], [2, 3, 4]):
        assert np.all(np.diff(c[mask]) > 0)
    with pytest.raises(ValueError):
        rank.policies(score, size, p / 2)


@pytest.mark.parametrize("deduplicate", [False, True])
def test_issuer_uses_exact_best_key_across_groups_and_refills(deduplicate):
    from scripts.discovery import observed_issue_rank as rank

    bank = fixture()
    layout = issue.Layout(bank)
    depth = 3
    skeleton = np.arange(bank.sid[-1] + 1)
    skeleton[bank.sid[[0, 1, 7]]] = 888
    keys = np.array([str(100 + i) for i in range(len(skeleton))], "S14")
    if deduplicate:
        keys[bank.sid[7]] = keys[bank.sid[0]]
    n = layout.offsets[-1]
    native = np.arange(n, dtype=np.float32)
    native[8:16] = [72, 71, 3, 2, 3, 1, 3, 73]
    native[16:] = 4
    z = np.stack([native, native / 2, native / 2])
    out, audit = rank.order(bank, layout, z, skeleton, depth=depth, resolve=lambda rows: keys[rows])
    assert audit["removed"] == 6 * int(deduplicate)
    assert audit["passes"] == 1 + int(deduplicate)
    assert (out["sid"][:, 2] == -1).all() and (out["scores"][:, 2] == 0).all()
    for i in range(len(bank.ids)):
        a, b = layout.offsets[i : i + 2]
        ids, slot = layout.positions(i)
        g = bank.search.routes.group[ids]
        prior = bank.search.routes.probability[ids]
        sid = bank.sid[slot]
        for j, policy in enumerate(rank.POLICIES):
            zq = z[0, a:b].astype(float)
            if policy == "evidence":
                zq += np.log(prior / bank.search.routes.visible[ids])
            if policy == "conditional":
                zq += np.log(prior) - np.array([np.logaddexp.reduce(zq[g == f]) for f in g])
            seen = set()
            expected = []
            for k in np.lexsort((sid, -zq)):
                if keys[sid[k]] in seen:
                    continue
                seen.add(keys[sid[k]])
                expected.append(k)
                if len(expected) == depth:
                    break
            count = len(expected)
            np.testing.assert_array_equal(out["sid"][j, i, :count], sid[expected])
            np.testing.assert_array_equal(out["groups"][j, i, :count], g[expected])
            np.testing.assert_array_equal(
                out["positions"][j, i, :count], a + np.array(expected, dtype=np.int64)
            )
            np.testing.assert_allclose(out["scores"][j, i, :count], zq[expected], atol=1e-12)
            for ch, k in enumerate(issue.CHANNELS):
                np.testing.assert_array_equal(out[k][j, i, :count], z[ch, a:b][expected])
            assert (out["sid"][j, i, count:] == -1).all()
    assert rank.summarize(out, layout)["served"] == 4


def test_full_roster_without_offers():
    from scripts.discovery import observed_issue_rank as rank

    bank = fixture()
    bank.group = bank.group[:0]
    bank.off = bank.off[:1]
    bank.sid = bank.sid[:0]
    bank.bits = bank.bits[:0]
    bank.selected[:] = False
    bank.search.routes.active[:] = False
    bank.search.routes.visible[:] = 0
    layout = issue.Layout(bank)
    z, _ = issue.sweep(torch.rand(5, 24), None, None, layout, [])
    out, _ = rank.order(bank, layout, z.numpy(), np.array([1]))
    assert rank.summarize(out, layout)["served"] == 0
    assert (out["positions"] == -1).all()


def test_reclaims_only_consumed_blocks_after_last_slice(tmp_path, monkeypatch):
    offsets = np.array([0, 3, 8, 13, 14])
    path = tmp_path / "blocks"
    path.write_bytes(b"0" * offsets[-1])
    rows = np.array([1, issue.TILE, issue.TILE + 1, 3 * issue.TILE], np.int32)
    bits = SimpleNamespace(row=rows, sequential=False, index=SimpleNamespace(off=offsets, file=path))
    seen = []

    def reader(lo, hi):
        for a, b in [(0, 2), (2, 3), (3, 4)]:
            yield a, b, None, None

    def retire(fd, a, n, mode):
        assert mode == issue.os.POSIX_FADV_DONTNEED
        seen.append((a, n))

    monkeypatch.setattr(issue.os, "posix_fadvise", retire)
    stream = issue.Retiring(SimpleNamespace(read=reader), bits)
    assert len(list(stream.read(0, 4))) == 3
    assert seen == [(0, 8), (13, 1)]
    bits.sequential = True
    assert len(list(stream.read(0, 4))) == 3
    assert seen == [(0, 8), (13, 1)]


def test_judge_does_not_offer_unseen_formula():
    from scripts.discovery import observed_issue_grade as grade
    from scripts.discovery import observed_issue_rank as rank

    bank = fixture()
    layout = issue.Layout(bank)
    # The same physical candidate is only offered to owners that actually selected its group.
    visible = [[(0, 1)], [(0, 1)], [(3, 1)], [(0, 1)], [(24, 4)]]
    offering, pos, groups = grade.addresses(bank, layout, visible)
    assert [v.tolist() for v in offering] == [[0], [], [], [0], [24]]
    z = np.zeros((3, layout.offsets[-1]), np.float32)
    z[0, 0] = 2
    z[0, 2] = 3
    z[0, 8] = 3
    out, _ = rank.order(bank, layout, z, np.arange(40), depth=8)
    menus = {}
    for j, k in enumerate(rank.POLICIES):
        sid = out["sid"][j]
        menus[k] = SimpleNamespace(sid=sid, scores=out["scores"][j], valid=sid >= 0)
    labels = SimpleNamespace(
        family=np.arange(5), known=np.array([1, 1, 1, 3, 4]), offered=offering, positions=pos, groups=groups
    )
    rr, det, known, alias, tie = grade.compute(layout, z, menus, labels)
    np.testing.assert_allclose(rr["native"], [0.5, 0, 0, 1, (1 + 0.5 + 1 / 3) / 3])
    assert det["native"][0] == 2 and det["within"][0] == 1
    assert known[3] == 0 and alias[3] and tie[4, 0]


def test_judge_counts_tied_keys_paid_beyond_25():
    from scripts.discovery import observed_issue_grade as grade

    z = np.r_[np.full(24, 4.0), 2.0, 2.0, 0.0]
    reward, place, better, equal = grade.reciprocal(z, 25)
    assert place == 26 and better == 24 and equal == 1
    assert reward == pytest.approx(1 / 50)


def test_portable_module_executes_without_repository_or_labels(tmp_path):
    import ast

    from scripts.discovery import observed_issue_rank as rank
    from scripts.discovery import observed_runtime as runtime

    path = tmp_path / "isolated.py"
    path.write_text(runtime.render())
    imports = {
        node.module for node in ast.walk(ast.parse(path.read_text())) if isinstance(node, ast.ImportFrom)
    }
    assert imports <= {"__future__", "typing", "torch", "torch.nn", "time", "dataclasses", "types", "pathlib"}
    pkg = runtime.module(path)
    assert pkg.POLICIES == rank.POLICIES
    bank = fixture()
    layout = pkg.Layout(bank)
    z = np.zeros((3, layout.offsets[-1]), np.float32)
    z[0] = np.arange(z.shape[1])
    skeleton = np.arange(40)
    left, _ = pkg.order(bank, layout, z, skeleton, depth=3)
    right, _ = rank.order(bank, layout, z, skeleton, depth=3)
    for name in left:
        np.testing.assert_array_equal(left[name], right[name])
    with pytest.raises(ValueError):
        pkg.restore(path, "0" * 64, "cpu")
