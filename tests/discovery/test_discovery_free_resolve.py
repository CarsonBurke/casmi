"""No release, label or public metric table is touched by these fixtures."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from scripts.discovery import free_resolve as r


def routes(menus):
    rows = [
        (q, i, menu[i], len(set(menu)), width, None)
        for i, width in enumerate(r.DRAWS)
        for q, menu in enumerate(menus)
    ]
    return pl.DataFrame(rows, schema=r.ROUTES, orient="row")


def fixture():
    vocab = r.tokens.Vocab.build({"N", "C", "O", "[NH4+]"})
    ids = np.zeros((3, 256, 6), np.uint8)
    done = np.zeros((3, 256), bool)
    scores = np.zeros((3, 256), np.float32)

    def add(q, j, s, score):
        raw = vocab.encode(s)
        ids[q, j, : len(raw)] = raw
        done[q, j] = True
        scores[q, j] = score

    add(0, 0, "C", 12)  # Wrong composition here, eligible later on a different route
    add(0, 1, "CCO", 9)
    add(0, 79, "COC", 9)
    add(0, 80, "COC", 11)
    add(0, 81, "OCC", 10)
    add(0, 160, "C", 9)
    add(0, 191, "C", 8)
    add(0, 192, "C", 10)
    add(0, 239, "[NH4+]", 8)
    add(0, 240, "[NH4+]", 9)
    add(1, 3, "CC", 10)
    add(1, 4, "N", 10)
    add(1, 5, "O", np.inf)
    add(1, 6, "O", np.nan)
    add(1, 7, "O", 4)
    done[1, 7] = False
    add(1, 160, "C", 1)
    menus = routes([("C2H6O", "CH4", "H4N"), ("NH3", "CH4", "CH4"), ("H2O",) * 3])
    return vocab, r.Tape(menus, ids, done, scores)


def write_arm(folder, arm, raw):
    folder.mkdir()
    raw.routes.write_parquet(folder / "routes.parquet")
    for name, i, start, width in r.chunks(len(raw.ids)):
        offset = sum(r.DRAWS[:i])
        take = np.s_[start : start + r.SLAB, offset : offset + width]
        np.savez(
            folder / name,
            ids=raw.ids[take],
            qids=np.arange(len(raw.ids))[start : start + r.SLAB],
            done=raw.done[take],
            score_cond=raw.scores[take],
            score_prior=np.zeros_like(raw.scores[take]),
        )
    doc = dict(
        version=2,
        arm=arm,
        revision=r.ref.REVISION,
        manifest=r.ref.MANIFEST,
        issuer=r.receipt.file_digest(Path(r.issue_blind.__file__)),
        inputs=r.source()["issuer"],
        files={f.name: r.receipt.file_digest(f) for f in folder.iterdir()},
        draws=r.DRAWS,
        width=32,
        batch=32,
        slab=32,
        seed=173,
        zero_donors=arm == "free",
        measurements=dict(
            scans=2053,
            scans_used=2053,
            queries=len(raw.ids),
            eligible=len(raw.ids),
            dtype="bf16",
            donors=0 if arm == "free" else 13488,
        ),
    )
    r.receipt.write(folder / "receipt.json", doc)
    return r.receipt.file_digest(folder / "receipt.json")["sha256"]


def test_paired_release_and_integrity(tmp_path, monkeypatch):
    vocab, raw = fixture()
    roster = pl.DataFrame({"molecule_id": ["a", "b", "z"]})
    monkeypatch.setattr(r, "ROOT", tmp_path)
    monkeypatch.setattr(r, "OWNERS", len(roster))
    monkeypatch.setattr(r, "inputs", lambda: (vocab, roster))
    # The store in each pytest fixture is private. Test both positive and negative hits.
    r.chem.MetricKeys().add(["C", "N"], {"key": np.asarray(["VNWKTOKETHGBQD", ""], dtype=r.chem.KEY)})
    pins = {arm: write_arm(tmp_path / arm, arm, raw) for arm in r.ARMS}
    with pytest.raises(ValueError, match="input drift"):
        r.authorize("free", pins["native"], r.source())
    r.issue(pins, SimpleNamespace(report=lambda: {}))
    sha = r.receipt.file_digest(tmp_path / "resolution.json")["sha256"]
    proof = r.bound(tmp_path / "resolution.json", sha)
    assert proof["stats"]["held"] == 2
    assert proof["stats"]["described"] == 6
    assert proof["stats"]["new_keys"] == 4
    assert proof["stats"]["skipped_for_formula"] == 1
    pair = r.load(sha)
    for frames in pair.values():
        assert frames["counts"]["count"].to_list() == [4, 1, 0]
        assert frames["counts128"]["count"].to_list() == [4, 1, 0]
        assert frames["origins"]["draw"].to_list() == [80, 81, 192, 240, 160]
        assert frames["origins128"]["draw"].to_list() == [1, 79, 160, 239, 160]
        assert frames["origins128"]["route_draw"].to_list() == [1, 79, 0, 15, 0]
        assert frames["offers"]["smiles"].to_list() == ["COC", "CCO", "C", "[NH4+]", "C"]
        assert frames["offers"]["exact_mass"][3] == pytest.approx(r.ref.exact_mass("H4N+"))
    with pytest.raises(ValueError, match="release exists"):
        r.issue(pins, None)
    with pytest.raises(ValueError, match="input drift"):
        r.load("0" * 64)
    (tmp_path / "native-offers" / "origins.parquet").write_bytes(b"drift")
    with pytest.raises(ValueError, match="corrupt payload"):
        r.load(sha)


def test_randomized_against_reference_including_duplicate_keys_and_ties(monkeypatch):
    rng = np.random.default_rng(481)
    vocab = SimpleNamespace(eos=255, decode=lambda row: str(int(row[0])))
    records = {
        str(i): ("" if i % 17 == 0 else chr(65 + i % 25) * 14, "C", ("CH4", "H2O", "NH3")[i % 3])
        for i in range(1, 160)
    }
    arms = {}
    for arm in r.ARMS:
        n = 13
        shape = (n, 256)
        ids = rng.integers(1, 160, size=(*shape, 1), dtype=np.uint8)
        scores = rng.integers(0, 9, size=shape).astype(np.float32)
        scores[:, 30:36] = -np.inf
        done = rng.random(shape) > 0.1
        done[-1] = False
        menus = [rng.choice(["CH4", "NH3", "H2O"], 3).tolist() for _ in range(n)]
        arms[arm] = r.Tape(routes(menus), ids, done, scores)

    called = []

    def fake(jobs):
        called.extend(s for s, _, _ in jobs)
        return {s: records[s] for s, _, _ in jobs}, r.usage.process()

    monkeypatch.setattr(r, "describe", fake)

    def held(names):
        return pl.DataFrame({"smiles": [], "key": []})

    store = SimpleNamespace(held=held, add=lambda names, values: None)
    frontiers, targets = r.prepare(arms, vocab)
    with ThreadPoolExecutor(2) as pool:
        r.resolve(frontiers, targets, pool, 2, store)
    assert len(called) == len(set(called))
    for arm, raw in arms.items():
        for suffix, cap in r.BUDGETS.items():
            valid = raw.done & (r.PREFIX if suffix else True)
            expected, _ = r.ref.rank(
                raw.ids,
                valid,
                raw.scores,
                r.ROUTE,
                r.formulas(raw.routes, n),
                lambda rows: [records[vocab.decode(row)] for row in rows],
                cap,
            )
            for actual, wanted in zip(frontiers[arm][suffix], expected, strict=True):
                assert list(actual.winners.items()) == list(wanted.items())


def test_wrong_routes_and_npz_order(tmp_path):
    _, raw = fixture()
    bad = raw.routes.with_columns(pl.lit(0, pl.Int64).alias("qid"))
    with pytest.raises(ValueError, match="wrong routes"):
        r.formulas(bad, 3)
    raw.routes.write_parquet(tmp_path / "routes.parquet")
    np.savez(
        tmp_path / "formula-1-000_w0p00.npz",
        qids=np.arange(3)[::-1],
        ids=raw.ids,
        done=raw.done,
        score_cond=raw.scores,
        score_prior=raw.scores,
    )
    with pytest.raises(ValueError, match="changed query"):
        r.tape(tmp_path, 3)


def test_no_lookahead_past_the_last_required_slot(monkeypatch):
    frontier = r.Frontier([(str(i), r.signature("C"), i) for i in range(30)], 16)
    targets = {s: {atoms} for s, atoms, _ in frontier.queue}
    model = {"free": {"": [frontier]}}
    store = SimpleNamespace(
        held=lambda names: pl.DataFrame(
            {"smiles": list(targets), "key": [str(i).encode() for i in range(30)]}
        ),
    )

    def fake(jobs):
        return {s: (key, "C", "C") for s, key, _ in jobs}, r.usage.process()

    monkeypatch.setattr(r, "describe", fake)
    with ThreadPoolExecutor(1) as pool:
        stats = r.resolve(model, targets, pool, 1, store)
    assert frontier.draws == list(range(16))
    assert stats["described"] == 16
