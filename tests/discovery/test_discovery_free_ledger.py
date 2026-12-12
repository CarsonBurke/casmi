"""Generate only synthetic token IDs and fake worker reports, never a chemical parse."""

import hashlib
from concurrent.futures import Future

import numpy as np
import polars as pl
import pytest

from casmi import usage
from casmi.denovo.tokens import Vocab
from scripts.discovery import free_ledger as ledger
from scripts.discovery import free_resolve as r


def literal(i):
    return f"{i:06d}"


def key(s):
    if int(s) in (1, 5):
        return ""
    if int(s) == 7:
        s = literal(6)
    return "".join(chr(65 + x % 26) for x in hashlib.shake_128(s.encode()).digest(14))


class Store:
    def __init__(self):
        self.entries = {literal(i): key(literal(i)) for i in (1, 2, 4, 7, 31)}
        self.calls = 0

    def held(self, names):
        self.calls += 1
        return pl.DataFrame(
            [(s, self.entries[s].encode()) for s in names if s in self.entries],
            schema={"smiles": pl.String, "key": pl.Binary},
            orient="row",
        )

    def add(self, names, cols):
        for s, k in zip(names, cols["key"], strict=True):
            assert s not in self.entries
            self.entries[s] = k.decode("ascii")


class Worker:
    def __init__(self):
        self.requests = {}

    def submit(self, fn, jobs):
        assert fn is r.describe
        output = {}
        for s, warm, expected in jobs:
            assert s not in self.requests
            self.requests[s] = (warm, expected)
            i = int(s)
            if i == 0:
                output[s] = ("", "", "")
            elif i in (2, 3):
                output[s] = ("", "", "H2O")
            else:
                code = key(s)
                output[s] = (code, "printed" + code, "CH4")
        result = Future()
        result.set_result((output, dict(pid=0, cpu_s=0, peak_rss_gb=0)))
        return result


def fixture(n=3):
    vocab = Vocab.build(set("0123456789"))
    roster = pl.DataFrame({"molecule_id": [f"q{i:04d}" for i in range(n)]})
    menus = pl.DataFrame(
        [
            (q, i, "NH3" if i == 1 else "CH4", 2, width, None)
            for i, width in enumerate(r.DRAWS)
            for q in range(n)
        ],
        schema=r.ROUTES,
        orient="row",
    )
    arms = {}
    for arm_id, arm in enumerate(r.ARMS):
        row = np.arange(n, dtype=np.int32)[:, None] + n * arm_id
        values = np.broadcast_to(np.arange(256, dtype=np.int32) % 32, (n, 256)).copy()
        values = np.where((values >= 8) & (values < 31), values + row * 32, values)
        ids = np.zeros((n, 256, 8), np.uint8)
        ids[..., 0], ids[..., -1] = vocab.bos, vocab.eos
        for j in range(6):
            ids[..., 6 - j] = vocab.index["0"] + (values // 10**j) % 10
        done = np.ones((n, 256), bool)
        done[-1] = False
        # Every trajectory on route 1 has the wrong prompt. One crosses the top.
        score = -np.broadcast_to(np.arange(256, dtype=np.float32), (n, 256)).copy()
        score[:, 7] = score[:, 6]
        score[:, 80] = 2
        score[:, 160 + 8] = 3
        score[:, 225] = np.nan
        arms[arm] = r.Tape(menus, ids, done, score)
    return arms, vocab, roster


def sample():
    inputs = fixture()
    pool, store = Worker(), Store()
    outputs = ledger.capture(*inputs, pool, 2, store)
    return inputs, outputs, pool, store


def test_matches_frozen_frontier_and_exact_worker_budget():
    inputs, (frames, table, stats), pool, store = sample()
    arms, vocab, roster = inputs
    vanilla, targets = r.prepare(arms, vocab)
    other, cache = Worker(), Store()
    baseline = r.resolve(vanilla, targets, other, 2, cache)
    assert all(stats[k] == v for k, v in baseline.items())
    assert pool.requests == other.requests and cache.entries == store.entries
    assert store.calls == cache.calls == 1
    assert set(table["state"]) == set(ledger.State)
    for arm, raw in arms.items():
        expected = r.publish(roster, raw, vanilla[arm])
        assert all(df.equals(expected[k]) for k, df in frames[arm].items())
    totals = ledger.verify(*inputs, frames, table, stats, store)
    assert store.calls == 2
    assert len(totals) == 4 and all(
        row["empty"] == 1 and row["uncontested_rows"] == 3 for row in totals.values()
    )


@pytest.mark.parametrize("value", [None, "Z" * 14])
@pytest.mark.parametrize("i", [2, 4, 6, 31])
def test_missing_or_changed_positive_keys_are_fatal(i, value):
    inputs, outputs, _, store = sample()
    if value is None:
        del store.entries[literal(i)]
    else:
        store.entries[literal(i)] = value
    with pytest.raises(ValueError, match="missing or stale"):
        ledger.verify(*inputs, *outputs, store)


def test_omitted_earlier_positive_at_identical_score_is_detected():
    inputs, (frames, table, stats), _, store = sample()
    # Same score and metric key. The anchor must be draw 6, not draw 7.
    origins = frames["native"]["origins128"]
    ix = origins["draw"].to_list().index(6)
    origins[ix, "draw"] = 7
    origins[ix, "route_draw"] = 7
    with pytest.raises(ValueError, match="qualifying draw omitted"):
        ledger.verify(*inputs, frames, table, stats, store)


def test_omitted_unknown_or_false_formula_exclusion_is_detected():
    inputs, (frames, table, stats), _, store = sample()
    # Removing an invalid row and changing the aggregate count still breaks coverage.
    incomplete = table.filter(pl.col("state") != ledger.State.INVALID)
    altered = dict(stats, described=stats["described"] - 1)
    with pytest.raises(ValueError, match="unresolved predecessor"):
        ledger.verify(*inputs, frames, incomplete, altered, store)
    table[table["state"].to_list().index(ledger.State.MISMATCH), "formula"] = "CH4"
    with pytest.raises(ValueError, match="false formula exclusion"):
        ledger.verify(*inputs, frames, table, stats, store)


def test_no_new_key_required_for_old_formula_only_exclusions():
    inputs, outputs, _, store = sample()
    store.entries[literal(3)] = key(literal(3))
    ledger.verify(*inputs, *outputs, store)
    del store.entries[literal(1)]
    with pytest.raises(ValueError, match="negative key"):
        ledger.verify(*inputs, *outputs, store)


def test_bound_portable_release(tmp_path):
    inputs, (frames, table, stats), _, store = sample()
    target = tmp_path / "synthetic"
    pins = {"native": "a" * 64, "free": "b" * 64}
    sha = ledger.save(target, pins, frames, table, stats, ledger.source())
    signed, frames2, table2, stats2 = ledger.load(target, sha)
    assert pins == signed and table.equals(table2) and stats == stats2
    ledger.verify(*inputs, frames2, table2, stats2, store)
    (target / "dispositions.parquet").write_bytes(b"bad")
    with pytest.raises(ValueError, match="digest mismatch"):
        ledger.load(target, sha)


@pytest.mark.slow(reason="synthetic full 845 x 256 x 2 tape, no real data or chemical computations")
def test_synthetic_full_geometry(tmp_path):
    with usage.Scope() as scope:
        inputs = fixture(845)
        store, pool = Store(), Worker()
        frames, table, stats = ledger.capture(*inputs, pool, 2, store)
        assert len(pool.requests) == stats["described"] and store.calls == 1
        path = tmp_path / "synthetic.parquet"
        table.write_parquet(path, compression="zstd")
        size = path.stat().st_size
        report = ledger.verify(*inputs, frames, pl.read_parquet(path), stats, store)
        assert store.calls == 2
        assert sum(v["uncontested_rows"] for v in report.values()) == 3380
        assert all(v["cold_pairs"] == v["unwitnessed_warm_pairs"] == 0 for v in report.values())
        print(
            "full synthetic",
            dict(
                dispositions=len(table),
                bytes=size,
                bytes_each=size / len(table),
                winners=sum(v["winners"] for v in report.values()),
                stats=stats,
                scope=scope.report(),
                process=usage.process(),
            ),
        )


def test_synthetic_issue_verify_cli_with_partial_slab(tmp_path, monkeypatch, capsys):
    """Exercise the real command and tape reader. Replace only the loader, pool and key store."""
    import sys
    from contextlib import nullcontext

    arms, vocab, roster = fixture(33)
    pins = {}
    for arm, raw in arms.items():
        folder = tmp_path / arm
        folder.mkdir()
        raw.routes.write_parquet(folder / "routes.parquet")
        for name, i, start, width in r.chunks(33):
            offset = sum(r.DRAWS[:i])
            take = np.s_[start : start + 32, offset : offset + width]
            np.savez(
                folder / name,
                qids=np.arange(33)[start : start + 32],
                ids=raw.ids[take],
                done=raw.done[take],
                score_cond=raw.scores[take],
                score_prior=np.zeros_like(raw.scores[take]),
            )
        doc = dict(
            version=2,
            arm=arm,
            zero_donors=arm == "free",
            manifest=r.ref.MANIFEST,
            revision=ledger.audit.TREE,
            issuer={"sha256": r.PINS[r.issue_blind]},
            inputs={"sha256": ledger.audit.ISSUER},
            draws=r.DRAWS,
            seed=173,
            width=32,
            slab=32,
            batch=32,
            files={p.name: ledger.receipt.file_digest(p) for p in folder.iterdir()},
            measurements=dict(
                queries=33,
                eligible=33,
                scans=2053,
                scans_used=2053,
                dtype="bf16",
                donors=13488 if arm == "native" else 0,
            ),
        )
        ledger.receipt.write(folder / "receipt.json", doc)
        pins[arm] = ledger.receipt.file_digest(folder / "receipt.json")["sha256"]
    store = Store()
    monkeypatch.setattr(r, "inputs", lambda: (vocab, roster))
    monkeypatch.setattr(ledger.chem, "MetricKeys", lambda: store)
    monkeypatch.setattr(ledger, "ProcessPoolExecutor", lambda *args, **kw: nullcontext(Worker()))
    common = ["--draw-root", str(tmp_path), "--release", str(tmp_path / "output")]
    monkeypatch.setattr(
        sys,
        "argv",
        ["free_ledger", "issue", *common, "--native-sha256", pins["native"], "--free-sha256", pins["free"]],
    )
    ledger.main()
    digest = capsys.readouterr().out.split()[1]
    monkeypatch.setattr(sys, "argv", ["free_ledger", "verify", *common, "--sha256", digest])
    ledger.main()
    assert "verified" in capsys.readouterr().out and store.calls == 2
    (tmp_path / "free" / "formula-3-001_w0p00.npz").write_bytes(b"drift")
    with pytest.raises(ValueError, match="digest mismatch"):
        ledger.main()
