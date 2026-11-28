"""The writer's experimental protocol on small fixtures (CPU): the batch stream's determinism, the schedules, the
warm-up's rewind, branching from a trunk and the paired read."""

import itertools
import json
import math
import pickle
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_aligned_writer import SMALL, VOCAB, small_config, write_pack

from casmi.aligned.paired import POWER, bootstrap_se, compare, paired
from casmi.aligned.wdata import (
    Batches,
    Bucket,
    OwnerEpoch,
    Shape,
    bucket_of,
    query_batches,
    query_buckets,
    spelling_draws,
)
from casmi.aligned.wtrain import Recipe, branches, per_query_reads
from casmi.optim import Muon
from casmi.training import EMA, Rewind, lr_at


@pytest.fixture
def pack(tmp_path):
    p = write_pack(tmp_path / "wpack", small_config())
    np.save(p.path / "prior_np.npy", np.array([True, False, True, False, True]))  # natural products in both buckets
    return p


def stream(pack, workers: int, n: int, **kw) -> list[tuple[int, bytes]]:
    ds = Batches(pack.path, small_config(), SMALL, **kw)
    loader = torch.utils.data.DataLoader(ds, batch_size=None, num_workers=workers,  # as the trainer's (polars hangs in a fork)
                                         multiprocessing_context="forkserver" if workers else None,
                                         **({"prefetch_factor": 8, "persistent_workers": True} if workers else {}))
    return [(b, bytes(buf.numpy())) for b, buf in itertools.islice(loader, n)]


def test_the_stream_is_the_same_under_any_worker_count_and_resumes_exactly(pack):
    whole = stream(pack, 0, 9, seed=3)
    assert stream(pack, 2, 9, seed=3) == whole
    assert stream(pack, 3, 6, seed=3, start=3) == whole[3:]  # a run resumed at batch 3 goes on as it would have
    ds = Batches(pack.path, small_config(), SMALL, seed=3)
    assert [(b, bytes(buf.numpy())) for b, buf in map(ds.batch, range(9))] == whole
    assert stream(pack, 0, 9, seed=4) != whole
    assert {b for b, _ in stream(pack, 0, 40, seed=3)} == {0, 1}


def test_owner_epoch_covers_every_supported_owner_and_allocates_heavy_batches():
    lengths = [[4, 6, 12], *([[3]] * 8), [30, 7], [9], [12], [20], [30], []]
    m_sp = np.r_[0, np.cumsum(list(map(len, lengths)))]
    sp_off = np.r_[0, np.cumsum(list(itertools.chain.from_iterable(lengths)))]
    mols = np.arange(len(lengths))
    buckets = (Bucket(8, 2, 0), Bucket(16, 2, 0), Bucket(24, 1, 0))
    plan = OwnerEpoch(m_sp, sp_off, np.ones(len(mols), bool), mols, buckets, seed=17, min_bucket2_p=.4)
    assert plan.owners == 13 and plan.unsupported_owners == 2
    assert plan.owners_per_bucket == (10, 2, 1)
    assert plan.bucket_steps == (5, 1, 4)
    assert plan.steps == 10 and plan.visits_before(10) == 16

    variants = set()
    for epoch in range(10):
        seen = set()
        for step in range(epoch * plan.steps, (epoch + 1) * plan.steps):
            bucket, owners, spellings = plan.batch(step, np.random.default_rng(step))
            seen.update(owners.tolist())
            assert plan.visits_before(step + 1) - plan.visits_before(step) == buckets[bucket].queries
            assert (spellings >= m_sp[owners]).all() and (spellings < m_sp[owners + 1]).all()
            assert (bucket_of(sp_off[spellings + 1] - sp_off[spellings], buckets) == bucket).all()
            variants.update(spellings[owners == 0])
        assert seen == set(range(plan.owners))
    assert variants == {0, 1}


def test_owner_epoch_batch_stream_resumes_with_shards_and_no_evaluation_queries(pack, monkeypatch):
    pack.queries.filter(set="s1").write_parquet(pack.path / "queries.parquet")
    whole = Batches(pack.path, small_config(), SMALL, seed=3, owner_epochs=True)
    plan = whole.prepare_owner_epoch(pack)
    assert (plan.owners, plan.steps) == (3, 2)
    checkpoints = [(b, bytes(buf.numpy())) for b, buf in map(whole.batch, range(9))]
    workers = [pickle.loads(pickle.dumps(whole)) for _ in range(3)]
    for worker, ds in enumerate(workers):
        ds.start = 2
        monkeypatch.setattr(torch.utils.data, "get_worker_info", lambda worker=worker: SimpleNamespace(id=worker, num_workers=3))
        own = checkpoints[2 + worker::3]
        assert [(b, bytes(buf.numpy())) for b, buf in itertools.islice(ds, len(own))] == own


def test_selection_batches_can_skip_the_formula_only_lane(pack):
    config = small_config()
    queries, mols = [np.array([0, 1]), np.array([7])], np.array([0, 4])
    evidence_only = tuple(replace(bucket, alone=0) for bucket in SMALL)
    with_prior = query_batches(pack, config, queries, mols, SMALL)
    no_prior = query_batches(pack, config, queries, mols, evidence_only)
    for (bucket, expected, rows), (b, actual, actual_rows) in zip(with_prior, no_prior, strict=True):
        assert b == bucket
        np.testing.assert_array_equal(rows, actual_rows)
        want = Shape(SMALL[b], config).views(expected.numpy())
        got = Shape(evidence_only[b], config).views(actual.numpy())
        for key, values in got.items():
            np.testing.assert_array_equal(values, want[key][:len(values)])


def test_a_treatment_of_the_prior_rows_leaves_the_queries_alone(pack):
    c = small_config()
    plain, weighted = (Batches(pack.path, c, SMALL, seed=1, np_share=share) for share in (0.0, 1.0))
    differ = 0
    for n in range(12):
        (b, x), (b2, y) = plain.batch(n), weighted.batch(n)
        assert b == b2
        vx, vy = Shape(SMALL[b], c).views(x.numpy()), Shape(SMALL[b], c).views(y.numpy())
        q = SMALL[b].queries
        for k in vx:
            if k in ("tokens", "formula"):
                np.testing.assert_array_equal(vx[k][:q], vy[k][:q])
                differ += not np.array_equal(vx[k][q:], vy[k][q:])
            else:  # evidence: query rows only
                np.testing.assert_array_equal(vx[k], vy[k])
        assert np.asarray(pack.prior_np)[prior_rows(vy, q, pack)].all()
    assert differ


def prior_rows(v: dict, q: int, pack) -> np.ndarray:
    """The prior rows a batch's formula-only tokens are (each fixture prior structure is one spelling)."""
    toks = [bytes(pack.prior_tok[pack.prior_off[r]:pack.prior_off[r + 1]]) for r in range(len(pack.prior_off) - 1)]
    rows = []
    for t in v["tokens"][q:]:
        n = int((t != VOCAB.pad).sum())
        rows.append(toks.index(bytes(t[:n])))
    return np.array(rows)


def test_query_buckets_are_the_exact_shares_of_the_draw(pack):
    m_sp, sp_off = np.asarray(pack.m_sp), np.asarray(pack.sp_off)
    canonical = pack.molecules["canonical"].to_numpy()
    mols, _ = pack.train_spectra()
    e180 = pack.molecules["e180"].to_numpy()[mols]
    groups = [np.flatnonzero(e180), np.flatnonzero(~e180)]
    exact = query_buckets(m_sp, sp_off, canonical, mols, groups, SMALL)
    rng = np.random.default_rng(0)
    n = 200_000
    other = rng.random(n) < 0.5
    j = np.where(other, groups[1][rng.integers(len(groups[1]), size=n)], groups[0][rng.integers(len(groups[0]), size=n)])
    sp = spelling_draws(m_sp, canonical, mols[j], rng.random(n), rng.random(n))
    seen = np.bincount(bucket_of(sp_off[sp + 1] - sp_off[sp], SMALL), minlength=len(SMALL) + 1)[: len(SMALL)] / n
    np.testing.assert_allclose(exact, seen, atol=4e-3)
    assert math.isclose(exact.sum(), seen.sum(), abs_tol=4e-3)


def wsd(**kw):
    return SimpleNamespace(**({"lr": 1.0, "min_lr_frac": 0.0, "schedule": "wsd", "decay": 100} | kw))


def test_wsd_holds_the_rate_then_decays_by_one_minus_root():
    cfg = wsd()
    assert lr_at(4, 1000, 10, cfg) == pytest.approx(0.5)
    assert lr_at(10, 1000, 10, cfg) == lr_at(900, 1000, 10, cfg) == 1.0
    assert lr_at(925, 1000, 10, cfg) == pytest.approx(0.5)
    assert lr_at(1000, 1000, 10, cfg) == lr_at(2000, 1000, 10, cfg) == 0.0
    assert lr_at(1000, 1000, 10, wsd(min_lr_frac=0.1)) == pytest.approx(0.1)
    cosine = SimpleNamespace(lr=1.0, min_lr_frac=0.1)  # a config without `schedule` keeps the cosine
    assert lr_at(505, 1000, 10, cosine) == pytest.approx(0.55)
    with pytest.raises(ValueError):
        lr_at(500, 1000, 10, wsd(schedule="step"))


def test_a_branch_keeps_its_trunks_rate_and_stream_up_to_its_start():
    trunk = Recipe(steps=100_000, schedule="wsd", decay=1, warmup=500, min_lr_frac=0.0)
    branches(trunk, Recipe(steps=12_000, schedule="wsd", decay=3_000, warmup=500, np_share=0.5), 9_000)
    with pytest.raises(ValueError, match="rate"):  # its decay would begin before the branch point
        branches(trunk, Recipe(steps=11_000, schedule="wsd", decay=3_000, warmup=500), 9_000)
    branches(trunk, Recipe(steps=12_000, schedule="wsd", decay=3_000, warmup=500, seed=1), 9_000)  # a replicate
    with pytest.raises(ValueError, match="muon_lr"):
        branches(trunk, Recipe(steps=12_000, schedule="wsd", decay=3_000, warmup=500, muon_lr=0.001), 9_000)
    with pytest.raises(ValueError, match="rate"):  # a cosine is not the trunk's constant rate
        branches(trunk, Recipe(steps=12_000, warmup=500), 9_000)


def toy():
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Linear(8, 2))
    opts = [Muon([model[0].weight], lr=0.02, normuon=True),
            torch.optim.AdamW([model[0].bias, *model[1].parameters()], lr=0.01, fused=True)]  # fused, as the trainer's
    ema = EMA(list(model.parameters()), 0.9)
    return model, opts, ema


def take_steps(model, opts, ema, n: int, seed: int = 1) -> None:
    g = torch.Generator().manual_seed(seed)
    for _ in range(n):
        x = torch.randn(16, 4, generator=g)
        for opt in opts:
            opt.zero_grad()
        model(x).square().mean().backward()
        for opt in opts:
            opt.step()
        ema.update()


def snapshot(model, opts, ema) -> list[torch.Tensor]:
    return [t.clone() for t in (*model.parameters(), *ema.avg, ema.n,
                                *(v for o in opts for s in o.state.values() for v in s.values()))]


def test_rewind_undoes_warm_up_steps_in_place_fresh_or_resumed():
    model, opts, ema = toy()
    rewind = Rewind(list(model.parameters()), opts, [ema])
    params = list(model.parameters())
    take_steps(model, opts, ema, 3)
    state = [v for o in opts for s in o.state.values() for v in s.values()]
    rewind.restore()
    assert all(p is q for p, q in zip(params, model.parameters(), strict=True))  # the same tensors, rewritten
    assert all(not v.any() for v in state)  # state the warm-up made: zero, as a fresh optimiser's
    take_steps(model, opts, ema, 2, seed=7)
    after_rewind = snapshot(model, opts, ema)
    fresh = toy()
    take_steps(*fresh, 2, seed=7)
    for x, y in zip(after_rewind, snapshot(*fresh), strict=True):
        torch.testing.assert_close(x, y)
    rewind = Rewind(list(model.parameters()), opts, [ema])  # a resumed run's state is put back as it was
    before = snapshot(model, opts, ema)
    take_steps(model, opts, ema, 3)
    rewind.restore()
    for x, y in zip(before, snapshot(model, opts, ema), strict=True):
        torch.testing.assert_close(x, y, rtol=0, atol=0)


def test_paired_differences_carry_the_query_samples_se():
    rng = np.random.default_rng(0)
    e180 = np.r_[np.ones(300, bool), np.zeros(582, bool)]
    b = rng.uniform(0, 1, 882)
    a = b + rng.normal(0.02, 0.1, 882)
    a[5] = np.nan  # a query one read missed counts in neither
    r = compare(a, b, e180, draws=4000)
    d = a - b
    assert r["e180"]["mean"] == pytest.approx(np.nanmean(d[e180]))
    se = 0.5 * math.hypot(np.nanstd(d[e180], ddof=1) / math.sqrt(299), np.nanstd(d[~e180], ddof=1) / math.sqrt(582))
    assert r["sel"]["se"] == pytest.approx(se)
    assert r["sel"]["mde"] == pytest.approx(POWER * se)
    assert r["sel"]["se_boot"] == pytest.approx(se, rel=0.1)
    assert bootstrap_se(d, e180, 4000)["e180"] == pytest.approx(r["e180"]["se"], rel=0.1)


def test_paired_reads_align_queries_by_id():
    rng = np.random.default_rng(1)
    qid, e180 = np.arange(10), np.arange(10) < 4
    nll = np.c_[rng.uniform(2, 8, 10), rng.uniform(8, 12, 10), np.full(10, 30.0)]
    ranks = {"own": {"rr": rng.uniform(0, 1, 10), "top1": rng.uniform(0, 1, 10)}}
    a = per_query_reads(nll, qid, e180, ranks, qid, e180)
    perm = rng.permutation(10)
    b = per_query_reads(nll[perm], qid[perm], e180[perm], {"own": {k: x[perm] for k, x in ranks["own"].items()}},
                        qid[perm], e180[perm])
    out = paired(a, b)
    assert all(r["mean"] == 0 for key in ("own_rr", "nll", "evidence") for r in out[key].values())
    # an arm under a hold-out reads the other's queries less the held-out molecules': compared over those
    keep = np.arange(10) != 3
    held = per_query_reads(nll[keep], qid[keep], e180[keep], {"own": {k: x[keep] for k, x in ranks["own"].items()}},
                           qid[keep], e180[keep])
    for x, y in ((held, b), (b, held)):
        out = paired(x, y)
        assert out["queries"]["both"] == 9 and all(r["mean"] == 0 for key in ("own_rr", "nll") for r in out[key].values())


def old_stream_buckets(pack, buckets, draws: int, seed: int = 0) -> np.ndarray:
    """Batches per bucket of the stream before batch n was a function of n: queries drawn one at a time (as the old
    loop drew them) fill whichever bucket their spelling falls in, and a full bucket is a batch."""
    rng = np.random.default_rng(seed)
    m_sp, sp_off = np.asarray(pack.m_sp), np.asarray(pack.sp_off)
    canonical = pack.molecules["canonical"].to_numpy()
    mols, _ = pack.train_spectra()
    e180 = pack.molecules["e180"].to_numpy()[mols]
    groups = [np.flatnonzero(e180), np.flatnonzero(~e180)]
    filled, out = np.zeros(len(buckets), int), np.zeros(len(buckets), int)
    for _ in range(draws):
        g = groups[int(rng.random() < 0.5)]
        mol = mols[g[rng.integers(len(g))]]
        spelling = m_sp[mol] if canonical[mol] and rng.random() < 0.5 else rng.integers(m_sp[mol], m_sp[mol + 1])
        b = int(bucket_of(np.array([sp_off[spelling + 1] - sp_off[spelling]]), buckets)[0])
        filled[b] += 1
        if filled[b] == buckets[b].queries:
            out[b], filled[b] = out[b] + 1, 0
    return out


def test_buckets_come_at_the_rate_the_old_stream_filled_them(pack):
    ds = Batches(pack.path, small_config(), SMALL)
    ds._prepare()
    seen = old_stream_buckets(pack, SMALL, 60_000)
    np.testing.assert_allclose(ds.bucket_p, seen / seen.sum(), atol=0.01)


def test_no_lists_generator_is_a_batch_generator():
    batch = {tuple(np.random.default_rng([s, 0, n, i]).integers(1 << 62, size=2)) for s in range(3) for n in range(8) for i in range(4)}
    lists = {tuple(np.random.default_rng([s, 1, start, w]).integers(1 << 62, size=2))
             for s in range(3) for start in range(8) for w in range(4)}
    assert not batch & lists


def test_paired_reads_name_lower_nll_a_gain_and_refuse_other_queries():
    e180 = np.r_[np.ones(50, bool), np.zeros(50, bool)]
    worse = np.linspace(1, 2, 100)
    jitter = np.random.default_rng(3).normal(0, 0.1, 100)
    r = compare(worse - 1.0 + jitter, worse, e180, lower_is_better=True)
    assert r["sel"]["mean"] < 0 and r["sel"]["verdict"] == "gain"
    assert compare(worse + 1.0 + jitter, worse, e180)["sel"]["verdict"] == "gain"
    rng = np.random.default_rng(2)
    ranks = {"own": {"rr": rng.uniform(0, 1, 4), "top1": rng.uniform(0, 1, 4)}}
    nll = np.c_[rng.uniform(2, 8, 4), rng.uniform(8, 12, 4), np.full(4, 30.0)]
    a = per_query_reads(nll, np.arange(4), e180[:4], ranks, np.arange(4), e180[:4])
    b = per_query_reads(nll, np.arange(4), e180[:4], ranks, np.arange(1, 5), e180[:4])
    with pytest.raises(ValueError, match="different queries"):
        paired(a, b)


def test_until_must_be_a_step_the_run_reads_and_keeps_at(tmp_path):
    from casmi.aligned.wtrain import run

    recipe = json.dumps({"steps": 60000, "schedule": "wsd", "decay": 3000, "eval_every": 3000, "keep_every": 3000})
    for until in (4000, 13500):
        with pytest.raises(ValueError, match="--until"):
            run(SimpleNamespace(out=tmp_path / "run", recipe=recipe, steps=0, until=until, minutes=1.0,
                                   pack=tmp_path / "no-pack", config=None))
