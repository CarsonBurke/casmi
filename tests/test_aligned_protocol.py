"""The writer's experimental protocol on small fixtures (CPU): the batch stream's determinism, the schedules, the
warm-up's rewind, branching from a trunk and the paired read."""

import itertools
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_aligned_writer import SMALL, VOCAB, small_config, write_pack

from casmi.aligned.paired import POWER, bootstrap_se, compare, paired
from casmi.aligned.wdata import Batches, Shape, bucket_of, query_buckets, spelling_draws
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
    loader = torch.utils.data.DataLoader(ds, batch_size=None, num_workers=workers,  # as the trainer: polars hangs in a fork
                                         multiprocessing_context="forkserver" if workers else None)
    return [(b, bytes(buf.numpy())) for b, buf in itertools.islice(loader, n)]


def test_the_stream_is_the_same_under_any_worker_count_and_resumes_exactly(pack):
    whole = stream(pack, 0, 9, seed=3)
    assert stream(pack, 2, 9, seed=3) == whole
    assert stream(pack, 3, 6, seed=3, start=3) == whole[3:]  # a run resumed at batch 3 goes on as it would have
    ds = Batches(pack.path, small_config(), SMALL, seed=3)
    assert [(b, bytes(buf.numpy())) for b, buf in map(ds.batch, range(9))] == whole
    assert stream(pack, 0, 9, seed=4) != whole
    assert {b for b, _ in stream(pack, 0, 40, seed=3)} == {0, 1}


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
    opts = [Muon([model[0].weight], lr=0.02, normuon=True), torch.optim.AdamW([model[0].bias, *model[1].parameters()], lr=0.01)]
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
