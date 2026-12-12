"""Fixed-u score caching preserves complete PoE fits and invalidates stale contexts."""

import numpy as np
import polars as pl

from casmi.studies import poe


class UncachedCombiner(poe.Combiner):
    """The original Hessian-vector calculation, retained as a numerical oracle."""

    def hessp(self, u, v, lists, weights):
        a, c = self.a, self.c
        theta, dv = self.theta(u), self.theta(v)
        s = poe.score_rows(theta, a.idx, a.frac, a.flags, lists.rows, a.flag_off)
        z = poe.score_rows(dv, a.idx, a.frac, a.flags, lists.rows, a.flag_off)
        sc, zc = s.copy(), z.copy()
        sc[lists.true_flat] = poe.score_rows(theta, c.idx, c.frac, c.flags, lists.true_rows, c.flag_off)
        zc[lists.true_flat] = poe.score_rows(dv, c.idx, c.frac, c.flags, lists.true_rows, c.flag_off)
        ca, cc = np.empty_like(s), np.empty_like(s)
        poe.list_hvp(s, z, lists.start, lists.flat_true, (1 - poe.NON_NP_SHARE) * weights, ca)
        poe.list_hvp(sc, zc, lists.start, lists.flat_true, poe.NON_NP_SHARE * weights, cc)
        h = poe.grad_rows(ca + np.where(lists.flat_true, 0.0, cc), a.idx, a.frac, a.flags,
                          lists.rows, a.flag_off, a.n_params)
        h += poe.grad_rows(cc[lists.true_flat], c.idx, c.frac, c.flags,
                           lists.true_rows, c.flag_off, c.n_params)
        f, kc = self.F, poe.KNOTS - 1
        curv = np.zeros_like(v)
        curv[:f * kc].reshape(f, kc)[:, 1:] = v[:f * kc].reshape(f, kc)[:, 1:]
        return self.to_u(h) / weights.sum() + 2 * self.smooth * curv + 2 * self.ridge * v


def fixture():
    rng = np.random.default_rng(9)
    qid = np.repeat(np.arange(10), 6)
    truth = np.arange(len(qid)) % 6 == 2
    truth[qid == 9] = False
    values = {f"x{j}": rng.normal(size=len(qid)) + (1.1 - j * .2) * truth for j in range(3)}
    values["x0"][0], values["x0"][1] = -100., 100.
    values["x1"][5] = np.nan
    data = pl.DataFrame({"qid": qid, "is_true": truth, **values,
                         "np_flag": rng.random(len(qid)) > .5, "flag": rng.random(len(qid)) > .7})
    data = data.with_columns(pl.when(pl.int_range(0, pl.len()) == 13).then(None)
                             .otherwise(pl.col("x2")).alias("x2"))
    cleared = data.with_columns(
        pl.when(pl.col("is_true")).then(False).otherwise(pl.col("np_flag")).alias("np_flag"),
        pl.when(pl.col("is_true")).then(pl.col("x1") + .17).otherwise(pl.col("x1")).alias("x1"),
    )
    return data, cleared, qid, truth


def designs(data, cleared, train):
    cont, flags = ["x0", "x1", "x2"], ["np_flag", "flag"]
    stats = {}
    for name in cont:
        x = data[name].filter(train).fill_nan(None).drop_nulls().to_numpy()
        stats[name] = float(x.mean()), float(x.std()) or 1.
    return poe.Design(data, cont, flags, stats), poe.Design(cleared, cont, flags, stats)


def test_complete_five_fold_fit_and_oof_are_exact(monkeypatch):
    data, cleared, qid, truth = fixture()
    qids, folds = np.arange(10), np.arange(10) % 5
    weights = np.arange(1., 11.)
    weights[1] = 0.
    calls = {"reference": 0, "candidate": 0}
    active = "reference"
    original = poe.score_rows

    def counted(*args):
        calls[active] += 1
        return original(*args)

    monkeypatch.setattr(poe, "score_rows", counted)
    oof = {label: np.zeros(len(qids)) for label in calls}
    for fold in range(5):
        train_q = qids[(folds != fold) & (weights > 0)]
        a, c = designs(data, cleared, np.isin(qid, train_q))
        lists = poe.Lists(qid, truth, train_q)
        held = poe.Lists(qid, truth, qids[folds == fold])
        result = {}
        for active, cls in [("reference", UncachedCombiner), ("candidate", poe.Combiner)]:
            comb = cls(a, c, .03, 1e-5, 3)
            u, info = comb.fit(lists, weights[lists.qids])
            rr = comb.rr(u, held)
            result[active] = u, info, rr, comb.theta(u)
            oof[active][held.qids] = rr
        reference, candidate = result["reference"], result["candidate"]
        for item in (0, 2, 3):
            np.testing.assert_array_equal(reference[item], candidate[item])
        assert reference[1] == candidate[1]
        assert reference[1]["converged"], reference[1]
    np.testing.assert_array_equal(oof["reference"], oof["candidate"])
    assert calls["candidate"] < calls["reference"], calls


def test_same_u_array_mutation_and_list_switch_invalidate_cache(monkeypatch):
    data, cleared, qid, truth = fixture()
    rng = np.random.default_rng(4)
    a, c = designs(data, cleared, np.ones(len(qid), bool))
    reference, candidate = UncachedCombiner(a, c, .03, 1e-5, 3), poe.Combiner(a, c, .03, 1e-5, 3)
    contexts = [poe.Lists(qid, truth, np.array(q)) for q in ([2, 3], [6, 9], [2, 3])]
    weights = np.array([1., .3])
    u, v = rng.normal(size=candidate.n_coef), rng.normal(size=candidate.n_coef)
    original = poe.score_rows
    calls = []

    def counted(*args):
        calls.append(len(args[4]))
        return original(*args)

    monkeypatch.setattr(poe, "score_rows", counted)

    def check(lists, expected_full_calls):
        expected = reference.hessp(u, v, lists, weights)
        before = len(calls)
        got = candidate.hessp(u, v, lists, weights)
        np.testing.assert_array_equal(got, expected)
        assert calls[before:].count(len(lists.rows)) == expected_full_calls

    check(contexts[0], 2)
    v[:] = rng.normal(size=len(v))
    check(contexts[0], 1)
    u[:] += np.linspace(-.2, .3, len(u))
    check(contexts[0], 2)
    check(contexts[1], 2)
    check(contexts[2], 2)
    check(contexts[2], 1)
