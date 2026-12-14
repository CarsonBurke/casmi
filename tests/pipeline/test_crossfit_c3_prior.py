from __future__ import annotations

import numpy as np

from casmi.pipeline.crossfit import c3_prior


def test_chemical_prior_prefers_np_glycoside_over_peroxide_and_benzene() -> None:
    baicalein_pent = "O=c1cc(-c2ccccc2)oc2cc(OC3OCC(O)C(O)C3O)c(O)c(O)c12"
    peroxide = "O=c1cc(-c2ccccc2)oc2cc(OO)c(O)c(O)c12"
    synth = "Clc1ccc(C#N)cc1"
    prior, nps, hygs = c3_prior.score_chemical_prior([baicalein_pent, peroxide, synth], query_np_est=1.5)
    assert nps[0] > 1.0
    assert hygs[1] <= -3.5
    assert prior[0] > prior[1]
    assert prior[0] > prior[2]


def test_chemical_prior_does_not_penalize_synthetic_query() -> None:
    synth = "Cc1ccc(NC(=O)c2ccccc2Cl)cc1"
    flavone = "O=c1cc(-c2ccccc2)oc2cc(OC3OCC(O)C(O)C3O)c(O)c(O)c12"
    prior, _, _ = c3_prior.score_chemical_prior([synth, flavone], query_np_est=-1.0)
    assert prior[0] > prior[1]


def test_score_chemical_priors_batch_dedup_cache_and_parallel_parity() -> None:
    smis = [
        "O=c1cc(-c2ccccc2)oc2cc(OC3OCC(O)C(O)C3O)c(O)c(O)c12",
        "O=c1cc(-c2ccccc2)oc2cc(OO)c(O)c(O)c12",
        "Clc1ccc(C#N)cc1",
        "Cc1ccc(NC(=O)c2ccccc2Cl)cc1",
        "CCO",
        "CC(=O)Oc1ccccc1C(=O)O",
        "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
        "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
        "c1ccccc1",
        "CC1=CC(=O)C=CC1=O",
        "CC(C)CCCC(C)C1CCC2C1(CCC3C2CC=C4C3(CCC(C4)O)C)C",
        "OC1C(O)C(O)C(CO)OC1O",
        "C12CCC(=C1)CC2",
        "C1CC2C3C1C23",
        "CCCCCCCC(=O)O",
        "c1ccc2c(c1)ccc3ccccc23",
        "",
        "not_a_valid_smiles",
        "CCO",
        "Clc1ccc(C#N)cc1",
    ]
    c3_prior.clear_prior_cache()
    seq_map = c3_prior.score_chemical_priors_batch(smis, workers=0)
    ref_prior, ref_np, ref_hyg = c3_prior.score_chemical_prior(smis, query_np_est=0.7)

    c3_prior.clear_prior_cache()
    par_map = c3_prior.score_chemical_priors_batch(smis, workers=2)
    assert par_map == seq_map
    par_prior, par_np, par_hyg = c3_prior.score_chemical_prior(smis, query_np_est=0.7)
    np.testing.assert_array_equal(par_prior, ref_prior)
    np.testing.assert_array_equal(par_np, ref_np)
    np.testing.assert_array_equal(par_hyg, ref_hyg)

    class _SpyPool:
        def __init__(self) -> None:
            self.calls: list[list[str]] = []

        def map(self, fn, iterable):
            out = []
            for ch in iterable:
                self.calls.append(list(ch))
                out.append(fn(ch))
            return out

    spy = _SpyPool()
    cached_map = c3_prior.score_chemical_priors_batch(smis, pool=spy)
    assert cached_map == seq_map
    assert spy.calls == []

    c3_prior.clear_prior_cache()
    with c3_prior.make_prior_pool(2) as pool:
        pool_map = c3_prior.score_chemical_priors_batch(smis, pool=pool)
        pool_prior, pool_np, pool_hyg = c3_prior.score_chemical_prior(smis, query_np_est=0.7, pool=pool)
    assert pool_map == seq_map
    np.testing.assert_array_equal(pool_prior, ref_prior)
    np.testing.assert_array_equal(pool_np, ref_np)
    np.testing.assert_array_equal(pool_hyg, ref_hyg)
    c3_prior.shutdown_prior_pool()


def test_chemical_prior_preserves_cyclic_endoperoxide_and_disulfide() -> None:
    artemisinin = "CC1CCC2C(C)C(=O)OC3OC4(C)CCC1C23OO4"
    lipoic_disulfide = "O=C(O)CCCCC1CCSS1"
    acyclic_peroxide = "O=c1cc(-c2ccccc2)oc2cc(OO)c(O)c(O)c12"
    _, _, hygs = c3_prior.score_chemical_prior([artemisinin, lipoic_disulfide, acyclic_peroxide], query_np_est=1.0)
    assert hygs[0] == 0.0
    assert hygs[1] == 0.0
    assert hygs[2] <= -3.5
