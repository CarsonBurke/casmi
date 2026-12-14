from __future__ import annotations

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
