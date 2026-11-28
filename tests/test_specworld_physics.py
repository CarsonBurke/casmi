"""Tests for exact support and the shared physics interface."""

from dataclasses import fields, replace

import pytest
import torch

from casmi.chem import ELECTRON, ELEMENT_INDEX, ELEMENTS, MONOISOTOPIC
from casmi.forward.isotopes import NUCLIDES
from casmi.specworld import MolState, PhysicsOut, SpecAnalogState, SpecWorldConfig
from casmi.specworld.physics import HybridFragPhysics, PhysicsChemistry, nearest_centroids, physics_loss

CFG = SpecWorldConfig(d_model=16, n_heads=2, d_slot=4)


def fixture(mz=(60., 100., 137.)):
    a, k = 3, 2
    p = len(mz)
    g = torch.Generator().manual_seed(20)
    h = torch.randn((1, k, a, CFG.d_model), generator=g)
    mol = MolState(
        h, h.mean(dim=2), torch.zeros(1, k, CFG.k_slots, CFG.d_slot),
        torch.ones(1, k, a, dtype=torch.bool), torch.ones(1, k, dtype=torch.bool),
        torch.zeros(1, k, dtype=torch.long), torch.zeros(1, k, a, CFG.wl_radii, dtype=torch.long),
    )
    hp = torch.randn((1, p, CFG.d_model), generator=g)
    spec = SpecAnalogState(
        hp, hp.mean(dim=1), torch.zeros(1, p, CFG.d_slot), torch.zeros(1, p, 4),
        torch.ones(1, p, dtype=torch.bool), torch.tensor([mz], dtype=torch.float64),
        torch.full((1, p), 1 / p), torch.tensor([200.]),
    )
    mass = torch.tensor([[[60., 88.], [100., 129.]]], dtype=torch.float64)
    member = torch.tensor([[[[1, 0, 0], [0, 1, 0]], [[0, 1, 0], [0, 0, 1]]]], dtype=torch.bool)
    return mol, spec, mass, member, torch.ones_like(mass, dtype=torch.bool)


def flat_model():
    model = HybridFragPhysics(CFG, width=8)
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
    return model


def test_contracts_validated():
    mol, spec, mass, membership, valid = fixture()
    model = HybridFragPhysics(CFG, width=8)
    output = model(mol, spec, mass, membership, valid)
    assert isinstance(output, PhysicsOut)
    output.validate(1, 2, 3, 3)
    with pytest.raises(ValueError, match="Boolean"):
        model(mol, spec, mass, membership.float(), valid)
    with pytest.raises(ValueError, match="geometry"):
        model(mol, spec, mass, membership[..., :2], valid)
    wrong = replace(spec, peak_intensity=torch.zeros_like(spec.peak_intensity[..., :-1]))
    with pytest.raises(ValueError, match="peak array"):
        model(mol, wrong, mass, membership, valid)


def test_atom_error_tracks_missing_and_matched_fragments():
    mol, spec, mass, membership, valid = fixture()
    out = flat_model()(mol, spec, mass, membership, valid)
    torch.testing.assert_close(out.peak_hit_prob[0, 0], torch.tensor([1 / 3, 0., 0.]))
    torch.testing.assert_close(out.missing_mass[0, 0], torch.tensor(1 / 3))
    torch.testing.assert_close(out.atom_error[0, 0], torch.tensor([-1 / 3, 1 / 3, 0.]))
    torch.testing.assert_close(out.peak_residual[0, 0], torch.tensor([0., 1 / 3, 1 / 3]))


def test_exact_retained_adduct_mass_isotopes_and_scan_locality():
    sodium = 12. + MONOISOTOPIC["Na"] - ELECTRON
    chloride = 12. + MONOISOTOPIC["Cl"] + ELECTRON
    (_, cl_light), (cl_heavy_mass, cl_heavy) = NUCLIDES["Cl"]
    isotope = 12. + cl_heavy_mass + ELECTRON
    mol, spec, mass, member, _ = fixture((sodium, chloride, isotope, sodium))
    mass = torch.full_like(mass[..., :1], 12.)
    counts = torch.zeros(1, 2, 1, len(ELEMENTS), dtype=torch.int16)
    counts[..., ELEMENT_INDEX["C"]] = 1
    delta = torch.zeros(1, 2, len(ELEMENTS), dtype=torch.int16)
    delta[0, 0, ELEMENT_INDEX["Na"]] = delta[0, 1, ELEMENT_INDEX["Cl"]] = 1
    chemistry = PhysicsChemistry(
        counts, torch.tensor([[0, 1, 1, 1]]), torch.tensor([[1, -1]]),
        torch.tensor([[200., 200.]]), delta,
    )
    out = flat_model()(mol, spec, mass, member[:, :, :1], torch.ones_like(mass, dtype=torch.bool),
                       chemistry=chemistry)
    light_carbon = NUCLIDES["C"][0][1]
    expected = torch.tensor([light_carbon / 3, light_carbon * cl_light / 2, light_carbon * cl_heavy / 2, 0.])
    torch.testing.assert_close(out.peak_hit_prob[0, 0], expected, atol=1e-6, rtol=1e-6)
    with pytest.raises(ValueError, match="adduct counts"):
        flat_model()(mol, spec, mass, member[:, :, :1], torch.ones_like(mass, dtype=torch.bool),
                     chemistry=replace(chemistry, scan_delta=delta[..., :-1]))


def swap_candidates(mol, perm):
    return replace(mol, **{f.name: t[:, perm] for f in fields(mol) if (t := getattr(mol, f.name)) is not None})


def test_candidate_and_wrong_view_symmetry_and_gradients():
    mol, spec, mass, membership, valid = fixture()
    model = HybridFragPhysics(CFG, width=8)
    wrong_spec = replace(spec, peak_mz=spec.peak_mz[..., [1, 2, 0]] + 45., h_peak=spec.h_peak.flip(1))
    out, wrong = [model(mol, view, mass, membership, valid) for view in (spec, wrong_spec)]
    perm = torch.tensor([1, 0])
    alt = swap_candidates(mol, perm)
    reordered = [model(alt, view, mass[:, perm], membership[:, perm], valid[:, perm]) for view in (spec, wrong_spec)]
    for original, shuffled in zip((out, wrong), reordered, strict=True):
        for field in fields(PhysicsOut):
            torch.testing.assert_close(getattr(original, field.name)[:, perm], getattr(shuffled, field.name))
    metrics = physics_loss(out, wrong, mol.cand_valid, torch.tensor([0]))
    rev = physics_loss(*reordered, alt.cand_valid, torch.tensor([1]))
    for key in metrics:
        torch.testing.assert_close(metrics[key], rev[key])
    metrics["loss"].backward()
    for layer in (model.frag_key, model.peak_query, model.atom_key):
        assert layer.weight.grad.isfinite().all() and layer.weight.grad.norm() > 0


def test_missing_query_and_padding_are_finite_and_neutral():
    mol, spec, mass, member, valid = fixture()
    mol = replace(mol, cand_valid=torch.tensor([[True, False]]))
    spec = replace(spec, peak_valid=torch.zeros_like(spec.peak_valid),
                   peak_mz=torch.full_like(spec.peak_mz, float("nan")))
    out = HybridFragPhysics(CFG, width=8)(mol, spec, mass, member, valid)
    for field in fields(out):
        assert (getattr(out, field.name) == 0).all()


@pytest.mark.parametrize("with_chemistry", [False, True])
def test_fixed_shapes_compile_once_when_peak_and_fragment_masks_change(with_chemistry, monkeypatch):
    # Dynamo's host trace should not initialize CUDA to snapshot its RNG.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    calls = []

    def backend(graph, _):
        calls.append(graph)
        return graph.forward

    torch._dynamo.reset()
    model = torch.compile(HybridFragPhysics(CFG, width=8), backend=backend, fullgraph=True, dynamic=False)
    mol, spec, mass, member, valid = fixture()
    chemistry = None
    if with_chemistry:
        counts = torch.zeros((*mass.shape, len(ELEMENTS)), dtype=torch.int16)
        counts[..., ELEMENT_INDEX["C"]] = torch.tensor([[[5, 7], [8, 10]]])
        mass = counts[..., ELEMENT_INDEX["C"]].double() * 12.
        delta = torch.zeros(1, 1, len(ELEMENTS), dtype=torch.int16)
        delta[..., ELEMENT_INDEX["Na"]] = 1
        chemistry = PhysicsChemistry(
            counts, torch.zeros_like(spec.peak_mz, dtype=torch.long), torch.ones(1, 1, dtype=torch.long),
            spec.precursor_mz[:, None], delta,
        )
    valid = valid.clone()
    for i in range(3):
        valid[0, 0, 0] = i > 0
        shifted = replace(spec, peak_mz=spec.peak_mz + i * .002)
        assert model(mol, shifted, mass, member, valid, chemistry=chemistry).ll_total.isfinite().all()
    assert len(calls) == 1


def test_chooses_nearest_eligible_centroid_when_ppm_windows_differ():
    masses = torch.tensor([[999.9700005, 1000.0300001]], dtype=torch.float64)
    ions = torch.full((1, 1, 1, 1, 1, 1), 1000., dtype=torch.float64)
    index, hit = nearest_centroids(masses, torch.zeros_like(masses, dtype=torch.long),
                                  torch.ones_like(masses, dtype=torch.bool), ions)
    assert hit.item() and index.item() == 1
