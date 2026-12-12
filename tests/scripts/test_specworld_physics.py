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
    torch.testing.assert_close(out.peak_hit_prob[0, 0], torch.tensor([.5, 0., 0.]))
    torch.testing.assert_close(out.missing_mass[0, 0], torch.tensor(.5))
    torch.testing.assert_close(out.atom_error[0, 0], torch.tensor([-1 / 3, .5, 0.]))
    torch.testing.assert_close(out.peak_residual[0, 0], torch.tensor([1 / 3 - .5, 1 / 3, 1 / 3]))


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
    model = flat_model()
    with torch.no_grad():
        model.variant.bias.fill_(-80.)
        model.variant.bias[12:14] = 0.  # H0, water loss 0, both carriers
    out = model(mol, spec, mass, member[:, :, :1], torch.ones_like(mass, dtype=torch.bool), chemistry=chemistry)
    light_carbon = NUCLIDES["C"][0][1]
    expected = torch.tensor([light_carbon / 2, light_carbon * cl_light, light_carbon * cl_heavy, 0.])
    torch.testing.assert_close(out.peak_hit_prob[0, 0], expected, atol=1e-6, rtol=1e-6)
    with pytest.raises(ValueError, match="adduct counts"):
        flat_model()(mol, spec, mass, member[:, :, :1], torch.ones_like(mass, dtype=torch.bool),
                     chemistry=replace(chemistry, scan_delta=delta[..., :-1]))


def test_h_transfer_water_loss_and_acquisition_only_emission():
    mass_value = 3 * MONOISOTOPIC["C"] + 6 * MONOISOTOPIC["H"] + MONOISOTOPIC["O"]
    product = mass_value - 2 * MONOISOTOPIC["H"] - MONOISOTOPIC["O"] - ELECTRON
    mol, spec, mass, member, valid = fixture((product, product + MONOISOTOPIC["H"], 137.))
    mass = torch.full_like(mass, mass_value)
    counts = torch.zeros((*mass.shape, len(ELEMENTS)), dtype=torch.int16)
    for element, count in (("C", 3), ("H", 6), ("O", 1)):
        counts[..., ELEMENT_INDEX[element]] = count
    delta = torch.zeros(1, 1, len(ELEMENTS), dtype=torch.int16)
    delta[..., ELEMENT_INDEX["H"]] = 1
    chemistry = PhysicsChemistry(
        counts, torch.zeros_like(spec.peak_mz, dtype=torch.long), torch.ones(1, 1, dtype=torch.long),
        spec.precursor_mz[:, None], delta, torch.tensor([[[20., 40., 60.]]]),
    )
    model = flat_model()
    with torch.no_grad():
        model.variant.bias.fill_(-80.)
        model.variant.bias[8] = 0.  # H−1 transfer, H2O loss, proton carrier
    out = model(mol, spec, mass, member, valid, chemistry=chemistry)
    torch.testing.assert_close(out.peak_hit_prob[..., 0], torch.full((1, 2), NUCLIDES["C"][0][1] ** 3))
    torch.testing.assert_close(out.peak_hit_prob[..., 1:], torch.zeros(1, 2, 2), atol=1e-6, rtol=0)

    model = HybridFragPhysics(CFG, width=8)
    shifted = replace(spec, h_peak=spec.h_peak.flip(1) * 10,
                      peak_mz=spec.peak_mz + 50, peak_intensity=torch.tensor([[1., 0., 0.]]))
    key = model.frag_key(mol.h_atom[:, :, :2])
    first = model.ions(mass, key, model.spectrum_context(spec, chemistry)[3], valid, chemistry)
    second = model.ions(mass, key, model.spectrum_context(shifted, chemistry)[3], valid, chemistry)
    for lhs, rhs in zip(first, second, strict=True):
        torch.testing.assert_close(lhs, rhs, atol=0, rtol=0)
    limited = replace(chemistry, scan_pmz=torch.tensor([[product - 1.]]))
    limited_mz, limited_prob, _, _ = model.ions(
        mass, key, model.spectrum_context(spec, limited)[3], valid, limited,
    )
    assert (limited_prob[limited_mz >= product] == 0).all()


def swap_candidates(mol, perm):
    return replace(mol, **{f.name: t[:, perm] for f in fields(mol) if (t := getattr(mol, f.name)) is not None})


def test_candidate_and_wrong_view_symmetry_and_gradients():
    mol, spec, mass, membership, valid = fixture()
    model = HybridFragPhysics(CFG, width=8)
    wrong_spec = replace(spec, peak_mz=spec.peak_mz[..., [1, 2, 0]] + 45., h_peak=spec.h_peak.flip(1))
    out, wrong = [model(mol, view, mass, membership, valid) for view in (spec, wrong_spec)]
    torch.testing.assert_close(wrong.ll_unexplained, torch.zeros_like(wrong.ll_unexplained), atol=1e-6, rtol=0)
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


def test_compact_wrong_views_match_masked_full_loss():
    def evidence(total, unexplained):
        total, unexplained = torch.tensor(total), torch.tensor(unexplained)
        empty = total.new_zeros((*total.shape, 1))
        return PhysicsOut(total - unexplained, unexplained, total, empty, empty, empty, total * 0)

    real = evidence([[2., 1., 0.], [1., 1., 1.], [2., 1., 3.]], [[.1, .2, 0.], [0., 0., 0.], [.3, .2, .1]])
    wrong = evidence([[4., 2., 7.], [5., 6., 7.], [4., 3., 2.]], [[.5, .1, .2], [.3, .2, .1], [.1, .2, .6]])
    candidate_valid = torch.ones_like(real.ll_total, dtype=torch.bool)
    wrong_valid = torch.tensor([[True, True, False], [False, False, False], [True, False, True]])
    target = torch.tensor([0, 0, 2])
    rows = torch.tensor([2, 0])
    compact = PhysicsOut(*(getattr(wrong, field.name)[rows] for field in fields(PhysicsOut)))
    full = physics_loss(real, wrong, candidate_valid, target, wrong_valid=wrong_valid)
    small = physics_loss(real, compact, candidate_valid, target, wrong_valid=wrong_valid[rows], wrong_rows=rows)
    torch.testing.assert_close(full, small, atol=0, rtol=0)
    assert full["l_swap"] > 0


def test_missing_query_and_padding_are_finite_and_neutral():
    mol, spec, mass, member, valid = fixture()
    mol = replace(mol, cand_valid=torch.tensor([[True, False]]))
    spec = replace(spec, peak_valid=torch.zeros_like(spec.peak_valid),
                   peak_mz=torch.full_like(spec.peak_mz, float("nan")))
    out = HybridFragPhysics(CFG, width=8)(mol, spec, mass, member, valid)
    for field in fields(out):
        assert (getattr(out, field.name) == 0).all()


@pytest.mark.parametrize(("with_chemistry", "version"), [(False, 3), (True, 3), (True, 4)])
def test_fixed_shapes_compile_once_when_peak_and_fragment_masks_change(with_chemistry, version, monkeypatch):
    # Dynamo's host trace should not initialize CUDA to snapshot its RNG.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    calls = []

    def backend(graph, _):
        calls.append(graph)
        return graph.forward

    torch._dynamo.reset()
    model = torch.compile(HybridFragPhysics(CFG, width=8, head_version=version),
                          backend=backend, fullgraph=True, dynamic=False)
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


def test_signed_peak_features_align_or_fall_back_with_raw_peaks(monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace

    import numpy as np

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    from scripts.specworld import physics_data

    width = physics_data.N_PEAK_FEATURES
    st = SimpleNamespace(
        adducts=SimpleNamespace(names=["[M+H]+"]),
        adduct_id=np.zeros(3, dtype=np.int64),
        precursor_mz=np.full(3, 100.),
        ce=np.zeros((3, 3)),
    )
    raw_mz = (np.array([10., 20.]), np.array([40., 30., 31.]), np.array([70., 80.]))
    raw_i = (np.ones(2), np.array([9., 1., 4.]), np.ones(2))
    st.peaks = lambda row: (raw_mz[row], raw_i[row])
    off = np.array([0, 2, 4, 6])
    sidecar = physics_data.PeakFeatureSidecar(off, np.full((6, width), 7., np.float32), {})
    native = physics_data.NativePeakFeatures(sidecar, off, np.array([10., 20., 30., 40., 80., 90.]))
    fallback = []

    def canonical(mz, intensity, pmz):
        fallback.append((mz, intensity, pmz))
        return np.broadcast_to(mz.astype(np.float32)[:, None], (len(mz), width))

    monkeypatch.setattr(physics_data, "peak_features", canonical)
    spectra = physics_data.Spectra(st, native)
    spec, _, _, _, features = spectra.batch(np.array([0, 1, 2, -1]), 3)
    assert len(fallback) == 2
    np.testing.assert_array_equal(fallback[0][0], [30., 31., 40.])
    np.testing.assert_array_equal(fallback[0][1], [1., 4., 9.])
    torch.testing.assert_close(spec.peak_intensity[1], torch.tensor([1., 2., 3.]) / 6)
    torch.testing.assert_close(features[..., 0], torch.tensor([
        [7., 7., 0.], [30., 31., 40.], [70., 80., 0.], [0., 0., 0.],
    ]))
    spectra.batch(np.array([1, 2]), 3)
    assert len(fallback) == 2


def test_cut_and_parent_messages_change_ion_evidence_and_preserve_candidate_symmetry():
    from types import SimpleNamespace

    mol, spec, mass, member, valid = fixture()
    member = member.clone()
    member[..., 0, :] = True
    edges = torch.full((1, 2, 2, 3, 5), -1, dtype=torch.long)
    edges[..., 1, 0, :] = torch.tensor([1, 2, 1, 0, 0])
    parents = torch.full((1, 2, 2, 4), -1, dtype=torch.long)
    parents[..., 1, 0] = 0
    geometry = SimpleNamespace(
        frag_cuts=torch.tensor([[[0, 1], [0, 1]]]),
        frag_formula=torch.tensor([[[0, 1], [0, 1]]]),
        frag_cut_edges=edges,
        frag_parent=parents,
        frag_complement=torch.full((1, 2, 2), -1, dtype=torch.long),
    )
    model = HybridFragPhysics(CFG, width=8)
    out = model(mol, spec, mass, member, valid, geometry=geometry)
    ablated = SimpleNamespace(**(vars(geometry) | {"frag_parent": torch.full_like(parents, -1)}))
    without_parent = model(mol, spec, mass, member, valid, geometry=ablated)
    assert (out.ll_2cut - without_parent.ll_2cut).abs().max() > 1e-5
    changed_edge = edges.clone()
    changed_edge[..., 1, 0, 2] = 2
    changed = SimpleNamespace(**(vars(geometry) | {"frag_cut_edges": changed_edge}))
    without_edge = model(mol, spec, mass, member, valid, geometry=changed)
    assert (out.ll_2cut - without_edge.ll_2cut).abs().max() > 1e-5

    perm = torch.tensor([1, 0])
    shuffled = SimpleNamespace(**{name: value[:, perm] for name, value in vars(geometry).items()})
    reorder = model(swap_candidates(mol, perm), spec, mass[:, perm], member[:, perm], valid[:, perm],
                    geometry=shuffled)
    for field in fields(PhysicsOut):
        torch.testing.assert_close(getattr(reorder, field.name), getattr(out, field.name)[:, perm])
    out.ll_2cut.sum().backward()
    force = model.cut_cascade.bond[0].weight.grad
    assert force is not None and force.isfinite().all() and force[1].norm() > 0


def test_v4_full_ion_support_affine_head_and_exact_readout():
    hydrogen = MONOISOTOPIC["H"]
    neutral = 5 * MONOISOTOPIC["C"] + 4 * hydrogen
    low = neutral - 2 * hydrogen - ELECTRON
    high = neutral + 4 * hydrogen - ELECTRON
    mol, spec, mass, member, valid = fixture((low, high, high + 13.))
    mass = torch.full_like(mass, neutral)
    counts = torch.zeros((*mass.shape, len(ELEMENTS)), dtype=torch.int16)
    counts[..., ELEMENT_INDEX["C"]] = 5
    counts[..., ELEMENT_INDEX["H"]] = 4
    delta = torch.zeros(1, 1, len(ELEMENTS), dtype=torch.int16)
    delta[..., ELEMENT_INDEX["H"]] = 1
    chemistry = PhysicsChemistry(
        counts, torch.zeros_like(spec.peak_mz, dtype=torch.long), torch.ones(1, 1, dtype=torch.long),
        spec.precursor_mz[:, None], delta,
    )
    model = HybridFragPhysics(CFG, width=8, head_version=4)
    assert model.variant.out_features == 42
    assert model.peak_noise.peak_in.out_features == 128 and len(model.peak_noise.mlps) == 2
    out = model(mol, spec, mass, member, valid, chemistry=chemistry)
    out.ll_total.sum().backward()
    affine_gradient = model.modulate.bias.grad
    assert affine_gradient.isfinite().all()
    assert (affine_gradient.unflatten(0, (2, model.width)).norm(dim=-1) > 0).all()

    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
        chosen = (model.h_shift.abs() == 3) & (model.water_loss == 0) & (model.carrier_ix == 0)
        model.variant.bias.fill_(-80.)
        model.variant.bias[chosen] = 0.
    exact = model(mol, spec, mass, member, valid, chemistry=chemistry)
    abundance = NUCLIDES["C"][0][1] ** 5
    torch.testing.assert_close(exact.peak_hit_prob[..., :2], torch.full((1, 2, 2), abundance / 2))
    torch.testing.assert_close(exact.peak_hit_prob[..., -1], torch.zeros(1, 2), atol=1e-7, rtol=0)
    torch.testing.assert_close(exact.ll_total, exact.ll_2cut, atol=0, rtol=0)
    assert exact.atom_error.abs().max() > 0 and exact.peak_residual.abs().max() > 0
