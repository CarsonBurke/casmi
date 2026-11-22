"""Independent matching oracle and invariants of packed alternative evidence."""

import numpy as np
import pytest
import torch

from casmi.inverse.fragments import (
    M_H,
    MAX_DH,
    alternatives,
    fragment_code,
    fragment_windows,
    match_fragment_windows,
    match_fragments,
)
from casmi.inverse.model import CrossHead, InverseConfig


def fixture():
    frags = (np.array([0, 4]), np.array([50., 50., 70., 100.]),
             np.array([1, 1, 2, 0], np.uint8), np.array([[3, 0], [12, 0], [16, 0], [31, 0]], np.uint64))
    mz = np.array([[50., 70., 51. + M_H - 1., 999.]])
    return frags, np.array([0]), np.array([0]), mz, np.array([4]), np.array([[0., np.nan]])


def oracle(frags, mz, delta):
    got = []
    for mass in mz:
        tol = max(20e-6 * mass, .002)
        matches = []
        for f in range(len(frags[1])):
            for ion, shift in enumerate(delta):
                if not np.isfinite(shift):
                    continue
                for dh in range(-MAX_DH, MAX_DH + 1):
                    error = mass - shift - dh * M_H - frags[1][f]
                    if abs(error) <= tol:
                        matches.append((int(frags[2][f]) + abs(dh),
                                        int(fragment_code(frags[2][f], dh, ion)),
                                        tuple(map(int, frags[3][f])), error / tol))
        best = min((m[0] for m in matches), default=255)
        got.append([m[1:] for m in matches if m[0] == best])
    return got


def test_matches_independent_oracle_and_legacy_union():
    args = fixture()
    out = alternatives(*args, capacity=32)
    expected = oracle(args[0], args[3][0], args[5][0])
    legacy_code = np.zeros((1, 4), np.uint8)
    legacy_mask = np.zeros((1, 4, 2), np.uint64)
    legacy_stat = np.zeros((1, 4, 3), np.float32)
    match_fragments(*args[0], *args[1:], legacy_code, legacy_mask, legacy_stat)
    for q, want in enumerate(expected):
        selected = out["query"][0] == q
        got = list(zip(out["code"][0, selected].tolist(),
                       map(tuple, out["mask"][0, selected].tolist()),
                       out["error"][0, selected].tolist(), strict=True))
        assert len(got) == len(want) == out["count"][0, q]
        assert {(c, m) for c, m, _ in got} == {(c, m) for c, m, _ in want}
        for c, m, err in got:
            target = next(e for wc, wm, e in want if wc == c and wm == m)
            assert err == pytest.approx(target)
        union = np.bitwise_or.reduce(out["mask"][0, selected], axis=0, initial=0)
        assert np.array_equal(union, legacy_mask[0, q])
    assert np.all(out["query"][out["code"] == 0] == -1)


def test_prepared_windows_preserve_legacy_match_bytes():
    frags, _, _, mz, _, _ = fixture()
    mz = np.vstack([mz, mz + .002])
    lengths = np.array([4, 3])
    deltas = np.array([[0., np.nan], [0., .25]])
    pair_mol = np.array([0, 0, 0])
    pair_spec = np.array([1, 0, 1])
    original = (np.zeros((3, 4), np.uint8), np.zeros((3, 4, 2), np.uint64),
                np.zeros((3, 4, 3), np.float32))
    prepared = tuple(np.zeros_like(a) for a in original)
    match_fragments(*frags, pair_mol, pair_spec, mz, lengths, deltas, *original)
    windows = fragment_windows(mz, lengths, deltas)
    match_fragment_windows(*frags, pair_mol, pair_spec, lengths, *windows, *prepared)
    for before, after in zip(original, prepared, strict=True):
        np.testing.assert_array_equal(before.view(np.uint8), after.view(np.uint8))


def test_capacity_is_round_robin_and_counts_are_uncapped():
    out = alternatives(*fixture(), capacity=3)
    assert out["query"][0].tolist() == [0, 1, 2]
    assert out["count"][0].tolist() == [2, 1, 2, 0]
    assert np.count_nonzero(out["code"]) == 3


def test_missing_fragment_graph_and_unknown_ion_are_empty():
    args = list(fixture())
    args[5][:] = np.nan
    out = alternatives(*args, capacity=8)
    assert not out["count"].any() and (out["query"] == -1).all()
    args[0] = (np.array([0, 0]), np.zeros(0), np.zeros(0, np.uint8), np.zeros((0, 2), np.uint64))
    out = alternatives(*args, capacity=8)
    assert not out["code"].any() and (out["query"] == -1).all()


def test_collation_packs_each_molecule_slot_and_padding():
    from test_inverse import SMILES, ToySpectra, plant_fragment_ions, slot_formulas

    from casmi.inverse.atom_masks import unpack_atom_masks
    from casmi.inverse.data import InverseShape, MolBatch, collate_fingerprints
    from casmi.inverse.fingerprint import fingerprint
    from casmi.molgraph import GraphStore, encode
    from casmi.spectra import MAX_CE_VALUES

    rng = np.random.default_rng(2)
    spectra = ToySpectra(1, rng)
    plant_fragment_ions(spectra, 0, SMILES[4], 5, rng)
    records = [encode(s) for s in SMILES]
    graphs = GraphStore(np.concatenate(records), np.r_[0, np.cumsum([len(p) for p in records])])
    rows, slots = np.array([4, 0]), np.array([0, 1])
    shape = InverseShape(spectra=1, rows=1, row_len=40, peaks=32, mols=4, entries=1024,
                         ce_values=MAX_CE_VALUES, graph_rows=2, graph_row_len=24,
                         cross_peaks=8, fragment_cuts=2, fragment_alternatives=32)
    mols = MolBatch(collate_fingerprints([fingerprint(SMILES[r]) for r in rows]), slots, None, graphs, rows)
    buf, _ = shape.collate(spectra, [0], mols, formulas=slot_formulas(rows, slots, 1, 3))
    v = shape.views(buf.numpy())
    assert v["x_alt_count"][0, 0].sum() > 0
    assert np.all(v["x_alt_query"][0, 2] == -1)
    assert not v["x_alt_count"][0, 2].any()
    memberships = unpack_atom_masks(torch.from_numpy(v["x_alt_mask"])).numpy()
    for slot in slots:
        for q in range(9):
            owners = v["x_alt_query"][0, slot] == q
            assert owners.sum() <= v["x_alt_count"][0, slot, q]
            if v["x_alt_count"][0, slot].sum() <= 32:
                union = np.any(memberships[0, slot, owners], axis=0)
                assert np.array_equal(union, v["x_fatoms"][0, slot, q])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for model execution")
def test_alternative_head_permutations_masks_gradients_and_compile():
    device = "cuda"
    torch.manual_seed(31)
    cfg = InverseConfig(d_model=32, graph_d=32, graph_heads=4, cross_heads=4, cross_layers=1,
                        cross_peaks=3, mol_tower="graph", fragment_cuts=2, fragment_alternatives=8,
                        dropout=0., zero_init=False)
    head = CrossHead(cfg).to(device).eval()
    x = torch.randn(2, 4, 32, device=device)
    kv = torch.randn(2, 6, 32, device=device, requires_grad=True)
    valid = torch.ones(2, 6, dtype=torch.bool, device=device)
    x_valid = torch.ones(2, 4, dtype=torch.bool, device=device)
    alt = {"query": torch.tensor([[0, 1, 1, 2, -1, -1, -1, -1]] * 2, device=device),
           "code": torch.tensor([[1, 2, 3, 4, 0, 0, 0, 0]] * 2, device=device),
           "error": torch.randn(2, 8, device=device),
           "mask": torch.zeros(2, 8, 1, dtype=torch.uint8, device=device)}
    atoms = torch.zeros(2, 8, 5, dtype=torch.bool, device=device)
    atoms[:, :4, :2] = True
    atoms[:, 0] = True  # whole molecule: complement must be exactly empty in BF16 too
    atoms[:, 2, :2] = False
    atoms[:, 2, 2:4] = True

    def packed(members):
        padded = torch.nn.functional.pad(members, (0, (-members.shape[-1]) % 8)).to(torch.uint8)
        shifts = torch.arange(8, device=device, dtype=torch.uint8)
        return (padded.unflatten(-1, (-1, 8)) << shifts).sum(-1, dtype=torch.uint8)

    alt["mask"] = packed(atoms)
    union = torch.zeros(2, 4, 5, dtype=torch.bool, device=device)

    def call(states, evidence):
        with torch.autocast(device, dtype=torch.bfloat16):
            return head(x, x_valid, states, valid, union, evidence)

    pooled = []
    hook = head.frag_ln.register_forward_pre_hook(lambda _, args: pooled.append(args[0].detach()))
    expected = call(kv, alt)
    hook.remove()
    assert pooled[0][:, 1, 0].count_nonzero() == 0
    order = torch.tensor([3, 2, 0, 7, 4, 1, 5, 6], device=device)
    assert torch.allclose(expected, call(kv, {k: v[:, order] for k, v in alt.items()}), atol=.002, rtol=.002)
    atom_order = torch.tensor([3, 0, 4, 1, 2], device=device)
    permuted = alt | {"mask": packed(atoms[:, :, atom_order])}
    kv_order = torch.cat([torch.zeros(1, device=device, dtype=torch.long), atom_order + 1])
    assert torch.allclose(expected, call(kv[:, kv_order], permuted), atol=.002, rtol=.002)
    dirty = {k: v.clone() for k, v in alt.items()}
    dirty["mask"][:, 4:] = 255
    dirty["code"][:, 4:] = 7
    dirty["error"][:, 4:] = 1e3
    assert torch.equal(expected, call(kv, dirty))
    logit, state = head(x, x_valid, kv, valid, union, alt, return_state=True)
    assert torch.equal(logit, head.score(state).squeeze(-1))
    expected.sum().backward()
    for name in ("frag_states.weight", "alt_error.weight", "alt_attention.q.weight"):
        gradient = dict(head.named_parameters())[name].grad
        assert gradient is not None and torch.isfinite(gradient).all() and gradient.abs().sum() > 0
    # The deployed recipe zeroes both fragment projection and attention output.
    # Verify that its error embedding gives this branch a route to learn, rather
    # than relying only on a nonzero-initialized test head.
    from dataclasses import replace
    fresh = CrossHead(replace(cfg, zero_init=True)).to(device)
    optimizer = torch.optim.SGD(fresh.parameters(), lr=.02)
    learned = set()
    for _ in range(4):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device, dtype=torch.bfloat16):
            logits = fresh(x, x_valid, kv.detach(), valid, union, alt)
        (logits - torch.tensor([1., -1.], device=device)).square().mean().backward()
        for name in ("frag_states.weight", "alt_error.weight", "alt_attention.out.weight"):
            gradient = dict(fresh.named_parameters())[name].grad
            assert gradient is not None and torch.isfinite(gradient).all()
            if gradient.abs().sum() > 0:
                learned.add(name)
        optimizer.step()
    assert learned == {"frag_states.weight", "alt_error.weight", "alt_attention.out.weight"}
    compiled = torch.compile(call, dynamic=False)
    assert torch.allclose(expected, compiled(kv, alt), atol=.004, rtol=.004)
    with torch.no_grad():
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                compiled(kv, alt)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = compiled(kv, alt)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.allclose(expected, captured, atol=.004, rtol=.004)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for model execution")
@pytest.mark.parametrize("capture", [False, True])
def test_alternative_scoring_matches_training_and_state_sink(monkeypatch, capture):
    import polars as pl
    from test_inverse import JOINT, SMILES, TOY, ToySpectra, plant_fragment_ions

    import casmi.inverse.score as scoring
    from casmi.inverse.annotate import formula_counts
    from casmi.inverse.data import FingerprintStore, InverseShape, MolBatch, fp_cache
    from casmi.inverse.model import InverseModel
    from casmi.molgraph import GraphStore, graph_cache
    from casmi.spectra import MAX_CE_VALUES

    torch.manual_seed(11)
    cfg = InverseConfig(**TOY, **JOINT, dropout=0., zero_init=False, fragment_cuts=2, fragment_alternatives=32)
    model = InverseModel(cfg).cuda().eval()
    spectra = ToySpectra(2, np.random.default_rng(11))
    plant_fragment_ions(spectra, 0, SMILES[4], 4, np.random.default_rng(13))
    plant_fragment_ions(spectra, 1, SMILES[1], 4, np.random.default_rng(15))
    cands = pl.DataFrame({"qid": [0, 0], "ik14": ["A", "B"], "smiles": [SMILES[4], SMILES[1]],
                          "formula": ["C7H6O2", "C6H6O"]})
    queries = pl.DataFrame({"qid": [0], "spectra": [[0, 1]]})
    monkeypatch.setattr(scoring, "PAIR_CHUNK", 4)
    monkeypatch.setattr(scoring, "MOL_CHUNK", 4)
    monkeypatch.setattr(scoring, "MOL_ENTRIES", 1024)
    monkeypatch.setattr(scoring, "GRAPH_ROWS", 2)
    monkeypatch.setattr(scoring, "BLOCK_CANDS", 2)
    pairs = {}

    def sink(dest, ids, scores, states):
        reconstructed = model.cross.score(states).squeeze(-1)
        torch.testing.assert_close(scores["xe"], reconstructed, atol=.004, rtol=.004)
        for index, sid, value in zip(dest.tolist(), ids.tolist(), scores["joint"].tolist(), strict=True):
            pairs[index, sid] = value

    got = scoring.score_joint(model, {"max_peaks": 32}, cands, queries, spectra, "cuda", 0,
                              pair_sink=sink, capture=capture)
    fc, gc = fp_cache(), graph_cache()
    fp_rows, graph_rows = fc.rows(cands["smiles"]), gc.rows(cands["smiles"])
    fps, graphs = FingerprintStore.cached(fc), GraphStore.cached(gc)
    shape = InverseShape(spectra=1, rows=1, row_len=40, peaks=32, mols=2, entries=512,
                         ce_values=MAX_CE_VALUES, graph_rows=1, graph_row_len=136,
                         cross_peaks=8, fragment_cuts=2, fragment_alternatives=32)
    formulas = formula_counts(cands["formula"].to_list())
    expected = []
    for index in range(2):
        values = []
        for sid in range(2):
            mols = MolBatch(fps.gather(fp_rows[index:index + 1]), np.array([0]), None, graphs,
                           graph_rows[index:index + 1])
            buf, _ = shape.collate(spectra, [sid], mols, formulas=formulas[index:index + 1, None])
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(shape.views(buf.cuda()))
            score = model.scale() * (out["spec"][0].float() * out["mol"][0].float()).sum() + out["cross"][0, 0]
            assert pairs[index, sid] == pytest.approx(score.item(), abs=.04)
            values.append(score.item())
        expected.append(values)
    assert got["joint_mean"].to_list() == pytest.approx(np.mean(expected, axis=1), abs=.04)
    assert got["joint_max"].to_list() == pytest.approx(np.max(expected, axis=1), abs=.04)
