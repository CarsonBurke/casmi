"""Lossless mask representation: byte values, positions, striding and padding."""
import numpy as np
import pytest
import torch

from casmi.inverse.atom_masks import pack_atom_masks, unpack_atom_masks
from casmi.inverse.fragments import unpack_atoms


def test_every_byte_value_at_every_byte_position_decodes_in_atom_order():
    raw = np.zeros((16, 256, 16), np.uint8)
    for position in range(16):
        raw[position, :, position] = np.arange(256, dtype=np.uint8)
    words = raw.view(np.uint64)
    packed = pack_atom_masks(words)
    assert packed.dtype == np.uint8 and packed.shape == raw.shape
    assert np.shares_memory(packed, words)
    np.testing.assert_array_equal(packed, raw)
    observed = unpack_atom_masks(torch.from_numpy(packed)).numpy()
    np.testing.assert_array_equal(observed, unpack_atoms(words), strict=True)


def test_strided_masks_preserve_high_bits_both_words_empty_rows_and_all_ones():
    masks = np.array([[[0, 0], [1 << 63, 1 << 63]],
                      [[(1 << 64)-1, (1 << 64)-1], [1, 1]],
                      [[1 << 62, 1 << 62], [1 << 32, 1 << 32]]], np.uint64)
    for values in (masks, masks[::2], masks[:, ::-1], masks[:0]):
        packed = pack_atom_masks(values)
        assert packed.shape == (*values.shape[:-1], 16)
        expected = unpack_atoms(values)
        observed = unpack_atom_masks(torch.from_numpy(packed)).numpy()
        np.testing.assert_array_equal(observed, expected, strict=True)
    bits = unpack_atom_masks(torch.from_numpy(pack_atom_masks(masks)))
    assert bits[0, 1].nonzero().flatten().tolist() == [63, 127]
    assert bits[1, 1].nonzero().flatten().tolist() == [0, 64]


def test_malformed_mask_dtypes_and_word_counts_are_rejected():
    with pytest.raises(AssertionError):
        pack_atom_masks(np.zeros((2, 2), np.int64))
    with pytest.raises(AssertionError):
        pack_atom_masks(np.zeros((2, 3), np.uint64))
    with pytest.raises(AssertionError):
        unpack_atom_masks(torch.zeros(16, dtype=torch.int64))


@pytest.mark.gpu
def test_full_production_shape_compiled_captured_byte_decode_is_exact():
    from casmi.cuda_graph import compile_static

    raw = np.arange(4096*256*16, dtype=np.uint8).reshape(4096, 256, 16)
    value = torch.from_numpy(raw).cuda()
    expected = torch.from_numpy(np.unpackbits(raw, axis=-1, bitorder='little').astype(bool)).cuda()
    compiled = compile_static(unpack_atom_masks)
    for _ in range(3):
        observed = compiled(value)
    assert torch.equal(observed, expected)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        compiled(value)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = compiled(value)
    graph.replay()
    torch.cuda.synchronize()
    assert captured.shape == (4096, 256, 128)
    assert torch.equal(captured, expected)


@pytest.mark.gpu
def test_nonzero_alternative_head_matches_frozen_boolean_head_outputs_and_gradients(monkeypatch):
    """The packed alternative masks give the frozen fast_v3 head's (boolean atoms) outputs and gradients. The frozen
    head predates the last block run for the condition token alone (972a9107; `test_inverse_cross_head` checks it
    against the full stack), so both heads run every block whole: what differs is the mask representation alone,
    and the outputs agree bit for bit (job 24104). With the shortcut on, the bf16 read-out state moves by up to
    8.8e-3 (other GEMM shapes, other accumulation orders), within either path's own bf16 error against float32
    (1.1e-2 frozen, 1.2e-2 shortcut)."""
    import importlib.util
    import sys
    from pathlib import Path

    from casmi.cuda_graph import compile_static
    from casmi.inverse.model import CrossHead, InverseConfig
    from casmi.transformer import TransformerBlock

    whole = TransformerBlock.forward
    monkeypatch.setattr(TransformerBlock, "forward", lambda self, x, mask, queries=None: whole(self, x, mask))

    frozen = Path(__file__).resolve().parents[2]/'data/tmp/inverse_architecture_fast_v3/profile_snapshot/src/casmi/inverse/model.py'
    if not frozen.is_file():
        pytest.skip('local source-bound reference proof requires preserved fast_v3 source')
    spec = importlib.util.spec_from_file_location('inverse_mask_reference_model', frozen)
    reference = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = reference
    spec.loader.exec_module(reference)
    torch.manual_seed(43)
    # Production operator geometry; dropout is disabled only for deterministic parity.
    pairs = 64
    cfg = InverseConfig(d_model=384, graph_d=256, graph_heads=8, cross_heads=8, cross_layers=2,
                        cross_peaks=64, mol_tower='graph', fragment_cuts=2, fragment_alternatives=256,
                        dropout=0., zero_init=False)
    new = CrossHead(cfg).cuda().eval()
    old = reference.CrossHead(cfg).cuda().eval()
    old.load_state_dict(new.state_dict())
    raw = np.arange(pairs*256*16, dtype=np.uint8).reshape(pairs, 256, 16)
    mask = torch.from_numpy(raw).cuda()
    atoms = torch.from_numpy(np.unpackbits(raw, axis=-1, bitorder='little').astype(bool)).cuda()
    owners = torch.arange(256, device='cuda', dtype=torch.int16).remainder(65).expand(pairs, -1).clone()
    owners[:, 224:] = -1
    common = {'query': owners, 'code': torch.randint(1, 40, (pairs, 256), device='cuda', dtype=torch.uint8),
              'error': torch.randn(pairs, 256, device='cuda')}
    legacy = torch.zeros(pairs, 65, 128, device='cuda', dtype=torch.bool)
    valid = torch.ones(pairs, 129, device='cuda', dtype=torch.bool)
    valid[1, 90:] = False
    valid[2, 1:] = False  # production fingerprint-only fallback: no atom evidence
    x_valid = torch.ones(pairs, 65, device='cuda', dtype=torch.bool)
    q, kv = torch.randn(pairs, 65, cfg.graph_d, device='cuda'), torch.randn(pairs, 129, cfg.graph_d, device='cuda')
    q_old, kv_old = q.clone().requires_grad_(), kv.clone().requires_grad_()
    q_new, kv_new = q.clone().requires_grad_(), kv.clone().requires_grad_()
    old_forward, new_forward = compile_static(old), compile_static(new)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        old_logits, old_state = old_forward(q_old, x_valid, kv_old, valid, legacy,
                                             common | {'atoms': atoms}, return_state=True)
        new_logits, new_state = new_forward(q_new, x_valid, kv_new, valid, legacy,
                                             common | {'mask': mask}, return_state=True)
    torch.testing.assert_close(new_logits, old_logits, atol=.004, rtol=.004)
    torch.testing.assert_close(new_state, old_state, atol=.004, rtol=.004)
    old_logits.square().mean().backward()
    new_logits.square().mean().backward()
    torch.testing.assert_close(q_new.grad, q_old.grad, atol=2e-5, rtol=.004)
    torch.testing.assert_close(kv_new.grad, kv_old.grad, atol=2e-5, rtol=.004)
    old_params = dict(old.named_parameters())
    for name, parameter in new.named_parameters():
        expected = old_params[name].grad
        assert (parameter.grad is None) == (expected is None), name
        if expected is not None:
            assert torch.isfinite(parameter.grad).all(), name
            torch.testing.assert_close(parameter.grad, expected, atol=2e-5, rtol=.004, msg=name)
    for name in ('frag_states.weight', 'alt_error.weight', 'alt_attention.out.weight'):
        assert dict(new.named_parameters())[name].grad.abs().sum() > 0, name

    def captured_outputs(forward, evidence):
        inputs = (q.clone(), x_valid.clone(), kv.clone(), valid.clone(), legacy.clone())
        evidence = {name: value.clone() for name, value in evidence.items()}
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            for _ in range(3):
                forward(*inputs, evidence, return_state=True)
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                forward(*inputs, evidence, return_state=True)
            torch.cuda.current_stream().wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                outputs = forward(*inputs, evidence, return_state=True)
            graph.replay()
            torch.cuda.synchronize()
            return tuple(output.clone() for output in outputs)

    old_capture = captured_outputs(old_forward, common | {'atoms': atoms})
    new_capture = captured_outputs(new_forward, common | {'mask': mask})
    for observed, expected in zip(new_capture, old_capture, strict=True):
        torch.testing.assert_close(observed, expected, atol=.004, rtol=.004)


def test_collated_logical_fields_equal_preserved_boolean_source(monkeypatch):
    import importlib.util
    import sys
    from pathlib import Path

    from test_inverse import SMILES, ToySpectra, plant_fragment_ions, slot_formulas

    from casmi.inverse import fingerprint as fingerprints
    from casmi.inverse import model
    from casmi.inverse.data import InverseShape, MolBatch, collate_fingerprints
    from casmi.inverse.fingerprint import fingerprint
    from casmi.molgraph import GraphStore, encode, graph_pairs
    from casmi.spectra import MAX_CE_VALUES

    frozen = Path(__file__).resolve().parents[2]/'data/tmp/inverse_architecture_fast_v3/profile_snapshot/src/casmi/inverse/data.py'
    if not frozen.is_file():
        pytest.skip('local source-bound reference proof requires preserved fast_v3 source')
    spec = importlib.util.spec_from_file_location('inverse_mask_reference_data', frozen)
    reference = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, reference)
    for name in ("FP_MORGAN", "FP_MORGAN_RADIUS", "FP_PAIR", "FP_TORSION", "fingerprint"):
        # the snapshot imports these from casmi.inverse.model, where they lived until casmi.inverse.fingerprint
        monkeypatch.setattr(model, name, getattr(fingerprints, name), raising=False)
    spec.loader.exec_module(reference)
    # The reference collates graphs with its own molgraph, whose host build wrote the pair codes (`g_pair`) that the
    # current batch replaces by bonds the device builds them from (`casmi.molgraph.graph_pairs`).
    spec = importlib.util.spec_from_file_location('inverse_mask_reference_molgraph', frozen.parents[1]/'molgraph.py')
    reference_graphs = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, reference_graphs)
    spec.loader.exec_module(reference_graphs)
    reference.pack_graphs, reference.reset_graphs = reference_graphs.pack_graphs, reference_graphs.reset_graphs
    rng = np.random.default_rng(2)
    spectra = ToySpectra(1, rng)
    plant_fragment_ions(spectra, 0, SMILES[4], 5, rng)
    records = [encode(s) for s in SMILES]
    graphs = GraphStore(np.concatenate(records), np.r_[0, np.cumsum([len(p) for p in records])])
    rows, slots = np.array([4, 0]), np.array([0, 2])
    values = dict(spectra=1, rows=1, row_len=40, peaks=32, mols=5, entries=1024,
                  ce_values=MAX_CE_VALUES, graph_rows=2, graph_row_len=24,
                  cross_peaks=8, fragment_cuts=2, fragment_alternatives=32)
    old_shape, new_shape = reference.InverseShape(**values), InverseShape(**values)
    mols = MolBatch(collate_fingerprints([fingerprint(SMILES[r]) for r in rows]), slots, None, graphs, rows)
    formulas = slot_formulas(rows, slots, 1, 4)
    old_buf, old_dropped = old_shape.collate(spectra, [0], mols, formulas=formulas)
    new_buf, new_dropped = new_shape.collate(spectra, [0], mols, formulas=formulas)
    assert old_dropped == new_dropped == 0
    expected = old_shape.views(old_buf.numpy())
    observed = new_shape.views(new_buf.numpy())
    observed['x_alt_atoms'] = unpack_atom_masks(torch.from_numpy(observed.pop('x_alt_mask'))).numpy()
    observed['g_pair'] = graph_pairs({k: torch.from_numpy(v) for k, v in observed.items() if k.startswith('g_')}).numpy()
    del observed['g_bond'], observed['g_bond_pos']
    assert expected.keys() == observed.keys()
    for name in expected:
        assert expected[name].dtype == observed[name].dtype, name
        assert expected[name].shape == observed[name].shape, name
        assert expected[name].tobytes() == observed[name].tobytes(), name
    assert new_buf.numel() < old_buf.numel()
