"""Training plumbing tests; CUDA execution is explicitly allocated through mlq."""
import json
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

from casmi.denovo.model import Generator, GeneratorConfig
from casmi.denovo.tokens import Vocab
from casmi.denovo.train import BatchShape, Recipe, binding, checkpoint, development_data, teacher_statistics


def test_batch_buffer_is_complete_and_zeroes_absent_relatives():
    config = GeneratorConfig(vocab=7, d=32, d_embed=16, max_len=8, rel_len=8, relatives=2)
    shape = BatchShape(2, config)
    supplied = {'tokens': np.full((2, 8), 3), 'embedding': np.ones((2, 16)),
                'heavy': np.ones((2, 15)), 'hydrogen': np.array([6, 8]), 'mass': np.array([46, 58])}
    tensors = shape.views(shape.pack(supplied))
    for name, expected in supplied.items():
        np.testing.assert_array_equal(tensors[name].numpy(), expected)
    assert tensors['relative_tokens'].shape == (2, 2, 8)
    assert tensors['relative_tokens'].count_nonzero() == 0
    assert tensors['relative_embeddings'].count_nonzero() == 0


def test_recipe_binding_tracks_content_and_full_recipe(tmp_path):
    path = tmp_path / 'mask'
    path.write_bytes(b'abc')
    config, recipe = GeneratorConfig(), Recipe()
    first = binding([path], recipe, config)
    assert first['recipe'] == asdict(recipe)
    assert first == json.loads(json.dumps(first))
    path.write_bytes(b'xyz')
    assert binding([path], recipe, config) != first


def test_checkpoint_atomic_roundtrip_rng(tmp_path):
    rng = np.random.default_rng(19)
    rng.normal(size=11)
    path = tmp_path / 'last.pt'
    checkpoint(path, {'numpy_rng': rng.bit_generator.state, 'step': 37})
    state = torch.load(path, weights_only=False)
    resumed = np.random.default_rng()
    resumed.bit_generator.state = state['numpy_rng']
    np.testing.assert_array_equal(rng.normal(size=20), resumed.normal(size=20))
    assert state['step'] == 37
    assert not path.with_suffix('.tmp').exists()


def test_development_uses_actual_spectrum_and_reports_unsupported(tmp_path):
    pl.DataFrame({'smiles': ['CCO', 'CNC', '[SiH4]'], 'formula': ['C2H6O', 'C2H7N', 'H4Si']}).write_parquet(
        tmp_path / 'validation.parquet')
    np.save(tmp_path / 'development.npy', np.array([True, False, True]))
    fs = np.arange(4 * 16, dtype=np.float32).reshape(4, 16)
    gm = np.arange(3 * 16, dtype=np.float32).reshape(3, 16) / 100
    np.savez(tmp_path / 'calibration.npz', spectrum=fs, molecule=gm, owner=np.array([0, 0, 1, 2]))
    vocab = Vocab.build({'C', 'O', 'N'})
    rows, coverage = development_data(tmp_path, vocab, 12)
    assert len(rows) == 1
    np.testing.assert_array_equal(rows[0]['embedding'], fs[0])
    np.testing.assert_array_equal(rows[0]['clean'], gm[0])
    assert coverage == {'identities': 2, 'supported': 1, 'unsupported': 1}


@pytest.mark.skipif(os.environ.get('CASMI_QUEUED_GPU_TESTS') != '1', reason='requires queued CUDA')
def test_teacher_loss_compiles_and_backpropagates_remaining_counts():
    config = GeneratorConfig(vocab=7, d=32, heads=4, d_embed=16, enc_layers=1, dec_layers=1,
                             cond_tokens=2, relatives=0, max_len=8, rel_len=8)
    model = Generator(config).cuda().train()
    tokens = torch.tensor([[1, 3, 3, 2, 0]], device='cuda')
    atoms = torch.zeros(7, 15, device='cuda')
    atoms[3, 0] = 1
    heavy = torch.zeros(1, 15, device='cuda')
    heavy[:, 0] = 2
    forward = torch.compile(model, fullgraph=True)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        logits = forward(tokens[:, :-1], torch.randn(1, 16, device='cuda'), heavy,
                         torch.tensor([6.], device='cuda'), torch.tensor([30.], device='cuda'), atoms)
        stats = teacher_statistics(logits, tokens[:, 1:], 0)
        loss = stats[0] / stats[1]
    loss.backward()
    assert torch.isfinite(loss)
    assert stats[1] == 3
    assert model.remaining.weight.grad is not None
    assert model.condition.weight.grad is not None
    assert model.token.weight.grad.isfinite().all()


@pytest.mark.skipif(os.environ.get('CASMI_QUEUED_GPU_TESTS') != '1', reason='requires queued CUDA')
def test_capture_counts_one_real_update_per_call_and_resume_state():
    from casmi.cuda_graph import GraphedStep, StaticBatch
    from casmi.denovo.train import TrainStep

    class CounterStep(TrainStep):
        def __init__(self, counter, shape):
            self.counter = counter
            GraphedStep.__init__(self, StaticBatch(shape, torch.device('cuda')), warmup=2)

        def _body(self):
            self.counter.add_(1)

    shape = BatchShape(1, GeneratorConfig(d=32, d_embed=16, max_len=8, rel_len=8))
    count = torch.zeros((), device='cuda')
    step = CounterStep(count, shape)
    packed = shape.pack({})
    for expected in range(1, 6):
        step(packed)
        assert count.item() == expected
    # Recreating graph machinery after resume must preserve exact update count.
    resumed = CounterStep(count, shape)
    for expected in range(6, 10):
        resumed(packed)
        assert count.item() == expected


@pytest.mark.skipif(os.environ.get('CASMI_QUEUED_GPU_TESTS') != '1', reason='requires queued CUDA')
def test_full_recipe_trainstep_capture_replay_and_optimizer_ema_resume():
    """Full-shape update accounting is correctness evidence, not a training-quality run."""
    import gc

    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors

    from casmi.chem import formula_mass, parse_formula
    from casmi.denovo.tokens import HEAVY, heavy_counts
    from casmi.denovo.train import TrainStep
    from casmi.training import EMA, ema_decay, make_optimizers

    # Release compilation caches left by preceding tests before allocating the
    # full recipe. No model is executed outside this explicitly queued test.
    gc.collect()
    torch.compiler.reset()
    torch.cuda.empty_cache()
    assert torch.cuda.is_bf16_supported(including_emulation=False)
    vocab_path = Path(__file__).resolve().parents[1] / 'data/denovo/corpus/vocab.json'
    vocab = Vocab(tuple(json.loads(vocab_path.read_text())['tokens']))
    config, recipe = GeneratorConfig(vocab=len(vocab.tokens), pad=vocab.pad), Recipe()
    shape = BatchShape(recipe.batch, config)
    model = Generator(config).cuda().train()
    hidden = [m.weight for m in model.modules() if isinstance(m, torch.nn.Linear)
              and min(m.weight.shape) >= 16 and m.weight is not model.token.weight]
    opts = make_optimizers(model, hidden, recipe)
    ema = EMA(list(model.parameters()), ema_decay(recipe, 65536))
    atoms = torch.as_tensor(vocab.atoms(), device='cuda')
    step = TrainStep(model, opts, ema, shape, atoms)

    # Complete valid targets include aromatic rings, branches, double bonds and
    # bracket atoms. Relative slots mix complete structures with absent slots;
    # every fifth target deliberately has no retrieved relative at all.
    structures = ('CCO', 'CC(=O)Oc1ccccc1C(=O)O', 'Cn1c(=O)c2c(ncn2C)n(C)c1=O',
                  'CC(N)C(=O)O', 'c1ccc2[nH]ccc2c1')
    encoded, counts, hydrogens, masses = [], [], [], []
    for smiles in structures:
        sequence = vocab.encode(smiles)
        assert sequence is not None and len(sequence) <= config.max_len
        tokens = np.full(config.max_len, vocab.pad, np.int64)
        tokens[:len(sequence)] = sequence
        formula = rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(smiles))
        encoded.append(tokens)
        counts.append(heavy_counts(formula))
        hydrogens.append(parse_formula(formula).get('H', 0))
        masses.append(formula_mass(parse_formula(formula)))
    owner = np.arange(recipe.batch) % len(structures)
    rng = np.random.default_rng(20261011)
    embedding = rng.normal(size=(recipe.batch, config.d_embed)).astype(np.float32)
    embedding /= np.linalg.norm(embedding, axis=-1, keepdims=True)
    relatives = np.full((recipe.batch, config.relatives, config.rel_len), vocab.pad, np.int64)
    relative_embeddings = np.zeros((recipe.batch, config.relatives, config.d_embed), np.float32)
    relative_heavy = np.zeros((recipe.batch, config.relatives, len(HEAVY)), np.float32)
    relative_scores = np.zeros((recipe.batch, config.relatives), np.float32)
    for row in range(recipe.batch):
        for slot in range(row % (config.relatives + 1)):
            relative = (int(owner[row]) + slot + 1) % len(structures)
            relatives[row, slot] = encoded[relative]
            relative_embeddings[row, slot] = embedding[(row + slot + 1) % recipe.batch]
            relative_heavy[row, slot] = counts[relative]
            relative_scores[row, slot] = embedding[row] @ relative_embeddings[row, slot]
    packed = shape.pack({'tokens': np.asarray(encoded)[owner], 'embedding': embedding,
                         'heavy': np.asarray(counts, np.float32)[owner],
                         'hydrogen': np.asarray(hydrogens, np.float32)[owner],
                         'mass': np.asarray(masses, np.float32)[owner],
                         'relative_tokens': relatives, 'relative_embeddings': relative_embeddings,
                         'relative_heavy': relative_heavy, 'relative_scores': relative_scores})
    initial = model.token.weight.detach().clone()

    def assert_finite(value):
        if isinstance(value, torch.Tensor):
            assert torch.isfinite(value).all().item()
        elif isinstance(value, dict):
            for item in value.values():
                assert_finite(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                assert_finite(item)

    def assert_update_count(expected):
        assert ema.n.item() == expected
        adam = next(opt for opt in opts if isinstance(opt, torch.optim.AdamW))
        counters = [state['step'] for state in adam.state.values()]
        assert counters
        assert all(counter.is_cuda and counter.item() == expected for counter in counters)
        assert torch.isfinite(step.loss).item()

    for expected in range(1, 5):  # Two warm-ups, capture, then one replay.
        step(packed)
        assert_update_count(expected)
        assert (step.graph is not None) == (expected >= 3)
    assert step.calls == 4
    assert not torch.equal(initial, model.token.weight)
    assert_finite(list(model.parameters()))
    assert_finite([opt.state_dict() for opt in opts])
    assert_finite(ema.state_dict())

    # Resume the real optimizer/EMA state on these same checkpoint parameters.
    # Destroy the old capture before creating another static batch/graph pool.
    optimizer_states, ema_state = [opt.state_dict() for opt in opts], ema.state_dict()
    del step, opts, ema
    model.zero_grad(set_to_none=True)
    gc.collect()
    torch.cuda.empty_cache()
    opts = make_optimizers(model, hidden, recipe)
    for opt, state in zip(opts, optimizer_states, strict=True):
        opt.load_state_dict(state)
    ema = EMA(list(model.parameters()), ema_decay(recipe, 65536))
    ema.load_state_dict(ema_state)
    assert ema.n.item() == 4
    assert all(torch.equal(restored, saved) for restored, saved in zip(ema.avg, ema_state['avg'], strict=True))
    del optimizer_states, ema_state
    step = TrainStep(model, opts, ema, shape, atoms)
    before_resume = model.token.weight.detach().clone()
    for expected in range(5, 9):
        step(packed)
        assert_update_count(expected)
        assert (step.graph is not None) == (expected >= 7)
    assert step.calls == 4
    assert not torch.equal(before_resume, model.token.weight)
    assert_finite(list(model.parameters()))
    assert_finite([opt.state_dict() for opt in opts])
    assert_finite(ema.state_dict())


def test_tensorboard_resume_discards_uncommitted_points_without_checkpoint(tmp_path):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    from casmi.denovo.train import tensorboard_writer

    with tensorboard_writer(tmp_path, 0) as writer:
        writer.add_scalar('train/loss', 3., 32)
    with tensorboard_writer(tmp_path, 0) as writer:
        writer.add_scalar('train/loss', 2., 1)
    events = EventAccumulator(str(tmp_path / 'tb')).Reload().Scalars('train/loss')
    assert [(event.step, event.value) for event in events] == [(1, 2.)]


def test_tensorboard_resume_keeps_durable_points(tmp_path):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    from casmi.denovo.train import tensorboard_writer

    with tensorboard_writer(tmp_path, 0) as writer:
        writer.add_scalar('train/loss', 3., 32)
        writer.add_scalar('train/loss', 2., 64)
    with tensorboard_writer(tmp_path, 32) as writer:
        writer.add_scalar('train/loss', 1., 64)
    events = EventAccumulator(str(tmp_path / 'tb')).Reload().Scalars('train/loss')
    assert [(event.step, event.value) for event in events] == [(32, 3.), (64, 1.)]
