"""Opt-in production checkpoint parity for cache storage changes (queued CUDA only)."""
import os

import pytest
import torch

from casmi.denovo.tokens import heavy_counts


@pytest.mark.skipif(os.environ.get('CASMI_QUEUED_GPU_TESTS') != '1' or not os.environ.get('CASMI_DENOVO_CHECKPOINT'),
                    reason='requires queued CUDA and explicitly selected production checkpoint')
def test_real_checkpoint_bf16_cache_matches_previous_fp32_cache():
    """Certify cache storage using the selected production checkpoint and B1 inputs."""
    from pathlib import Path

    import numpy as np
    import polars as pl
    import torch.nn.functional as F

    from casmi.chem import formula_mass, parse_formula
    from casmi.denovo.data import Arrays, retrieve
    from casmi.denovo.evaluate import load_generator, permitted_rows, relative_context
    from casmi.denovo.model import DecodeCache
    from casmi.denovo.prepare_hash import digest
    from casmi.denovo.sample import GeneratorCondition

    # Isolate the real model from earlier unit-fixture specializations; the
    # production path must compile without raising Dynamo's guard-cache limit.
    torch._dynamo.reset()
    paths = {name: Path(os.environ[f'CASMI_DENOVO_{name.upper()}']).resolve()
             for name in ('checkpoint', 'corpus', 'arrays', 'conditions', 'bench')}
    model, vocab, _ = load_generator(paths['checkpoint'], paths['corpus'])
    assert model.config.d == 512 and model.config.dec_layers == 8
    arrays = Arrays(paths['arrays'])
    embedding = np.load(paths['corpus'] / 'embed/emb.f16.npy', mmap_mode='r')
    table = pl.read_parquet(paths['bench'] / 'b1.parquet')
    query_row = int(np.flatnonzero(table['eligible'].to_numpy())[0])
    truth = table.row(query_row, named=True)
    measured = np.load(paths['conditions'] / 'queries.npz')
    row = int(np.flatnonzero(measured['qid'] == truth['qid'])[0])
    e = F.normalize(torch.as_tensor(measured['condition'][row:row + 1],
                                   dtype=torch.float32, device='cuda'), dim=-1)
    counts = parse_formula(truth['formula'])
    condition = GeneratorCondition(e, torch.as_tensor(heavy_counts(truth['formula']), device='cuda')[None],
                                   torch.tensor([counts.get('H', 0)], device='cuda'),
                                   torch.tensor([formula_mass(counts)], device='cuda'))
    base = pl.read_parquet(paths['corpus'] / 'corpus.parquet', columns=['excluded'])['excluded'].to_numpy()
    identity = np.load(paths['bench'] / 'identity_excluded.npy')
    held = pl.concat([pl.read_parquet(paths['bench'] / f'{name}.parquet').select('metric_key')
                      for name in ('b1', 'b2')])['metric_key'].to_numpy().astype('S14')
    identity = identity | np.isin(arrays.keys, held) | (arrays.keys == b'')
    packed = np.load(paths['bench'] / 'b1_excluded.packbits.npy', mmap_mode='r')[query_row]
    allowed = permitted_rows(base, identity, packed)
    selected, scores = retrieve(e, embedding, allowed, model.config.relatives)
    assert selected.shape[1] == model.config.relatives, 'real B1 proof requires the full retrieved context'
    relatives = relative_context(selected[0], scores[0], arrays, embedding)
    encoded = vocab.encode(truth['canonical_smiles'])
    assert encoded is not None and len(encoded) <= model.config.max_len
    tokens = torch.full((1, model.config.max_len - 1), vocab.eos, device='cuda', dtype=torch.long)
    prefix = encoded[:model.config.max_len - 1]
    tokens[0, :len(prefix)] = torch.as_tensor(prefix.astype(np.int64), device='cuda')
    atoms = torch.as_tensor(vocab.atoms(), device='cuda')
    remaining = condition.heavy[:, None] - atoms[tokens].cumsum(1)
    assert (remaining >= 0).all()
    shape = (1, model.config.heads, model.config.max_len, model.config.d // model.config.heads)
    encode = torch.compile(model.encode, fullgraph=True)
    step = torch.compile(model.step, fullgraph=True)

    @torch.compile(fullgraph=True)
    def previous_cross(memory):
        return [block.project_memory(memory) for block in model.decoder]

    @torch.compile(fullgraph=True)
    def cached_cross(memory):
        # Match DecodeWorkspace's compiled projection, rather than comparing
        # compiled reference arithmetic against eager projection rounding.
        return [block.project_cached_memory(memory) for block in model.decoder]

    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        for context in ({}, relatives):
            memory, mask = encode(**(vars(condition) | context))
            cross = previous_cross(memory)
            old = DecodeCache([k.new_zeros(shape) for k, _ in cross],
                              [v.new_zeros(shape) for _, v in cross], cross, mask,
                              torch.zeros((), device='cuda', dtype=torch.long))
            projected = cached_cross(memory)
            new = DecodeCache([k.new_zeros(shape) for k, _ in projected],
                              [v.new_zeros(shape) for _, v in projected], projected, mask,
                              torch.zeros((), device='cuda', dtype=torch.long))
            assert all(k.dtype == torch.float32 and v.dtype == torch.bfloat16 for k, v in old.cross)
            assert all(k.dtype == v.dtype == torch.bfloat16 for k, v in new.cross)
            assert all(k.dtype == v.dtype == torch.bfloat16 for k, v in zip(new.keys, new.values, strict=True))
            for (old_k, old_v), (new_k, new_v) in zip(old.cross, new.cross, strict=True):
                torch.testing.assert_close(new_k, old_k.to(torch.bfloat16), atol=0, rtol=0)
                torch.testing.assert_close(new_v, old_v, atol=0, rtol=0)
            previous, actual = [], []
            for pos in range(tokens.shape[1]):
                previous.append(step(tokens[:, pos], remaining[:, pos], old))
                actual.append(step(tokens[:, pos], remaining[:, pos], new))
            previous, actual = torch.stack(previous, 1), torch.stack(actual, 1)
            difference = (previous.float() - actual.float()).abs()
            print({'production_checkpoint_sha256': digest(paths['checkpoint']), 'qid': truth['qid'],
                   'relative_count': len(context.get('relative_tokens', [])[0]) if context else 0,
                   'memory_tokens': memory.shape[1], 'positions': tokens.shape[1],
                   'previous_key_dtype': str(old.keys[0].dtype), 'key_dtype': str(new.keys[0].dtype),
                   'value_dtype': str(new.values[0].dtype), 'cross_key_dtype': str(new.cross[0][0].dtype),
                   'max_error': difference.max().item(), 'rms_error': difference.square().mean().sqrt().item(),
                   'argmax_agreement': (previous.argmax(-1) == actual.argmax(-1)).float().mean().item()})
            torch.testing.assert_close(actual, previous, atol=0, rtol=0)
