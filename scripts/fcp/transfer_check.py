"""GPU contracts and full-shape transfer feasibility; exclusively run through mlq.

The readout mode consumes the complete frozen W1 peak population. Export mode
requires the complete prepared candidate cache. Profiled optimization steps are
compute/correctness evidence only and never become nested fit artifacts.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def timed(fn, inputs, iterations):
    records = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(iterations)]
    start = time.monotonic()
    for i, (begin, end) in enumerate(records):
        begin.record()
        fn(inputs[i % len(inputs)])
        end.record()
    torch.cuda.synchronize()
    times = np.asarray([begin.elapsed_time(end) for begin, end in records])
    return {'wall_seconds': time.monotonic() - start, 'median_ms': float(np.median(times)),
            'p95_ms': float(np.quantile(times, .95)), 'iterations': iterations}


def readout(args, manifest, worker):
    from casmi.eval.report import query_weights, truth_popularity
    from casmi.queries import read_queries
    from casmi.rank import stage2_shortlist
    inputs = manifest['inputs']
    full, short = stage2_shortlist(Path(inputs['pool']['path']), Path(inputs['stage1']['path']), 500)
    rows = full.filter(pl.Series(short)).select('qid', 'ik14', 'is_true').join(
        pl.read_parquet(manifest['evidence']['v2']['scores']), on=['qid', 'ik14'], how='left')
    mapping = pl.read_parquet(Path(manifest['out']) / 'folds.parquet').sort('qid')
    qids, folds = mapping['qid'].to_numpy(), mapping['fold'].to_numpy()
    table = worker.StaticTable(Path(manifest['evidence']['v2']['directory']), rows, qids, 'cuda')
    batch_size = max(1, min(32, 2 ** int(np.floor(np.log2(max(1, 4194304 // (table.C * table.P)))))))
    weights = dict(query_weights(read_queries(Path(inputs['queries']['path'])), truth_popularity(full),
                                pools={'np': 1., 'pub': 1.}).iter_rows())
    weight = torch.tensor([weights.get(int(q), 0.) for q in qids] + [0.], device='cuda')
    eligible = ((table.valid & table.label).any(1) & (weight > 0)).cpu().numpy()[:-1]
    train = np.flatnonzero(eligible & worker.exclusion_sets(folds, 0, 1))
    if not len(train):
        raise ValueError('empty actual nested training context')
    torch.manual_seed(0)
    model = worker.StaticReadout().cuda()
    # Nonzero readout validates peak features/gradient paths, not only its zero-init identity.
    with torch.no_grad():
        model.h[-1].weight.normal_(std=.025)
    indices = np.full(batch_size, table.padding, np.int64)
    indices[:min(batch_size, len(train))] = train[:batch_size]
    idx = torch.as_tensor(indices, device='cuda')

    def score(index):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            return model(*table.batch(index))

    def objective(index):
        return worker.listwise_loss(score(index), table.label[index], table.valid[index], weight[index])

    compiled = torch.compile(objective, fullgraph=True, mode='reduce-overhead')
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.0001)
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        compiled(idx).backward()
    torch.cuda.synchronize()
    compile_seconds = time.monotonic() - start
    # Tensor-only vectorized independent FP32 reference; neural execution remains compiled BF16.
    density, desc, peak_weight, ll, valid, peak_valid = table.batch(idx)
    supported = torch.isfinite(density) & valid[:, :, None] & peak_valid[:, None, :]
    d = density.float().masked_fill(~supported, -torch.inf)
    best = d.amax(1, keepdim=True)
    rel = torch.where(supported, d - torch.where(torch.isfinite(best), best, 0), -torch.inf)
    reach = supported.float().sum(1) / valid.sum(1).clamp_min(1)[:, None]
    x = torch.cat([torch.stack([torch.tanh(d / 8), torch.sigmoid(d), torch.tanh(rel / 8),
                               reach[:, None].expand_as(d)], -1),
                   desc[:, None].expand(-1, table.C, -1, -1)], -1)
    # Reference linear operations explicitly use BF16 operands; reductions stay FP32.
    with torch.autocast('cuda', dtype=torch.bfloat16):
        h = torch.nn.functional.gelu(torch.nn.functional.linear(x, model.h[0].weight, model.h[0].bias))
        h = torch.nn.functional.gelu(torch.nn.functional.linear(h, model.h[2].weight, model.h[2].bias))
        h = torch.nn.functional.linear(h, model.h[4].weight, model.h[4].bias).squeeze(-1).float()
    expected_score = model.a.float() * ll.float() + (h * peak_weight[:, None] * peak_valid[:, None]).sum(-1)
    actual_score = torch.compile(score, fullgraph=True, mode='reduce-overhead')(idx)
    score_error = float((actual_score - expected_score).abs().amax().detach())
    torch.testing.assert_close(actual_score, expected_score, rtol=2e-3, atol=3e-3)
    # Padding query must have finite zero loss and zero gradient despite all-invalid candidates.
    pad = torch.full_like(idx, table.padding)
    optimizer.zero_grad(set_to_none=True)
    padding_loss = compiled(pad)
    padding_loss.backward()
    padding_loss_value = float(padding_loss.detach())
    if padding_loss_value != 0 or any(p.grad is not None and bool((p.grad != 0).any()) for p in model.parameters()):
        raise ValueError('invalid padding changes the objective or gradient')
    groups = []
    for start_at in range(0, min(len(train), 4 * batch_size), batch_size):
        index = np.full(batch_size, table.padding, np.int64)
        selected = train[start_at:start_at + batch_size]
        index[:len(selected)] = selected
        groups.append(torch.as_tensor(index, device='cuda'))

    def train_step(index):
        optimizer.zero_grad(set_to_none=True)
        loss = compiled(index)
        loss.backward()
        optimizer.step()
        return loss

    profile = timed(train_step, groups, args.iterations)
    loss = train_step(idx)
    finite = bool(torch.isfinite(loss)) and all(bool(torch.isfinite(p).all()) and
        (p.grad is None or bool(torch.isfinite(p.grad).all())) for p in model.parameters())
    if not finite:
        raise ValueError('readout loss/parameters/gradients are nonfinite')
    batches_per_epoch = (len(train) + batch_size - 1) // batch_size
    return {'kind': 'readout', 'shape': {'queries': batch_size, 'candidates': table.C, 'peaks': table.P},
            'population_queries': len(qids), 'population_candidates': table.rows.height,
            'training_queries_excluding_0_1': len(train), 'compile_seconds': compile_seconds,
            'profile': profile, 'score_parity_max_abs': score_error, 'padding_loss': padding_loss_value,
            'finite_loss_parameters_gradients': finite,
            'estimated_20epoch_fit_seconds': profile['wall_seconds'] / args.iterations * batches_per_epoch * 20,
            'scope': 'full-population resident cache, full-query shapes; disposable fitting steps, no quality result'}


def export(args, manifest, worker):
    from types import SimpleNamespace

    from casmi.cuda_graph import GraphedForward, StaticBatch, compile_static
    from casmi.forward.score import load_model
    inputs = manifest['inputs']
    key = args.arm + '_checkpoint'
    if key not in inputs:
        raise ValueError('profile requires frozen checkpoint input: ' + key)
    model, cfg = load_model(Path(inputs[key]['path']), torch.device('cuda'))
    plan = worker.prepared_plan(SimpleNamespace(
        candidates=Path(inputs['shortlist']['path']), queries=Path(inputs['queries']['path']),
        spectra=Path(manifest['fcp_source']) / 'data/corpus/spectra_store',
        molstore=args.molstore or Path(manifest['out']) / 'cache/molstore'), cfg)
    dataset = worker.PackedPeaks(plan['store'], plan['collator'], plan['units'], plan['costs'], plan['bases'],
                                 plan['spectrum_positions'])
    loader = torch.utils.data.DataLoader(dataset, batch_size=None, num_workers=2, prefetch_factor=1)
    iterator = iter(loader)
    held = [next(iterator) for _ in range(4)]
    del iterator, loader
    shape = plan['shape']
    static = StaticBatch(shape, torch.device('cuda'))
    wrapper = worker.PeakExport(model).eval()
    forward = GraphedForward(wrapper, compile_static(wrapper, cfg.compile_mode), static, torch.bfloat16)
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    for i in range(forward.warmup + 1):
        forward(held[i % len(held)]['buf'])
    torch.cuda.synchronize()
    compile_seconds = time.monotonic() - start
    actual = {key: value.clone() for key, value in forward(held[0]['buf']).items()}
    base = GraphedForward(model, compile_static(model, cfg.compile_mode), static, torch.bfloat16,
                          pool=forward.graph_pool)
    for _ in range(base.warmup + 1):
        reference = base(held[0]['buf'])
    torch.testing.assert_close(actual['spec_ll'], reference['spec_ll'], rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(actual['explained'], reference['explained'], rtol=2e-5, atol=2e-5)
    expected = worker.gate_free_density(reference, static.views, model)
    finite = torch.isfinite(expected)
    if not torch.equal(torch.isneginf(actual['peak_dens']), torch.isneginf(expected)):
        raise ValueError('export changed unsupported-peak status')
    torch.testing.assert_close(actual['peak_dens'][finite], expected[finite], rtol=2e-5, atol=2e-5)
    density_error = float((actual['peak_dens'][finite] - expected[finite]).abs().amax())
    bias = model.noise_head[-1].bias
    original = bias.detach().clone()
    try:
        with torch.no_grad():
            bias.add_(.7)
        shifted = forward(held[0]['buf'])['peak_dens'].clone()
    finally:
        with torch.no_grad():
            bias.copy_(original)
    torch.testing.assert_close(shifted[finite], actual['peak_dens'][finite], rtol=2e-5, atol=2e-5)
    profile = timed(lambda batch: forward(batch['buf']), held, args.iterations)
    spectra = sum(held[i % len(held)]['n_spectra'] for i in range(args.iterations))
    profile['spectra_per_second'] = spectra / profile['wall_seconds']
    # Candidate throughput counts item ownership touched by each physical batch;
    # split acquisitions can span batches, so complete-export estimate uses spectrum exposure.
    candidate_exposures = sum(len(torch.unique(held[i % len(held)]['owner'])) for i in range(args.iterations))
    profile['candidate_batch_exposures_per_second'] = candidate_exposures / profile['wall_seconds']
    worker.verify_candidate_cache(args.molstore or Path(manifest['out']) / 'cache/molstore')
    estimated = int(plan['acquisition_offsets'][-1]) / profile['spectra_per_second']
    exposure = [{'part_key': batch['part_key'], 'spectra': batch['n_spectra'],
                 'candidate_exposures': int(torch.unique(batch['owner']).numel()),
                 'buffer_sha256': hashlib.sha256(memoryview(batch['buf'].numpy())).hexdigest()}
                for batch in held]
    return {'kind': 'export', 'arm': args.arm, 'shape': shape.__dict__, 'profile': profile,
            'compile_seconds': compile_seconds, 'population_candidates': plan['candidates'].height,
            'population_acquisitions': int(plan['acquisition_offsets'][-1]),
            'population_peaks': int(plan['offsets'][-1]), 'gate_free_parity_max_abs': density_error,
            'gate_invariance_max_abs': float((shifted[finite] - actual['peak_dens'][finite]).abs().amax()),
            'finite_likelihood': bool(torch.isfinite(actual['spec_ll']).all()),
            'estimated_full_export_gpu_seconds': estimated, 'profiled_batch_exposures': exposure,
            'checkpoint_sha256': inputs[key]['sha256'],
            'full_list_sha256': inputs['shortlist']['sha256'],
            'cache_sha256': worker.file_hash((args.molstore or Path(manifest['out']) / 'cache/molstore') / 'transfer_cache.json'),
            'scope': 'complete-list static shape and real packed batches; estimate excludes CPU collation, setup and I/O'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--kind', choices=('export', 'readout'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--arm', choices=('control', 'query', 'v2'), default='control')
    parser.add_argument('--molstore', type=Path)
    parser.add_argument('--iterations', type=int, default=30)
    args = parser.parse_args()
    if args.iterations < 10:
        raise ValueError('at least 10 full-shape profiling iterations required')
    if os.environ.get('TORCHINDUCTOR_COMPILE_THREADS') != '2':
        raise ValueError('queue with TORCHINDUCTOR_COMPILE_THREADS=2')
    from casmi.cuda_graph import use_expandable_segments
    use_expandable_segments()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise ValueError('CUDA with native BF16 required')
    manifest = json.loads(args.manifest.read_text())
    import casmi
    expected_source = Path(manifest['rank_source' if args.kind == 'readout' else 'fcp_source']) / 'src'
    if Path(casmi.__file__).resolve().parents[1] != expected_source.resolve():
        raise ValueError('GPU check imported a different casmi source')
    executor = Path(manifest['out']) / 'executor'
    coordinator = load(executor / 'coordinator.py', 'fcp_transfer_contract')
    coordinator.verify(manifest)
    worker_path = executor / ('transfer_readout.py' if args.kind == 'readout' else 'peak_export.py')
    worker = load(worker_path, 'fcp_transfer_worker')
    frozen_name = 'transfer_readout.py' if args.kind == 'readout' else 'peak_export.py'
    if coordinator.digest(worker_path) != manifest['source_hashes']['executor/' + frozen_name]:
        raise ValueError('GPU contract worker differs from prepared packet')
    tested_check_sha256 = coordinator.digest(Path(__file__))
    result = readout(args, manifest, worker) if args.kind == 'readout' else export(args, manifest, worker)
    if result['profile']['wall_seconds'] > 120:
        raise ValueError('steady full-shape feasibility profile exceeded two-minute budget')
    result.update(manifest_sha256=coordinator.digest(args.manifest), tested_worker_sha256=coordinator.digest(worker_path),
                  tested_check_sha256=tested_check_sha256, correctness_passed=True,
                  full_shape_profile_passed=True, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                  peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                  tested_neural_source_hashes=manifest['fcp_source_hashes'],
                  runtime={**{name: importlib.metadata.version(name) for name in manifest['runtime_versions']},
                           'cuda': torch.version.cuda, 'triton': importlib.metadata.version('triton')},
                  gpu=torch.cuda.get_device_name())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
