"""Released-DiffMS sampling at matched budgets for the de novo comparison (isolated runtime only).

Run with the packet's runtime venv, never the project venv:

    data/tmp/diffms_compare_20261024/runtime/venv/bin/python -I scripts/denovo_compare/diffms_sample.py \
        --bundle msg --inputs RUNTIME_INPUTS.json --out OUT_DIR --draws 1000 --shard 0/4

Reuses the qualified, label-free adapter (`qualify/diffms_runtime.py`): formula-only nodes, empty edges,
spectral conditioning from the bundle's own MIST encoder, uncapped peaks (training-era featurisation).
The first chunk is exactly `--first` draws with the adapter's per-query seed, so the `--first`-draw budget is
a prefix of the same run (and reproduces the earlier 100-draw runs where queries overlap). Later chunks use
seed + chunk index. One JSON per query (raw SMILES per draw, '' for unparsable) makes the job resumable.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKET = ROOT / 'data/tmp/diffms_compare_20261024'
spec = importlib.util.spec_from_file_location('diffms_runtime', PACKET / 'qualify/diffms_runtime.py')
rt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rt)
torch = rt.torch
CONSTANTS = {'msg': PACKET / 'constants_work/msg/constants.json',
             'canopus': PACKET / 'constants_work/canopus/constants.json'}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--bundle', choices=sorted(rt.BUNDLES), default='msg')
    p.add_argument('--inputs', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--draws', type=int, default=1000)
    p.add_argument('--first', type=int, default=100)
    p.add_argument('--chunk', type=int, default=200, help='draws per sampler batch after the first chunk')
    p.add_argument('--shard', default='0/1')
    p.add_argument('--budget-seconds', type=float, default=780)
    a = p.parse_args()
    t_start = time.time()
    torch.set_float32_matmul_precision('medium')          # as upstream spec2mol_main.py
    rows = rt.load_runtime_inputs(a.inputs, 'casmi')
    k, n = (int(x) for x in a.shard.split('/'))
    rows = [r for i, r in enumerate(sorted(rows, key=lambda r: r['qid'])) if i % n == k]
    out = a.out / 'samples'
    out.mkdir(parents=True, exist_ok=True)
    todo = [r for r in rows if not (out / f'{r["qid"]}.json').exists()]
    if not todo:
        print('nothing to do'); return
    constants = json.loads(CONSTANTS[a.bundle].read_text())
    if constants.get('dataset') != a.bundle or 'PROVISIONAL' in constants['status']:
        raise SystemExit('constants do not match bundle')
    model = rt.build_model(a.bundle, constants)
    rt.strict_load(model, rt.load_state(rt.CKPT_DIR / rt.BUNDLES[a.bundle][0]))
    model = model.to(torch.device('cuda')).eval()
    cfg = model.cfg
    print(json.dumps({'bundle': a.bundle, 'todo': len(todo), 'init_seconds': time.time() - t_start,
                      'gpu': torch.cuda.get_device_name(0)}), flush=True)
    # Optional cost cap: if OUT/full_qids.json exists, only those queries get --draws; others get --first.
    full = set(json.loads((a.out / 'full_qids.json').read_text())) if (a.out / 'full_qids.json').exists() else None
    for r in todo:
        draws = a.draws if full is None or r['qid'] in full else a.first
        if time.time() - t_start > a.budget_seconds:
            print('budget reached; resubmit to resume', flush=True)
            break
        x, why = rt.formula_x(r['formula'])
        rec = {'qid': r['qid'], 'formula': r['formula'], 'bundle': a.bundle, 'draws': draws}
        if x is None:
            rec.update(status='unsupported', reason=why, smiles=[], seconds=0.0)
        else:
            torch.cuda.synchronize(); t = time.time()
            b = rt.encoder_batch([r], cfg, a.out / 'features', max_peaks=None)
            y = rt.conditioning(model, b)[0]
            torch.cuda.synchronize(); enc_s = time.time() - t
            smiles, chunk_seconds, sizes = [], [], []
            seed = rt.seed_for(r['qid'])
            done, ci = 0, 0
            try:
                chunk = a.chunk
                while done < draws:
                    size = min(a.first if ci == 0 else chunk, draws - done)
                    torch.cuda.synchronize(); t = time.time()
                    try:
                        mols = rt.sample(model, rt.sampler_view(x, y, size), seed + ci)
                    except torch.cuda.OutOfMemoryError:
                        # memory grows ~linearly with draws per batch; halve and retry the same seed
                        torch.cuda.empty_cache()
                        if size <= 50:
                            raise
                        chunk = max(50, size // 2)
                        continue
                    torch.cuda.synchronize(); chunk_seconds.append(time.time() - t)
                    smiles += rt.describe(mols, r['formula'])[0]
                    sizes.append(size); done += size; ci += 1
                rec.update(status='ok', heavy_atoms=int(x.shape[0]), num_peaks=int(b['num_peaks'][0]),
                           encoder_seconds=enc_s, chunk_sizes=sizes, chunk_seconds=chunk_seconds,
                           seconds_first=enc_s + chunk_seconds[0], seconds=enc_s + sum(chunk_seconds),
                           peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20, smiles=smiles)
            except Exception as exc:          # explicit failed outcome; stays in the denominator
                rec.update(status='failed', error=repr(exc)[:500], smiles=[], seconds=time.time() - t)
                torch.cuda.empty_cache()
        tmp = out / f'{r["qid"]}.tmp'
        tmp.write_text(json.dumps(rec) + '\n')
        tmp.replace(out / f'{r["qid"]}.json')
        print(json.dumps({k_: v for k_, v in rec.items() if k_ != 'smiles'}), flush=True)


if __name__ == '__main__':
    main()
