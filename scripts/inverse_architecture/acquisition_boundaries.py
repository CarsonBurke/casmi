"""Compiled BF16 boundary diagnostic; returned intermediates can alter fusion.

No model execution occurs on CPU. This diagnostic cannot certify production parity
or throughput: it isolates the final block using a shared frozen input and reports
how instrumentation changes its final output versus uninstrumented execution.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

NAMES = ('qkv', 'attention', 'projection', 'residual', 'ln2', 'ffn_hidden', 'ffn_activation', 'ffn_output', 'final')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, result):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(result, indent=2) + '\n')
    temporary.replace(path)


def errors(actual, expected):
    delta = actual.float() - expected.float()
    return {'max_absolute': float(delta.abs().max()), 'rms': float(delta.square().mean().sqrt()),
            'relative_l2': float(delta.norm() / expected.float().norm().clamp_min(1e-6))}


class Earlier(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, features, valid):
        x = self.model.input(torch.where(valid[..., None], features, 0))
        x = torch.cat((self.model.query.expand(x.shape[0], -1, -1), x), 1)
        mask = torch.cat((torch.ones_like(valid[:, :1]), valid), 1)[:, None, None, :]
        for block in self.model.blocks[:-1]:
            x = block(x, mask)
        return x


class Final(nn.Module):
    def __init__(self, block, narrow, instrument):
        super().__init__()
        self.block, self.narrow, self.instrument = block, narrow, instrument

    def forward(self, x, mask):
        block = self.block
        batch, tokens, width = x.shape
        qkv = block.qkv(block.ln1(x))
        q, k, v = qkv.view(batch, tokens, 3, block.heads, width // block.heads).permute(2, 0, 3, 1, 4)
        if block.qk_norm:
            q, k = F.rms_norm(q, (q.shape[-1],)), F.rms_norm(k, (k.shape[-1],))
        attention = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.)
        if self.narrow:
            attention = attention[:, :, :1]
            base = x[:, :1]
        else:
            base = x
        projected = block.out(attention.transpose(1, 2).reshape(batch, base.shape[1], width))
        residual = base + projected
        normalized = block.ln2(residual)
        hidden = block.ffn[0](normalized)
        activation = block.ffn[1](hidden)
        output = block.ffn[2](activation)
        final = residual + output
        if not self.instrument:
            return final[:, :1]
        return (qkv[:, :1], attention[:, :, :1], projected[:, :1], residual[:, :1], normalized[:, :1],
                hidden[:, :1], activation[:, :1], output[:, :1], final[:, :1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--original-packet', type=Path, required=True)
    parser.add_argument('--variant-packet', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--phase', choices=('train', 'evaluation'), required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    shape = (512, 4, 294) if args.phase == 'train' else (500, 7, 294)
    original_path = args.original_packet / 'src/casmi/inverse/acquisitions.py'
    variant_path = args.variant_packet / 'src/casmi/inverse/acquisitions.py'
    result = {'complete': False, 'shape': shape, 'scope': 'compiled BF16 final-block boundary diagnostic; no parity/quality/speed certification',
              'instrumentation': 'shared earlier block and returned stages can alter fusion; first nonzero boundary locates a hypothesis, not the production first divergence; output changes versus uninstrumented final block are reported',
              'execution_scope': 'cold compiled first execution of each isolated module; not warmed production replay or capture certification',
              'fixture_scope': 'same seed/model construction/features/mixed masks as frozen v2, including count1; eval mode with declared dropout0',
              'source': {'original': digest(original_path), 'variant': digest(variant_path), 'diagnostic': digest(Path(__file__))}}

    def phase(name):
        result['phase'], result['elapsed_seconds'] = name, time.monotonic() - started
        write(args.out, result)
        if result['elapsed_seconds'] > 90:
            raise TimeoutError('soft90s diagnostic deadline; incomplete report retained')

    phase('verify_frozen_sources')
    original_manifest = args.original_packet / 'repair_manifest.json'
    variant_manifest = args.variant_packet / 'execution_manifest.json'
    declarations = {}
    for name, packet, manifest_path in (('original', args.original_packet, original_manifest),
                                         ('variant', args.variant_packet, variant_manifest)):
        declaration = json.loads(manifest_path.read_text())
        for relative, expected in declaration['source_files'].items():
            if digest(packet / relative) != expected:
                raise ValueError(f'changed frozen {name} source: {relative}')
        declarations[name] = declaration['source_files']
        result['source'][name + '_manifest'] = digest(manifest_path)
        result['source'][name + '_files'] = declaration['source_files']
    differing = [name for name in declarations['original']
                 if declarations['original'][name] != declarations['variant'].get(name)]
    if differing != ['src/casmi/inverse/acquisitions.py']:
        raise ValueError(f'diagnostic expects only readout source difference: {differing}')
    phase('load_model')
    import casmi.inverse.acquisitions as imported
    from casmi.inverse.acquisitions import AcquisitionConfig, AcquisitionReadout
    if digest(Path(imported.__file__)) != digest(original_path):
        raise ValueError('PYTHONPATH must resolve the declared original validated packet')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required; no CPU fallback')
    spec = importlib.util.spec_from_file_location('failed_variant', variant_path)
    module = importlib.util.module_from_spec(spec)
    import sys
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    torch.manual_seed(2026)
    original = AcquisitionReadout(AcquisitionConfig(input_dim=294)).cuda().eval()
    variant = module.AcquisitionReadout(module.AcquisitionConfig(input_dim=294)).cuda().eval()
    variant.load_state_dict(original.state_dict())
    features = torch.randn(shape, device='cuda')
    valid = torch.ones(shape[:2], dtype=torch.bool, device='cuda')
    valid[::3, -1] = False
    valid[0] = False
    valid[1, 1:] = False
    features[~valid] = torch.nan
    mask = torch.cat((torch.ones_like(valid[:, :1]), valid), 1)[:, None, None, :]

    def execute(model, *inputs):
        torch.compiler.cudagraph_mark_step_begin()
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            value = torch.compile(model, fullgraph=True, dynamic=False, mode='reduce-overhead')(*inputs)
        torch.cuda.synchronize()
        return tuple(x.clone() for x in value) if isinstance(value, tuple) else value.clone()

    phase('uninstrumented_original')
    expected = execute(original, features, valid)
    phase('uninstrumented_variant')
    observed = execute(variant, features, valid)
    result['uninstrumented_logit_errors'] = errors(observed, expected)
    phase('shared_earlier_blocks')
    shared = execute(Earlier(original), features, valid)
    boundary = {}
    plain = {}
    for narrow in (False, True):
        name = 'narrow' if narrow else 'full'
        phase(name + '_plain_final')
        plain[name] = execute(Final(copy.deepcopy(original.blocks[-1]), narrow, False), shared, mask)
        phase(name + '_instrumented_final')
        boundary[name] = execute(Final(copy.deepcopy(original.blocks[-1]), narrow, True), shared, mask)
    result['boundaries'] = {name: errors(b, a) for name, a, b in zip(NAMES, boundary['full'], boundary['narrow'], strict=True)}
    result['first_nonzero_boundary'] = next((name for name in NAMES if result['boundaries'][name]['max_absolute'] > 0), None)
    result['plain_final_errors'] = errors(plain['narrow'], plain['full'])
    result['instrumentation_output_changes'] = {name: errors(boundary[name][-1], plain[name]) for name in ('full', 'narrow')}
    result['complete'] = True
    phase('complete')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
