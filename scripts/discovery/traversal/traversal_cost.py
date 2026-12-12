"""Label-free causal-prefix and cross-projection costs on the signed V5 inputs."""

from __future__ import annotations

import io
import json
from dataclasses import replace
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.aligned.writer import Writer, evidence_fields
from casmi.denovo.tokens import SPECIALS, Vocab
from casmi.eval.replay import require
from casmi.v34.receipt import authenticated
from scripts.discovery import canonical_spelling, density, uniform
from scripts.discovery.free_cost import branches
from scripts.discovery.traversal_reader import projected_reads
from scripts.discovery.writer_input import CONFIG

CANONICAL = "44ee1236fed54db675e4eae754cc4a018eb9b7e3309b271d47539bbf0aa07e43"


def inputs():
    # Reading the signed numeric sidecar directly avoids opening the separate
    # vocabulary, graph store, score files, original strings or checkpoint.
    arrays, _ = density._validated_inputs(uniform.PREP)
    root = canonical_spelling.ROOT
    require(not root.is_symlink() and not any(p.is_symlink() for p in root.iterdir()), "linked sidecar")
    meta = json.loads(authenticated(root / "receipt.json", CANONICAL))
    require(
        meta["binding"] == canonical_spelling._binding()
        and meta["binding"]["prepared"] == uniform.PREP
        and set(meta["files"]) == {"tokens.npy", "length.npy"},
        "changed token sidecar",
    )
    second = {
        name[:-4]: np.load(io.BytesIO(authenticated(root / name, sha)), allow_pickle=False)
        for name, sha in meta["files"].items()
    }
    for a in (arrays, second):
        length, tokens = a["length"], a["tokens"]
        valid = length > 0
        require(
            tokens.shape == (uniform.N, CONFIG.max_len)
            and tokens.dtype == np.uint8
            and tokens.max() < CONFIG.vocab
            and length.shape == (uniform.N,)
            and length.dtype == np.int64
            and (length >= 0).all()
            and (length[valid] >= 3).all()
            and np.array_equal(tokens != CONFIG.pad, np.arange(CONFIG.max_len) < length[:, None])
            and (tokens[valid, 0] == 1).all()
            and (tokens[valid, length[valid] - 1] == 2).all()
            and (arrays["index"][valid] >= 0).all(),
            "invalid token envelope",
        )
    return arrays, second


def prefix_cost(tokens, groups, formula, present):
    count = len(tokens)
    lengths = (tokens != 0).sum(1) - 1
    _, prior = np.unique(formula, axis=0, return_inverse=True)

    def states(keys, which):
        n = int(np.count_nonzero(which))
        return branches(tokens[which, 1:], lengths[which], keys[which], np.ones(n, bool))

    all_rows = np.ones(count, bool)
    same_group = states(groups, all_rows)
    same_prior = states(prior.ravel()[groups], all_rows)
    # No donor tokens means encode adds zero and context is masked out.
    native = states(groups, present[groups]) if present.any() else {"unique_positions": 0}
    before = 3 * lengths.sum()
    after = sum(s["unique_positions"] for s in (same_group, same_prior, native))
    return dict(
        rows=count,
        targets=lengths.sum(),
        grouped=same_group["unique_positions"],
        prior=same_prior["unique_positions"],
        no_analog=int((~present[groups]).sum()),
        three_conditions=before,
        distinct=after,
        saved=1 - after / before,
        depth=same_group["depth"],
    )


def paired_plan(arrays, length, different, *, group_batch=128, slot_batch=64):
    """Each covered slot contributes its first spelling and at most one different spelling."""
    for group, blocks in uniform._paired_rows(
        arrays, length, length > 0, group_batch=group_batch, pair_batch=slot_batch
    ):
        reads = []
        for slots, addr, width in blocks:
            take = np.column_stack((np.ones(len(slots), bool), different[slots]))
            local, version = np.nonzero(take)
            reads.append((slots[local] * 2 + version, addr[local], width))
        yield False, group, reads


def projections(plan):
    """Count K/V linear transforms and dense decoder linears in full V5 geometry."""
    rows = active = prior = original = cached = dense = 0
    layers, dim, heads = CONFIG.dec_layers, CONFIG.d, CONFIG.heads
    assert (layers, dim, heads, CONFIG.memory, CONFIG.context) == (8, 512, 8, 192, 4)
    for repair, group, blocks in plan:
        n = sum(len(index) for index, _, _ in blocks)
        padded = sum(len(index) * (width - 1) for index, _, width in blocks)
        a = 1 + int(repair)  # one native context plus an optional repaired context
        spec = (1 + a) * CONFIG.memory * layers
        analog = a * 516 * len(range(1, layers, 2))
        rows += n
        active += (2 + a) * padded
        prior += layers * n
        original += spec * n + analog * len(group) * len(blocks)
        cached += (spec + analog) * len(group)
        # Per query vector: 3 self QKV, 1 self out, 2 cross Q/out, 8 MLP,
        # plus 2 context Q/out in half the native layers, excluding SDPA.
        dense += padded * ((2 + a) * 14 * layers + a * layers)
    unit = 2 * dim**2 / 1e12
    return dict(
        rows=rows,
        padded=active,
        prior_TF=2 * unit * prior,
        projection_TF=2 * unit * original,
        reused_TF=2 * unit * cached,
        non_kv_linear_TF=dense * unit,
        fraction=2 * (original - cached) / (dense + 2 * (prior + original)),
    )


def probe(arrays, table, length, different):
    """A deterministic middle-size group on CPU with the real owner and attention axes."""
    subset = list(paired_plan(arrays, length, different, group_batch=32))
    _, group, blocks = sorted(subset, key=lambda x: sum(len(b[0]) for b in x[2]))[len(subset) // 2]
    # No chemistry or checkpoint in this cost probe. Every ordinary symbol is
    # an opaque embedding with zero element counts, while the original token IDs,
    # formulas, measurements, masks, projection lengths and row order are used.
    cfg = replace(CONFIG, d=64, heads=4, enc_layers=1, dec_layers=2, d_alt=16, context_layers=1)
    vocab = Vocab(SPECIALS + tuple(f"sym{i}" for i in range(cfg.vocab - len(SPECIALS))))
    model = Writer(cfg, vocab).eval()
    for layer in (*model.ctx_attn, *model.decoder):
        layer.out.weight.normal_(std=cfg.d**-0.5)
    for layer in model.decoder:
        layer.cross_out.weight.normal_(std=cfg.d**-0.5)
    model.peak_analog_out.weight.normal_(std=cfg.d**-0.5)
    formula = torch.from_numpy(arrays["formula"][group])
    ev = {k: torch.from_numpy(arrays[k][group]) for k in evidence_fields(cfg)}
    ctx = {k: torch.from_numpy(arrays[k][group]) for k in density.CONTEXT}
    reads = [(torch.from_numpy(table[dst, :w]).long(), torch.from_numpy(owner)) for dst, owner, w in blocks]
    report = dict(groups=len(group), reads=len(reads), rows=sum(len(r[0]) for r in reads))
    for name in uniform.CONDITIONS:
        encoded = density._encode(model, formula, ev, ctx, name)

        def run(reuse, encoded=encoded):
            if reuse:
                return projected_reads(model, formula, encoded, reads)
            return [model.read(tok, owner, formula, *encoded) for tok, owner in reads]

        ref = torch.cat(run(False))
        error = (torch.cat(run(True)) - ref).abs()
        require(torch.isfinite(ref).all() and error[:, 0].max() <= 1e-5 and not error[:, 1].any(), "drift")
        elapsed = [[], []]
        for cached in (False, True, True, False, True, False, False, True):
            start = perf_counter()
            run(cached)
            elapsed[cached].append(1000 * (perf_counter() - start))
        report[name] = dict(
            original_ms=elapsed[0],
            reused_ms=elapsed[1],
            ratio=np.median(elapsed[0]) / np.median(elapsed[1]),
            max_error=error.max().item(),
        )
    return report


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.manual_seed(0)
    with usage.Scope() as scope:
        arrays, canonical = inputs()
        second, lengths = canonical["tokens"], canonical["length"]
        index = arrays["index"]
        valid = lengths > 0
        different = valid & (second != arrays["tokens"]).any(1)
        present = (arrays["c_tok"] != 0).any((1, 2))
        table = np.stack((arrays["tokens"], second), 1).reshape(-1, CONFIG.max_len)
        table_index = np.repeat(index, 2)
        original = np.flatnonzero(valid) * 2
        both = np.r_[original, np.flatnonzero(different) * 2 + 1]
        results = {
            name: prefix_cost(table[rows], table_index[rows], arrays["formula"], present)
            for name, rows in (("original", original), ("canonical", original + 1), ("distinct", both))
        }
        repair = density._response_change(arrays["p_sw"], arrays["p_sw_repaired"]) > 0
        results["density"] = projections(density._plan(index, arrays["length"], repair, 128, 192))
        results["pair"] = projections(paired_plan(arrays, lengths, different))
        results["probe"] = probe(arrays, table, lengths, different)
    print(
        json.dumps(
            {**results, "scope": scope.report(), "process": usage.process()},
            default=lambda x: x.item(),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
