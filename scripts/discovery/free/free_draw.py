"""Issue paired V5 token tapes on the signed opaque spectrum panel.

Run as a file under the frozen Writer runtime, as for issue_blind.py. Only the
native arm receives the analog bank, spellings or retrieved row indices.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from time import perf_counter
from types import MappingProxyType
from typing import NamedTuple

import numpy as np
import polars as pl

from casmi import receipt, usage

if __package__:
    from ..issue import issue_blind as blind
else:  # run as a file: issue_blind is in another group, beside this one's (`casmi.lab.layout`)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "issue"))
    import issue_blind as blind

ROOT = Path("data/tmp/discovery_free_writer_20261211")
MANIFEST = "54727b31aa5a339bc1a372526a6482d998121e543257db9f3ddee8568bfeb51f"
ISSUER = "fc480f39d36dd9aa88b1ccf998a1a9970b68ce3b994463fed7f09d8c2abcd978"
ARMS = ("native", "free")
DRAWS = (160, 64, 32)
BATCH = WIDTH = 32
SEED = 173
ALLOCATOR_GIB = 6


class Context(NamedTuple):
    pack: object
    bank: object
    donors: list | None


def contexts(pack, bank, donors):
    blind.check(pack is not None and bank is not None and donors, "missing native context")
    return {"native": Context(pack, bank, donors), "free": Context(None, None, None)}


def prompts(evaluator, model, source, spectra, mass, formula, roster, ctx):
    menus, fallback = evaluator._formulas(
        model, source, ctx.pack, spectra, mass, formula, ctx.bank, ctx.donors
    )
    routes = evaluator._prompt_routes(roster, menus, fallback).with_columns(
        planned_draws=pl.col("planned_draws") // pl.lit(2, pl.UInt16)
    )
    # The legacy picker repeats the last choice when a menu has fewer than
    # three distinct formulas. Empty menus would silently drop queries there.
    n = len(roster)
    blind.check(
        np.array_equal(routes["qid"].to_numpy(), np.tile(np.arange(n), len(DRAWS)))
        and np.array_equal(routes["route"].to_numpy(), np.repeat(np.arange(len(DRAWS)), n))
        and np.array_equal(routes["planned_draws"].to_numpy(), np.repeat(DRAWS, n)),
        "incomplete or reordered formula routes",
    )
    return routes


def stream(route, slab):
    """Reserve nonoverlapping RNG seeds per route, slab and 32-draw round."""
    return SEED + (slab * len(DRAWS) + route) * (max(DRAWS) // WIDTH)


class PairedWorkspace:
    """Shared conditional-only cache entry for stage1_guided_decode.decode_panel.

    Its sampler exits as soon as the last active sequence terminates. Different
    EOS lengths can therefore change all subsequent draws. Rebase the device
    generator for every round, using the same base in both arms. This retains
    the original graph, memory projections, padding and per-step sampler.
    """

    # Frozen decoder cache key: no prior, context, grouped cross, no grammar, T=1.
    key = ("gws", BATCH, WIDTH, False, True, True, False, 1.0)

    def __init__(self, model, vocab):
        import torch

        self.model = model
        self.vocab = vocab
        self.rng = torch.Generator(device="cpu")  # decode_panel sets the slab seed here
        self.inner = None
        self.rounds = 0

    def set_guidance(self, weight):
        blind.check(weight == 0, "conditional sampling only")

    def update_memory(self, memory, mask, prior, prior_mask, context, context_mask):
        from scripts.aligned.stage1_guided_decode import CHUNK, GuidedDecodeWorkspace

        blind.check(
            prior is prior_mask is None and len(memory) == len(context) == BATCH,
            "changed conditional workspace geometry",
        )
        if self.inner is None:
            self.inner = GuidedDecodeWorkspace(
                self.model,
                self.vocab,
                memory,
                mask,
                None,
                None,
                self.model.token_atoms,
                width=WIDTH,
                length=self.model.config.max_len,
                graph_chunk=CHUNK,
                ctx_mem=context,
                ctx_mask=context_mask,
                use_prior=False,
                compact_cross=True,
                grouped_cross=True,
            )
        else:
            self.inner.update_memory(memory, mask, None, None, context, context_mask)

    def sample_rounds(self, heavy, rounds, *, hydrogens=None):
        import torch

        blind.check(hydrogens is None and 1 <= rounds <= max(DRAWS) // WIDTH, "wrong sampler")
        groups = []
        for index in range(rounds):
            self.inner.rng.manual_seed(self.rng.initial_seed() + index)
            groups.append(self.inner.sample_rounds(heavy, 1))
        self.rounds += rounds
        if rounds == 1:
            return groups[0]
        return tuple(torch.cat(parts, 1) for parts in zip(*groups, strict=True))

    def close(self):
        if self.inner is not None:
            self.inner.close()


def decode(model, vocab, source, spectra, arms, routes, stage):
    from casmi.inverse.annotate import formula_counts
    from scripts.aligned.stage1_guided_decode import decode_panel

    workspace = PairedWorkspace(model, vocab)
    # A different upstream cache key must fail before a second graph is created.
    cache = MappingProxyType({workspace.key: workspace})
    stats = {arm: [] for arm in ARMS}
    n = len(spectra)
    try:
        for i, draws in enumerate(DRAWS):
            for j, pos in enumerate(range(0, n, BATCH)):
                batch = np.arange(pos, min(n, pos + BATCH), dtype=np.int64)
                scans = spectra[pos : pos + BATCH]
                tag = f"formula-{i + 1}-{j:03d}"
                for arm in ARMS:
                    ctx = arms[arm]
                    donors = None if ctx.donors is None else ctx.donors[pos : pos + BATCH]
                    formulas = routes[arm]["formula"].slice(i * n + pos, len(batch)).to_list()
                    info = decode_panel(
                        model,
                        vocab,
                        source,
                        ctx.pack,
                        batch,
                        formula_counts(formulas),
                        scans,
                        [0.0],
                        draws,
                        WIDTH,
                        BATCH,
                        stage / arm,
                        tag,
                        cache,
                        an_store=ctx.bank,
                        an_list=donors,
                        seed=stream(i, j),
                        grouped_cross=True,
                    )
                    blind.check(info["draws"] == draws, "decoder draw mismatch")
                    stats[arm].append(info)
        slabs = (n + BATCH - 1) // BATCH
        blind.check(workspace.rounds == slabs * len(ARMS) * sum(DRAWS) // WIDTH, "missing rounds")
    finally:
        workspace.close()
    return stats


def publish(stage, data, stats, inputs, issuer):
    blind.check(receipt.file_digest(Path(__file__)) == inputs, "paired issuer drift")
    blind.check(receipt.file_digest(Path(blind.__file__)) == issuer, "blind issuer drift")
    digests = {}
    for arm in ARMS:
        target = stage / arm
        outputs = {f.name: receipt.file_digest(f) for f in sorted(target.iterdir())}
        report = dict(
            version=2,
            arm=arm,
            revision=blind.REVISION,
            manifest=MANIFEST,
            inputs=inputs,
            issuer=issuer,
            files=outputs,
            draws=DRAWS,
            width=WIDTH,
            batch=BATCH,
            slab=BATCH,
            seed=SEED,
            zero_donors=arm == "free",
            measurements={
                **data,
                "stages": stats[arm],
                "donors": 0 if arm == "free" else data["donors"],
            },
        )
        path = target / "receipt.json"
        path.write_text(json.dumps(report, indent=2, allow_nan=False))
        digests[arm] = receipt.file_digest(path)
    stage.rename(ROOT)
    print("paired decode complete", json.dumps(digests), data, flush=True)


def execute(manifest_sha256, preflight):
    blind.check(manifest_sha256 == MANIFEST, "unknown acquisition release")
    inputs = receipt.file_digest(Path(__file__))
    issuer = receipt.file_digest(Path(blind.__file__))
    blind.check(issuer["sha256"] == ISSUER, "blind issuer drift")
    blind.check(not ROOT.exists() and not ROOT.is_symlink(), "paired output already exists")
    blind.runtime()
    import torch

    from scripts.aligned import stage1_guided_decode
    from scripts.specworld import evaluate_clean_writer as evaluator

    for module in (stage1_guided_decode, evaluator):
        blind.check(Path(module.__file__).resolve().is_relative_to(blind.TREE), "wrong decoder tree")
    blind.check(tuple(evaluator.ROUTE_DRAWS) == tuple(x * 2 for x in DRAWS), "wrong route policy")
    start = perf_counter()
    with usage.Scope() as scope:
        projection = blind.bound(blind.BUNDLE / "manifest.json", MANIFEST)
        blind.verify(projection)
        model, device, vocab, source, ctx, spectra, bank, donors, mass, formula, roster, data = blind.prepare(
            projection, preflight
        )
        blind.check(
            data["queries"] == 845
            and data["scans_used"] == data["scans"] == 2053
            and data["donors"] == 13488,
            "changed raw acquisition or nomination counts",
        )
        arms = contexts(ctx, bank, donors)
        if preflight:
            print("paired preflight ok", inputs, scope.report(), usage.process(), flush=True)
            return
        # prepare uses the historical 3-query cap for loading. The decoder now
        # shares one 32 x 32 self KV and one set of grouped conditional caches.
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, ALLOCATOR_GIB * 2**30 / total))
        with tempfile.TemporaryDirectory(dir=ROOT.parent, prefix=ROOT.name) as temp, torch.inference_mode():
            stage = Path(temp)
            routes = {}
            for arm in ARMS:
                (stage / arm).mkdir()
                routes[arm] = prompts(evaluator, model, source, spectra, mass, formula, roster, arms[arm])
                routes[arm].write_parquet(stage / arm / "routes.parquet")
            torch.cuda.empty_cache()
            print("paired formula menus ready", len(roster), flush=True)
            stats = decode(model, vocab, source, spectra, arms, routes, stage)
            torch.cuda.synchronize(device)
            data.update(
                dtype="bf16",
                eligible=len(roster),
                peak_vram_gib=torch.cuda.max_memory_reserved(device) / 2**30,
                elapsed_s=perf_counter() - start,
                usage=scope.report(),
            )
            blind.runtime()
            publish(stage, data, stats, inputs, issuer)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--preflight", action="store_true")
    execute(**vars(parser.parse_args()))
