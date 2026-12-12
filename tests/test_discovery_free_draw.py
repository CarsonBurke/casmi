"""Synthetic paired-stream checks through the unmodified V5 panel decoder."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch

from casmi import receipt
from casmi.chem import ELEMENT_INDEX
from scripts.aligned import stage1_guided_decode as stage
from scripts.discovery import free_draw as draw


def test_only_native_formula_head_receives_any_reference_inputs():
    source, pack, bank, donors = object(), object(), object(), [object()]
    mass, formula = object(), object()
    arms = draw.contexts(pack, bank, donors)
    checked = []

    def formulas(model, raw, ctx, spectra, masses, table, refs, ids):
        assert raw is source and masses is mass and table is formula
        checked.append((ctx, refs, ids))
        return [["C2H6" if refs is bank else "CH4"]], [None]

    def prompt(roster, menus, fallback):
        return pl.DataFrame(
            {
                "qid": [0] * 3,
                "route": [0, 1, 2],
                "formula": menus[0] * 3,
                "planned_draws": pl.Series([320, 128, 64], dtype=pl.UInt16),
            }
        )

    evaluator = SimpleNamespace(_formulas=formulas, _prompt_routes=prompt)
    args = (evaluator, None, source, [0], mass, formula, [0])
    for name, expected in zip(draw.ARMS, ["C2H6", "CH4"], strict=True):
        routes = draw.prompts(*args, arms[name])
        assert routes["formula"].to_list() == [expected] * 3
        assert routes["planned_draws"].dtype == pl.UInt16
        assert routes["planned_draws"].to_list() == [160, 64, 32]
    assert checked == [(pack, bank, donors), (None, None, None)]
    evaluator._prompt_routes = lambda *args: prompt(*args).reverse()
    with pytest.raises(ValueError, match="incomplete or reordered"):
        draw.prompts(*args, arms["free"])
    evaluator._prompt_routes = lambda *args: prompt(*args).clear()
    with pytest.raises(ValueError, match="incomplete or reordered"):
        draw.prompts(*args, arms["native"])


class Writer(torch.nn.Module):
    config = SimpleNamespace(
        peaks=2,
        spectra=1,
        lossless=True,
        context=4,
        context_v2=True,
        pad=77,
        max_len=32,
    )
    token_atoms = None

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(()))

    def heavy(self, counts):
        return counts[:, ELEMENT_INDEX["C"]]

    def encode(self, counts, *, p_analog, c_present, **kwargs):
        q = kwargs["s_pmz"]
        assert torch.equal(c_present, p_analog.any((1, 3)))
        assert torch.equal(c_present[:, 0], self.heavy(counts) == 2)
        return q[..., None], torch.ones_like(q, dtype=torch.bool)

    def encode_context(self, counts, memory, tokens, formulas, features, analog, p_w):
        seen = (tokens != self.config.pad).any(-1)
        assert torch.equal(seen, formulas.any(2)) and torch.equal(seen, features.any(2))
        return seen[..., None].float(), seen


def test_slabs_match_even_when_an_arm_advances_beyond_eos(tmp_path, monkeypatch):
    n = draw.BATCH + 1
    vocab, source, bank = object(), object(), object()
    pack = SimpleNamespace(m_sp=[], sp_off=[], sp_tok=[], m_formula=[])
    draws, lifetimes = [], []
    spectra = [np.array([i]) for i in range(n)]
    arms = draw.contexts(pack, bank, [(row, 1.0) for row in spectra])

    def rows(raw, cfg, scans, counts):
        assert raw is source
        return {k: np.stack(scans) for k in stage.evidence_fields(cfg)}

    def fill(v, i, j, mass, ids, sim, m_sp, sp_off, sp_tok, m_formula, store):
        assert store is bank and ids[0] == v["s_pmz"][i, 0]
        v["p_analog"][i, 0, 0, 0] = 1
        v["c_tok"][i, 0, 0] = 1
        v["c_formula"][i, 0, 0] = 1
        v["c_feat"][i, 0, 0] = 1

    class Workspace:
        def __init__(self, model, v, mem, mask, prior, pmask, atoms, **options):
            lifetimes.append("open")
            assert options["compact_cross"] and options["grouped_cross"] and not options["use_prior"]
            assert options["width"] == 32 and options["graph_chunk"] == stage.CHUNK
            self.rng = torch.Generator()
            self.update_memory(mem, mask, prior, pmask, options["ctx_mem"], options["ctx_mask"])

        def update_memory(self, mem, mask, prior, pmask, ctx, cmask):
            assert prior is pmask is None and len(mem) == draw.BATCH
            self.is_native = cmask.any().item()
            self.qids = mem[:, 0, 0]

        def sample_rounds(self, heavy, rounds):
            assert rounds == 1
            draws.append((self.is_native, self.rng.initial_seed()))
            # Different burn after each group simulates unequal numbers of CUDA graph replays.
            scores = torch.rand(draw.BATCH, draw.WIDTH, generator=self.rng)
            torch.rand(15 if self.is_native else 1, generator=self.rng)
            tokens = torch.zeros(*scores.shape, Writer.config.max_len, dtype=torch.uint8)
            tokens[:, :, 0] = self.qids[:, None]
            tokens[:, :, 1] = heavy[:, None]
            return tokens, scores, torch.zeros_like(scores), scores > 0.1

        def close(self):
            lifetimes.append("closed")

    monkeypatch.setattr(stage, "hypothesis_rows", rows)
    monkeypatch.setattr(stage, "fill_analog_slots", fill)
    monkeypatch.setattr(stage, "GuidedDecodeWorkspace", Workspace)
    routes = {}
    temp = tmp_path / "stage"
    for arm, formula in zip(draw.ARMS, ["C2H6", "CH4"], strict=True):
        (temp / arm).mkdir(parents=True)
        routes[arm] = pl.DataFrame({"formula": [formula] * (3 * n)})
        routes[arm].write_parquet(temp / arm / "routes.parquet")
    stats = draw.decode(Writer(), vocab, source, spectra, arms, routes, temp)
    assert lifetimes == ["open", "closed"]
    native = [s for yes, s in draws if yes]
    assert native == [s for yes, s in draws if not yes]
    assert len(set(native)) == len(native) == 16
    for i, d in enumerate(draw.DRAWS):
        for j in range(2):
            file = f"formula-{i + 1}-{j:03d}_w0p00.npz"
            with np.load(temp / "native" / file) as a, np.load(temp / "free" / file) as b:
                qids = np.arange(n)[draw.BATCH * j : draw.BATCH * (j + 1)]
                assert a["ids"].shape == b["ids"].shape == (len(qids), d, Writer.config.max_len)
                assert a["ids"].dtype == np.uint8 and a["score_cond"].dtype == np.float32
                for k in ("qids", "score_cond", "score_prior", "done"):
                    np.testing.assert_array_equal(a[k], b[k])
                np.testing.assert_array_equal(a["qids"], qids)
                for block, count in [(a, 2), (b, 1)]:
                    assert (block["ids"][:, :, 0] == qids[:, None]).all()
                    assert (block["ids"][:, :, 1] == count).all()
    monkeypatch.setattr(draw, "ROOT", tmp_path / "published")
    inputs = receipt.file_digest(Path(draw.__file__))
    issuer = receipt.file_digest(Path(draw.blind.__file__))
    draw.publish(temp, {"donors": n}, stats, inputs, issuer)
    for arm in draw.ARMS:
        target = draw.ROOT / arm
        proof = json.loads((target / "receipt.json").read_bytes())
        assert proof["arm"] == arm and proof["inputs"] == inputs and proof["issuer"] == issuer
        assert proof["zero_donors"] == (arm == "free")
        assert proof["measurements"]["donors"] == (0 if arm == "free" else n)
        assert len(proof["files"]) == 7
        for name, digest in proof["files"].items():
            assert receipt.file_digest(target / name) == digest


def test_no_stream_collisions_over_full_panel():
    seeds = [
        draw.stream(i, j) + r
        for i, count in enumerate(draw.DRAWS)
        for j in range((845 + draw.BATCH - 1) // draw.BATCH)
        for r in range(count // draw.WIDTH)
    ]
    assert len(seeds) == len(set(seeds)) == 27 * 8
    with pytest.raises(ValueError, match="unknown acquisition"):
        draw.execute("0" * 64, True)
