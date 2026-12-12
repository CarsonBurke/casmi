import torch

from casmi.inverse import refit
from scripts.discovery import inverse_cross as read


def test_native_with_unequal_owner_counts_and_duplicate_drawings():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(38232)
        stage = read.history.StageA(16, width=32, hidden=8, middle=16).eval()
        joint = refit.Inverse("joint", width=32, hidden=8, bits=16).eval()
        bits = torch.randint(0, 2, (4, 16)).float()
        ids = torch.arange(32)[None].expand(3, -1)
        vals = torch.randn(3, 32)
        a = torch.tensor([1, 1, 2, 0, 0])
        b = torch.tensor([1, 2, 2, 0, 3])
        for model in (stage, joint):
            heads = model.spectrum(ids, vals)
            terms = read.contrast_scores(model, heads, bits, a, b)
            expected = stage.score(*heads, bits) if model is stage else joint(ids, vals, bits)
            torch.testing.assert_close(terms["total"], expected[a, b], atol=2e-5, rtol=2e-5)
            torch.testing.assert_close(terms["explicit"] + terms["embedding"], terms["total"])
            if model is joint:
                torch.testing.assert_close(terms["raw"], (heads[1].clamp(-9.21, 9.21) @ bits.T)[a, b])
