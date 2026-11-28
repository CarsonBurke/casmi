import numpy as np
import pytest
import torch

from casmi.specworld import specreader as sr
from casmi.specworld.specreader_batch import Graphs


def _pack(tmp_path, smiles):
    from rdkit import Chem

    from casmi.molstore import atom_features, bond_features

    af, bd, bf, ao, bo = [], [], [], [0], [0]
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        a = atom_features(m)
        b, f = bond_features(m)
        af.append(a), bd.append(b), bf.append(f)
        ao.append(ao[-1] + len(a)), bo.append(bo[-1] + len(b))
    for name, arr in (("atom_feat", np.concatenate(af)), ("bonds", np.concatenate(bd)),
                      ("bond_feat", np.concatenate(bf)), ("atom_off", np.asarray(ao)), ("bond_off", np.asarray(bo))):
        np.save(tmp_path / f"{name}.npy", arr)
    return Graphs(tmp_path, "cpu")


def test_graph_gather_and_distance_codes(tmp_path):
    g = _pack(tmp_path, ["CCO", "c1ccccc1O"])
    m = g.gather(torch.tensor([0, 1, -1]), 16)
    assert m["valid"].sum(1).tolist() == [3 + 2, 7 + 7, 0]
    codes = sr.mol_codes(m)
    # ethanol atoms 0-1-2: atom distances
    assert codes[0, 0, 2].item() == sr.AA + 2 and codes[0, 0, 1].item() == sr.AA + 1
    # bond token 3 is C0-C1; its distance to atom 2 (O) is 1
    assert m["is_bond"][0, 3] and codes[0, 3, 2].item() == sr.AB + 1
    # bonds C0-C1 and C1-O share atom 1: distance 0
    assert codes[0, 3, 4].item() == sr.BB + 0
    # phenol: O (atom 6) sits on C5; C2 is para (4 bonds), C3 meta (3)
    assert codes[1, 6, 2].item() == sr.AA + 4 and codes[1, 6, 3].item() == sr.AA + 3
    assert (codes[2] == sr.PAD).all() and (codes[0, :, 5:] == sr.PAD).all()


@pytest.mark.gpu
def test_reader_forward_backward_and_bias_gradient(tmp_path):
    g = _pack(tmp_path, ["CCO", "OCC", "c1ccccc1O"])
    g.__dict__.update({k: v.cuda() for k, v in g.__dict__.items() if torch.is_tensor(v)})
    cfg = sr.ReaderConfig(d=128, heads=4, spec_layers=1, mol_layers=1, joint_layers=2, ffn=192)
    model = sr.SpecReader(cfg).cuda()
    b, k, p = 2, 2, 64
    u = {"mz": torch.rand(b, p, device="cuda") * 100 + 20, "pmz": torch.full((b,), 140., device="cuda"),
         "ion": torch.tensor([[2, 7, 0, 1] + [0] * 12] * b, device="cuda", dtype=torch.int16),
         "valid": torch.arange(p, device="cuda")[None].expand(b, -1) < 10,
         "ann_index": torch.randint(-1, 20, (b, p, 4), device="cuda"), "ann_err": torch.zeros(b, p, 4, device="cuda"),
         "ann_count": torch.ones(b, p, device="cuda", dtype=torch.uint8),
         "intensity": torch.rand(b, p, 4, device="cuda"), "slot_ce": torch.rand(b, 4, 3, device="cuda") * 40,
         "high_res": torch.ones(b, dtype=torch.bool, device="cuda"), "charge": torch.ones(b, device="cuda"),
         "n_slots": torch.full((b,), 2, device="cuda"), "adduct": torch.full((b,), 6, device="cuda")}
    m = g.gather(torch.tensor([0, 2, 1, 2], device="cuda"), 32)
    fn = torch.compile(lambda u, m: model(u, m, k))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        scores, peaks = fn(u, m)
    assert scores.shape == (b, k) and peaks.shape == (b * k, p, 5)
    for blk in model.joint:  # the zero-initialised output projection blocks gradient on a fresh model
        torch.nn.init.normal_(blk.o.weight, std=.02)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        scores, _ = fn(u, m)
    sr.listwise_loss(scores, torch.zeros_like(scores), torch.ones_like(scores, dtype=torch.bool)).mean().backward()
    assert model.joint[0].bias.grad is not None and model.joint[0].bias.grad.abs().sum() > 0
    # ethanol drawn twice (CCO / OCC) scores identically: the reader sees graphs, not drawing order
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        s2, _ = fn(u, g.gather(torch.tensor([0, 1, 0, 1], device="cuda"), 32))
    assert torch.allclose(s2[:, 0].float(), s2[:, 1].float(), atol=2e-2)
