import numpy as np
import pytest
import torch

from casmi.one import fread_states


def test_fragment_states_are_reusable_and_keep_bf16_bits(tmp_path):
    ids = np.array([3, 8])
    counts = np.array([2, 1])
    a = torch.arange(12, dtype=torch.bfloat16).reshape(2, 3, 2)
    a.view(torch.uint16)[0, 0, 0] = 0x8000
    a.view(torch.uint16)[1, 0, 0] = 0x7FC5

    def batches():
        yield ids[::-1], a.flip(0)

    binding = {"checkpoint": "model", "molstore_generation": "records"}
    store = fread_states.prepare(tmp_path, binding, ids, counts, 2, "bfloat16", batches)

    def should_not_encode():
        pytest.fail("warm read encoded a drawing")

    warm = fread_states.prepare(tmp_path, binding, ids, counts, 2, "bfloat16", should_not_encode)
    assert warm.path == store.path
    warm.verify()
    drawings = np.array([8, -1, 3, 8])
    expected = torch.zeros(4, 3, 2, dtype=a.dtype)
    expected[0, :1] = expected[3, :1] = a[1, :1]
    expected[2, :2] = a[0, :2]
    device = torch.device("cpu")
    got = warm.gather(drawings, 3, device)
    assert torch.equal(got.view(torch.uint16), expected.view(torch.uint16))
    resident = warm.stage(device)
    idx = warm.descriptor(drawings, 3, device)
    assert torch.equal(resident.gather(idx, 3).view(torch.uint16), expected.view(torch.uint16))
    with pytest.raises(ValueError, match="fragment width"):
        warm.descriptor(drawings, 1, device)
    with pytest.raises(ValueError, match="fragment counts"):
        warm.descriptor(drawings, 3, device, counts=np.array([1, 0, 1, 1]))
    with pytest.raises(KeyError, match="absent"):
        warm.gather(np.array([4]), 3, device)
    with pytest.raises(ValueError, match="binding"):
        fread_states.StateStore(warm.path, binding | {"checkpoint": "other"})
    with (warm.path / "states.npy").open("ab") as handle:
        handle.write(b"tamper")
    with pytest.raises(ValueError, match="file changed"):
        fread_states.StateStore(warm.path, binding)


def test_an_incomplete_state_store_is_never_published(tmp_path):
    ids, counts = np.array([4, 5]), np.array([1, 1])
    state = torch.ones((1, 1, 1), dtype=torch.float16)
    with pytest.raises(ValueError, match="unencoded"):
        fread_states.prepare(tmp_path, {"model": "one"}, ids, counts, 1, "float16",
                             lambda: iter([(ids[:1], state)]))
    assert not any(p.is_dir() for p in tmp_path.iterdir())


def test_panel_builder_keeps_native_packing_across_scans(tmp_path, monkeypatch):
    from test_one_forward import Store

    from casmi import cache, cuda_graph, molstore
    from casmi.one import fdata, fread, fserve

    store = Store(("CC(=O)O", "CCO"))
    store.root = tmp_path / "mols"
    store.atom_off = np.r_[0, np.cumsum([len(r.atom_feat) for r in store.recs])]
    store.frag_off = np.r_[0, np.cumsum([len(r.frag_lo) for r in store.recs])]
    monkeypatch.setattr(molstore, "mol_cache", lambda: store)
    monkeypatch.setattr(molstore, "MolStore", lambda value: value)
    monkeypatch.setattr(cache, "generation_of", lambda _: "test-generation")
    monkeypatch.setattr(cuda_graph, "compiled", lambda fn, **_: fn)
    shape = fdata.Shape(8, 4, 32, 32, 8, 32)
    monkeypatch.setattr(fdata, "SHAPES", (shape,))

    class Stream:
        def __init__(self, work, jobs, wire=False):
            assert work == tmp_path and wire
            assert len(jobs) == 1 and jobs[0][0] == 0
            np.testing.assert_array_equal(jobs[0][1], np.arange(5))

        def __iter__(self):
            assert self.molstore_rows
            batch = fdata.Batch.empty(shape, wire=True)
            # Row-major tape positions, but reverse the drawing layout in the wire.
            batch.v["slot"][:5] = [3, 4, 0, 1, 2]
            batch.v["spec_row"][:5] = [0, 0, 1, 1, 1]
            batch.v["frag_valid"][0, :store.frag_off[2] - store.frag_off[1]] = True
            batch.v["frag_valid"][1, :store.frag_off[1]] = True
            yield {"bucket": np.array(0), "buf": batch.buf}

    monkeypatch.setattr(fread, "Stream", Stream)

    seen = []

    class Encoder:
        def states(self, batch):
            seen.append(int(batch["frag_valid"].any(-1).sum()))
            code = torch.arange(shape.rows, dtype=torch.bfloat16)[:, None, None]
            return code.expand(*batch["frag_valid"].shape, 2)

    monkeypatch.setattr(fserve, "load", lambda *_: (Encoder(), 42))
    np.savez(tmp_path / "instances.npz", row=np.array([0, 0, 0, 1, 1]))
    spectra = tmp_path / "spectra"
    spectra.mkdir()
    np.save(spectra / "mz.npy", [42.])
    checkpoint = tmp_path / "model.pt"
    torch.save({"recipe": {"forward": {"d_emit": 2}}}, checkpoint)
    device = torch.device("cpu")
    built = fread_states.build_panel(tmp_path, checkpoint, device)
    reopened = fread_states.build_panel(tmp_path, checkpoint, device)
    assert reopened.path == built.path
    assert seen == [2]
    np.testing.assert_array_equal(reopened.rows, [0, 1])
    np.testing.assert_array_equal(reopened.offsets, store.frag_off)
    values = reopened.gather(reopened.rows, shape.frags, device)
    assert values[0, 0, 0] == 1 and values[1, 0, 0] == 0
    np.save(spectra / "mz.npy", [43.])
    changed = fread_states.build_panel(tmp_path, checkpoint, device)
    assert changed.path != built.path
    assert seen == [2, 2]
