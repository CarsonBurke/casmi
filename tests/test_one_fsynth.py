"""F's synthesised spectra (`casmi.one.fsynth`) and the item distribution they are drawn from
(`casmi.one.forward.Forward.items`), on small fixtures (CPU)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from test_one_forward import SHAPE, Trunk, batch, tensors  # noqa: F401  (batch: the fixture)

from casmi.aligned.synth import compact
from casmi.forward.data import ITEMS
from casmi.one import fdata, fsynth
from casmi.one.forward import Forward, ForwardConfig


class Model:
    """`FModel`'s interface over the trunk stand-in."""

    def __init__(self):
        torch.manual_seed(0)
        self.trunk, self.f = Trunk(), Forward(ForwardConfig())

    def states(self, b):
        return self.f.states(*self.trunk(b), b)


def test_items_are_normalised_at_their_m_z_and_the_likelihood_reads_them(batch):  # noqa: F811
    b, _ = batch
    m, t = Model(), tensors(b)
    with torch.no_grad():
        log_item, item_mz, _ = m.f.items(m.states(t), t)
        ll = m.f.spectrum_ll(m.states(t), t)["ll"]
    valid = t["spec_valid"]
    assert log_item.shape == item_mz.shape == (SHAPE.spectra, SHAPE.formulas * ITEMS)
    assert torch.allclose(torch.logsumexp(log_item[valid], -1), torch.zeros(int(valid.sum())), atol=1e-5)
    assert torch.isinf(log_item[~t["item_valid"].reshape(SHAPE.spectra, -1)]).all()
    # every edge's item sits at its peak's m/z less the edge's offset: the m/z `items` gives is the matched one
    e = np.flatnonzero(b.v["e_valid"])
    peak = t["peak_mz"].reshape(-1)[t["e_peak"][e]]
    assert torch.allclose(item_mz.reshape(-1)[t["e_item"][e]], peak - t["e_dmz"][e], atol=2e-3)
    assert torch.isfinite(ll[valid]).all()


def test_ions_are_the_heaviest_merged_items_and_padding_has_none(batch):  # noqa: F811
    b, _ = batch
    m, t = Model(), tensors(b)
    mz, logp = fsynth.ions(m, t, top_items=512, k=16)
    valid = t["spec_valid"].numpy()
    mz, p = mz.numpy(), torch.exp(logp).numpy()
    assert (mz[~valid] == 0).all() and (p[~valid] == 0).all()
    assert (mz[valid, 0] > 0).all() and (np.diff(p[valid], axis=1) <= 1e-12).all()  # by descending mass
    assert (p[valid].sum(1) <= 1 + 1e-6).all()
    with torch.no_grad():
        log_item, item_mz, _ = m.f.items(m.states(t), t)
    for s in np.flatnonzero(valid):  # each ion lies among its spectrum's valid items
        ok = torch.isfinite(log_item[s])
        lo, hi = item_mz[s][ok].min().item(), item_mz[s][ok].max().item()
        kept = mz[s][mz[s] > 0]
        assert (kept >= lo - 1e-3).all() and (kept <= hi + 1e-3).all()
        heaviest = torch.exp(torch.topk(log_item[s][ok], min(16, int(ok.sum()))).values).sum().item()
        assert p[s].sum() >= heaviest - 1e-4  # merging items into ions only adds mass to the heaviest k


def test_a_condition_is_the_acquisition_alone():
    class Adducts:
        charge, carrier_mass = np.array([1, 1]), np.array([np.nan, 22.989])

    s = fsynth.condition(Adducts, np.array([0, 0]), 1, np.array([20.0, 40.0, np.nan], np.float32), 301.2, 3, 2)
    assert s.mz.tolist() == [301.2] and s.w.tolist() == [1.0] and s.feat.shape[0] == 1
    assert (s.adduct, s.charge, s.lib, s.domain, s.pmz) == (1, 1, 3, 2, 301.2) and s.carrier_mass == pytest.approx(22.989)
    assert s.ce.shape == (fdata.CE_SLOTS,) and s.ce[:2].tolist() == [20.0, 40.0] and np.isnan(s.ce[2:]).all()


def test_ion_cosine_pairs_ions_within_tolerance():
    a = np.array([[100.0, 150.0, 0.0], [100.0, 0.0, 0.0]])
    w = np.array([[0.6, 0.4, 0.0], [1.0, 0.0, 0.0]])
    assert np.allclose(fsynth.ion_cosine(a, w, a + 0.005, w, 0.01), [1.0, 1.0])
    assert np.allclose(fsynth.ion_cosine(a, w, a + 0.05, w, 0.01), [0.0, 0.0])


def store(path, n=3, C=2, K=4):
    """A synthesised store: every (row, condition) present but row 1's second, ions at 100 + row + condition / 10."""
    path.mkdir()
    mz = np.zeros((n, C, K), np.float32)
    logp = np.full((n, C, K), -np.inf, np.float16)
    present = np.ones((n, C), bool)
    present[1, 1] = False
    for r in range(n):
        for c in range(C):
            if present[r, c]:
                mz[r, c, :2] = [100 + r + c / 10, 50 + r]
                logp[r, c, :2] = np.log([0.7, 0.3])
    arrays = {}
    for k, x in (("ion_mz", mz), ("ion_logp", logp)):
        np.save(path / f"{k}.npy", x)
        arrays[k] = np.load(path / f"{k}.npy", mmap_mode="r")
    np.save(path / "present.npy", present)
    np.save(path / "ok.npy", np.ones(n, bool))
    compact(path, arrays, present)
    return path


def read(path):
    return {k: np.load(path / f"{k}.npy") for k in ("ion_mz", "ion_logp", "c_ion_mz", "c_ion_logp", "c_at", "present", "ok")}


def test_the_copy_takes_the_new_ions_where_written_and_keeps_the_rest_byte_for_byte(tmp_path):
    src = store(tmp_path / "src")
    before = read(src)
    out = tmp_path / "out"
    fsynth.copy_store(src, out, reflink="auto")  # /tmp is not btrfs; the job copies with --reflink=always
    with pytest.raises(FileExistsError):
        fsynth.copy_store(src, out, reflink="auto")
    new_mz = np.array([[200.0, 210.0, 0, 0], [0, 0, 0, 0]])  # row 0: condition 0 rewritten, condition 1 no ion
    new_lp = np.log(np.array([[0.9, 0.1, 0, 0], [0, 0, 0, 0]]))
    counts = fsynth.write(out, np.array([0, 0]), np.array([0, 1]), new_mz, new_lp, np.array([2]))
    assert counts == {"conditions_written": 1, "conditions_made_absent": 1, "rows_made_absent": 1}
    a = read(out)
    assert a["ion_mz"][0, 0, :2].tolist() == [200.0, 210.0]
    assert a["c_ion_mz"][before["c_at"][0, 0], :2].tolist() == [200.0, 210.0]
    assert a["present"].tolist() == [[True, False], [True, False], [False, False]]
    assert a["c_at"][0, 1] == -1 and (a["c_at"][2] == -1).all() and a["c_at"][1, 0] == before["c_at"][1, 0]
    assert (a["ion_mz"][2] == 0).all() and a["ok"].tolist() == [True, True, False]
    for k in ("ion_mz", "ion_logp", "c_ion_mz", "c_ion_logp"):  # row 1 untouched, and the source untouched
        x = a[k][1] if k.startswith("ion") else a[k][before["c_at"][1, 0]]
        y = before[k][1] if k.startswith("ion") else before[k][before["c_at"][1, 0]]
        assert x.tobytes() == y.tobytes()
    for k, x in read(src).items():
        assert x.tobytes() == before[k].tobytes()
    with pytest.raises(AssertionError, match="no ions for"):  # a condition absent in the source is never written
        fsynth.write(out, np.array([1]), np.array([1]), new_mz[:1], new_lp[:1], np.zeros(0, np.int64))


def test_jobs_chunk_units_by_atom_bucket():
    atoms = np.array([s.atoms for s in fdata.SHAPES])
    units = np.arange(6)
    n = np.array([atoms[0], atoms[0] + 1, atoms[-1], 1, atoms[1], atoms[0]])
    out = fsynth.jobs(units, n)
    by = {k: sorted(np.concatenate([u for kk, u in out if kk == k]).tolist()) for k in {k for k, _ in out}}
    assert by[0] == [0, 3, 5] and by[len(atoms) - 1] == [2] and 1 in by[1] and 4 in by[1]


def test_zero_peak_wire_preserves_model_input(batch):  # noqa: F811
    from dataclasses import replace

    from test_one_forward import make_spectrum

    b, recs = batch
    rng = np.random.default_rng(9)
    shape = b.shape
    comp = fdata.Batch.empty(replace(shape, peaks=0, edges=0), wire=True)
    orig = fdata.Batch.empty(shape)
    for i, rec in enumerate(recs):
        sp = make_spectrum(np.array([100., 109.]), rng)
        assert orig.add(i, rec, [sp])
        mz, w, feat = fsynth.EMPTY_PEAKS
        assert comp.add(i, rec, [replace(sp, mz=mz, w=w, feat=feat)])
    a, c = tensors(orig), fdata.on_device(tensors(comp))
    for key in set(a) - {"peak_w", "peak_mz", "peak_feat", "peak_valid", "e_peak", "e_item", "e_dmz", "e_valid"}:
        torch.testing.assert_close(c[key], a[key], rtol=0, atol=0, equal_nan=True)


def test_streamed_ions_match_store_layout_and_track_conditions(tmp_path):
    from casmi.one.fsynth_store import IonSummary, IonWriter

    src, old, stream = (tmp_path / name for name in ("source", "old", "stream"))
    store(src)
    fsynth.copy_store(src, old, reflink="auto")
    fsynth.copy_store(src, stream, reflink="auto")
    rows, cond = np.array([0, 0]), np.array([0, 1])
    mz = np.array([[200.0, 210.0, 0, 0], [0, 0, 0, 0]])
    lp = np.array([[-0.1, -2.0, -np.inf, -np.inf], [-np.inf] * 4], np.float32)
    expected = fsynth.write(old, rows, cond, mz, lp, np.array([2]))
    writer = IonWriter(stream)
    summary = IonSummary(src, np.arange(3), 2, fsynth.ion_cosine, fsynth.COSINE_DA)
    for k in [1, 0]:
        ix = np.array([k])
        writer.append(rows[ix], cond[ix], mz[ix], lp[ix])
        summary.append(rows[ix], cond[ix], mz[ix], lp[ix])
    assert writer.finish(np.array([2])) == expected
    for name, x in read(old).items():
        np.testing.assert_array_equal(read(stream)[name], x)
    t = summary.table(np.array([fsynth.OK, 0, fsynth.NO_GRAPH]))
    assert t.columns == ["row", "state", "cond", "cos", "written"]
    assert t["cond"].to_list() == [[0, 1], None, None]
    assert t["written"].to_list() == [1, None, None]
