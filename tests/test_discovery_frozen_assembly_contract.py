"""Independent assembly adapter checks. Parameter matrices and candidate rows here are synthetic."""

import hashlib
import io
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from scripts.discovery import assembly_rank as worker
from scripts.discovery import frozen_assembly_contract as contract


def sample():
    # Distinct source exclusions can induce identical coefficients.
    masks = np.ones((32, 4492), bool)
    masks[np.arange(32), np.arange(32)] = False
    eligible = masks.copy()
    eligible[:, 2::5] = False
    eligible[:, 99] = False
    weights = np.arange(32 * 44, dtype=np.float64).reshape(32, 44)
    weights[2] = weights[1]
    return dict(deployment=masks, eligible=eligible, weights=weights)


def encode(arrays):
    blob = io.BytesIO()
    np.savez(blob, **arrays)
    files = []
    for row in arrays["weights"]:
        out = io.BytesIO()
        np.save(out, row)
        files.append(hashlib.sha256(out.getvalue()).hexdigest())
    return contract.Contract(hashlib.sha256(blob.getvalue()).hexdigest(), tuple(files)), blob.getvalue()


def projection():
    old = sample()
    signed, blob = encode(old)
    bank = signed.bind(blob)
    view = {k: v[[2, 1, 7]].copy() for k, v in old.items()}
    view["deployment"][2, 101] = False
    view["eligible"][2, 101] = False
    ids = np.array([2, 1, 0, 0, 1])
    view.update(group=ids, historical=np.array([2, 1, -1]), matched=view["deployment"][ids])
    return bank, view


def test_signed_metadata_when_archived():
    root = Path(__file__).resolve().parents[1] / "data/tmp"
    if not (root / "discovery_assembly_rank_20261211/fit.json").exists():
        pytest.skip("Published 37137 receipt unavailable in this checkout")
    frozen = contract.load(root)
    assert frozen.parameters == "b19601bcf615f699460b888acddb9241abbe9bf65b0f769cf36176336a00d2a3"
    assert len(frozen.row_hashes) == 32
    assert len(set(frozen.row_hashes)) == 30


def test_receipt_rejected_before_reaching_a_model(tmp_path):
    bank = tmp_path / "discovery_assembly_rank_20261211"
    bank.mkdir()
    (bank / "fit.json").write_text("{}")
    with pytest.raises(ValueError, match="receipt"):
        contract.load(tmp_path)


def test_projection_never_assigns_a_new_mask_by_nearest_or_equal_coefficients():
    bank, view = projection()
    assert bank.verify_projection(**view).tolist() == [2]
    assert bank.indices(view["deployment"]).tolist() == [2, 1, -1]
    assert np.array_equal(bank.coefficients(view["deployment"][0]), bank.coefficients(view["deployment"][1]))
    with pytest.raises(ValueError, match="separate fit"):
        bank.coefficients(view["deployment"][2])
    with pytest.raises(ValueError):
        bank.coefficients(view["deployment"][1])[0] = 0.0


@pytest.mark.parametrize(
    "alter", ["deployment", "index", "owner", "eligible", "weight", "float", "nan", "minus_one"]
)
def test_projection_detects_changed_bindings(alter):
    bank, view = projection()
    if alter == "deployment":
        view["deployment"][0] = view["deployment"][1]
    elif alter == "index":
        view["historical"][:2] = [1, 2]
    elif alter == "owner":
        view["matched"][1, 900] ^= True
    elif alter == "eligible":
        # A consistent but incorrect inclusion in every mask is still ineligible.
        view["eligible"][:, 99] = True
    elif alter == "weight":
        view["weights"][0, [0, 1]] = view["weights"][0, [1, 0]]
    elif alter == "float":
        view["weights"] = view["weights"].astype(np.float32)
    elif alter == "nan":
        view["weights"][2, 0] = np.nan
    else:
        view["group"][0] = -1
    with pytest.raises(ValueError):
        bank.verify_projection(**view)


def test_archive_and_deployed_row_hashes_are_separately_bound():
    proof, blob = encode(sample())
    with pytest.raises(ValueError, match="archive"):
        proof.bind(blob + b" ")
    swapped = contract.Contract(proof.parameters, proof.row_hashes[::-1])
    with pytest.raises(ValueError, match="coefficient order"):
        swapped.bind(blob)


def test_physical_coordinate_order_direct_and_loss_by_cut_depth():
    mz = np.array([30.0, 50.0, 70.0, 90.0])
    intensity = np.array([0.75, 0.5, 0.25, 0.125])
    kind = np.array([0, 1, 0, 1])
    spectrum = mz, intensity, kind, np.searchsorted(mz, np.arange(2001) / 20.0)
    paths = (mz.astype(np.int64) * 1_000_000 << 8) | np.array([0, 10, 31, 17])
    expected = []
    for w, flags in zip(intensity, [(0, 0, 0, 0), (1, 0, 1, 0), (1, 1, 1, 1), (0, 0, 0, 1)], strict=True):
        expected.extend([1, w, w * w, w, w, *(w * bit for bit in flags), w])
    expected.extend([2, 1, 2, 1])
    assert len(expected) == 44
    np.testing.assert_allclose(worker.features(paths, spectrum), np.arcsinh(expected), rtol=1e-14)


def test_per_scan_signed_fragment_and_loss_projection():
    scans = pl.DataFrame(
        dict(
            precursor_mz=[100.0, 90.0],
            adduct=["[M+H]+", "[M-H]-"],
            ms2_mzs=[[12.0, 20.0, 40.0, 98.5], [25.0, 26.0]],
            ms2_normalized_intensities=[[700.0, 25.0, 100.0, 900.0], [0.0, 4.0]],
        )
    )
    mass, weight, kind, _ = worker.measurements(scans)
    proton = 1.00782503223 - 0.000548579909065
    np.testing.assert_allclose(mass, [20 - proton, 26 + proton, 40 - proton, 60.0, 64.0, 80.0], rtol=1e-14)
    assert weight.tolist() == [0.5, 1.0, 1.0, 1.0, 1.0, 0.5]
    assert kind.tolist() == [0, 0, 0, 1, 1, 1]


def test_adapter_ordinal_alias_centering_and_full_rank_cost():
    ballots = {"site": ["alias2"], "pure": ["b"], "mixed": ["c"], "parent": ["alias1", None, "alias2", "b"]}
    graphs = {
        name: (code, np.array([mz * 1_000_000 << 8], dtype=np.int64).tobytes())
        for name, code, mz in [("alias1", b"a", 30), ("alias2", b"a", 30), ("b", b"b", 50), ("c", b"c", 60)]
    }
    mz = np.array([30.0])
    spec = mz, np.array([0.5]), np.array([0]), np.searchsorted(mz, np.arange(1500) / 20.0)
    beta = np.zeros(44)
    beta[1] = 1.0
    # The spelling at slot three wins representation by a second vote on a separate ballot.
    names = sorted(["alias2", "b", "c"], key=lambda v: hashlib.blake2b(v.encode(), digest_size=8).digest())
    mass = {"alias2": 2.0, "b": 2.25, "c": 2.0}
    prior = np.log([mass[n] for n in names])
    physical = np.array(
        [worker.features(np.array([30_000_000 << 8]), spec)[1] if n == "alias2" else 0.0 for n in names]
    )

    def place(values):
        return [names[i] for i in np.argsort(-values, kind="stable")] + [None] * 22

    result = dict(
        proposals=names,
        rank_prior=prior,
        physical_score=physical,
        graph=place(prior),
        physical=place(physical),
        joint=place(prior + 0.5 * physical),
    )
    assert result["graph"][0] == "b" and result["joint"][0] == "alias2"
    contract.verify_response(ballots, graphs, spec, beta, result)
    with pytest.raises(ValueError, match="four-ballot"):
        contract.verify_response(dict(ballots, extra=[]), graphs, spec, beta, result)
    with pytest.raises(ValueError, match="physical_score"):
        contract.verify_response(ballots, graphs, spec, beta, dict(result, physical_score=physical + 0.1))
    with pytest.raises(ValueError, match="joint"):
        contract.verify_response(ballots, graphs, spec, beta, dict(result, joint=result["graph"]))
    with pytest.raises(ValueError, match="proposals"):
        contract.verify_response(ballots, graphs, spec, beta, dict(result, proposals=names[::-1]))
