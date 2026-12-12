"""Exercise the raw judge through actual files, metric keys and family bootstrap."""

import hashlib
import json

import numpy as np
import polars as pl
import pytest

from casmi.chem import metric_keys
from scripts.v33 import masked_replay as replay


def _hash(value):
    return hashlib.sha256(value.encode()).hexdigest()


def _save(path, value):
    path.write_text(json.dumps(value, allow_nan=False))


def _release(root, support, guesses, checkpoint, *, writer=None):
    root.mkdir()
    ids = list(guesses)
    empty = [uid for uid in ids if not support[uid]]
    rows = [(uid, *candidate) for uid in ids for candidate in support[uid]]
    table = pl.DataFrame(rows, schema=["id", "source_key", "mk", "is_c3"], orient="row")
    table.write_parquet(root / "digests.support.parquet")
    pl.DataFrame(dict(molecule_id=ids, smiles=list(guesses.values()))).write_csv(root / "submission.csv")
    policy = dict(
        strict_no_failsafe=True,
        pin_ppm_cal=True,
        no_ema=False,
        max_queries=None,
        max_candidates=608,
        isorefine_max_candidates=32,
        disable_alt_hyps=False,
    )
    _save(
        root / "digests.json",
        dict(
            version=1,
            assembly_only=False,
            roster=ids,
            empty_support=empty,
            digests={uid: _hash(str(support[uid])) for uid in ids},
            provenance=dict(
                **replay.PINS, policy=policy, checkpoint_sha256=checkpoint, writer_offers_sha256=writer
            ),
            support_sha256=replay.sha(root / "digests.support.parquet"),
        ),
    )
    _save(
        root / "report.json",
        dict(
            n_queries=len(ids),
            n_templates_total=7,
            n_fallbacks=0,
            n_deadline_skips=0,
            n_fp32_fallbacks=0,
            assembly_only=False,
            errors=[],
            n_cands_total=table.height,
            n_c3_total=table["is_c3"].sum(),
            n_empty_support=len(empty),
            max_slate_size=max(map(len, support.values())),
            **({"n_writer_added": 1} if writer else {}),
            n_alt_pass1=4,
            device="cuda",
            amp_dtype="torch.bfloat16",
            checkpoint_meta=dict(used_ema=True, step=9, effective_k_total=640, max_scans_per_bag=4, max_templates=8),
        ),
    )
    _save(
        root / "release.json",
        dict(
            version=replay.contract.VERSION,
            files={name: replay.sha(root / name) for name in replay.FILES},
            stack=_hash("same source"),
            assets={key: _hash(key) for key in replay.contract.ASSETS},
            writer=writer,
            checkpoint=checkpoint,
        ),
    )
    return root


@pytest.fixture
def releases(tmp_path, monkeypatch):
    # The compare() reader cannot reach a real data tree even by accident.
    monkeypatch.chdir(tmp_path)
    keto, enol, unreached, added, hit = "CC(=O)C", "C=C(C)O", "CCO", "CCN", "COC"
    padding = ["C" * i for i in range(1, 26)]
    x, y = padding[:2]
    smiles = [keto, enol, unreached, added, hit, *padding]
    keys = dict(zip(smiles, metric_keys(smiles).astype("U14").tolist(), strict=True))
    assert keys[keto] == keys[enol] and len(set(keys.values())) == len(smiles) - 1

    # Real panel order and opaque serving order disagree. The last owner has
    # historical C3 status but is excluded from the exact raw comparison.
    uids = sorted(["owner1", "owner2", "owner3", "owner4"], key=replay.opaque, reverse=True)
    ids = [replay.opaque(u) for u in uids]
    m, empty, c, d = ids
    truth = [keys[s] for s in [keto, unreached, added, hit]]
    exact = pl.DataFrame(
        dict(id=ids, truth_key=truth, key=truth, truth_ik14=truth, masked_c3=[False, False, True, True])
    ).sort("id")
    panel = pl.DataFrame(dict(uid=[*uids, "other"], family=["a", "b", "a", "b", "off"]))
    cells = {
        k: np.array(v, dtype=bool)
        for k, v in {
            "v13_C1C2": [1, 1, 0, 0, 0],
            "c3": [0, 0, 1, 1, 0],
            "v13_C3": [0, 0, 1, 1, 1],
            "all": [1] * 5,
        }.items()
    }
    register = replay.cumulative
    design = register.Design.build(uids, panel["family"].to_numpy()[:4], cells["v13_C1C2"][:4], draws=512)
    scratch = tmp_path / "registry"
    scratch.mkdir()
    initial = np.zeros(design.draws)
    register.initialize(scratch / "history.sqlite", initial)
    monkeypatch.setattr(register, "ROOT", scratch)
    monkeypatch.setattr(register, "load_design", lambda _: (design, {}, initial))
    monkeypatch.setattr(replay, "N", 4)
    monkeypatch.setattr(replay, "population", lambda data: exact)
    monkeypatch.setattr(replay, "roster", lambda data: (panel, cells))
    monkeypatch.setattr(replay, "anchors", lambda data, frame: {"past": np.array([1.0, 0.0, 0.0, 0.0, 1.0])})

    def proposal(smiles, generated=False):
        return (keys[smiles], keys[smiles], generated)

    def row(*first):
        # Include the truth even in padding on the empty and unreached bags.
        return ";".join(([*first] + [s for s in padding if s not in first])[:25])

    support = {
        m: [proposal(x), proposal(keto), ("Z" * 14, keys[enol], False)],
        empty: [],
        c: [proposal(x), proposal(y)],
        d: [proposal(hit, True), proposal(x)],
    }
    raw = {m: row(x, enol), empty: row(unreached), c: row(x, y, added), d: row(hit, x)}
    guesses = {uid: raw[uid] for uid in exact["id"]}
    control = _release(tmp_path / "control", support, guesses, _hash("control"))
    weights = _release(tmp_path / "weights", support, {**guesses, m: row(enol, x)}, _hash("weights"))

    # The duplicate offer already exists in base. Only the unseen one adds
    # support, and both guesses must be present in the signed writer file.
    offers = tmp_path / "offers"
    offers.mkdir()
    pl.DataFrame(dict(molecule_id=[c, c], metric_key=[keys[x], keys[added]])).write_parquet(
        offers / "offers.parquet"
    )
    _save(
        offers / "receipt.json",
        {"outputs": {"offers.parquet": {"sha256": replay.sha(offers / "offers.parquet")}}},
    )
    monkeypatch.setattr(replay, "WRITER", offers)
    monkeypatch.setattr(replay, "WRITER_SHA", replay.sha(offers / "receipt.json"))
    expanded = {**support, c: [*support[c], proposal(added, True)]}
    writer = _release(
        tmp_path / "writer",
        expanded,
        {**guesses, c: row(added, x, y)},
        _hash("control"),
        writer=replay.WRITER_SHA,
    )
    return control, weights, writer


def test_checkpoint_and_writer_grade_real_csv_keys_in_owner_order(releases):
    control, weights, writer = releases
    for trial, is_writer, rr_delta, reach_delta in [
        (weights, False, 0.2125, 0.0),
        (writer, True, 0.075, 0.075),
    ]:
        result = replay.compare(control, trial, writer_treatment=is_writer)
        assert result["cumulative"]["comparisons"] == 1 + int(is_writer)
        assert result["cumulative"]["scores"]["rr"]["delta"] == pytest.approx(rr_delta)
        assert result["intervention"] == ("writer" if is_writer else "weights")
        assert result["allow_promotion"] is False
        assert result["historical_context_only"]["past"] == pytest.approx(0.425)
        for metric, delta in [("rr", rr_delta), ("reach", reach_delta)]:
            grade = result[metric]
            assert grade["n_families"] == 2
            assert grade["counts"] == {"v13_C1C2": 2, "c3": 2, "all": 4}
            assert set(grade["scores"]) == {"v13_C1C2", "c3", "all", "exact"}
            change = grade["contrasts"]["trial - control"]["exact"]
            assert change["delta"] == pytest.approx(delta)
            assert change["ci95"] == pytest.approx([0.0, delta * 2])
        assert result["rr"]["scores"]["exact"]["control"] == pytest.approx(0.2875)
        assert result["reach"]["scores"]["exact"]["control"] == pytest.approx(0.5)
        assert result["runs"]["control"]["padding"] == 94
        assert result["runs"]["trial"]["padding"] == 94 - int(is_writer)
        assert result["runs"]["trial"]["empty_bags"] == 1
        assert result["runs"]["trial"]["n_writer_added"] == int(is_writer)
        json.dumps(result, allow_nan=False)


def _refresh_file_hash(root, name):
    path = root / "release.json"
    manifest = json.loads(path.read_bytes())
    manifest["files"][name] = replay.sha(root / name)
    _save(path, manifest)


def test_csv_rejects_stale_bytes_and_rehashed_alias_duplicates(releases):
    control, weights, _ = releases
    csv = weights / "submission.csv"
    rows = pl.read_csv(csv, infer_schema=False)
    # Two different SMILES at the top of one CSV row have the same metric key.
    rows.with_columns(pl.col("smiles").str.replace("^C=C[(]C[)]O;C;", "C=C(C)O;CC(=O)C;")).write_csv(csv)
    with pytest.raises(ValueError, match="protocol input changed"):
        replay.compare(control, weights)
    _refresh_file_hash(weights, csv.name)
    with pytest.raises(ValueError, match="repeated issued key"):
        replay.compare(control, weights)


def test_writer_rejects_rebound_base_order_and_stale_support(releases):
    control, _, writer = releases
    path = writer / "digests.support.parquet"
    table = pl.read_parquet(path)
    # Exchange two scored base candidates within one group. Counts, proposal
    # sets, empty roster and canonical issued keys still agree.
    changed = pl.concat([table[1:2], table[:1], table[2:]])
    assert changed["id"].equals(table["id"])
    changed.write_parquet(path)
    with pytest.raises(ValueError, match="protocol input changed"):
        replay.compare(control, writer, writer_treatment=True)
    _refresh_file_hash(writer, path.name)
    with pytest.raises(ValueError, match="changed proposal census"):
        replay.compare(control, writer, writer_treatment=True)
    digest_path = writer / "digests.json"
    digest = json.loads(digest_path.read_bytes())
    digest["support_sha256"] = replay.sha(path)
    _save(digest_path, digest)
    _refresh_file_hash(writer, digest_path.name)
    with pytest.raises(ValueError, match="displaced or changed"):
        replay.compare(control, writer, writer_treatment=True)


def test_writer_offer_binding_and_mode_are_mandatory(releases):
    control, weights, writer = releases
    with pytest.raises(ValueError, match="identical proposal policy"):
        replay.compare(control, writer)
    with pytest.raises(ValueError, match="same checkpoint"):
        replay.compare(control, weights, writer_treatment=True)
    (replay.WRITER / "offers.parquet").write_bytes(b"changed")
    with pytest.raises(ValueError, match="protocol input changed"):
        replay.compare(control, writer, writer_treatment=True)
