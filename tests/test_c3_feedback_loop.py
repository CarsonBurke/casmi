from shutil import copyfile
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from casmi import receipt
from casmi.aligned.feedback_contract import read_json, verify_preference_pack, verify_writer_release
from casmi.denovo.tokens import Vocab
from casmi.inverse.annotate import formula_counts
from scripts.editsearch import c3_feedback_loop as loop


def _release(tmp_path, inputs):
    refs = {}
    for name in ("guard_keys", "guard_rows"):
        path = inputs / name
        path.write_text(name)
        refs[name] = path
    panes = inputs / "panels.json"
    blockers = {name: receipt.file_digest(refs[name]) for name in ("guard_keys", "guard_rows")}
    receipt.write(panes, {"outputs": blockers})
    refs["c3"] = inputs / "manifest.json"
    receipt.write(refs["c3"], {"inputs": {panes.name: receipt.file_digest(panes)}})
    refs["fit_guard"] = tmp_path / "fit_guard.json"
    names = ("s_role.npy", "prior_held.npy", "molecules.parquet", "queries.parquet")
    for name in names:
        (tmp_path / name).touch()
    receipt.write(refs["fit_guard"], {
        "cohort_sha256": "sealed-cohort", "inputs": blockers,
        "overlays": {name: receipt.file_digest(tmp_path / name) for name in names},
    })
    refs["checkpoint"] = tmp_path / "checkpoint.pt"
    refs["checkpoint"].write_text("checkpoint")
    status = tmp_path / "status.json"
    receipt.write(status, {"step": 4, "steps": 4, "done": True, "culled": False})
    refs["training_receipt"] = tmp_path / "training_receipt.json"
    receipt.write(refs["training_receipt"], {
        "format": "c3-writer-training-receipt-v1", "recipe": {"steps": 4, "synth": ""},
        "ancestry": {"from_scratch": True}, "selection": {"best_step": 2},
        "completion": {"final_step": 4, "expected_steps": 4, "done": True, "culled": False,
                       "status_json": receipt.file_digest(status), "last_pt": {"sha256": "last"}},
    })
    refs["analog_guard"] = tmp_path / "analog.json"
    audit = {field: 0 for field in ("guarded_train_scans_in_cc", "forbidden_keys_in_clean_lib",
                                     "train_nb_embargo_hits", "eval_analogs_embargo_hits")}
    receipt.write(refs["analog_guard"], {"pack_cohort_sha256": "sealed-cohort",
        **{f"{key}_sha256": value["sha256"] for key, value in blockers.items()},
        "audit": audit | {"legacy_v1_v2_used": False}})
    release = tmp_path / "release.json"
    receipt.write(release, {
        "format": "c3-writer-release-v1", "paths": {k: str(p) for k, p in refs.items()},
        "inputs": {k: receipt.file_digest(p) for k, p in refs.items()},
        "config": {"scope": "joint-key-series-copy", "cohort_sha256": "sealed-cohort", "context": 4},
    })
    return release, refs


def test_writer_release_checks_live_hashes_and_fit_cohort(tmp_path):
    release, bindings = _release(tmp_path, tmp_path)
    assert verify_writer_release(release)["checkpoint"] == bindings["checkpoint"]
    bindings["guard_rows"].write_text("different copy veto")
    with pytest.raises(ValueError, match="Content differs"):
        verify_writer_release(release)


@pytest.mark.parametrize(("setting", "expected"), [("partial", "full registered fit"), ("legacy", "teacher ancestry")])
def test_writer_rejects_partial_fit_and_legacy_synthetic_lineage(tmp_path, setting, expected):
    release, paths = _release(tmp_path, tmp_path)
    train = paths["training_receipt"]
    attestation = read_json(train)
    if setting == "partial":
        attestation["completion"]["final_step"] = 2
    else:
        attestation["recipe"]["synth"] = "data/aligned/synth2"
    receipt.write(train, attestation)
    manifest = read_json(release)
    manifest["inputs"]["training_receipt"] = receipt.file_digest(train)
    receipt.write(release, manifest)
    with pytest.raises(ValueError, match=expected):
        verify_writer_release(release)


def test_preference_admission_requires_signed_fit_reward_generation(tmp_path):
    release, refs = _release(tmp_path, tmp_path)
    base = receipt.file_digest(release)
    cohort = tmp_path / "cohort.json"
    rewards = tmp_path / "reward.json"
    pack = tmp_path / "packed.npz"
    pack.touch()
    receipt.write(cohort, {"config": {"scope": "fit"}, "inputs": {
        "writer_release": base, **{k: receipt.file_digest(refs[k]) for k in ("guard_keys", "guard_rows")},
    }})
    for scope in ("held", "fit"):
        receipt.write(rewards, {"config": {"scope": scope, "independent": True}, "inputs": {"fit_cohort": receipt.file_digest(cohort)}})
        receipt.write(tmp_path / "pack.json", {"format": "c3-preference-pack-v1", "config": {"scope": "fit"},
            "paths": {"fit_cohort": cohort.name, "verifier_receipt": rewards.name},
            "inputs": {"writer_release": base, "fit_cohort": receipt.file_digest(cohort),
                       "verifier_receipt": receipt.file_digest(rewards)},
            "outputs": {pack.name: receipt.file_digest(pack)}})
        if scope == "held":
            with pytest.raises(ValueError, match="fit-only"):
                verify_preference_pack(tmp_path, release)
        else:
            assert verify_preference_pack(tmp_path, release)["pack"] == pack


def _tape(root, lane, vocab, context_path, inputs, *, parent=None):
    root.mkdir()
    chars = [vocab.encode("CCO"), vocab.encode("COC"), vocab.encode("CCO")]
    chars[2][2] = vocab.pad
    body = root / "draws.npz"
    np.savez(body, qids=np.array([4]), ids=np.ascontiguousarray([chars], np.uint8),
             score_cond=np.array([[-3, -4, -1]], np.float32), done=np.ones((1, 3), bool),
             parent_present=np.array([parent is not None]), n_measured=np.array([1]))
    refs = {"queries": inputs / "queries.parquet", "c3": inputs / "manifest.json", "context": context_path,
            "writer_release": inputs / "release.json"}
    if parent is not None:
        refs["parents"] = parent / "parents.json"
    frame = receipt.receipt(refs, {
        "draws": 3, "lane": lane, "pool": "z_np", "vocab": vocab.tokens, "active": 1,
        "seed_policy": "per-qid-and-pass-v1",
    })
    frame.update(format=loop.DECODE_FORMAT, outputs={body.name: receipt.file_digest(body)})
    receipt.write(root / "draws.json", frame)


def test_matched_round_ledger_preserves_invalid_attempts_and_inactive_queries(monkeypatch, tmp_path):
    monkeypatch.setattr(loop, "grant", lambda: 1)
    monkeypatch.setattr("rdkit.RDLogger.DisableLog", lambda *_: None)
    queries = pl.DataFrame({
        "panel": ["clean_z", "clean_z"], "qid": [4, 6], "pool": ["z_np", "z_np"],
        "formula": ["C2H6O", "C2H6O"], "spectra": [[0], []],
    })
    monkeypatch.setattr(loop, "load_seed_pools", lambda _: SimpleNamespace(
        queries=queries, guard_keys=pl.DataFrame(schema={"mkey": pl.String})
    ))
    monkeypatch.setattr(loop, "verify_writer_release", lambda _: {"c3": tmp_path / "manifest.json"})
    queries.write_parquet(tmp_path / "queries.parquet")
    for name in ("manifest.json", "release.json"):
        (tmp_path / name).touch()
    vocab = Vocab.build({"C", "O"})
    context = tmp_path / "context"
    context.mkdir()
    np.savez(context / "context.npz", qids=np.array([4, 6]), spectra=np.array([[0], [-1]]),
             lib_rows=np.array([[17], [-1]]), formula=formula_counts(queries["formula"].to_list()))
    path = context / "context.json"
    receipt.write(path, {"config": {"output": receipt.file_digest(context / "context.npz")}})
    parent = tmp_path / "parents"
    samples = tmp_path / "round1"
    _tape(samples, "round1", vocab, path, tmp_path)
    first = tmp_path / "first"
    loop.ledger(SimpleNamespace(tapes=[samples], inputs=tmp_path, parents=None, context=context, out=first, round1_ledger=None))
    valid = pl.read_parquet(first / "candidates.parquet")
    assert set(valid["smiles"]) == {"CCO", "COC"}
    scores = tmp_path / "scores"
    scores.mkdir()
    copyfile(first / "candidates.parquet", scores / "candidates.parquet")
    scored = valid.select(*loop.DRAWING).with_columns(
        spectral=(pl.col("smiles") == "COC").cast(pl.Float64),
        explained=(pl.col("smiles") == "COC").cast(pl.Float64),
    )
    scored.write_parquet(scores / "scores.parquet")
    receipt.write(scores / "scores.json", {
        "inputs": {"draws": receipt.file_digest(first / "draws.json")},
        "outputs": {p.name: receipt.file_digest(p) for p in scores.iterdir()},
        "config": {"independent": True},
    })
    loop.choose(SimpleNamespace(inputs=tmp_path, release=tmp_path / "release.json", ledger=first,
                                round1=samples, scores=scores, out=parent))
    chosen = dict(pl.read_parquet(parent / "parents.parquet").select("lane", "smiles").iter_rows())
    assert chosen == {"writer": "CCO", "verifier": "COC"}
    paths = [samples]
    for lane in loop.ROUND2:
        paths.append(tmp_path / lane)
        _tape(paths[-1], lane, vocab, path, tmp_path, parent=parent if lane != "empty" else None)
    final = tmp_path / "final"
    loop.ledger(SimpleNamespace(tapes=paths, inputs=tmp_path, parents=parent, context=context, out=final, round1_ledger=first))
    attempts = pl.read_parquet(final / "attempts.parquet")
    assert len(attempts) == 12 and attempts["mkey"].null_count() == 4
    exact = []
    for lane, loc in zip(loop.TAPES, paths, strict=True):
        _, tape = loop.open_tape(loc, lane)
        exact.extend(loop._attempts(
            (4, lane, "C2H6O", tape["ids"][0], tape["score_cond"][0], tape["done"][0])))
    assert attempts.equals(pl.DataFrame(exact, schema=loop.ATTEMPTS, orient="row"))
    assert pl.read_parquet(final / "inactive.parquet")["qid"].to_list() == [6]
    assert len(pl.read_parquet(final / "candidates.parquet")) == 2
    assert len(pl.read_parquet(final / "parents.parquet")) == 2
    assert read_json(final / "draws.json")["config"]["round2_draws"] == 3


def test_bulk_keys_reuse_certified_drawings_and_mask_unkeyable_attempts(monkeypatch):
    visits = []

    class Keys:
        def keys(self, smiles, workers):
            visits.extend(smiles)
            return np.asarray([b""] * len(smiles), dtype="S14")

    monkeypatch.setattr("casmi.chem.MetricKeys", Keys)
    def rows(keys, smiles, lane):
        return pl.DataFrame([("clean_z", 4, lane, i, key, s, "CH4", s, -2.)
                             for i, (key, s) in enumerate(zip(keys, smiles, strict=True))],
                             schema=loop.ATTEMPTS, orient="row")

    previous = rows(["inherited"], ["C"], "round1")
    proposed = rows([None, None, None], ["C", "bad-key", "bad-key"], "writer")
    result = loop._key_drawings(proposed, previous)
    assert visits == ["bad-key"]
    assert result["draw"].to_list() == [0, 1, 2]
    assert result["mkey"].to_list() == ["inherited", None, None]
    assert result.select("smiles", "formula", "ik14", "writer").tail(2).rows() == [(None,) * 4] * 2


def test_v3_release_refuses_the_old_measured_donor_tape(tmp_path):
    guard = tmp_path / "fit_guard.json"
    release = tmp_path / "release.json"
    proof = {"v3_proof": {"sha256": "closed"}}
    receipt.write(guard, {"inputs": {"v3_copy_closure": proof}})
    receipt.write(release, {"checkpoint": "sealed"})
    stamp = {"config": {"v3_copy_closure": proof},
             "inputs": {"writer_release": receipt.file_digest(release)}}
    loop._check_context_closure(stamp, {"fit_guard": guard}, release)
    with pytest.raises(ValueError, match="V3 copy closure"):
        loop._check_context_closure({"config": {}, "inputs": {}}, {"fit_guard": guard}, release)
