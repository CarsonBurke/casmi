import json
from pathlib import Path

import polars as pl
import pytest

from casmi import receipt
from scripts.frag_physics.roster import Inputs
from scripts.specworld import prepare_union_native_shard as prep
from scripts.specworld import run_union_native_fold as fold
from scripts.specworld import score_union_forward_v4 as native


def _fixture(tmp_path: Path, monkeypatch, producers=fold.PRODUCERS, *, sampled=True):
    nomination = tmp_path / "nomination"
    preparation = tmp_path / "prepared"
    nominal = nomination / "manifest.json"
    labelled = {}
    cap, formula_limit = (512, 3) if sampled else (128, 5)
    sampling = {"training_sampling": fold.SAMPLING} if sampled else {}
    for number in range(2):
        part = nomination / f"{number:06d}"
        part.mkdir(parents=True)
        candidates = part / "nominations.parquet"
        pl.DataFrame({"qid": [number + 1], "metric_key": ["A" * 14], "isomer_row": [number],
                      "source_rank": [150 + number if sampled else 1]}).write_parquet(candidates)
        row = {"folder": part.name, "source_part": {"number": number, "query_start": number, "query_stop": number + 1},
               "offers": 1, "output": receipt.file_digest(candidates)}
        receipt.write(part / "part.json", row)
        labelled[number] = (row, part, candidates)
    receipt.write(nominal, {"format": fold.NOMINATION, "scope": {"excluded_fold": 0}, "limit": cap,
                            "formula_limit": formula_limit, **sampling, "paired_queries": 2, "queries": 2,
                            "parts": [row for row, _, _ in labelled.values()]})
    registry = pl.DataFrame({"qid": [1, 2]})
    raw = {"bytes": 2, "sha256": "canonical"}
    monkeypatch.setattr(fold, "_owner_roster", lambda data, index: (registry, raw))
    for number, (nominee, source, candidates) in labelled.items():
        out = preparation / f"part-{number:06d}"
        out.mkdir(parents=True)
        owners = out / "owners.parquet"
        pl.DataFrame({"qid": [number + 1]}).write_parquet(owners)
        physical = {"slate": fold._ref(candidates), "query_owners": fold._ref(owners),
                    "drawing_map": {"path": str(tmp_path / "drawings"), "bytes": 0, "sha256": "drawings"},
                    "fit_proof": {"path": str(tmp_path / "epoch"), "bytes": 0, "sha256": "epoch"},
                    "packed_graph": {"kind": "cache_view", "generation": "base",
                                     "rows": {"path": str(tmp_path / "rows"), "bytes": 1, "sha256": "rows"}}}
        requests = {}
        for producer in producers:
            request = out / f"{producer}.json"
            receipt.write(request, {"format": fold.PAIRED_REQUEST, "fold": 0, "checkpoint_scope": "fold_paired",
                                    "producer": producer,
                                    "checkpoint": {"path": str(tmp_path / producer), "bytes": 0, "sha256": producer},
                                    **physical})
            requests[producer] = {"path": request.name, **receipt.file_digest(request)}
        terms = {"owners": 1, "rows": 1, "physical_terms": 2}
        receipt.write(out / "manifest.json", {
            "format": fold.PREPARED, "fold": 0, "part": number, "cap": cap, "checkpoint_scope": "fold_paired",
            **({"formula_limit": 5} if not sampled else sampling), "spectra": {"queries": raw}, **terms,
            "inputs": {str(nominal): receipt.file_digest(nominal), str(candidates): nominee["output"],
                       str(source / "part.json"): receipt.file_digest(source / "part.json")},
            "parts": [{**terms, "requests": requests}],
        })
    return nomination, preparation


@pytest.mark.parametrize("physics_only", [False, True])
@pytest.mark.parametrize("sampled", [True, False])
def test_plan_preserves_signed_candidate_policy_and_complete_serial_order(tmp_path, monkeypatch, physics_only, sampled):
    nomination, prepared = _fixture(tmp_path, monkeypatch, sampled=sampled)
    verified = tmp_path / "plan"
    spec = fold.plan(tmp_path, nomination, prepared, 0, verified, physics_only=physics_only)
    producers = ["physics-v5"] if physics_only else list(fold.PRODUCERS)
    assert set(spec["invariants"]["checkpoints"]) == set(producers)
    assert [row["number"] for row in spec["parts"]] == [0, 1]
    assert [row["physical_terms"] for row in spec["parts"]] == [2, 2]
    if sampled:
        assert spec["training_sampling"]["max_emitted"] == 40
    else:
        assert spec["training_sampling"] is None
        assert (spec["formula_limit"], spec["cap"]) == (5, 128)
    scored = tmp_path / "scores"
    calls = []

    def fake_session(data, path, out):
        assert out.name not in calls
        calls.append(out.name)
        requests = json.loads(path.read_text())["requests"]
        session = {"format": fold.SESSION, "producer_fold": [out.name, 0, True], "plan": fold._ref(path),
                   "parts": [{"request": request} for request in requests]}
        out.mkdir()
        receipt.write(out / "manifest.json", session)
        return session

    monkeypatch.setattr(fold, "_producer_session", fake_session)
    result = fold._score_fold(tmp_path, verified / "manifest.json", scored)
    assert calls == producers
    assert len(result["parts"]) == 2
    for i, row in enumerate(result["parts"]):
        for producer, ref in row["producers"].items():
            doc = json.loads(Path(ref["path"]).read_text())
            assert doc["producer_fold"] == [producer, 0, True]
            assert len(doc["parts"]) == 1
            assert f"part-{i:06d}" in doc["parts"][0]["request"]["path"]
    assert fold._score_fold(tmp_path, verified / "manifest.json", scored) == result
    assert calls == producers
    split = Path(result["parts"][0]["producers"][producers[0]]["path"])
    split.write_text("changed")
    with pytest.raises(ValueError, match="digest|integrity|receipt"):
        fold._score_fold(tmp_path, verified / "manifest.json", scored)


def test_exact_top5_nomination_rejects_a_gap_in_issued_ranks(tmp_path, monkeypatch):
    root, _ = _fixture(tmp_path, monkeypatch, sampled=False)
    manifest, _, issued = prep._nomination(root, 0, 128, Inputs())
    assert prep.fold_candidate_width(manifest) == 128
    assert issued["qid"].to_list() == [1]
    part = manifest["parts"][0]
    slot = root / part["folder"]
    path = slot / "nominations.parquet"
    pl.read_parquet(path).with_columns(source_rank=pl.lit(2)).write_parquet(path)
    part["output"] = receipt.file_digest(path)
    receipt.write(slot / "part.json", part)
    receipt.write(root / "manifest.json", manifest)
    with pytest.raises(ValueError, match="contiguous source ranks"):
        prep._nomination(root, 0, 128, Inputs())


def test_physics_only_preparation_cannot_feed_a_dual_plan(tmp_path, monkeypatch):
    nomination, prepared = _fixture(tmp_path, monkeypatch, ("physics-v5",))
    with pytest.raises(ValueError, match="selected likelihood producer"):
        fold.plan(tmp_path, nomination, prepared, 0, tmp_path / "dual")
    spec = fold.plan(tmp_path, nomination, prepared, 0, tmp_path / "physics", physics_only=True)
    assert set(spec["sessions"]) == {"physics-v5"}


def test_plan_rejects_missing_part_or_unsampled_width(tmp_path, monkeypatch):
    nomination, prepared = _fixture(tmp_path, monkeypatch)
    part = prepared / "part-000001/manifest.json"
    spec = json.loads(part.read_text())
    part.unlink()
    with pytest.raises(ValueError, match="missing"):
        fold.plan(tmp_path, nomination, prepared, 0, tmp_path / "plan")
    changed = {**spec, "cap": 40}
    receipt.write(part, changed)
    with pytest.raises(ValueError, match="Top32"):
        fold.plan(tmp_path, nomination, prepared, 0, tmp_path / "plan")


def test_verify_completed_native_part_before_resume(tmp_path):
    request = tmp_path / "request.json"
    receipt.write(request, {"format": native.PAIRED_REQUEST, "producer": "forward-v4.0", "fold": 1})
    counted, scored = tmp_path / "count", tmp_path / "score"
    counted.mkdir()
    scored.mkdir()
    edge_file = counted / "edges.npz"
    edge_file.write_bytes(b"count data")
    score_file = scored / "scores.parquet"
    score_file.write_bytes(b"score data")
    common = {"producer": "forward-v4.0", "fold": 1, "matching_law": "monoisotopic",
              "inputs": {"request": receipt.file_digest(request)}}
    receipt.write(counted / "manifest.json",
                  {"format": native.PAIRED_COUNTS, "counts": {"archive": fold._ref(edge_file)}, **common})
    receipt.write(scored / "manifest.json", {"format": native.PAIRED_SCORED, **common,
                                            "counts_receipt": fold._ref(counted / "manifest.json"),
                                            "outputs": {"scores": receipt.file_digest(score_file)}})
    assert native._check_sealed_part(request, counted, scored) == ("forward-v4.0", 1, "fold_paired")
    score_file.write_bytes(b"changed")
    with pytest.raises(ValueError, match="differs from its receipt"):
        native._check_sealed_part(request, counted, scored)
