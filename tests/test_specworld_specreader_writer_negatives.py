import numpy as np

from scripts.specworld.specreader_writer_negatives import CAP, DRAWS, resolve_part


def test_writer_rank_filters_truth_blocked_duplicate_and_wrong_formula():
    qids = np.array([17])
    ids = np.arange(DRAWS, dtype=np.uint8).reshape(1, DRAWS, 1)
    complete = np.ones((1, DRAWS), dtype=bool)
    complete[0, 3] = False
    score = -np.arange(DRAWS, dtype=np.float32).reshape(1, DRAWS)
    score[0, 5] = np.nan
    records = [(f"KEY{i}", f"SMILES{i}", "C2H6O") for i in range(DRAWS)]
    records[0] = ("TRUTH", "TRUTH_ALIAS", "C2H6O")
    records[1] = ("BLOCKED", "BLOCKED_ALIAS", "C2H6O")
    records[2] = ("FIRST", "FIRST_SMILES", "C2H6O")
    records[4] = ("FIRST", "SECOND_SMILES", "C2H6O")
    records[6] = ("WRONG", "OTHER_FORMULA", "C2H4O")

    offers, stats = resolve_part(
        qids, ids, complete, score, ["TRUTH"], ["C2H6O"], {"BLOCKED"},
        lambda rows: [records[int(row[0])] for row in rows],
    )

    assert len(offers) == CAP
    assert offers[0] == (17, "FIRST", "FIRST_SMILES", "C2H6O", 1, -2.0)
    assert [offer[1] for offer in offers[1:]] == [f"KEY{i}" for i in range(7, 14)]
    assert [offer[4] for offer in offers] == list(range(1, CAP + 1))
    assert stats == {"complete_draws": DRAWS - 1, "finite_draws": DRAWS - 2, "checked_draws": DRAWS - 2}


def test_writer_bridge_preserves_cached_draws_and_exact_owner_denominator(tmp_path):
    import polars as pl

    from casmi import receipt
    from scripts.specworld.specreader_writer_fallback import FALLBACK_FORMAT, bridge
    from scripts.specworld.specreader_writer_negatives import DRAW_FORMAT, ROUTES

    base, fallback, out = (tmp_path / name for name in ("base", "fallback", "out"))
    for folder in (base, fallback, out):
        folder.mkdir()
    schema = {"qid": pl.Int64, "fold": pl.UInt8, "truth_key": pl.String, "writer_owner": pl.UInt32,
              "formula": pl.String, "spectra": pl.List(pl.Int64)}
    pl.DataFrame([(5, 0, "MISS", None, None, None), (8, 0, "CACHE", 7, "C", [123])],
                 schema=schema, orient="row").write_parquet(base / "owners.parquet")
    pl.DataFrame([(2, 1, "OTHER", None, "O", [22]), (5, 0, "MISS", None, "N", [39])],
                 schema=schema, orient="row").write_parquet(fallback / "owners.parquet")
    old_tokens = base / "part-00000_w0p00.npz"
    old_tokens.write_bytes(b"original")
    extra_tokens = fallback / "missing_w0p00.npz"
    np.savez(extra_tokens, qids=np.array([2, 5]), ids=np.array([[10], [20]]))
    inputs = {str(tmp_path / ROUTES / "manifest.json"): receipt.file_digest(old_tokens)}
    checkpoint = {"sha256": "same", "bytes": 10}
    common = {"checkpoint": checkpoint, "inputs": inputs, "draws_per_owner": DRAWS}
    receipt.write(base / "manifest.json", common | {
        "format": DRAW_FORMAT, "profile_size": 0, "owners": 2, "fold": 0,
        "outputs": {"owners.parquet": receipt.file_digest(base / "owners.parquet")},
        "parts": {old_tokens.name: {"file": receipt.file_digest(old_tokens)}},
    })
    receipt.write(fallback / "manifest.json", common | {
        "format": FALLBACK_FORMAT,
        "outputs": {name: receipt.file_digest(fallback / name) for name in ("owners.parquet", extra_tokens.name)},
    })

    report = bridge(base, fallback, out)
    assert report["owners_with_pack_scans"] == 2
    assert report["added_raw_owners"] == 1
    assert (out / old_tokens.name).resolve() == old_tokens
    completed = pl.read_parquet(out / "owners.parquet")
    assert completed.select("qid", "scan_reference").rows() == [(8, "writer-pack"), (5, "v4-raw")]
    with np.load(out / "zz-fallback_w0p00.npz", allow_pickle=False) as tape:
        assert tape["qids"].tolist() == [5]
        assert tape["ids"].tolist() == [[20]]


def test_writer_batching_is_exactly_the_individual_piece_resolution(tmp_path):
    from casmi import receipt
    from scripts.frag_physics.roster import Inputs
    from scripts.specworld.specreader_writer_negatives import draw_batches

    ids = np.arange(DRAWS, dtype=np.uint8).reshape(1, DRAWS, 1)
    done = np.ones((1, DRAWS), dtype=bool)
    scores = -np.arange(DRAWS, dtype=np.float32).reshape(1, DRAWS)
    pieces = {}
    expected = []

    def resolve_draws(tokens):
        return [(f"KEY{int(draw[0])}", f"SMILES{int(draw[0])}", "C") for draw in tokens]

    for qid in (7, 3):
        name = f"part-{qid:05d}.npz"
        np.savez(tmp_path / name, qids=[qid], ids=ids, done=done, score_cond=scores)
        pieces[name] = {"file": receipt.file_digest(tmp_path / name)}
        offers, _ = resolve_part(np.array([qid]), ids, done, scores, ["KEY2"], ["C"], {"KEY0"}, resolve_draws)
        expected.extend(offers)

    [(qids, ids, done, scores)] = list(draw_batches(tmp_path, pieces, Inputs()))
    assert qids.tolist() == [3, 7]
    offers, _ = resolve_part(qids, ids, done, scores, ["KEY2"] * 2, ["C"] * 2, {"KEY0"}, resolve_draws)
    assert sorted(offers) == sorted(expected)
