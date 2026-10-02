import pytest


@pytest.fixture(autouse=True)
def _private_caches(tmp_path, monkeypatch):
    """Tests never read or extend the repository's cross-run caches (`casmi.cache`)."""
    import casmi.chem as chem
    import casmi.eval.candidates as candidates
    import casmi.generate.pipeline as pipeline
    import casmi.inverse.data as inverse_data

    cache = tmp_path / "cache"
    monkeypatch.setattr(candidates, "KEY_CACHE", cache / "metric_keys")
    monkeypatch.setattr(pipeline, "IDENTITY_CACHE", cache / "identities")
    monkeypatch.setattr(pipeline, "EDIT_CACHE", cache / "edit_products")
    monkeypatch.setattr(inverse_data, "CACHE", cache)
    monkeypatch.setattr(chem, "CACHE", cache)
