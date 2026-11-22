"""An initialiser must have been kept from what the run it starts is kept from."""

import json

import numpy as np
import polars as pl
import pytest
import torch
from torch import nn

from casmi.forward import train as forward_train
from casmi.holdout import ROOT, binding_changes, held_out_keys, key_digest, require_kept_from, split_binding
from casmi.inverse import pretrain
from casmi.inverse.train import InverseTrainConfig, init_graph_tower, kept_from, trained_negatives


def write_split(path, held_out=(1, 3), queries=("KEYB", "KEYD", "KEYE")):
    path.mkdir(parents=True)
    np.save(path / "train_excluded_mols.npy", np.array(held_out, np.int64))
    np.save(path / "train_excluded_spectra.npy", np.array([7, 9], np.int64))
    np.save(path / "val_spectra.npy", np.array([11, 12, 13], np.int64))
    pl.DataFrame({"qid": np.arange(len(queries)), "key": list(queries)}).write_parquet(path / "queries.parquet")
    return path


@pytest.fixture
def corpus(tmp_path):
    path = tmp_path / "structures.parquet"
    pl.DataFrame({"mol_id": np.arange(5, dtype=np.uint32), "key": ["KEYA", "KEYB", "KEYC", "KEYD", "KEYE"]}).write_parquet(path)
    return path



def test_held_out_keys_are_every_query_key_and_every_excluded_molecule_key(tmp_path, corpus):
    # KEYA is a C1 query (its molecule is not excluded); KEYB a query whose molecule is; KEYD an excluded molecule no
    # query holds. KEYC and KEYE stay trainable.
    splits = write_split(tmp_path / "splits", held_out=(1, 3), queries=("KEYB", "KEYA", "KEYB"))
    assert held_out_keys(splits, corpus).tolist() == ["KEYA", "KEYB", "KEYD"]

def checkpoints(tmp_path, binding, splits="data/splits"):
    """A pretraining and a forward checkpoint of one tiny tower graph, trained under `binding` (None: written
    before checkpoints carried one)."""
    graph = nn.Linear(2, 2)
    extra = {} if binding is None else {"split_binding": binding}
    pretrain, forward = tmp_path / "pretrain.pt", tmp_path / "forward.pt"
    torch.save({"tower": Tower().state_dict(), "config": {"splits": splits}, **extra}, pretrain)
    torch.save({"model": {f"mol.{k}": v for k, v in graph.state_dict().items()} | {"mol.global_tok": torch.zeros(2)},
                "config": {"splits": splits}, "step": 5, **extra}, forward)
    return pretrain, forward


class Tower(nn.Module):
    def __init__(self):
        super().__init__()
        self.graph = nn.Linear(2, 2)


def test_bound_initialisers_load_only_under_their_own_split(tmp_path, corpus):
    run = split_binding(write_split(tmp_path / "splits"), structures=corpus)
    pretrain, _ = checkpoints(tmp_path, run)
    init_graph_tower(Tower(), pretrain, "data/splits", run)
    other = split_binding(write_split(tmp_path / "other", held_out=(1, 2)), structures=corpus)
    with pytest.raises(ValueError, match="was kept from other held-out data; differs in ") as refused:
        init_graph_tower(Tower(), pretrain, "data/splits", other)
    assert set(str(refused.value).split("differs in ")[1].split(", ")) == {"held_out", "splits.train_excluded_mols.npy"}
    # A path names a directory, not its contents: an equal split elsewhere passes.
    init_graph_tower(Tower(), pretrain, "data/elsewhere", run)


def test_renumbered_corpus_changes_held_out_identity(tmp_path, corpus):
    splits = write_split(tmp_path / "splits")
    run = split_binding(splits, structures=corpus)
    pretrain, _ = checkpoints(tmp_path, run)
    renumbered = tmp_path / "renumbered.parquet"
    pl.read_parquet(corpus).with_columns(pl.col("key").shift(1, fill_value="KEYE")).write_parquet(renumbered)
    with pytest.raises(ValueError, match="differs in held_out$"):
        init_graph_tower(Tower(), pretrain, "data/splits", split_binding(splits, structures=renumbered))


def test_negatives_must_be_unseen_or_seen_under_the_runs_exclusions(tmp_path, corpus):
    splits = write_split(tmp_path / "splits")
    manifest = tmp_path / "exclusions.json"
    manifest.write_text("{}")
    corrected = split_binding(splits, manifest, structures=corpus)
    # Pretraining saw decoys under MoleculeData's held-out-key masks alone: not clean for a corrected run.
    pretrain, forward = checkpoints(tmp_path, split_binding(splits, structures=corpus))
    with pytest.raises(ValueError, match="negatives under other exclusions"):
        init_graph_tower(Tower(), pretrain, "data/splits", corrected)
    # A forward model trains on no negatives at all.
    _, forward = checkpoints(tmp_path, split_binding(splits, negatives=False, structures=corpus))
    tower = Tower()
    init_graph_tower(tower, forward, "data/splits", corrected)
    assert torch.equal(tower.graph.weight, torch.load(forward)["model"]["mol.weight"])


def test_unbound_checkpoints_are_checked_on_what_they_record(tmp_path, corpus):
    splits = write_split(tmp_path / "splits")
    run = split_binding(splits, structures=corpus)
    # The audit's reproduction: a pretraining checkpoint of other splits used to load unchecked.
    pretrain, forward = checkpoints(tmp_path, None, splits="WRONG-SPLITS")
    for ckpt in (pretrain, forward):
        with pytest.raises(ValueError, match="trained on WRONG-SPLITS, not data/splits"):
            init_graph_tower(Tower(), ckpt, "data/splits", run)
    pretrain, forward = checkpoints(tmp_path, None)
    init_graph_tower(Tower(), pretrain, "data/splits", run)
    init_graph_tower(Tower(), forward, "data/splits", run)
    manifest = tmp_path / "exclusions.json"
    manifest.write_text("{}")
    corrected = split_binding(splits, manifest, structures=corpus)
    with pytest.raises(ValueError, match="negatives under other exclusions"):
        init_graph_tower(Tower(), pretrain, "data/splits", corrected)
    init_graph_tower(Tower(), forward, "data/splits", corrected)


def manifest(tmp_path, name, keys):
    """A ranking manifest whose development queries have metric keys `keys`."""
    queries = tmp_path / f"{name}_dev.parquet"
    pl.DataFrame({"qid": np.arange(len(keys)), "key": list(keys)}).write_parquet(queries)
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps({"status": "ready", "inputs": {"dev_queries": {"path": str(queries)}}}))
    return path


def test_trainers_bind_what_they_were_kept_from(tmp_path, corpus):
    splits = write_split(tmp_path / "splits")
    exclusions = tmp_path / "exclusions.json"
    exclusions.write_text("{}")
    dev = manifest(tmp_path, "dev", ["KEYD", "KEYB"])
    # Pretraining draws decoys under the held-out-key masks; its checkpoint records it.
    jepa = nn.Module()
    jepa.tower = Tower()
    cfg = pretrain.PretrainConfig(splits=str(splits))
    record = pretrain.tower_record(jepa, cfg, pretrain.kept_from(cfg, corpus), 7, {"val_loss": 1.0})
    assert record["split_binding"] == split_binding(splits, structures=corpus)
    assert record["split_binding"]["negatives"] == "" and record["split_binding"]["selected_on"] is None
    # A forward run sees no negatives; a ranking manifest picks its weights on its development queries.
    fwd = forward_train.TrainConfig(splits=str(splits), ranking_manifest=str(dev))
    record = forward_train.model_record({}, fwd, forward_train.BatchShape(*range(1, 13)), forward_train.Progress(9, 4),
                                        forward_train.kept_from(fwd, corpus), weights="ema")
    assert record["split_binding"] == split_binding(splits, negatives=False, selection=dev, structures=corpus)
    assert record["split_binding"]["selected_on"] == key_digest(["KEYB", "KEYD"])
    assert (record["step"], record["batches"], record["weights"]) == (9, 4, "ema")
    # An inverse run binds its exclusions and manifest; before bindings its config said which exclusions it used.
    inv = InverseTrainConfig(splits=str(splits), negative_exclusions=str(exclusions), ranking_manifest=str(dev))
    assert kept_from(inv, corpus) == split_binding(splits, exclusions, selection=dev, structures=corpus)
    assert trained_negatives(tmp_path / "x.pt", {"negative_exclusions": str(exclusions)}) == kept_from(inv, corpus)["negatives"]
    assert trained_negatives(tmp_path / "x.pt", {}) == ""
    with pytest.raises(ValueError, match="x.pt trained under negative exclusions .* cannot be read now"):
        trained_negatives(tmp_path / "x.pt", {"negative_exclusions": str(tmp_path / "gone.json")})
    # A check that does not compare selection does not read the manifest.
    gone = InverseTrainConfig(splits=str(splits), ranking_manifest=str(tmp_path / "gone.json"))
    assert kept_from(gone, corpus, selection=False)["selected_on"] is None


def test_initialisers_picked_on_evaluation_queries_start_only_runs_picked_on_them(tmp_path, corpus):
    splits = write_split(tmp_path / "splits")
    dev = manifest(tmp_path, "dev", ["KEYB"])
    picked = split_binding(splits, negatives=False, selection=dev, structures=corpus)
    _, forward = checkpoints(tmp_path, picked)
    with pytest.raises(ValueError, match="picked on development queries"):
        init_graph_tower(Tower(), forward, "data/splits", split_binding(splits, structures=corpus))
    # The same development queries under another manifest: the run's own selection.
    init_graph_tower(Tower(), forward, "data/splits",
                     split_binding(splits, selection=manifest(tmp_path, "copy", ["KEYB"]), structures=corpus))
    with pytest.raises(ValueError, match="picked on development queries"):
        init_graph_tower(Tower(), forward, "data/splits",
                         split_binding(splits, selection=manifest(tmp_path, "other", ["KEYD"]), structures=corpus))
    # Evaluating it on the run's held-out data inherits no choice of weights.
    state = torch.load(forward, weights_only=False)
    require_kept_from(forward, state, split_binding(splits, structures=corpus), "data/splits", None, selection=False)
    # Before bindings, the recorded ranking manifest says how a checkpoint was picked.
    _, legacy = checkpoints(tmp_path, None)
    state = torch.load(legacy, weights_only=False)
    state["config"]["ranking_manifest"] = str(dev)
    with pytest.raises(ValueError, match="picked on development queries"):
        require_kept_from(legacy, state, split_binding(splits, structures=corpus), "data/splits", None)
    require_kept_from(legacy, state, picked, "data/splits", None)


def test_selection_unrecorded_in_a_binding_is_read_from_the_config(tmp_path, corpus):
    splits = write_split(tmp_path / "splits")
    dev = manifest(tmp_path, "dev", ["KEYB"])
    early = split_binding(splits, negatives=False, structures=corpus)
    del early["selected_on"]  # bindings of 2026-10-24
    _, forward = checkpoints(tmp_path, early)
    state = torch.load(forward, weights_only=False)
    state["config"]["ranking_manifest"] = str(dev)
    with pytest.raises(ValueError, match="picked on development queries"):
        require_kept_from(forward, state, split_binding(splits, structures=corpus), "data/splits", None)
    require_kept_from(forward, state, split_binding(splits, selection=dev, structures=corpus), "data/splits", None)
    # Its manifest is read as it is now; one that is gone refuses, naming the checkpoint.
    state["config"]["ranking_manifest"] = str(tmp_path / "gone.json")
    with pytest.raises(ValueError, match="forward.pt was picked by ranking manifest .* cannot be read now"):
        require_kept_from(forward, state, split_binding(splits, structures=corpus), "data/splits", None)


def test_unbound_split_paths_compare_as_directories(tmp_path, corpus):
    run = split_binding(write_split(tmp_path / "splits"), structures=corpus)
    pretrain, _ = checkpoints(tmp_path, None, splits="./data/splits/")
    init_graph_tower(Tower(), pretrain, "data/splits", run)
    init_graph_tower(Tower(), pretrain, str(ROOT / "data/splits"), run)
    with pytest.raises(ValueError, match="trained on ./data/splits/, not data/splits_v1"):
        init_graph_tower(Tower(), pretrain, "data/splits_v1", run)


def test_resumed_checkpoints_carry_the_runs_binding(tmp_path, corpus):
    splits = write_split(tmp_path / "splits")
    run = split_binding(splits, negatives=False, structures=corpus)
    assert binding_changes({"split_binding": dict(run)}, run) == []
    assert binding_changes({}, run) == []  # written before bindings: its config and shape are what resume checks
    early = {k: v for k, v in run.items() if k != "selected_on"}
    assert binding_changes({"split_binding": early}, run) == []
    other = split_binding(write_split(tmp_path / "other", held_out=(1, 2)), negatives=False, structures=corpus)
    assert set(binding_changes({"split_binding": other}, run)) == {"held_out", "splits.train_excluded_mols.npy"}
    picked = split_binding(splits, negatives=False, selection=manifest(tmp_path, "dev", ["KEYB"]), structures=corpus)
    assert binding_changes({"split_binding": picked}, run) == ["selected_on"]
