"""One stable simultaneous assignment, with the original metric spelling deciding origin."""

from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from scripts.discovery.v13_compass import assign


def case():
    # First and third rows are two drawings of key 0, the later one has the opposite origin.
    anchor = 10.0 - 0.125 * np.arange(15)[None, :]
    scores = np.insert(anchor[0], 2, 9.82)
    source = np.insert(np.arange(15), 2, 0)
    head = SimpleNamespace(anchor=anchor, qids=np.array([50]), source=source, rows=np.arange(len(scores)))
    slots = pl.DataFrame(
        dict(
            member=[False, True, True, True] + [False] * 12,
            written=[False, False, False, True] + [False] * 12,
        )
    )
    return slots, scores, head, np.zeros_like(anchor), np.ones(1, bool)


def test_earliest_representative_and_written():
    slots, scores, head, weak, valid = case()
    delta = assign(slots, scores, head, weak, valid)
    assert delta.tolist() == [-0.125, 0.125, -0.125] + [0.0] * 13


def test_joint_price_one_permutation():
    slots, scores, head, weak, valid = case()
    weak[0, 1] = -1.5  # 9.875 + .5 - .375 ties 10 and retains original order
    assert not assign(slots, scores, head, weak, valid).any()
    weak[0, 1] = -2.0  # exact cancellation
    assert not assign(slots, scores, head, weak, valid).any()


@pytest.mark.parametrize("mode", ["zero", "missing", "nullable", "wrong"])
def test_abstain_both(mode):
    slots, scores, head, weak, valid = case()
    weak[0, 1] = 2.0
    if mode == "zero":
        valid[:] = False
    elif mode == "missing":
        slots = slots.drop("member")
    elif mode == "nullable":
        slots[1, "written"] = None
    else:
        slots = slots.with_columns(pl.col("member").cast(pl.Int8))
    assert not assign(slots, scores, head, weak, valid).any()


def test_empty_prefix():
    slots, scores, head, weak, valid = case()
    for name in vars(head):
        setattr(head, name, getattr(head, name)[:0])
    assert not assign(slots, scores, head, weak[:0], valid[:0]).any()


def test_guarded_hosted_contrasts():
    from scripts.kaggle.v13_compass_check import contrast

    audit = dict(
        dtype="torch.float16",
        owners=400,
        largest_paths=4250000,
        largest_atoms=92,
        blocks=13,
        seconds=72.1,
        applied=398,
        measurement=1,
        short_or_tied=1,
        abstained=2,
    )
    info = dict(
        selected="compass",
        issue=dict(active=True, changed=781, added=0),
        comparisons=dict(
            original=dict(
                owners=400,
                positions=780,
                lists=225,
                first=23,
                output=10000,
                new=0,
                active=False,
                changed=0,
                added=0,
            )
        ),
        seconds=dict(ion=73.1),
    )
    policy = dict(
        prefixes=399,
        applied=397,
        missing_flags=1,
        listed=2692,
        mixed=210,
        positions=780,
        lists=225,
        first=23,
        vs_weak_positions=608,
        vs_weak_first=19,
    )
    report = contrast(audit, info, policy)
    assert report["coverage"] == 397 / 400 and report["listing_movement"] and not report["no_abstentions"]
    for change in (
        dict(first=22),
        dict(positions=779),
        dict(missing_flags=0),
        dict(mixed=12),
        dict(listed=5955),
        dict(vs_weak_first=211),
        dict(vs_weak_positions=3151),
    ):
        with pytest.raises(ValueError):
            contrast(audit, info, policy | change)
    with pytest.raises(ValueError):
        contrast(audit, info | dict(selected="weak"), policy)


def test_compass_source_is_private_and_bound(tmp_path, monkeypatch):
    import json

    from scripts.kaggle import v13_compass_check as cli

    monkeypatch.setattr(cli, "ROOT", tmp_path)
    script = b"print('private')"
    local, remote = tmp_path / "kernel", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    meta = dict(
        code_file="v13_discovery.py",
        id=cli.KERNEL,
        is_private=True,
        enable_gpu=True,
        enable_internet=False,
        docker_image="image@sha256:abc",
        model_sources=["owner/name/pytorch/triad/1"],
    )
    (local / "kernel-metadata.json").write_text(json.dumps(meta))
    (local / "v13_discovery.py").write_bytes(script)
    (tmp_path / "model").mkdir()
    w = tmp_path / "model/triad.pt"
    w.write_bytes(b"pinned")
    release = tmp_path / "release.json"
    release.write_text(
        json.dumps(dict(files={p.name: cli.digest(p) for p in local.iterdir()}, weights=cli.digest(w)))
    )
    monkeypatch.setattr(cli, "PIN", cli.digest(release))
    for name in ("TORCH", "SAMPLE"):
        monkeypatch.setattr(cli, name, w)
        monkeypatch.setattr(cli, name + "_PIN", cli.digest(w))
    (remote / "kernel-metadata.json").write_text(
        json.dumps(dict(meta, id_no=123, code_file="casmi-v13-compass.py"))
    )
    kernel = remote / "casmi-v13-compass.py"
    kernel.write_bytes(script)
    assert cli.source()["id_no"] == 123
    kernel.write_bytes(b"other")
    with pytest.raises(ValueError, match="hosted source"):
        cli.source()
