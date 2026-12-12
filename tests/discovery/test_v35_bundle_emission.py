"""Exercise isolated raw-to-CSV inference with generated inputs and fresh on-disk stores."""

import inspect
import json
import os
import runpy
import shutil
import subprocess
import sys
from functools import partial
from pathlib import Path

import numpy as np
import pytest
import torch
from test_v35_live_stage import digest, inputs, payload  # noqa: F401 (shared synthetic fit fixture)

from casmi import disk
from scripts.discovery import direct_issue
from scripts.kaggle.stage_v33_joint import bundle_name, collect_v33_import_closure
from scripts.v33 import issue_physical
from scripts.v34 import raw_reader, slate_model
from scripts.v35 import live_stage

ROOT = Path(__file__).resolve().parents[2]


def _parent(root):
    """Keep V34's loader, checks, scan packer and projections. Stub only Forward weights."""
    payload(root, "assets/forward.pt", "synthetic forward")
    payload(root, "assets/config.json", json.dumps({"adducts": ["[M+H]+"]}))
    forward = digest(root / "assets/forward.pt")
    names = slate_model._LAYOUT
    physical = dict(
        schema=issue_physical.SCHEMA,
        forward=forward,
        columns=names,
        scale=[1.0] * len(names),
        beta=[0.0] * len(names),
    )
    payload(root, "assets/conditional.json", json.dumps(physical))
    calibration = digest(root / "assets/conditional.json")
    for pkg in ("scripts", "scripts/v33", "scripts/v34"):
        payload(root, pkg + "/__init__.py", "")
    script = Path(issue_physical.__file__).read_text()
    script = script.replace(issue_physical.FORWARD, forward).replace(issue_physical.PACKAGE, calibration)
    payload(root, "scripts/v33/issue_physical.py", script)
    for rel in ("scripts/v33/physical_grid.py", "scripts/v34/slate_model.py"):
        shutil.copyfile(ROOT / rel, root / rel)
    closure = collect_v33_import_closure(
        ROOT,
        entry_script=Path(raw_reader.__file__),
        extra_modules=(
            "casmi.v33.async_pack",
            "casmi.v33.joint_forward_pairformer",
            "casmi.v33.pass1_io",
            "casmi.v34.physical_grid",
        ),
    )
    for src in closure:  # at its former place, as the snapshot `raw_reader_stage` archives has it
        dst = root / bundle_name(src, ROOT / "src")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
    body = Path(raw_reader.__file__).read_text()
    for name, pin in raw_reader.PINS.items():
        body = body.replace(pin, digest(root / name))
    # Use the real manifest verifier even in the fixture. Its three asset
    # identities refer exclusively to the generated files above.
    body += """
def _load_forward(root, device):
    assert device == "cpu" and (root / "forward.pt").read_text() == "synthetic forward"
    return object(), json.loads((root / "config.json").read_bytes())["adducts"]
"""
    payload(root, "raw_reader.py", body)
    base = dict(schema=raw_reader.SCHEMA, projection_base=raw_reader.BASE, files=raw_reader.inventory(root))
    payload(root, "manifest.json", json.dumps(base, sort_keys=True))


def _fit(template, root):
    """A known active V35 path. Only the full arm promotes oxygen-first spellings."""
    weights = torch.load(template / "weights.pt", map_location="cpu", weights_only=True)
    for arm in weights.values():
        for parameter in arm.values():
            parameter.zero_()
    # g[...,1] is ll_obs/10. The summary adds 20*SiLU(g[...,1]).
    weights["full"]["summary.0.weight"][0, -3] = 1
    weights["full"]["summary.2.weight"][0, 0] = 20
    root.mkdir()
    torch.save(weights, root / "weights.pt")
    receipt = json.loads((template / "receipt.json").read_bytes())
    receipt["weights"] = digest(root / "weights.pt")
    payload(root, "receipt.json", json.dumps(receipt))


def _build(tmp_path, template):
    from scripts.v35 import live_bundle

    raw, fit, bridge = tmp_path / "raw", tmp_path / "fit", tmp_path / "bridge"
    _parent(raw)
    _fit(template, fit)
    # Keep production trust anchors immutable. Only temporary copies of the
    # two standalone stagers receive pins computed from these synthetic assets.
    code = Path(live_stage.__file__).read_text()
    for original, generated in (
        (live_stage.V34, raw / "manifest.json"),
        (live_stage.FORWARD, raw / "assets/forward.pt"),
        (live_stage.FIT, fit / "receipt.json"),
        (live_stage.WEIGHTS, fit / "weights.pt"),
    ):
        assert code.count(original) == 1
        code = code.replace(original, digest(generated))
    stage = tmp_path / "stage.py"
    stage.write_text(code)
    identity = runpy.run_path(str(stage))["stage"](raw, fit, bridge, source=ROOT)["manifest_sha256"]

    source = Path(live_bundle.__file__).read_text()
    assert source.count(live_bundle.PARENT_SHA) == 1
    loader = tmp_path / "loader.py"
    loader.write_text(source.replace(live_bundle.PARENT_SHA, identity))
    api = runpy.run_path(str(loader))
    directory = tmp_path / "runtime"
    pin = api["extend"](bridge, directory, source=ROOT)["manifest_sha256"]
    return api, directory, pin


def _exercise():
    """This entire function runs under -I -B -S, without the source checkout."""
    import csv
    import hashlib
    import json
    import runpy
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    root, pin, libraries, packet_pin = sys.argv[1:]
    sys.path.append(libraries)
    root = Path(root)
    cache = root.parent / "cache"
    load = runpy.run_path(str(root / "live_bundle.py"))["load"]
    bound = load(root, pin, cache=cache)

    import numpy as np
    import polars as pl
    import torch

    from casmi import usage
    from casmi.chem import ELEMENT_INDEX, MetricKeys
    from casmi.molstore import MolStore
    from casmi.v32 import input as source
    from casmi.v33.live_writer import Proposal
    from casmi.v34.physical_grid import PhysicalGrid
    from scripts.discovery import direct_issue, live_inverse

    torch.set_num_threads(1)
    chains = ["C" * j for j in range(1, 27)]
    extras = ["C" * j + "N" for j in range(1, 17)]
    source.CURATED_FALLBACK_SMILES = tuple(chains)
    key = source.CachedMetricKeys(MetricKeys(cache / "synthetic-index"))
    assert key("OCC") == key("CCO") == "LFQSCWFLJHTTHZ"
    fp = bytes([1]) + bytes(255)
    unit = np.zeros(256, np.float32)
    unit[0] = 1
    encoding = SimpleNamespace(z_spec=unit, z_rank=np.zeros(2048, np.float32))
    windows, votes = [], []

    def encode(bag):
        assert bag.molecule_id == "query"
        windows.append((bag.precursor_mz, len(bag.scans)))
        return encoding

    window = SimpleNamespace(
        mol_m2_weight_t=np.zeros((2048, 256), np.float32),
        mol_bias=unit,
        tau_joint=1.0,
        nb_coeff=0.0,
        encode_single_bag=encode,
    )

    def stream(rows):
        assert all(s["molecule_id"] == "query" and s["spectrum_id"] == i for i, s in enumerate(rows))
        writer = Proposal(key("CCO"), "CCO", "C2H6O", 46.04, fp)
        yield "query", (writer,) if rows[0]["precursor_mz"] in (101.0, 106.0) else ()

    def hit(drawing, score, raw=None, alt=0):
        return live_inverse.SearchHit(key(drawing), raw or drawing, drawing, fp, score, 0.0, -1.0, -2.0, alt)

    def search(bag, scorer, z):
        assert scorer is window and z is encoding
        pmz = int(bag.precursor_mz)
        if pmz == 102:
            return [hit("CCO", 10.0), hit("C", 1.0)]
        if pmz == 103:
            return [hit(s, float(len(s))) for s in chains[:25]]
        if pmz == 104:
            return []
        if pmz == 105:
            return [hit("C", 1.0)]
        assert pmz in (101, 106)
        hits = (
            [hit(s, float(100 - i if i < 23 else 50)) for i, s in enumerate(chains)]
            if pmz == 101
            else [hit(s, 100.0) for s in chains + extras]
        )
        # Winning primary spelling differs from the writer spelling. A
        # tempting alternate hypothesis must not replace the primary row.
        return hits + [hit("CCO", 1.0, "B"), hit("OCC", 1.0, "A"), hit("CCO", 999.0, "alt", 1)]

    packet = (root.parent / "direct.json").read_bytes()
    assert hashlib.sha256(packet).hexdigest() == packet_pin
    supplied = dict(
        issuer=direct_issue.DirectIssuer(packet),
        writer=SimpleNamespace(stream=stream),
        inverse=live_inverse.LiveInverse(window),
        search=search,
    )

    def forward(model, store, spectra, ids, rows, device, **options):
        assert type(store) is MolStore and device == "cpu"
        assert options == {"graph_first": True, "fragments": 131071, "instances": 511}
        rows, ids = np.unique(np.stack((rows, ids)), axis=1)
        g = np.zeros((len(ids), 4), np.float32)
        for i, (row, sid) in enumerate(zip(rows, ids, strict=True)):
            symbols = store.atoms(row)[:, 0]
            # Only the exact winning atom order can put OCC first. The
            # calibrated raw evidence alone always prefers C.
            g[i, 0] = -50 if ELEMENT_INDEX["N"] in symbols else -len(symbols)
            g[i, 1] = 20 if symbols[0] == ELEMENT_INDEX["O"] else 0
            votes.append((int(spectra.precursor_mz[sid]), tuple(symbols.tolist())))
        obs = np.zeros((len(ids), 16), np.float32)
        obs[:, 0], obs[:, 1], obs[:, 4], obs[:, 7] = 1.0, 0.3, 0.4, 0.5
        obs[:, 14:] = g[:, 1::-1]
        return PhysicalGrid(ids, rows, np.arange(len(ids) + 1), torch.from_numpy(obs), torch.from_numpy(g))

    def scan(uid, pmz, ce=20.0):
        empty = pmz in (103, 105)
        return dict(
            molecule_id=uid,
            spectrum_id=f"s-{uid}-{ce}",
            precursor_mz=float(pmz),
            adduct="[M+H]+",
            instrument_type="timsTOF",
            collision_energy_ev=ce,
            ms2_mzs=[] if empty else [31.07, 43.02, 51.08 + ce / 100.0],
            ms2_normalized_intensities=[] if empty else [0.2, 1.0, 0.5],
        )

    def read_csv(path):
        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            assert next(reader) == ["molecule_id", "smiles"]
            return [(name, row.split(";")) for name, row in reader]

    bound.reader.raw._score_unique = forward
    denied = root.parent / "denied.csv"
    try:
        bound.submit(pl.DataFrame([scan("unsupported", 105)]), denied, ["unsupported"], **supplied)
    except ValueError as exc:
        assert "fallback_ids" in str(exc), exc
    else:
        raise AssertionError("unsupported owner silently accepted")
    assert not denied.exists() and not votes
    windows.clear()
    raw = pl.DataFrame(
        [
            scan("007,alias", 101),
            scan("short", 102),
            scan("empty", 104),
            scan("007,alias", 101, 40.0),
            scan("unsupported", 103),
        ]
    )
    required = ("short", "absent", "007,alias", "unsupported", "empty")
    issued = bound.submit(
        raw,
        root.parent / "issued.csv",
        required,
        fallback_ids=("short", "absent", "unsupported", "empty"),
        **supplied,
    )
    assert windows == [(101.0, 2), (102.0, 1), (104.0, 1), (103.0, 1)]
    assert issued.missing == ("absent", "empty")
    assert issued.padded == {"absent": 25, "empty": 25, "short": 23}
    assert issued.direct_ranks == {"unsupported": tuple(range(1, 26))}
    c, o = ELEMENT_INDEX["C"], ELEMENT_INDEX["O"]
    assert votes.count((101, (o, c, c))) == 2 and votes.count((102, (c, c, o))) == 1
    assert len(votes) == 2 * 27 + 2
    assert read_csv(issued.path) == [
        ("short", ["C", "CCO", *chains[1:24]]),
        ("absent", chains[:25]),
        ("007,alias", ["OCC", *chains[:24]]),
        ("unsupported", chains[24::-1]),
        ("empty", chains[:25]),
    ]
    wide = load(root, pin, cache=cache, wide=True)
    wide.reader.raw._score_unique = forward
    votes.clear()
    out = wide.submit(pl.DataFrame([scan("wide", 106)]), root.parent / "wide.csv", ["wide"], **supplied)
    assert len(votes) == 43 and not out.padded and not out.missing
    assert read_csv(out.path) == [("wide", ["OCC", *chains[:24]])]
    assert not list(cache.glob("v35-*"))
    for name, module in tuple(sys.modules.items()):
        if name.split(".")[0] in {"casmi", "scripts", "raw_reader"}:
            assert Path(module.__file__).resolve().is_relative_to(root), name
    print(json.dumps(usage.process()))


@pytest.mark.slow(reason="stages a real module closure and loads both readers in an isolated subprocess")
def test_isolated_bundle_to_csv(tmp_path, request, monkeypatch):
    # Temporary filesystems need not support btrfs extent sharing.
    monkeypatch.setattr(disk, "clone", partial(disk.clone, fallback=True))
    api, directory, pin = _build(tmp_path, request.getfixturevalue("inputs").fit)
    weights = np.zeros((5, len(direct_issue.DIRECT)))
    weights[:, 0] = 1.0
    packet = tmp_path / "direct.json"
    packet.write_bytes(direct_issue.pack_weights(weights, weights[:, : len(direct_issue.GLOBAL)]))
    code = inspect.getsource(_exercise) + "\n_exercise()"
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-S",
            "-c",
            code,
            directory,
            pin,
            Path(torch.__file__).parents[1],
            digest(packet),
        ],
        cwd=tmp_path,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        text=True,
        stdout=subprocess.PIPE,
    )
    assert result.returncode == 0, result.stdout
    print("isolated", json.loads(result.stdout.splitlines()[-1]))
    api["verify"](directory, pin)
