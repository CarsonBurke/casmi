"""Immutable candidate menus. The issuer never opens the answer ledger."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from casmi import usage
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_rel_issue_20261212")
DEPTH = 128
STRUCTURE = "6ed8dcf35b437f6de67bf2b769c0bb437f5b52a4c98c7f8f612595ab7057f4c9"
RELEASE = "56eed0a3dd367018b36f6cd1abf34e33af54471c61ac544373a79791e0211b51"
POPULATION = {"fit": (70902, 360990403, 8848807), "receiver": (18038, 88171434, 2249921)}


def top(row, k):
    """Select the first k in stable descending score order, including exact boundary ties."""
    if len(row) <= k:
        return np.argsort(-row, kind="stable")
    cutoff = np.partition(row, len(row) - k)[-k]
    chosen = np.flatnonzero(row > cutoff)
    ties = np.flatnonzero(row == cutoff)[: k - len(chosen)]
    return np.concatenate((chosen[np.argsort(-row[chosen], kind="stable")], ties))


def select(prices, bank, layout, *, depth=DEPTH):
    """Translate the source's query-major score addresses to physical representative ordinals."""
    n = len(bank.owners)
    require(
        depth > 0
        and prices.dtype == np.float32
        and prices.shape == (layout.scores[-1],)
        and np.array_equal(np.diff(layout.scores), np.diff(bank.off)[bank.group])
        and np.all((bank.rep_start >= 0) & (bank.rep_start + np.diff(bank.off) <= 2**31)),
        "wrong candidate or score axes",
    )
    sid = np.full((n, depth), -1, dtype="<i4")
    scores = np.zeros((n, depth), dtype="<f4")
    for i, group in enumerate(bank.group):
        row = prices[layout.scores[i] : layout.scores[i + 1]]
        require(np.isfinite(row).all(), "nonfinite candidate score")
        ix = top(np.asarray(row), depth)
        sid[i, : len(ix)] = bank.rep_start[group] + ix
        scores[i, : len(ix)] = row[ix]
    return sid, scores


@dataclass(frozen=True, slots=True)
class Packed:
    """Lazy gather from the signed source. No second packed store."""

    bank: object
    sid: np.ndarray

    @property
    def shape(self):
        return (*self.sid.shape, 1152)

    def __getitem__(self, rows):
        ids = self.sid[rows]
        group = self.bank.group[rows]
        shift = self.bank.off[group] - self.bank.rep_start[group]
        ix = ids + shift[..., None]
        live = ids >= 0
        result = np.zeros((*ids.shape, 1152), dtype=np.uint8)
        result[live] = self.bank.bits[ix[live]]
        return result


@dataclass(frozen=True, slots=True, eq=False)
class Menu:
    role: str
    sha256: str
    owners: np.ndarray
    sid: np.ndarray
    scores: np.ndarray
    bits: Packed

    @property
    def valid(self):
        return self.sid >= 0


def validate(owners, sid, scores, bank, depth=DEPTH):
    require(
        owners.dtype == np.uint32
        and np.array_equal(owners, bank.owners)
        and sid.dtype == np.int32
        and scores.dtype == np.float32
        and sid.shape == scores.shape == (len(owners), depth)
        and np.isfinite(scores).all(),
        "unexpected menu shape or values",
    )
    # Bound temporary arrays independently of the population.
    for first in range(0, len(owners), 4096):
        region = slice(first, first + 4096)
        ids, z, group = sid[region], scores[region], bank.group[region]
        lo = bank.rep_start[group, None]
        width = (bank.off[group + 1] - bank.off[group])[:, None]
        mask = np.arange(depth) < width
        ordered = (z[:, :-1] > z[:, 1:]) | ((z[:, :-1] == z[:, 1:]) & (ids[:, :-1] < ids[:, 1:]))
        by_id = np.sort(ids, axis=1)
        dup = (by_id[:, 1:] == by_id[:, :-1]) & (by_id[:, :-1] >= 0)
        require(
            ((ids >= 0) == mask).all()
            and ((ids == -1) | ((ids >= lo) & (ids < lo + width))).all()
            and ((z == 0) | mask).all()
            and (ordered | ~mask[:, 1:]).all()
            and not dup.any(),
            "wrong physical menu, ordering or padding",
        )


def binding(role, bank, layout, fit, tape):
    n, positions, retained = POPULATION[role]
    require(
        len(bank.owners) == n
        and int(layout.scores[-1]) == positions
        and int(np.minimum(np.diff(layout.scores), DEPTH).sum()) == retained
        and len(fit) == len(tape) == 64,
        "unexpected release size",
    )
    return dict(
        schema="casmi.discovery.rel-menu.v1",
        role=role,
        fit=fit,
        tape=tape,
        catalogue=bank.sha256,
        owners=data.sha(bank.owners),
        offsets=data.sha(layout.scores),
        representative=data.sha(bank.rep_start),
        group=data.sha(bank.group),
        positions=positions,
        retained=retained,
        depth=DEPTH,
        producer=data.digest(__file__),
        allow_promotion=False,
    )


def publish(proof, bank, sid, scores, scope):
    root = ROOT / proof["role"]
    require(not root.exists() and not root.is_symlink(), "refusing to replace a menu")
    validate(bank.owners, sid, scores, bank)
    ROOT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as temp:
        stage = Path(temp) / "release"
        stage.mkdir()
        arrays = dict(owners=bank.owners, sid=sid, scores=scores)
        for key, value in arrays.items():
            value.tofile(stage / key)
        doc = dict(
            binding=proof,
            files={k: data.sha(v) for k, v in arrays.items()},
            usage=usage.process(),
            scope=scope.report(),
        )
        (stage / "menu.json").write_text(json.dumps(doc, allow_nan=False, indent=2) + "\n")
        stage.rename(root)
    return data.digest(root / "menu.json")


def _read(path, pin, size):
    require(
        path.is_file()
        and not path.is_symlink()
        and path.stat().st_nlink == 1
        and path.stat().st_size <= size,
        "unexpected file",
    )
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == pin, "changed menu bytes")
    return raw


def _open(role, pin, bank, layout, fit, tape):
    root = ROOT / role
    require(root.resolve() == Path.cwd() / root, "noncanonical menu")
    doc = json.loads(_read(root / "menu.json", pin, 16384))
    require(doc["binding"] == binding(role, bank, layout, fit, tape), "wrong menu provenance")

    def column(key, dtype, *tail):
        shape = (len(bank.owners), *tail)
        raw = _read(root / key, doc["files"][key], 4 * np.prod(shape))
        return np.frombuffer(raw, dtype).reshape(shape)

    owners = column("owners", "<u4")
    sid, scores = column("sid", "<i4", DEPTH), column("scores", "<f4", DEPTH)
    validate(owners, sid, scores, bank)
    return Menu(role, pin, owners, sid, scores, Packed(bank, sid))


def load_receiver():
    from scripts.discovery import adaptive_issue, rel_issue_release

    return _open("receiver", rel_issue_release.RECEIVER, *adaptive_issue.open_bank(), STRUCTURE, RELEASE)


def load_fit():
    from scripts.discovery import rel_bank
    from scripts.discovery import rel_issue_release as release

    return _open("fit", release.FIT, *rel_bank.open_bank(), release.OOF, release.TAPE)


def issue_receiver(scope):
    from scripts.discovery import adaptive_issue

    bank, layout = adaptive_issue.open_bank()
    proof = binding("receiver", bank, layout, STRUCTURE, RELEASE)
    tape, source = adaptive_issue.tape(RELEASE, STRUCTURE)
    require(
        source["catalogue"] == bank.sha256
        and source["offsets"] == proof["offsets"]
        and source["owners"] == proof["owners"]
        and source["arms"].count("structure") == 1,
        "incorrect release or comparison order",
    )
    sid, scores = select(tape[source["arms"].index("structure")], bank, layout)
    return publish(proof, bank, sid, scores, scope)


if __name__ == "__main__":
    with usage.Scope() as scope:
        pin = issue_receiver(scope)
    print("Receiver", pin, usage.process(), scope.report())
