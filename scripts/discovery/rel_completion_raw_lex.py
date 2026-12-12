"""Build receiver-independent FIT bridge handles and expose measured route support."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.eval.transfer import checked
from casmi.inverse import completion_raw as policy
from scripts.discovery import counterjoin_pairs, observed_issue_release, observed_search
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import inverse_writer_absent as wide
from scripts.discovery import inverse_writer_absent_bits as pack
from scripts.discovery import inverse_writer_absent_proxy as proxy
from scripts.discovery import join_proposals as source
from scripts.discovery.frontier_real import require

ROOT = Path("data/tmp/discovery_rel_raw_completion_20261212")
LEX = ROOT / "lex"
ROLES = ("history", "prospective")
JOINT = "834d4d63f0b76ab0f2da8f3ef2705b71235da2032e0a43c87a45de34962f8891"


def raw(role):
    require(role in ROLES, "foreign input role")
    return observed_search.load(role, observed_issue_release.PINS[role][0])


def binding():
    return dict(
        fit=counterjoin_pairs.PIN,
        lex=grammar.digest(wide.__file__),
        cache=proxy.CAP,
        code=grammar.digest(__file__),
        operator=grammar.digest(pack.__file__),
        policy=grammar.digest(policy.__file__),
        oracle_inventory=False,
        allow_promotion=False,
    )


def fragments(root):
    # Every legal single-bridge half fits inside two FIT molecules. The envelope
    # derives solely from positive donors, with no mass or count supplied by a receiver.
    donors = counterjoin_pairs.load()
    inventory = donors["formula"]
    require(len(donors["owners"]) == 70902, "different donor set")
    lex = wide.lexicon(donors["rows"], np.vstack((inventory, 2 * inventory)))
    del donors
    previous = pack.load()
    names = {
        row[:size].tobytes(): i
        for i, (row, size) in enumerate(zip(previous["key"], previous["length"], strict=True))
    }
    mapping = np.fromiter(
        (names.get(row[:size].tobytes(), -1) for row, size in zip(lex["key"], lex["length"], strict=True)),
        dtype=np.int32,
        count=len(lex["key"]),
    )
    del names
    reuse = mapping >= 0
    old = mapping[reuse]
    for key in ("inventory", "freq", "source"):
        require(np.array_equal(lex[key][reuse], previous[key][old]), "different witness or chemistry")
    del previous
    missing = np.flatnonzero(~reuse).astype(np.int32)
    require(len(missing) > 0, "empty vocabulary extension")
    pack.parallel(root / "additional.u8", lex["key"], lex["length"], missing, np.full_like(missing, -1))
    idx = mapping.copy()
    idx[missing] = -np.arange(1, len(missing) + 1, dtype=np.int32)
    with (root / "donors.npz").open("xb") as f:
        np.savez_compressed(f, **lex, reference=idx)
    return lex, len(old), len(missing)


def survey(lex):
    grid = observed_search.catalogue()
    index = wide.shape_index(lex["inventory"])
    sizes = np.diff(index[1])
    support = {}
    summary = {}
    for role in ROLES:
        rows = raw(role)
        menu = policy.select(rows.routes)
        new = np.setdiff1d(menu.group, np.asarray(list(support), np.int64))
        for group, pairs in zip(new, wide.pairs(index, grid.formula[new].astype(np.int32)), strict=True):
            support[int(group)] = sum(
                int(sizes[x]) * int(sizes[y]) if x != y else int(sizes[x]) * (int(sizes[x]) + 1) // 2
                for x, y in pairs
            )
        volume = np.array([support[int(g)] for g in menu.group])
        active = volume > 0
        covered = np.bincount(menu.owner, weights=menu.prior * active, minlength=len(rows))
        summary[role] = dict(
            n=len(rows),
            owners=len(np.unique(menu.owner)),
            requests=len(menu.group),
            groups=len(np.unique(menu.group)),
            support=int(active.sum()),
            covered=int((covered > 0).sum()),
            mean_mass=float(covered.mean()),
            median_mass=float(np.median(covered)),
            actions=int(volume.sum()),
            planned=int(menu.budget.sum()),
            maximal=int(np.minimum(menu.budget, volume).sum()),
            width=int(grid.formula[menu.group].sum(1).max()),
        )
    return summary


def issue(root):
    before = perf_counter()
    lex, reused, extra = fragments(root)
    built = perf_counter()
    projection = survey(lex)
    return dict(
        binding=binding(),
        prior=reused,
        extra=extra,
        n=len(lex["key"]),
        width=lex["key"].shape[1],
        build_s=built - before,
        survey_s=perf_counter() - built,
        coverage=projection,
        donors=grammar.digest(root / "donors.npz"),
        additional=grammar.digest(root / "additional.u8"),
    )


def load(pin):
    doc = source.read_receipt(LEX / "receipt.json", pin)
    require(doc["binding"] == binding(), "changed root vocabulary")
    with np.load(checked(LEX / "donors.npz", doc["donors"]), allow_pickle=False) as data:
        return dict(data), doc


def packed(pin):
    lex, doc = load(pin)
    mapping = lex["reference"]
    del lex
    old = proxy.verified()
    extra = np.memmap(
        checked(LEX / "additional.u8", doc["additional"]),
        mode="r",
        dtype="u1",
        shape=(doc["extra"], pack.bits.WIDTH),
    )
    out = np.empty((len(mapping), pack.bits.WIDTH), np.uint8)
    for a in range(0, len(mapping), 16384):
        sl = slice(a, a + 16384)
        ids = mapping[sl]
        cached = ids >= 0
        out[sl][cached] = old[ids[cached]]
        out[sl][~cached] = extra[-1 - ids[~cached]]
    return out


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    with usage.Scope() as scope, TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "stage"
        stage.mkdir()
        doc = issue(stage)
        stage.rename(LEX)
    doc.update(usage=usage.process(), scope=scope.report())
    print(doc)
    grammar.stamp(LEX / "receipt.json", doc)
