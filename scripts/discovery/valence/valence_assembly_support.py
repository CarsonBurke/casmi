"""FIT-only oracle for open-branch reconstruction. Proposers may not consume this output."""

from dataclasses import dataclass

import numpy as np

from casmi import usage
from casmi.chem import ELECTRON, ELEMENT_MASSES
from casmi.structure.pickled import ELEMENT_OF
from scripts.discovery import novel_fit_unlisted, rel_ions
from scripts.discovery import valence_assembly as va
from scripts.discovery.refit_model_data import require

ARCHIVE = "e9c82b7bbf44563ffe64f7ed8834088c1345973287865e8002793b7a82d32b30"
CONTACT = "93f7c1017337b1059ac4f6f61b3e31566dfb772af23acfac4e762ef156a3dd0f"


def populations():
    doc, fields = novel_fit_unlisted.load(CONTACT)
    _, _, _, y, _ = novel_fit_unlisted.source.labels()
    rows = fields["source"]
    unlisted = ~y.indexed[rows]
    missing = fields["full"][unlisted, 0] == 0
    neither = missing & ~fields["h"][unlisted]
    ix = rows[unlisted]
    require(
        (len(ix), missing.sum(), neither.sum()) == (1790, 1118, 962)
        and np.array_equal(ix, np.flatnonzero(~y.indexed))
        and doc["binding"]["role"] == "fit",
        "changed structural reach",
    )
    return ix, missing, neither


def own(archive, field, i):
    return archive[field][slice(*archive[field + "_off"][i : i + 2])]


@dataclass
class Vocabulary:
    terminal: np.ndarray
    block: np.ndarray
    capped: np.ndarray
    ring: np.ndarray


def availability(archive):
    """Presence by donor route. Preserve orientation without any hashes."""

    def seen(field, columns):
        owners = np.repeat(archive["route"], np.diff(archive[field + "_off"]))
        ids = archive[field]
        if columns is not None:
            ids = ids[:, columns]
        present = np.zeros((2, len(archive["off"]) - 1), bool)
        present[owners, ids] = True
        return present

    parts = (
        seen("terminal", 0) | seen("terminal", 1),
        seen("block", 0),
        seen("block", 1),
        seen("ring", None),
    )
    return [Vocabulary(*(part[j] for part in parts)) for j in (1, 0)]


def mass(archive, j):
    c = va.key(archive, j)
    z = c[1 : 1 + c[0]]
    return ELEMENT_MASSES[ELEMENT_OF[z & 255]].sum() + ELEMENT_MASSES[1] * np.sum((z >> 13) & 31)


def evidence(ions, masses):
    """Directed support from either exact loss or product. Allow one net charge and up to 2 H shifts."""
    measured = np.sort(np.r_[ions[:, 1], ions[:, 0] + ELECTRON * ions[:, 7]].astype(np.float64))
    target = (
        masses[:, None, None]
        + np.array([0.0, -0.25, 0.25])[None, :, None]
        + ELEMENT_MASSES[1] * np.arange(-2, 3)
    )
    idx = np.searchsorted(measured, target - 0.01)
    return (np.r_[measured, np.inf][idx] <= target + 0.01).any(2)


def shortest_residual(pairs, allowed, sizes, n):
    """Two directed pieces are disjoint precisely when the two cuts both point outwards."""
    choices = np.flatnonzero(allowed & (sizes >= 3))
    if not len(choices):
        return n
    width = len(pairs) + 1
    d = np.full((width, width), 255, np.int32)
    i, j = pairs[:, 2:].T
    d[i, j] = d[j, i] = 1
    np.fill_diagonal(d, 0)
    for v in range(width):
        d = np.minimum(d, d[:, v, None] + d[None, v, :])
    a, b = pairs[choices // 2, 2 + choices % 2], pairs[choices // 2, 3 - choices % 2]
    ok = d[a[:, None], a] == d[b[:, None], b] + 2
    remaining = n - sizes[choices, None] - sizes[choices]
    return remaining[ok].min(initial=n)


def hub(links, blocks, support, sizes, exact, capped):
    fixed = open_ = reset = reusable = False
    for j in np.flatnonzero(np.bincount(links[:, 2:].ravel(), minlength=len(blocks)) >= 2):
        # Each branch is the terminal at the endpoint opposite j.
        refs = np.flatnonzero(links[:, 2:].ravel() == j) ^ 1
        if support[refs].all():
            fixed |= bool(exact[j])
            open_ |= bool(capped[j])
            reset |= bool(capped[j] and not exact[j])
            reusable |= bool(capped[j] and (sizes[refs] >= 3).sum() >= 2)
    return fixed, open_, reset, reusable


def one(archive, vocabulary, i, ions):
    links = own(archive, "terminal", i)
    blocks = own(archive, "block", i)
    rings = own(archive, "ring", i)
    n = int(archive["formula"][i].sum() - archive["formula"][i, 1])
    terms = links[:, :2].reshape(-1)
    sizes = archive["data"][archive["off"][terms]]
    exact = vocabulary.block[blocks[:, 0]]
    capped = vocabulary.capped[blocks[:, 1]]
    hot = vocabulary.terminal[terms]
    require(np.all(sizes.reshape(-1, 2).sum(1) == n), "composition differs")
    paired = hot.reshape(-1, 2).all(1)
    mn = sizes.reshape(-1, 2).min(1)
    balanced = (mn >= 3) & (3 * mn >= n)
    strict = mn >= 3
    h, loose, move, strong = hub(links, blocks, hot, sizes, exact, capped)
    width = shortest_residual(links, hot, sizes, n)
    ring_labels = np.array(
        [np.any(va.key(archive, k)[1 : va.key(archive, k)[0] + 1] & va.io.RING) for k in blocks[:, 0]], bool
    )
    hit = evidence(ions, np.array([mass(archive, k) for k in terms]))
    active = (hot & (sizes >= 3))[:, None] & hit
    both = (paired & strict)[:, None] & hit.reshape(len(links), 2, 3).all(1)
    answer = dict(
        n=True,
        small=n < 20,
        heavy=n >= 32,
        acyclic=len(rings) == 0,
        any_terminal=hot.any(),
        terminal_3=(hot & (sizes >= 3)).any(),
        terminal_third=(hot & (3 * sizes >= n)).any(),
        terminal_half=(hot & (2 * sizes >= n)).any(),
        direct=paired.any(),
        balanced=(paired & balanced).any(),
        strict=(paired & strict).any(),
        hub_exact=h,
        hub_open=loose,
        hub_new=loose and not paired.any(),
        hub_port=move,
        hub_strong=strong,
        hub_strong_new=strong and not paired.any(),
        residual_1=(width <= 1),
        residual_3=(width <= 3),
        residual_6=(width <= 6),
        residual_1_new=(width <= 1 and not paired.any()),
        residual_3_new=(width <= 3 and not paired.any()),
        residual_6_new=(width <= 6 and not paired.any()),
        blocks=exact.all(),
        free=capped.all(),
        new_blocks=exact.all() and not paired.any(),
        new_free=capped.all() and not paired.any(),
        fixed_rings=exact[ring_labels].all(),
        free_rings=capped[ring_labels].all(),
        unknown_shape=not vocabulary.ring[rings].all(),
        no_cut=len(links) == 0,
        multiple_shapes=len(rings) > 1,
        all_branches=len(links) > 1,
    )
    for prefix, evidence_ in (("terminal", active), ("both", both)):
        for j, suffix in enumerate(("real", "lower", "upper")):
            answer[prefix + "_" + suffix] = evidence_[:, j].any()
    return answer


def run():
    ix, missing, neither = populations()
    archive = va.load(ARCHIVE)
    vocab = availability(archive)
    ions = rel_ions.load_fit()
    require(np.array_equal(ions.owners, archive["owners"]), "spectra not aligned")
    data = [one(archive, vocab[archive["route"][i]], i, ions.values[i, ions.valid[i]]) for i in ix]
    stats = {k: np.array([d[k] for d in data], bool) for k in data[0]}
    groups = dict(
        unindexed=np.ones(len(ix), bool),
        missing=missing,
        neither=neither,
        acyclic=missing & stats["acyclic"],
        cyclic=missing & ~stats["acyclic"],
        direct=missing & stats["direct"],
        outside=missing & ~stats["direct"],
        heavy=missing & stats["heavy"],
        small=missing & stats["small"],
    )
    summary = {k: {name: int(row[mask].sum()) for name, row in stats.items()} for k, mask in groups.items()}
    return dict(
        summary=summary,
        allow_evaluation=False,
        allow_promotion=False,
        role="fit",
        oracle_only=True,
        archive=ARCHIVE,
        ions=rel_ions.FIT,
        contacts=CONTACT,
        code=va.io.digest(__file__),
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        report = run()
    report.update(scope=scope.report(), process=usage.process())
    print(report)
    va.io.stamp(va.ROOT / "support.json", report)
