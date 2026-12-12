"""Hold one-cut assignments fixed while averaging over K2-specific assignments."""


import numpy as np
import torch
import triton
import triton.language as tl

from casmi import usage
from scripts.discovery import atom_endpoint_issue as shared
from scripts.discovery import atom_ion_issue as emit
from scripts.discovery import atom_ion_train as base
from scripts.discovery import atom_lab
from scripts.discovery import atom_menu_issue as issue
from scripts.discovery import atom_segment as recipe
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

FIT = "95626a583011edc5d722accc1685cf32c653ce03029f2571c3c37ec9367a4131"
MAIN = "031322e79921de5cde5afd31ef4a1d20ff7af9377eadeb44f7e554a64992c82b"


@triton.jit
def _expected(
    X, M, V, Y, P: tl.constexpr, N: tl.constexpr, T: tl.constexpr, W: tl.constexpr, S: tl.constexpr
):
    b = tl.program_id(0)
    p = tl.program_id(1) * T + tl.arange(0, T)
    j = tl.arange(0, W)
    site = tl.load(V + b * N + j, j < N, other=0).to(tl.int1)
    ok = (p[:, None] < P) & (j[None, :] < N)
    u = p[:, None] * N + j[None, :]
    m = tl.load(M + b * P * N + u, ok, other=0)
    for h in tl.static_range(4):
        addr = (b * 4 + h) * P * N + u
        x = tl.load(X + addr, ok, other=0.0).to(tl.float32)
        if h > 0:
            strong = (m & (1 << (h - 1))) != 0
            weak = (m & (1 << (h + 2))) != 0
            free = site[None, :] & (~strong)
            ct = tl.sum((weak & free).to(tl.float32), 1)
            n = tl.sum(free.to(tl.float32), 1)
            bonus = 7.0 if h == 3 else 4.0
            gain = tl.log(1.0 + ct / tl.maximum(n, 1.0) * (tl.exp(bonus - 2.0) - 1.0))
            x += tl.where(strong, bonus, gain[:, None]) * S
        tl.store(Y + addr, x, ok)


def expected(x, marks, valid, scale):
    b, h, p, k, n = x.shape
    require(k == 1 and h == 4, "issuance uses one candidate per query replica")
    y = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    _expected[(b, triton.cdiv(p, 32))](
        x.contiguous(),
        marks.contiguous(),
        valid.contiguous(),
        y,
        p,
        n,
        32,
        triton.next_power_of_2(n),
        scale,
        num_warps=2,
    )
    return y


class Reader(recipe.Reader):
    def scores(self, z, s, controls=False):
        b, p, h, d = s.probe.shape
        n = z.valid.shape[1]
        one, extra, tri = z.table
        dots = (s.probe.transpose(1, 2) @ z.sites.permute(0, 2, 3, 1)).view(b, h, p, 1, n)
        support = recipe.reader.physics.marks(one, z.ids, s.query, n)
        recipe.paired.extend(support, one, extra, tri, z.ids, s.query)
        atom = z.prior.view(b, 1)
        ion = atom + 32 * (s.vector * z.vector).sum(-1, keepdim=True)

        def part(x):
            return recipe.reader.base.atom_reduce.evidence(x, z.valid, s.influence, scale=d**-0.5)

        def read(v):
            return ion + self.core.response(v).squeeze(-1).float() * 8

        def marked(x, m):
            return part(recipe.paired.Bias.apply(x, m, d**0.5))

        intact = read(marked(dots, support))
        conditional = read(part(expected(dots, support, z.valid, d**0.5)))
        count = read(part(dots) + marked(torch.zeros_like(dots), support))
        single = read(marked(dots, support & 7))
        return atom, ion, intact, single, conditional, count


@torch.inference_mode()
def run():
    root = issue.inputs.ROOT.parent / "discovery_atom_segment_20261212"
    spec = atom_lab.binding(recipe, None)
    fit = read_receipt(root / "fit.json", FIT)
    proof = read_receipt(issue.directory("segment") / "receipt.json", MAIN)["proof"]
    require(
        fit["binding"] == spec == proof["binding"]
        and proof["fit"] == FIT
        and digest(root / "model.pt") == fit["model"]
        and digest(shared.__file__) == proof["scorer"],
        "changed model",
    )
    pin = digest(__file__)
    base.refit_model.configure()
    with usage.Scope() as scope:
        net = Reader(recipe.reader.base.AtomIon())
        net.load_state_dict(torch.load(root / "model.pt", weights_only=True, map_location="cpu"))
        net.eval().requires_grad_(False).cuda()
        tapes = issue.load("segment", MAIN)
        menus, tests = {}, {}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for source, roles in (("history", ("history", "w1")), ("prospective", ("prospective",))):
                raw = base.scans.load(source)
                views = emit.encode(net, raw)
                for role in roles:
                    menu, prior, valid = tapes[role]
                    require(
                        np.array_equal(menu.owners, raw.owners) and np.array_equal(menu.valid, valid), "axis"
                    )
                    table = recipe.inputs(base.graphs.load(role, base.graphs.PINS[role], menu), role)
                    out = shared.predict(net, menu, views, table)
                    for i, name in enumerate(issue.ARMS):
                        require(np.array_equal(prior[name], out[i]), "changed primary " + name)
                    menus[role] = menu
                    tests[role] = dict(zip(issue.ARMS, out[3:], strict=True))
                    del table
                del views
        require(pin == digest(__file__) and spec == atom_lab.binding(recipe, None), "drift")
        print(
            "controls",
            issue.publish(
                "segment_counts",
                menus,
                tests,
                dict(proof, main=MAIN, code=pin, arms=dict(atom="single", ion="conditional", joint="count")),
            ),
        )
    print(scope.report(), usage.process(), torch.cuda.max_memory_reserved() / 2**30)


if __name__ == "__main__":
    run()
