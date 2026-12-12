"""Frozen directed-emitter scores on coupled acquisition and spanning-tree draws."""

import torch

from casmi.inverse import poly_evidence
from scripts.discovery import atom_isoa, atom_isob, atom_isotope, atom_lab, poly_issue
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

PINS = {
    atom_isoa: "1fb3e7ed5e117753a858462610359ef7922d50c533e9c3dff291805f43a4aee7",
    atom_isob: "79309d52b8deefa50d200b641c66d1c78b84052c459d2d85fb493f325e37515b",
    atom_isotope: "069ad52070d4238a072d5e2cef87a2dbe58964872c25e2a9c82c5425c48a2aec",
}
base = atom_isotope.base
WIDTHS = (*base.BUCKETS, 128)


def load(recipe):
    root = poly_issue.source.directory(recipe)
    receipt = read_receipt(root / "fit.json", PINS[recipe])
    path = root / "model.pt"
    axis = receipt["axis"]
    require(
        receipt["binding"] == atom_lab.binding(recipe, None)
        and receipt["selected"] == 32
        and digest(path) == receipt["model"]
        and axis["kernel"] == digest(atom_isotope.poly_cuda.SOURCE)
        and axis["stack"] == digest(atom_isotope.emitter.poly_stack.SOURCE)
        and axis["transfer"] == digest(atom_isotope.poly_transfer.SOURCE)
        and axis["tree"] == atom_isotope.poly_tree.PIN,
        "changed fit",
    )
    net = atom_isotope.model()
    net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return net.requires_grad_(False).eval().cuda()


@torch.no_grad()
def evaluate(net, table, store, scans, pos, owner, width):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        g = net.encode(table.gather(pos, width))
        first = scans.offset[owner]
        count = scans.offset[owner + 1] - first
        atoms = global_ = 0.0
        for v in range(4):
            obs = scans.observation(first + ((2 * v + 1) * count) // 8)
            tree = store.gather(pos, width, v)
            x, y = poly_evidence.evidence(net, g, obs, tree)
            atoms = atoms + x
            global_ = global_ + y
    return atoms * 0.25, global_ * 0.25


def profile():
    from casmi import usage
    from scripts.discovery import atom_poly

    base.refit_model.configure()
    with usage.Scope() as scope:
        f = atom_poly.Fit.__new__(atom_poly.Fit)
        f.load()
        net = load(atom_isotope)
        rows = torch.cat((f.val, f.rows[: 8192 - len(f.val)]))
        pos = f.address[rows]
        bucket = torch.bucketize(f.graph.lengths(pos), torch.tensor(WIDTHS, device="cuda"))
        groups = bucket.argsort().split(bucket.bincount(minlength=len(WIDTHS)).tolist())
        for width, idx in zip(WIDTHS, groups, strict=True):
            if not len(idx):
                continue
            size = min(128, 4096 // width)
            z = idx[:size]
            args = net, f.graph, f.tree, f.scans, pos[z], rows[z], width
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                expected = evaluate(*args)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    outputs = evaluate(*args)
                graph.replay()
                for x, y in zip(expected, outputs, strict=True):
                    torch.testing.assert_close(x, y, rtol=0.001, atol=0.00001)
                a, b, c = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
                a.record()
                for _ in range(5):
                    evaluate(*args)
                b.record()
                for _ in range(5):
                    graph.replay()
                c.record()
                c.synchronize()
                print(width, len(idx), len(z), a.elapsed_time(b) / 5, b.elapsed_time(c) / 5, flush=True)
                del graph, outputs
    print(scope.report(), usage.process(), torch.cuda.max_memory_reserved() / 2**30)


if __name__ == "__main__":
    profile()
