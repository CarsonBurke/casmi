"""Coupled high-resolution mass projections of one charged-component process."""

import numpy as np
import torch

from casmi import chem
from casmi.inverse import poly_emitter as base
from casmi.inverse import poly_hydrogen as transfer

RATES = (1.0, base.RATE, 431.163, 509.347, 593.781)
CHANNELS = len(RATES)


def phases(mass):
    mass = np.asarray(mass, dtype=np.float64)
    x = mass[..., None] * np.asarray(RATES)
    x[..., 0] = np.rint(mass)
    k = np.arange(base.BINS) * (-2 * np.pi / base.SIZE)
    return torch.from_numpy(np.exp(1j * x[..., None] * k).astype(np.complex64))


def carriers_table(carriers):
    elements = chem.ELEMENT_MASSES
    charge = carriers[:, 16]
    shifts = np.stack((carriers[:, :16] @ elements, charge * elements[1]), -1)
    total = shifts[..., None] - charge[:, None, None] * chem.ELECTRON + np.arange(-3, 4) * elements[1]
    return phases(total.reshape(len(total), 14))


class Emitter(transfer.Emitter):
    def __init__(self, carriers):
        super().__init__(carriers)
        m = chem.ELEMENT_MASSES
        self.units = phases((m[:, None] + m[1] * np.arange(16)).ravel()).flatten(-2)
        self.carriers = carriers_table(carriers)
        self.hydrogen = phases(m[1]).flatten()
        self.window = torch.cat((self.window, self.window[1:].expand(CHANNELS - 2, -1)))
        self.register_buffer("detectors", torch.tensor(RATES, dtype=torch.float32))

    def bins(self, mz):
        return (mz[:, None] * self.detectors[:, None]).round().long() % base.SIZE

    def law(self, signal, adduct, paths):
        b = len(adduct)
        carrier = torch.view_as_real(self.carriers[adduct.long()]).flatten(2)
        kernel = torch.view_as_complex((paths.shift @ carrier).reshape(b, base.MODES, CHANNELS, base.BINS, 2))
        data = signal.view(b, base.MODES, CHANNELS, base.BINS) * kernel
        raw = torch.fft.irfft((data * paths.mix[:, 1:, None, None]).sum(1) * self.window, n=base.SIZE)
        uniform = raw.new_full((b, CHANNELS - 2, base.SIZE), 1.0 / base.SIZE)
        noise = torch.cat((paths.background, uniform), dim=1)
        result = raw.clamp_min(0) + paths.mix[:, :1, None] * noise + 1e-5 / base.SIZE
        return result / result.sum(2, keepdim=True)

    def spectrum(self, graph, obs, tree, params):
        paths, rates = params
        q, p = base.factors(paths, graph, tree, "joint")
        mass = graph.mass.gather(1, tree.atom.long()).int().repeat_interleave(base.MODES, 0)
        with torch.autocast("cuda", enabled=False):
            count = graph.valid.sum(1, dtype=torch.int32).repeat_interleave(base.MODES)
            children = tree.children.repeat_interleave(base.MODES, 0)
            signal = transfer.poly_transfer.polynomial(
                self.units,
                mass,
                q.flatten(0, 1),
                p.flatten(0, 1),
                children,
                count,
                rates.flatten(0, 1),
                self.hydrogen,
            )
            return self.law(signal, obs.adduct, paths)
