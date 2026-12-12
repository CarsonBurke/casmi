def reconstruct(ratio, atoms):
    n = atoms.float().clamp_min(1)
    return (ratio.float() * n).round() / n
