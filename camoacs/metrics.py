"""Performance indicators for minimisation problems (3 objectives)."""
import numpy as np
from .algorithms import nondominated_mask


def hv2d(P, ref):
    P = P[np.all(P < ref, 1)]
    if not len(P):
        return 0.0
    P = P[np.argsort(P[:, 0])]
    ymin = np.minimum.accumulate(P[:, 1])
    xs = np.append(P[:, 0], ref[0])
    return float(np.sum((xs[1:] - xs[:-1]) * (ref[1] - ymin)))


def hv3d(P, ref):
    """Exact hypervolume by slicing along the 3rd objective."""
    P = np.asarray(P, float)
    P = P[np.all(P < ref, 1)]
    if not len(P):
        return 0.0
    P = P[np.argsort(P[:, 2])]
    zs = np.append(P[:, 2], ref[2])
    hv = 0.0
    for k in range(len(P)):
        dz = zs[k + 1] - zs[k]
        if dz > 0:
            hv += dz * hv2d(P[:k + 1, :2], ref[:2])
    return hv


def igd(P, R):
    d = np.sqrt(((R[:, None, :] - P[None]) ** 2).sum(-1))
    return float(d.min(1).mean())


def spacing(P):
    if len(P) < 3:
        return 0.0
    d = np.abs(P[:, None, :] - P[None]).sum(-1)
    np.fill_diagonal(d, np.inf)
    dm = d.min(1)
    return float(np.sqrt(((dm - dm.mean()) ** 2).sum() / (len(P) - 1)))


class Normaliser:
    def __init__(self, fronts):
        A = np.vstack([f for f in fronts if len(f)])
        self.lo = A.min(0); self.hi = A.max(0)
        self.ref_front = None
        nd = A[nondominated_mask(A)]
        self.ref_front = self(nd)

    def __call__(self, F):
        return (np.asarray(F) - self.lo) / np.maximum(self.hi - self.lo, 1e-12)


def knee(Fn):
    """Index of the compromise solution: minimum distance to the ideal point (normalised space)."""
    return int(np.argmin(np.sqrt((Fn ** 2).sum(1))))
