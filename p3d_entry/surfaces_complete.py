"""Join and complete the surfaces of one crop (config.json: surfaces.complete, false if not set).

The page-finder's signal is weak where layers are pressed together, so one papyrus sheet is often found as several pieces with
gaps between them, and the reader is less sure near the edge of a piece. This step joins the pieces that lie on the same layer
and continues each sheet over the whole crop, so that it is read as one:

  1. Depth function: one smooth function phi for the whole crop whose gradient follows the direction across the layers, taken
     from the page-finder's sheet probability. Its level sets run along the layers. phi is solved on cells of 8 voxels and
     corrected twice in the straightened crop.
  2. Each piece is one level of phi plus a slowly varying rest: the mean of phi at its points, smoothed over SIGMA pixels and
     held to the piece's middle level far from any point.
  3. A piece of which more than half lies within JOIN voxels of the sheet of a larger piece is joined to that sheet.
  4. The sheet is the surface phi = level over the whole crop, with normals from its slope.

Only this crop's page-finder output, the pieces found in it and the direction to the scroll centre are used. SIGMA and JOIN are
the same for every scroll. A sheet continues through places where the page-finder saw nothing: there it follows the layers around
it, and it can be wrong. The method describes every sheet as a height over one plane, so a crop that holds the scroll centre
itself, where the layers close in circles, is left as it is. Only the centre at the crop's middle height is looked at (holds_centre):
a leaning centre line that crosses another part of the crop is not noticed."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_erosion, gaussian_filter, map_coordinates
from scipy.special import expit

from .errors import CropGeometryError

SIGMA = 24.0  # pixels: smoothing of a sheet's level
JOIN = 4.0    # voxels: pieces this close to a sheet belong to it
CELL = 8      # voxels per cell of the depth function
PIX = 8       # pixels between the points at which a sheet's height is solved
STRIDE = 2    # voxels per value of the page-finder output
_OPS = {}     # cells per side -> difference operators


def completes_sheets(cfg, n=None):
    """surfaces.complete from config.json. True or false; anything else, or a crop size it cannot work with, is refused.
    n: edge of the crop at hand; not given: volume.crop_edge."""
    v = cfg.get("surfaces", {}).get("complete", False)
    if not isinstance(v, bool):
        raise ValueError(f'config.json: surfaces.complete must be true or false, not {v!r}')
    if v:
        n = int(cfg.get("volume", {}).get("crop_edge", cfg.get("cube", 192)) if n is None else n)
        if n % CELL or n < 6 * CELL or int(cfg.get("dense_stride", STRIDE)) != STRIDE or float(cfg.get("dense_half", 0.5)) != 0.5:
            raise ValueError(f"config.json: surfaces.complete needs a crop edge that is a multiple of {CELL} (at least {6 * CELL}; here {n}), "
                             f"dense_stride {STRIDE} and dense_half 0.5")
    return v


def holds_centre(centre_yx, n):
    """Does the scroll centre, at the crop's middle height, lie inside this crop? centre_yx is crop-local."""
    return all(-0.5 <= float(c) <= n - 0.5 for c in centre_yx)


# -- 1: depth function
def _directions(f, smooth, ok=None):
    """Direction across the layers and how clear it is, per cell, from the structure tensor of f (one value per 2 voxels)."""
    k = CELL // STRIDE
    m = f.shape[0] // k
    g = np.gradient(gaussian_filter(f, 1.0))
    if ok is not None:
        g = [a * ok for a in g]
    J = np.empty((m, m, m, 3, 3), np.float32)
    for a in range(3):
        for b in range(a, 3):
            t = gaussian_filter(g[a] * g[b], smooth, mode="nearest")
            J[..., a, b] = J[..., b, a] = t.reshape(m, k, m, k, m, k).mean((1, 3, 5))
    ev, vec = np.linalg.eigh(J)
    tr = ev.sum(-1)
    clear = (ev[..., 2] - ev[..., 1]) / np.maximum(tr, 1e-9) * (tr > 0.02 * np.median(tr))
    return vec[..., 2], clear.astype(np.float32)


def _axes(d, c, r):
    """Mean direction n0 across the layers, toward the scroll centre (r), and two axes in the plane: e1 along z, e2 = n0 x e1."""
    n0 = np.linalg.eigh(np.einsum("ijka,ijkb,ijk->ab", d, d, c))[1][:, 2]
    n0 = -n0 if n0 @ r < 0 else n0
    e1 = np.array([1.0, 0, 0]) - n0[0] * n0
    if np.linalg.norm(e1) < 1e-6:  # layers lying exactly in a z plane
        e1 = np.array([0.0, 1.0, 0]) - n0[1] * n0
    e1 /= np.linalg.norm(e1)
    return n0, e1, np.cross(n0, e1)


def _operators(m):
    """First differences between cells, and the sum of the squared second differences, for m cells a side."""
    from scipy import sparse as S
    if m not in _OPS:
        one = S.identity(m, format="csr")
        d1 = S.diags([-1.0, 1.0], [0, 1], shape=(m - 1, m)) / CELL
        d2 = S.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(m - 2, m))

        def along(d):
            return [S.kron(S.kron(a, b), c, format="csr") for a, b, c in ((d, one, one), (one, d, one), (one, one, d))]
        _OPS[m] = along(d1), sum(x.T @ x for x in along(d2))
    return _OPS[m]


def _solve_depth(d, c, n0, lam):
    """phi on the cell centres: its gradient is closest to the directions d (weight c), lam keeps it smooth, its mean is 0."""
    from scipy import sparse as S
    from scipy.sparse.linalg import cg
    m = d.shape[0]
    half = (m * CELL - 1) / 2.0
    s = np.sign(d @ n0)
    s[s == 0] = 1
    d = d * s[..., None]
    w = c * np.clip((np.abs(d @ n0) - 0.3) / 0.4, 0, 1) + 1e-3
    d = np.where((c > 0)[..., None], d, n0)
    D, bend = _operators(m)
    A, b = lam / CELL ** 2 * bend, 0

    def between(v, a):
        return ((np.take(v, range(1, m), a) + np.take(v, range(m - 1), a)) / 2).ravel()
    for a in range(3):
        W = between(w, a)
        A = A + D[a].T @ S.diags(W) @ D[a]
        b = b + D[a].T @ (W * between(d[..., a], a))
    flat = (np.stack(np.meshgrid(*[np.arange(m) * CELL + 3.5 - half] * 3, indexing="ij"), -1) @ n0).ravel()
    A = A + 1e-7 * S.identity(m ** 3)
    x, _ = cg(A.tocsr(), b + 1e-7 * flat, x0=flat, rtol=1e-5, maxiter=600, M=S.diags(1 / A.diagonal()))
    return (x - x.mean()).reshape(m, m, m).astype(np.float32)


def _phi_at(phi, X, n0):
    """phi at crop-local zyx points; beyond the outer cell centres continued straight along n0."""
    q = np.clip(X, 3.5, 3.5 + CELL * (phi.shape[0] - 1))
    v = map_coordinates(phi, np.moveaxis((q - 3.5) / CELL, -1, 0), order=1, mode="nearest")
    return v + (X - q) @ n0


def _heights_grid(half):
    """Heights above the middle plane, 3 voxels apart, that cover the crop's diagonal."""
    k = 3.0 * np.ceil(half * np.sqrt(3.0) / 3.0)
    return np.arange(-k, k + 1, 3.0)


def _phi_columns(g, u, v, w):
    """phi over the plane points (u, v) at the heights w, made strictly increasing along w."""
    X = g["c0"] + u[:, None, None, None] * g["e1"] + v[None, :, None, None] * g["e2"] + w[None, None, :, None] * g["n0"]
    return np.maximum.accumulate(_phi_at(g["phi"], X, g["n0"]), 2) + 1e-4 * np.arange(len(w))


def _straighten(f, g):
    """f on the axes (e1, e2, phi) instead of (z, y, x), one value per 2 voxels; 0 outside the crop."""
    c0, m = g["c0"], f.shape[0]
    a = np.arange(m) * STRIDE + 0.5 - c0
    w = _heights_grid(c0)
    edge = c0 + 4.5
    u = np.arange(-edge, edge + 1, 8.0)
    ph = _phi_columns(g, u, u, w)
    h = np.stack([[np.interp(a, ph[i, j], w) for j in range(len(u))] for i in range(len(u))])
    q = (a + edge) / 8
    A, B, C = np.meshgrid(q, q, np.arange(m), indexing="ij")
    h = map_coordinates(h, [A, B, C], order=1)
    Y = c0 + a[:, None, None, None] * g["e1"] + a[None, :, None, None] * g["e2"] + h[..., None] * g["n0"]
    return map_coordinates(f, np.moveaxis((Y - 0.5) / STRIDE, -1, 0), order=1, mode="constant", cval=0.0)


def _corrected(g, f):
    """Straighten the crop with the present phi, measure the slope that is left, correct phi."""
    c0, m = g["c0"], g["phi"].shape[0]
    ok = binary_erosion(_straighten(np.ones_like(f), g) > 0.99, iterations=3)
    d, c = _directions(_straighten(f, g), (8.0, 8.0, 2.0), ok)
    up = np.array([0.0, 0, 1])
    psi = _solve_depth(d, c, up, 0.005)
    x = np.stack(np.meshgrid(*[np.arange(m) * CELL + 3.5] * 3, indexing="ij"), -1) - c0
    q = np.stack([x @ g["e1"], x @ g["e2"], g["phi"]], -1) + c0
    return dict(g, phi=_phi_at(psi, q, up).astype(np.float32))


def depth_function(p, r):
    """p: sheet probability, one value per 2 voxels; r: direction to the scroll centre. -> dict(phi, n0, e1, e2, c0)"""
    d, c = _directions(p, 3.0)
    n0, e1, e2 = _axes(d, c, r)
    g = dict(phi=_solve_depth(d, c, n0, 0.02), n0=n0, e1=e1, e2=e2, c0=(p.shape[0] * STRIDE - 1) / 2.0)
    for _ in range(2):
        g = _corrected(g, p)
    if not np.isfinite(g["phi"]).all():
        raise CropGeometryError("no depth function for this crop")
    return g


# -- 2, 3: pieces to sheets
def _level(shape, i, j, f, middle):
    """Smoothed mean of f - middle at the pixels (i, j); no more than 16 points count per pixel; a weak pull (0.016) to middle."""
    k = np.rint(i).astype(int).clip(0, shape[0] - 1), np.rint(j).astype(int).clip(0, shape[1] - 1)
    a, b = np.zeros(shape), np.zeros(shape)
    np.add.at(a, k, f - middle)
    np.add.at(b, k, 1.0)
    c = np.minimum(b, 16) / np.maximum(b, 1)
    s = SIGMA / PIX
    return middle + gaussian_filter(a * c, s) / (gaussian_filter(b * c, s) + 0.02 * 16 * 0.05)


def _join(pieces, shape):
    """-> [(level map, numbers of the pieces in it)], from the largest piece down; a joined piece starts no sheet of its own."""
    used, out = set(), []
    for k, s in enumerate(pieces):
        if k in used:
            continue
        middle = float(np.median(s["f"]))
        level = _level(shape, s["i"], s["j"], s["f"], middle)
        for _ in range(2):
            members, parts = [k], [(s["i"], s["j"], s["f"])]
            for h, z in enumerate(pieces):
                if h == k or h in used:  # a piece that has its sheet already does not pull this one onto it
                    continue
                near = np.abs(z["f"] - map_coordinates(level, [z["i"], z["j"]], order=1, mode="nearest")) <= JOIN
                if near.mean() > 0.5:
                    members.append(h)
                    parts.append((z["i"][near], z["j"][near], z["f"][near]))
            level = _level(shape, *(np.concatenate(a) for a in zip(*parts)), middle)
        used.update(members)
        out.append((level, members))
    return out


# -- 4: whole sheets
def complete_sheets(surfaces, sheet_logit, r, step):
    """surfaces: the pieces of stage A; sheet_logit: the page-finder's sheet output of the crop; r: direction to the scroll
    centre; step: pixel size in voxels. -> list of sheets, each with pos, nrm (H, W, 3) and valid (H, W), rows along u and
    columns along v as meshfree.slab_from_points gives them, and the table values of the pieces in it."""
    r = np.asarray(r, float)
    sheet_logit = np.asarray(sheet_logit, np.float32)
    if not (np.isfinite(r).all() and np.linalg.norm(r) > 0 and np.isfinite(sheet_logit).all()):
        raise CropGeometryError("page-finder output or direction to the scroll centre is not finite")
    if not surfaces:
        return []
    try:
        g = depth_function(expit(sheet_logit), r)
    except np.linalg.LinAlgError as e:
        raise CropGeometryError(f"no depth function for this crop: {e}") from e
    c0, n0, e1, e2 = g["c0"], g["n0"], g["e1"], g["e2"]
    corners = np.array(np.meshgrid(*[[-c0, c0]] * 3)).reshape(3, -1).T
    hh, ww = (int(2 * np.abs(corners @ e).max() / step) // 2 * 2 + 2 for e in (e1, e2))
    uu, vv = (np.arange(hh) - (hh - 1) / 2) * step, -(np.arange(ww) - (ww - 1) / 2) * step  # columns run along -v up to the end
    ra, ca = np.arange(-PIX, hh + 2 * PIX, PIX), np.arange(-PIX, ww + 2 * PIX, PIX)
    w = _heights_grid(c0)
    F = _phi_columns(g, (ra - (hh - 1) / 2) * step, -(ca - (ww - 1) / 2) * step, w)
    pieces = []
    for s in surfaces:
        p = np.asarray(s["pts"])
        x = p - c0
        pieces.append(dict(f=_phi_at(g["phi"], p, n0), i=((x @ e1) / step + (hh - 1) / 2 + PIX) / PIX,
                           j=(-(x @ e2) / step + (ww - 1) / 2 + PIX) / PIX, s=s, n=len(p)))
    pieces.sort(key=lambda s: -s["n"])
    rr, cc = np.meshgrid(np.arange(hh) / PIX + 1, np.arange(ww) / PIX + 1, indexing="ij")
    out = []
    for level, members in _join(pieces, F.shape[:2]):
        h = np.array([[np.interp(level[a, b], F[a, b], w) for b in range(len(ca))] for a in range(len(ra))])
        h = map_coordinates(gaussian_filter(h, 0.7), [rr, cc], order=1)
        pos = c0 + uu[:, None, None] * e1 + vv[None, :, None] * e2 + h[..., None] * n0
        n = n0 - (np.gradient(h, axis=0) / step)[..., None] * e1 + (np.gradient(h, axis=1) / step)[..., None] * e2
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
        valid = ((pos >= 0) & (pos <= 2 * c0)).all(-1)
        own = [pieces[k]["s"] for k in members]
        cols = np.array([s["n_columns"] for s in own], float)
        faces = [(s["face_cos"], c) for s, c in zip(own, cols) if s["face_cos"] is not None]
        out.append(dict(pos=np.flip(pos, 1), nrm=np.flip(n, 1), valid=np.flip(valid, 1), n_pieces=len(own), n_columns=int(cols.sum()),
                        mean_p=float(np.average([s["mean_p"] for s in own], weights=cols)),
                        face_cos=float(np.average([f for f, _ in faces], weights=[c for _, c in faces])) if faces else None,
                        tilt_deg=float(np.degrees(np.arccos(np.clip(n0 @ r / np.linalg.norm(r), -1, 1)))),
                        plane_rms=float(h[valid].std()) if valid.any() else 0.0))
    return out


def slab_from_sheet(s, vol, step, n_planes, want):
    """As meshfree.slab_from_points, for a sheet of complete_sheets: n_planes planes along its normals. Pixels where every plane
    is 0 (outside the scan) do not count. want(valid, pos, nrm) false, before or after that: None."""
    pos, nrm, valid = s["pos"], s["nrm"], s["valid"]
    if not want(valid, pos, nrm):
        return None
    slab = np.zeros((n_planes,) + valid.shape, np.uint8)
    p, n = pos[valid], nrm[valid]
    for q in range(n_planes):
        x = p + (q - (n_planes - 1) / 2.0) * step * n
        slab[q][valid] = np.clip(np.rint(map_coordinates(vol, x.T, order=1, mode="constant", cval=0.0, prefilter=False)), 0, 255)
    valid = valid & (slab.max(0) > 0)
    if not want(valid, pos, nrm):
        return None
    return dict(slab=slab, pos=np.where(valid[..., None], pos, np.nan), nrm=np.where(valid[..., None], nrm, np.nan), valid=valid,
                tilt_deg=s["tilt_deg"], plane_rms=s["plane_rms"])
