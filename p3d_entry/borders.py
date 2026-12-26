"""Seamless blocks (config.json: volume.crop_margin).

A crop is used from `margin` voxels inside its faces, and its weight rises from there, so neighbouring crops fade into each
other also where they belong to different blocks. The output regions of blocks therefore overlap. Each block saves, in the folder
.p3d_borders of the output, what its crops say about the voxels it shares. Whoever finishes a shared voxel last writes it with every
crop's share. A block's file goes away when all blocks around it are finished, the folder when the run is.

The sums are whole or half numbers far below 2^23, so float32 holds them exactly and the order in which blocks are finished (a
restart, a split into z ranges) cannot change a single byte."""
from __future__ import annotations

import itertools
import os
import zipfile

import numpy as np

NONE, SCALE = 255, 254.0  # ink as one byte: round(254 p); 255 = no ink value here


def groups(origins, size, edge, margin, lo, hi):
    """Crop origins in pairs, as volume.axis_groups, but the region of a pair is all its crops are used for: regions overlap.
    Crops used for nothing in the range lo..hi of the run are left out."""
    used = {o: (o + margin if i else 0, o + edge - margin if i + 1 < len(origins) else int(size)) for i, o in enumerate(origins)}
    pairs = [tuple(origins[i:i + 2]) for i in range(0, len(origins), 2)]
    return [(tuple(o for o in g if used[o][0] < hi and used[o][1] > lo), used[g[0]][0], max(used[o][1] for o in g)) for g in pairs], used


def pack(ink):
    v = np.asarray(ink, np.float32)
    return np.where(np.isfinite(v), np.rint(np.clip(np.nan_to_num(v), 0, 1) * SCALE), NONE).astype(np.uint8)


class Borders:
    def __init__(self, out, shape, origins, edge, margin, box, record, finished):
        """box: (lo, hi) of the run; record(key) -> the block's journal line or None; finished(line) -> is it done for good?"""
        self.dir = os.path.join(out, ".p3d_borders")
        self.shape, self.box, self.record = shape, box, record
        self.finished = lambda key: finished(record(key))
        both = [groups(o, n, edge, margin, a, b) for o, n, a, b in zip(origins, shape, *box)]
        self.axes, self.used = [b[0] for b in both], [b[1] for b in both]
        self.at = {}  # block key -> its number on each axis
        for ijk in itertools.product(*(range(len(a)) for a in self.axes)):
            reg = [self.axes[d][i][1:] for d, i in enumerate(ijk)]
            if all(b > lo and a < hi for (a, b), lo, hi in zip(reg, *box)):
                self.at["_".join(str(a) for a, _ in reg)] = ijk

    def weight(self, origin, lo, hi):
        """Weight of a crop at the voxels lo..hi: distance to the nearest face of the part it is used for, at least 0.5. A face
        that is the scan's own edge does not count: no other crop could take over there."""
        d = []
        for a, o in enumerate(origin):
            v, (p, q) = np.arange(lo[a], hi[a], dtype=np.float32) + 0.5, self.used[a][o]
            far = np.full(len(v), 2.0 * self.shape[a], np.float32)
            d.append(np.minimum(v - p if p > 0 else far, q - v if q < self.shape[a] else far))
        w = np.minimum(np.minimum(d[0][:, None, None], d[1][None, :, None]), d[2][None, None, :])
        return np.clip(w, 0.5, 96)  # 96: a crop that is alone in the scan

    def crop_region(self, origin):
        """(lo, hi) of the voxels this crop is used for, inside the run's box."""
        u = [self.used[d][o] for d, o in enumerate(origin)]
        return tuple(max(a, lo) for (a, _), lo in zip(u, self.box[0])), tuple(min(b, hi) for (_, b), hi in zip(u, self.box[1]))

    def need_box(self, origin):
        """(lo, hi) in crop voxels of what the crop is used for in a run over the whole scan. Not cut to this run's range, so that a
        crop gets the same model calls, and the same ink, however the scan is split."""
        return [self.used[d][o][0] - o for d, o in enumerate(origin)], [self.used[d][o][1] - o for d, o in enumerate(origin)]

    def region(self, key):
        r = [self.axes[d][i][1:] for d, i in enumerate(self.at[key])]
        return tuple(max(a, lo) for (a, _), lo in zip(r, self.box[0])), tuple(min(b, hi) for (_, b), hi in zip(r, self.box[1]))

    def around(self, key):
        i = self.at[key]
        near = (tuple(a + b for a, b in zip(i, d)) for d in itertools.product((-1, 0, 1), repeat=3) if any(d))
        names = ("_".join(str(self.axes[d][j][1]) for d, j in enumerate(n)) for n in near
                 if all(0 <= j < len(a) for j, a in zip(n, self.axes)))
        return [k for k in names if k in self.at]

    def _file(self, key):
        return os.path.join(self.dir, key + ".npz")

    def _shared(self, key, lo, hi):
        """Mask over the box lo..hi of the voxels that other blocks write too."""
        own = []
        for d, i in enumerate(self.at[key]):
            v = np.arange(lo[d], hi[d])
            m = np.ones(len(v), bool)
            for j in (i - 1, i + 1):
                if 0 <= j < len(self.axes[d]):
                    m &= (v < self.axes[d][j][1]) | (v >= self.axes[d][j][2])
            own.append(m)
        return ~(own[0][:, None, None] & own[1][None, :, None] & own[2][None, None, :])

    def add(self, acc, wacc, region, origin, lo, hi, ink):
        """Add one crop's bytes (box lo..hi) to a block's sums."""
        a, b = [max(p, q) for p, q in zip(lo, region[0])], [min(p, q) for p, q in zip(hi, region[1])]
        if any(q <= p for p, q in zip(a, b)):
            return
        v = ink[tuple(slice(p - o, q - o) for p, q, o in zip(a, b, lo))]
        w = np.where(v != NONE, self.weight(origin, a, b), 0)
        t = tuple(slice(p - o, q - o) for p, q, o in zip(a, b, region[0]))
        acc[t] += v * w  # exact, see above
        wacc[t] += w

    def finish(self, key, crops, writer, replace):
        """crops: [(origin, bytes of its crop_region)] of this block. Saves the shared part, writes the block's region."""
        region = self.region(key)
        shape = [b - a for a, b in zip(*region)]
        acc, wacc = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
        os.makedirs(self.dir, exist_ok=True)
        save = {}
        for origin, ink in crops:
            lo, hi = self.crop_region(origin)
            self.add(acc, wacc, region, origin, lo, hi, ink)
            save["_".join(map(str, origin))] = ink[self._shared(key, lo, hi)]
        tmp = self._file(key) + ".tmp"
        with open(tmp, "wb") as f:
            with zipfile.ZipFile(f, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:  # as np.savez_compressed, but quick
                for name, v in save.items():
                    with z.open(name + ".npy", "w", force_zip64=True) as g:
                        np.lib.format.write_array(g, v)
            f.flush()
            os.fsync(f.fileno())
        replace(tmp, self._file(key))
        final = np.zeros(shape, bool)  # voxels that are on disk already with every share
        for k in self.around(key):
            if self.record(k) is None:
                continue
            if not os.path.exists(self._file(k)):  # all of its neighbours were done once: this block is being run again
                a, b = self.region(k)
                final[tuple(slice(max(p, r) - r, max(min(q, s), r) - r) for p, q, r, s in zip(a, b, *region))] = True
                continue
            with np.load(self._file(k)) as z:
                for name in z.files:
                    origin = tuple(int(v) for v in name.split("_"))
                    lo, hi = self.crop_region(origin)
                    if any(min(q, s) <= max(p, r) for p, q, r, s in zip(lo, hi, *region)):
                        continue
                    ink = np.full([q - p for p, q in zip(lo, hi)], NONE, np.uint8)
                    ink[self._shared(k, lo, hi)] = z[name]
                    self.add(acc, wacc, region, origin, lo, hi, ink)
        out = np.clip(np.rint(acc / np.maximum(wacc, 0.5) * np.float32(255 / SCALE)), 0, 255).astype(np.uint8)
        if final.any():
            out[final] = writer.read_region(region[0], shape)[final]
        writer.write_region(region[0], out)

    def tidy(self, key=None):
        """Remove files nobody needs any more: around a block just finished, or (no key) all of them if every block is done."""
        for k in ([key] + self.around(key)) if key else list(self.at):
            if self.finished(k) and all(self.finished(q) for q in self.around(k)) and os.path.exists(self._file(k)):
                try:
                    os.remove(self._file(k))
                except PermissionError:  # a virus scanner holds it; a file left over does no harm and is tried again at the end
                    pass
        if key is None and os.path.isdir(self.dir) and not os.listdir(self.dir):
            os.rmdir(self.dir)
