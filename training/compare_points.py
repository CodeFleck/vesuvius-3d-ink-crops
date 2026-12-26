#!/usr/bin/env python3
"""Compare rebuilt teaching points with the published points.npz, cube by cube and point by point.

  python training/compare_points.py REBUILT.npz points.npz

`identical`: every position, target and label is bit for bit the same, in the same order. `close`: the same points with the same
labels, no coordinate off by more than 0.01 voxel (rounding on another processor). Every other cube is printed. REBUILT may hold only
some of the cubes. Exit code 0 when every cube of REBUILT is identical or close."""
import sys

import numpy as np

CLOSE = 0.01


def load(path):
    z = np.load(path)
    return {k: z[k] for k in z.files}, np.r_[0, np.cumsum(z["npts"], dtype=np.int64)]


def main(new, ref):
    (a, sa), (b, sb) = load(new), load(ref)
    at = {str(c): i for i, c in enumerate(b["cube_id"])}
    total, bad, largest = {}, 0, 0.0
    for i, c in enumerate(map(str, a["cube_id"])):
        t = total.setdefault(c.split("_")[0], [0, 0, 0, 0])
        t[0] += 1
        t[1] += int(a["npts"][i])
        if c not in at:
            print(f"{c}: not in {ref}")
            bad += 1
            continue
        j = at[c]
        x, y = slice(sa[i], sa[i + 1]), slice(sb[j], sb[j + 1])
        if a["npts"][i] != b["npts"][j]:
            print(f"{c}: {a['npts'][i]} points against {b['npts'][j]}")
            bad += 1
            continue
        shift = float(np.abs(a["pos"][x] - b["pos"][y]).max())
        labels = int(((a["label"][x] != b["label"][y]) | (a["target"][x] != b["target"][y])).sum())
        head = all(np.array_equal(a[k][i], b[k][j]) for k in ("split", "scroll_id", "origin_zyx", "seg_ids"))
        if labels or not head or shift > CLOSE:
            print(f"{c}: largest shift {shift:.5f} voxels, {labels} labels differ{'' if head else ', other split, place or segments'}")
            bad += 1
        else:
            t[2 if shift == 0 else 3] += 1
            largest = max(largest, shift)
    for scroll, (n, points, same, close) in total.items():
        print(f"{scroll}: {n} cubes, {points} points: {same} cubes identical, {close} close, {n - same - close} different")
    print(f"{len(set(at) - set(map(str, a['cube_id'])))} cubes of {ref} were not rebuilt; largest shift among identical and close cubes {largest:.5f}")
    if list(a) == list(b) and all(a[k].dtype == b[k].dtype and np.array_equal(a[k], b[k]) for k in b):
        print("every array of the two files is identical")
    return int(bad > 0)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    sys.exit(main(*sys.argv[1:]))
