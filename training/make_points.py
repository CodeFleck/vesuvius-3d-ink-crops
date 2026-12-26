#!/usr/bin/env python3
"""Rebuild the teaching points (points.npz) of the page-finder head from public data.

  python training/make_points.py --data DIR --out FILE.npz

Downloads 121 published segment meshes and 4 published scan-to-scan transforms into DIR/meshes (2.1 GB, kept) and writes FILE.npz.
About 10 minutes after the download, 2 GB of memory, no graphics card. --only SCROLL builds one of the four scrolls.

What is done: each mesh was traced on a fine scan (about 2.4 um); the published transform carries its vertices p and normals n into
the coarse scan (about 9 um) that the page-finder reads. n is turned towards the written side. Every vertex in a 192-voxel cube gives
  sheet   p: 1    p + 8n, p - 9n: 0 (left out within 3 voxels of any mesh vertex in the cube: that is another sheet)
  face    p + 4n: 1 (written side)    p - 4n: 0
Label points outside the cube are left out. A cube gets at most 12,000 vertices, drawn at random.

Two lists made by us come with this script. They are choices, not data that can be derived again:
  points_segments.csv   the meshes, in order, with the sha256 of their x, y and z.tif taken together
  points_cubes.csv      the 1422 cubes drawn, in order, and the number of vertices we found in each. 1125 are kept: a cube with
                        fewer than 2000 vertices, or a training cube that a held-out segment passes through, is left out."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
BUCKET = "https://vesuvius-challenge-open-data.s3.amazonaws.com/"
# name: coarse scan, transform, does the transform run from fine to coarse, sign that turns a mesh normal to the written side
SCROLLS = {
    "PHerc0139": ("20250728140407-9.362um-1.2m-113keV-masked.zarr", "20260102150214-to-20250728140407-r2", True, 1),
    "PHerc0814": ("20250804134230-9.362um-1.2m-113keV-masked.zarr", "20260309142202-to-20250804134230-r2", True, 1),
    "PHerc0009B": ("20250521125136-8.640um-1.2m-116keV-masked.zarr", "20250521125136-to-20250820154339-r2", False, 1),
    "PHerc0500P2": ("20250820143440-9.362um-1.2m-113keV-masked.zarr", "20250526151718-to-20250820143440-r2", True, -1)}
HELD_OUT_SCROLL = "PHerc0009B"
HELD_OUT_SEGMENTS = {"PHerc0814__20260226000000-46527_2um_try2", "PHerc0139__20250108000004-w029_2025010827",
                     "PHerc0139__20260317000000-w035_2026031718"}
SPLITS = ("train", "eval_seg", "eval_scroll")
EDGE, MAX_VERTICES, MIN_VERTICES, SAME_SHEET, SEED = 192, 12000, 2000, 3.0, 20261210


def get(data, path):
    """The local copy of one file of the public bucket, downloaded if it is not there."""
    out = os.path.join(data, "meshes", *path.split("/"))
    if not os.path.exists(out):
        os.makedirs(os.path.dirname(out), exist_ok=True)
        for attempt in range(6):
            try:
                with urllib.request.urlopen(BUCKET + path, timeout=120) as r, open(out + ".part", "wb") as f:
                    while block := r.read(1 << 20):
                        f.write(block)
                    if r.length:
                        raise OSError(f"{path}: download cut short")
                break
            except OSError:
                if attempt == 5:
                    raise
                time.sleep(2 * (attempt + 1))
        os.replace(out + ".part", out)
    return out


def read_list(name):
    with open(os.path.join(HERE, name), newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_mesh(data, seg):
    """Vertices (rows, columns, xyz) in voxels of the fine scan; nan where the mesh has none."""
    with ThreadPoolExecutor(3) as ex:
        files = list(ex.map(lambda a: get(data, f"{seg['mesh']}/{a}.tif"), "xyz"))
    h = hashlib.sha256()
    for p in files:
        with open(p, "rb") as f:
            h.update(f.read())
    if h.hexdigest() != seg["sha256"]:
        raise SystemExit(f"{seg['mesh']}: not the files we used (delete them to download again)")
    P = np.stack([np.asarray(Image.open(p)) for p in files], -1).astype(np.float64)
    P[P[..., 0] < 0] = np.nan
    return P


def normals_of(P):
    """Unit normals: step along the rows x step along the columns; central differences, one-sided at a gap."""
    steps = []
    for axis in (0, 1):
        after, before = np.roll(P, -1, axis), np.roll(P, 1, axis)
        edge = [slice(None)] * 3
        edge[axis] = 0
        before[tuple(edge)] = np.nan
        edge[axis] = -1
        after[tuple(edge)] = np.nan
        c = (after - before) / 2
        steps.append(np.where(np.isnan(c), np.where(np.isnan(after - P), P - before, after - P), c))
    n = np.cross(*steps)
    with np.errstate(invalid="ignore", divide="ignore"):
        return n / np.linalg.norm(n, axis=-1, keepdims=True)


def normals(P, rows=200):
    """normals_of in blocks of rows, each with one more row on either side, to save memory."""
    n = np.empty_like(P)
    for i in range(0, len(P), rows):
        a = max(i - 1, 0)
        n[i:i + rows] = normals_of(P[a:i + rows + 1])[i - a:][:rows]
    return n


class FineToCoarse:
    """The published transform: a matrix plus a thin-plate spline, on xyz points."""

    def __init__(self, record, forward):
        M = np.asarray(record["transformation_matrix"], float)
        if not forward:
            M = np.hstack([np.linalg.inv(M[:, :3]), (-np.linalg.inv(M[:, :3]) @ M[:, 3])[:, None]])
        d = record["deformation"] if forward else record["deformation"]["inverse"]
        self.M, self.scale, centre = M, np.float32(d["scale"]), np.asarray(d["centre"], float)
        self.centre = centre.astype(np.float32)
        self.control = ((np.asarray(d["control_points"], float) - centre) / float(d["scale"])).astype(np.float32)
        self.weights, self.affine = np.asarray(d["weights"], np.float32), np.asarray(d["affine"], np.float32)

    def linear(self, p):
        return p @ self.M[:, :3].T + self.M[:, 3]

    def bend(self, p):
        out = np.empty((len(p), 3), np.float32)
        for i in range(0, len(p), 32768):
            u = ((p[i:i + 32768] - self.centre) / self.scale).astype(np.float32)
            r = np.sqrt(((u[:, None, :] - self.control[None]) ** 2).sum(-1))
            out[i:i + 32768] = -r @ self.weights + np.hstack([np.ones((len(u), 1), np.float32), u]) @ self.affine
        return out

    def __call__(self, p):
        out = np.empty_like(p)
        for i in range(0, len(p), 200000):
            out[i:i + 200000] = self.linear(p[i:i + 200000]) + self.bend(p[i:i + 200000])
        return out


def near_cubes(pos, origins, shape):
    """Which positions (zyx) lie in a 64-voxel block that a cube with a 16-voxel margin touches. Only saves time."""
    n = np.ceil(np.asarray(shape) / 64).astype(int)
    grid = np.zeros(tuple(n), bool)
    for o in origins:
        lo, hi = np.maximum(o - 16, 0) // 64, np.minimum(o + EDGE + 16, np.asarray(shape) - 1) // 64
        grid[lo[0]:hi[0] + 1, lo[1]:hi[1] + 1, lo[2]:hi[2] + 1] = True
    return grid[tuple(np.clip(np.floor(pos / 64).astype(int), 0, n - 1).T)]


def carry(P, to_coarse, sign, origins, shape):
    """Vertices and normals (zyx, float32) in voxels of the coarse scan, for the part of the mesh near the cubes."""
    n = normals(P)
    ok = np.isfinite(n[..., 0]).ravel()
    p, n = P.reshape(-1, 3)[ok], n.reshape(-1, 3)[ok]
    near = np.zeros(ok.size, bool)
    near[ok] = near_cubes(to_coarse.linear(p)[:, ::-1], origins, shape)
    near = ndimage.binary_dilation(near.reshape(P.shape[:2]), iterations=2).ravel()[ok]
    p, n = p[near], n[near]
    q = to_coarse(p)
    m = to_coarse(p + 20.0 * n) - q
    length = np.linalg.norm(m, axis=1, keepdims=True)
    m = m / np.where(length > 0, length, 1.0)
    return q[:, ::-1].astype(np.float32), m[:, ::-1].astype(np.float32) * np.float32(sign)


def share_out(pos, nrm, origins):
    """(cube number, vertices, normals) for every cube that holds a vertex. Order in a cube: by 192-voxel cell, then as in the mesh."""
    def code(cell):
        return (cell[..., 0] * 4096 + cell[..., 1]) * 4096 + cell[..., 2]
    c = code(np.floor(pos).astype(np.int64) // EDGE)
    order = np.argsort(c, kind="stable")
    c, pos, nrm = c[order], pos[order], nrm[order]
    corners = np.stack(np.meshgrid([0, 1], [0, 1], [0, 1], indexing="ij"), -1).reshape(-1, 3) * (EDGE - 1)
    for i, o in enumerate(origins):
        cells = np.unique(code((o + corners) // EDGE))
        k = np.concatenate([np.arange(a, b) for a, b in zip(np.searchsorted(c, cells), np.searchsorted(c, cells, "right"))])
        k = k[np.all((pos[k] >= o) & (pos[k] < o + EDGE), axis=1)]
        if len(k):
            yield i, pos[k], nrm[k]


def label_points(p, n):
    """Label points of one cube: position in the cube, target (0 sheet, 1 face), label."""
    gap = np.concatenate([p + 8 * n, p + -9 * n])
    d, _ = cKDTree(p.astype(np.float64)).query(gap.astype(np.float64), distance_upper_bound=SAME_SHEET)
    gap = gap[~(d <= SAME_SHEET)]
    pos = np.concatenate([p, gap, p + 4 * n, p + -4 * n]).astype(np.float32)
    size = [len(p), len(gap), len(p), len(p)]
    target, label = np.repeat(np.uint8([0, 0, 1, 1]), size), np.repeat(np.uint8([1, 0, 1, 0]), size)
    ok = np.all((pos >= 0) & (pos < EDGE), axis=1)
    return pos[ok], target[ok], label[ok]


def split_of(cube, inside):
    if cube["scroll"] == HELD_OUT_SCROLL:
        return "eval_scroll"
    if cube["scroll"] + "__" + cube["drawn_by"] in HELD_OUT_SEGMENTS:
        return "eval_seg"
    return None if HELD_OUT_SEGMENTS & set(inside) else "train"


def build(data, only=None):
    segments, cubes = read_list("points_segments.csv"), read_list("points_cubes.csv")
    number = {s["scroll"] + "__" + s["segment"]: i for i, s in enumerate(segments)}
    # The random choice of 12,000 vertices runs through all cubes in order. It uses the counts in the list, so that one vertex more or
    # less in one cube (rounding on another processor) does not change the choice in all cubes after it.
    rng, chosen = np.random.default_rng([SEED, 2]), {}
    for i, c in enumerate(cubes):
        if int(c["points_inside"]) > MAX_VERTICES:
            chosen[i] = rng.choice(int(c["points_inside"]), MAX_VERTICES, replace=False)
    kept, other_count, t0 = [], 0, time.time()
    for scroll_id, (scroll, (volume, transform, forward, sign)) in enumerate(SCROLLS.items()):
        if only and scroll != only:
            continue
        with open(get(data, f"{scroll}/volumes/{volume}/0/.zarray"), encoding="utf-8") as f:
            shape = json.load(f)["shape"]
        with open(get(data, f"{scroll}/transforms/{transform}/fit/transform.json"), encoding="utf-8") as f:
            to_coarse = FineToCoarse(json.load(f), forward)
        mine = [i for i, c in enumerate(cubes) if c["scroll"] == scroll]
        origins = np.array([[int(cubes[i]["origin_" + a]) for a in "zyx"] for i in mine], np.int64)
        found = [[] for _ in mine]
        for s in segments:
            if s["scroll"] == scroll:
                pos, nrm = carry(load_mesh(data, s), to_coarse, sign, origins, shape)
                for i, p, n in share_out(pos, nrm, origins):
                    found[i].append((scroll + "__" + s["segment"], p, n))
                print(f"{scroll} {s['segment']}: {time.time() - t0:.0f} s", flush=True)
        for i, o, parts in zip(mine, origins, found):
            c, inside = cubes[i], sorted(name for name, _, _ in parts)
            count = sum(len(p) for _, p, _ in parts)
            other_count += count != int(c["points_inside"])
            split = split_of(c, inside)
            if count < MIN_VERTICES or split is None:
                continue
            p, n = np.concatenate([p for _, p, _ in parts]), np.concatenate([n for _, _, n in parts])
            if i in chosen:
                k = chosen[i][chosen[i] < count]
                p, n = p[k], n[k]
            kept.append(((scroll_id, *o.tolist()), "{}_{:05d}_{:05d}_{:05d}".format(scroll, *o), SPLITS.index(split),
                         [number[name] for name in inside], label_points(p - o.astype(np.float32), n)))
    print(f"{len(kept)} cubes kept; {other_count} cubes hold another number of vertices than in our list (expected: 0)")
    return sorted(kept, key=lambda k: k[0])


def pack(kept, out):
    origin = np.array([k[0][1:] for k in kept], np.int32)
    in_cube = np.full((len(kept), 24), -1, np.int16)
    for i, k in enumerate(kept):
        in_cube[i, :len(k[3])] = k[3][:24]
    cell = origin // EDGE
    np.savez(out, cube_codes=(cell[:, 0] * 512 + cell[:, 1]) * 512 + cell[:, 2], origin_zyx=origin,
             cube_id=np.array([k[1] for k in kept], "<U32"), split=np.array([k[2] for k in kept], np.uint8),
             npts=np.array([len(k[4][0]) for k in kept], np.int32), pos=np.concatenate([k[4][0] for k in kept]),
             target=np.concatenate([k[4][1] for k in kept]), label=np.concatenate([k[4][2] for k in kept]),
             scroll_id=np.array([k[0][0] for k in kept], np.uint8), seg_ids=in_cube)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="folder for the downloads")
    ap.add_argument("--out", required=True, help="the .npz file to write; it must not exist yet")
    ap.add_argument("--only", choices=SCROLLS, help="build the cubes of one scroll")
    a = ap.parse_args()
    if not a.out.endswith(".npz") or os.path.exists(a.out):
        ap.error("--out must be a new .npz file")
    pack(build(a.data, a.only), a.out)
    with open(a.out, "rb") as f:
        print(a.out, "sha256", hashlib.file_digest(f, "sha256").hexdigest())


if __name__ == "__main__":
    main()
