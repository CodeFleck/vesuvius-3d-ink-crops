"""A volume or a z-range: overlapping crops -> blended uint8 probability OME-Zarr.

Tiling: 192-voxel crops (1.8 mm at 9.36 um, under the 2.5 mm limit) on a lattice with stride 128
(64-voxel overlap), and blended with the fixed weight window
    w = min over axes of min(v + 0.5, 192 - v - 0.5)
so neighbouring crops fade into each other everywhere. The work is done in blocks of 2x2x2 neighbouring crops; what a block
says about voxels it shares with the blocks around it waits on disk until those are done (borders.py), so the volume can be
streamed without holding it in memory. Without crop_margin in config.json blocks do not fade into
each other: a visible step every 256 voxels.

Writes OME-Zarr v2 (uncompressed uint8, chunked). ``--z0/--z1`` select a z range; the output
array starts at that range and its global offset is recorded in root ``p3d_entry.json`` and in
``.zattrs``. Blocks are journaled in ``.p3d_progress.jsonl`` so a restart resumes."""
from __future__ import annotations

import errno
import functools
import hashlib
import http.client
import itertools
import json
import os
import re
import socket
import threading
import time
import traceback
import urllib.parse
import urllib.request
import zlib
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .borders import Borders, pack
from .errors import CROP_ERRORS
from .pipeline import infer_crop, painting_half_width
from .pool import CropsAhead, closes_helpers, need_box_of
from .surfaces_complete import completes_sheets

UA = {"User-Agent": "research-client"}
_TRIES_403 = 3
_AWAY_MIN = 60  # a server or network that is away during a run is waited for so long
_FETCH_THREADS = 8  # scan chunks of one crop fetched at a time from a server
_CROP_ATTEMPTS = 2  # a block with a failed crop is run once more on resume, then left


def _raw_bytes(out):
    """What a codec returned (bytes, buffer or array) as plain C-order bytes."""
    if isinstance(out, (bytes, bytearray)):
        return out
    return np.ascontiguousarray(out).tobytes()


def _delta3d_decoder():
    """decode(payload, n) -> raw bytes with the organisers' codec, resolved when the volume is opened.
    The documented API (package README) is Delta3D(...).decode(encoded); a module-level decompress(payload, n) is
    accepted as well. Neither present: stop here, before any crop."""
    try:
        import vc_delta3d  # MIT, https://github.com/ScrollPrize/vc-delta3d
    except ImportError as e:
        raise ImportError("this volume uses the vc-delta3d codec: install the package vc-delta3d==0.3.2 "
                          "(requirements.txt); nothing is read without it") from e
    cls = getattr(vc_delta3d, "Delta3D", None)
    if cls is not None and callable(getattr(cls, "decode", None)):
        codec = cls(predictor="fast")  # the predictor only matters for encoding
        return lambda payload, n: _raw_bytes(codec.decode(payload))
    fn = getattr(vc_delta3d, "decompress", None)
    if callable(fn):
        return lambda payload, n: _raw_bytes(fn(payload, n))
    raise ImportError("the installed vc_delta3d offers neither Delta3D(...).decode nor decompress(payload, n): "
                      "install vc-delta3d==0.3.2 (requirements.txt)")


def _force_ipv4_once():
    """On some laptops IPv6 connections fail; prefer IPv4 for anonymous reads."""
    if getattr(socket, "_p3d_v4", False):
        return
    orig = socket.getaddrinfo

    def v4(host, port, family=0, type=0, proto=0, flags=0):
        try:
            return orig(host, port, socket.AF_INET, type, proto, flags)
        except socket.gaierror:  # a host or machine without IPv4
            return orig(host, port, family, type, proto, flags)
    socket.getaddrinfo = v4
    socket._p3d_v4 = True


def parse_vol_meta(zarray=None, zarrjson=None):
    """Shape, chunk shape and chunk-key prefix of uint8 level metadata (v2 raw or compressed, v3 raw)."""
    if zarray is not None:
        m = zarray
        comp = m.get("compressor")
        if m.get("filters"):
            raise ValueError(f"filtered volume (filters {m.get('filters')}): not supported")
        if comp is not None and comp.get("id") not in ("blosc", "zstd", "zlib", "gzip"):
            raise ValueError(f"compressor {comp}: supported are blosc, zstd, zlib, gzip")
        if m.get("dtype") not in ("|u1", "<u1", "u1", "uint8"):
            raise ValueError(f"dtype {m.get('dtype')} is not uint8")
        if m.get("dimension_separator", ".") != "/":
            raise ValueError("dimension_separator is not '/': chunk keys are not i/j/k")
        if str(m.get("order", "C")) != "C":
            raise ValueError("chunk order is not C")
        return dict(shape=tuple(int(v) for v in m["shape"]), chunk=tuple(int(v) for v in m["chunks"]),
                    prefix="", zarr_format=2, fill_value=m.get("fill_value"),
                    **({} if comp is None else dict(compressor=dict(comp))))
    if zarrjson is not None:
        m = zarrjson
        cfg = m.get("chunk_grid", {}).get("configuration", {})
        chain = m.get("codecs", [])
        shard = delta3d = None
        if len(chain) == 1 and chain[0].get("name") == "sharding_indexed":
            # sharded vc-delta3d volume (organisers' 2026-12 uploads): the unit we read is the inner chunk
            sc = chain[0].get("configuration", {})
            if sc.get("index_location", "end") != "end" or [c.get("name") for c in sc.get("index_codecs", [])] != ["bytes", "crc32c"]:
                raise ValueError("sharded zarr with an unsupported shard index")
            if [c.get("name") for c in sc.get("codecs", [])] != ["bytes", "vc-delta3d"]:
                raise ValueError(f"sharded zarr with unsupported inner codecs {sc.get('codecs')}")
            shard, delta3d = tuple(int(v) for v in cfg["chunk_shape"]), True
            cfg, chain = {"chunk_shape": sc["chunk_shape"]}, [{"name": "bytes"}]
        codecs = [c.get("name") for c in chain]
        if m.get("data_type") != "uint8" or any(c != "bytes" for c in codecs) or "chunk_shape" not in cfg:
            raise ValueError(f"zarr v3 array not readable raw (data_type {m.get('data_type')}, codecs {codecs})")
        enc = m.get("chunk_key_encoding", {"name": "default"})
        if enc.get("configuration", {}).get("separator", "/") != "/":
            raise ValueError("zarr v3 chunk keys use another separator")
        return dict(shape=tuple(int(v) for v in m["shape"]), chunk=tuple(int(v) for v in cfg["chunk_shape"]),
                    prefix="c/" if enc.get("name", "default") == "default" else "", zarr_format=3,
                    fill_value=m.get("fill_value"), shard=shard, delta3d=bool(delta3d))
    raise ValueError("no metadata")


def scan_name(source):
    """What an output says about its scan: the address, or for a local scan the folder's name without the path to it."""
    if source.remote:
        return str(source.base)
    parts = [p for p in str(source.root).replace("\\", "/").split("/") if p]
    return next((p for p in reversed(parts) if not re.fullmatch(r"s?[0-9]{1,2}", p)), "")


class ArraySource:
    """Read raw uint8 chunks from a local directory or an HTTP(S)/S3 URL (level 0 by default)."""

    def __init__(self, path_or_url: str, level: int = 0, cache_bytes: int = 256 << 20):
        s = str(path_or_url)
        self.remote = False
        if s.startswith("s3://"):
            p = urllib.parse.urlparse(s)
            self.base = f"https://{p.netloc}.s3.amazonaws.com/" + p.path.strip("/") + "/"
            self.remote = True
            root = self.base.rstrip("/")
        elif s.startswith("http://") or s.startswith("https://"):
            self.base = s.rstrip("/") + "/"
            self.remote = True
            root = self.base.rstrip("/")
        else:
            self.root = os.path.abspath(s)
            root = self.root
        self.level = int(level)
        self.cache = OrderedDict()
        self.shard_index = {}
        self._decode_lock = threading.Lock()  # the codecs do not promise to be safe for several threads
        self._lock = threading.RLock()  # guards cache, byte count, shard index and counters; never held during a fetch
        self.cache_bytes = int(cache_bytes)  # decoded chunk bytes kept; a byte limit works for 64^3 and 128^3 chunks alike
        self.cache_used = 0
        self.n_chunks_read = 0
        self.n_absent = 0  # chunks looked for and not found
        self.cut_off = set()  # absent or all-zero chunks with papyrus right up to their border: a copy with holes?
        self.meta_error = None  # why the metadata could not be fetched, for the message
        zarray = self._meta_file(".zarray")
        if zarray is not None:
            self.meta = parse_vol_meta(zarray=zarray)
            self.level_base = self._level_base(root, at_root=True)
            return
        zjson = self._meta_file("zarr.json")
        if zjson is not None:
            # metadata may be at the root (multiscale parent); try level subfolder
            zjson_l = self._meta_file("zarr.json", level=True)
            at_root = zjson_l is None and zjson.get("node_type") == "array"
            if zjson_l is not None:
                zjson = zjson_l
            self.meta = parse_vol_meta(zarrjson=zjson)
            self.level_base = self._level_base(root, at_root=at_root)
            if self.meta.get("delta3d"):
                self._delta_decode = _delta3d_decoder()
            return
        # a multiscale root: metadata sits under <level>/
        zarray = self._meta_file(".zarray", level=True)
        if zarray is not None:
            self.meta = parse_vol_meta(zarray=zarray)
            self.level_base = self._level_base(root)
            return
        zjson = self._meta_file("zarr.json", level=True)
        if zjson is not None:
            self.meta = parse_vol_meta(zarrjson=zjson)
            self.level_base = self._level_base(root)
            if self.meta.get("delta3d"):
                self._delta_decode = _delta3d_decoder()
            return
        raise ValueError(f"no readable .zarray / zarr.json at {path_or_url} (level {level})"
                         + (f"; last answer: {self.meta_error}" if self.meta_error else ""))

    @property
    def shape(self):
        return self.meta["shape"]

    def _level_base(self, root, at_root=False):
        lv = str(self.level)
        if at_root:  # the array metadata sits in the given folder itself: chunks are directly under it
            tail = root.rstrip("/\\").replace("\\", "/").split("/")[-1]
            if tail.isdigit() and tail != lv and self.level != 0:
                raise ValueError(f"{root} is level folder {tail} but --level {lv} was asked")
            return self.base if self.remote else root + os.sep
        if self.remote:
            return (self.base + lv + "/") if not root.rstrip("/").endswith("/" + lv) else self.base
        if os.path.basename(root.rstrip("/\\")) == lv and os.path.exists(os.path.join(root, ".zarray")):
            return root + os.sep
        return os.path.join(root, lv) + os.sep

    def _meta_file(self, name, level=False):
        if self.remote:
            if level:
                try:
                    return json.loads(self._http(self.base + str(self.level) + "/" + name))
                except Exception as e:
                    self.meta_error = e
                    return None
            try:
                return json.loads(self._http(self.base + name))
            except Exception as e:
                self.meta_error = e
                return None
        p = os.path.join(self.root, str(self.level), name) if level else os.path.join(self.root, name)
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
        return None

    @staticmethod
    def _http(url, tries=6, rng=None, patience=0.0):
        """GET with retries on server errors, throttling and dropped connections; other HTTP errors go to the caller. After
        `tries` tries it goes on once a minute until `patience` seconds have passed."""
        _force_ipv4_once()
        end = time.monotonic() + patience
        for t in itertools.count():
            last = t >= tries - 1 and time.monotonic() >= end
            try:
                headers = UA if rng is None else dict(UA, Range=rng)
                r = urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=90)
                if rng is not None and r.status != 206:
                    raise ValueError(f"{url}: server ignored the byte range")
                return r.read()
            except urllib.error.HTTPError as e:
                if (e.code < 500 and e.code != 429) or last:
                    raise
                why = e
            except (OSError, http.client.HTTPException) as e:
                if last:
                    raise
                why = e
            if t == tries - 1:
                print(f"  the scan's server does not answer ({why!r}): trying again for up to {patience / 60:.0f} minutes", flush=True)
            time.sleep(min(2 ** t, 60))

    def _fetch_remote(self, url, rng=None):
        """Chunk bytes, or None for an absent chunk (404). A refused chunk (403) is retried, then the run stops: a refusal
        is never read as empty."""
        for t in range(_TRIES_403):
            try:
                return self._http(url, rng=rng, patience=60.0 * _AWAY_MIN)
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    return None
                if e.code != 403:
                    raise
            if t < _TRIES_403 - 1:
                time.sleep(2 ** t)
        raise IOError(f"HTTP 403 (access refused) for {url}{'' if rng is None else f' ({rng})'} after {_TRIES_403} tries. A refused "
                      "chunk is not read as empty, so the run stops here. Finished blocks are kept: when access works again, run "
                      "the same command again. If this server answers 403 for chunks that do not exist, use a copy that answers 404")

    def _chunk_url(self, i, j, k):
        pref = self.meta["prefix"]
        if self.meta["zarr_format"] == 2:
            return f"{self.level_base}{pref}{i}/{j}/{k}"
        return f"{self.level_base}{pref}{i}/{j}/{k}"

    def _range(self, rel, start, length):
        """length bytes of a shard file from start (start None: its last length bytes); None if absent."""
        if not self.remote:
            try:
                with open(self.level_base + rel, "rb") as f:
                    f.seek(-length, 2) if start is None else f.seek(start)
                    return f.read(length)
            except FileNotFoundError:
                return None
        return self._fetch_remote(self.level_base + rel,
                                  f"bytes=-{length}" if start is None else f"bytes={start}-{start + length - 1}")

    def _read_sharded(self, i, j, k):
        c, sh = self.meta["chunk"], self.meta["shard"]
        n = [sh[d] // c[d] for d in range(3)]
        s = (i // n[0], j // n[1], k // n[2])
        rel = f"{self.meta['prefix']}{s[0]}/{s[1]}/{s[2]}"
        with self._lock:
            have, ix = s in self.shard_index, self.shard_index.get(s)
        if not have:
            size = 16 * n[0] * n[1] * n[2] + 4
            b = self._range(rel, None, size)
            if b is not None and len(b) != size:
                raise IOError(f"shard {rel}: short index")
            ix = None if b is None else np.frombuffer(b[:-4], "<u8").reshape(n[0], n[1], n[2], 2)
            with self._lock:
                ix = self.shard_index.setdefault(s, ix)
        if ix is None:
            return None
        off, nbytes = (int(v) for v in ix[i % n[0], j % n[1], k % n[2]])
        if off == 2 ** 64 - 1:
            return None
        payload = self._range(rel, off, nbytes)
        if payload is None or len(payload) != nbytes:
            raise IOError(f"shard {rel}: short chunk")
        with self._decode_lock:
            return self._delta_decode(payload, int(c[0]) * int(c[1]) * int(c[2]))

    def _read_chunk_bytes(self, i, j, k):
        if self.meta.get("delta3d"):
            return self._read_sharded(i, j, k)
        if self.remote:
            return self._fetch_remote(self._chunk_url(i, j, k))
        try:  # os.path.exists also says no to a chunk without read right, so ask for the file itself
            with open(self._chunk_url(i, j, k), "rb") as f:
                return f.read()
        except FileNotFoundError:
            return None

    def _decode(self, b):
        """Stored chunk bytes -> raw bytes. numcodecs is imported only for compressed volumes."""
        comp = self.meta.get("compressor")
        if comp is None:
            return b
        if comp.get("id") == "blosc":  # blosc decodes a cut-off chunk without complaint: compare with its own header
            said = int.from_bytes(b[12:16], "little") if len(b) >= 16 else None
            if said != len(b):
                raise IOError(f"blosc chunk has {len(b)} bytes, its header says {said}: truncated or corrupt")
        try:
            import numcodecs
        except ImportError as e:
            raise ImportError(f"compressed volume ({comp.get('id')}): install numcodecs (requirements.txt)") from e
        return numcodecs.get_codec(dict(comp)).decode(b)

    def get_chunk(self, i, j, k):
        key = (i, j, k)
        with self._lock:
            if key in self.cache:
                self.cache.move_to_end(key)
                return self.cache[key]
        shp = self.shape
        c = self.meta["chunk"]
        arr = None
        if not (i * c[0] >= shp[0] or j * c[1] >= shp[1] or k * c[2] >= shp[2]):
            b = self._read_chunk_bytes(i, j, k)
            if b is not None:
                with self._decode_lock:
                    b = self._decode(b)
                n = int(c[0]) * int(c[1]) * int(c[2])
                if len(b) != n:
                    raise IOError(f"chunk {i}/{j}/{k}: {len(b)} bytes, expected {n} (wrong compressor metadata?)")
                arr = np.frombuffer(b, np.uint8).reshape(tuple(int(v) for v in c))
        with self._lock:
            if key in self.cache:  # another thread fetched it meanwhile
                return self.cache[key]
            if arr is not None:
                self.n_chunks_read += 1
            else:
                self.n_absent += 1
            self.cache[key] = arr
            self.cache_used += 0 if arr is None else arr.nbytes
            while len(self.cache) > 1 and (self.cache_used > self.cache_bytes or len(self.cache) > 65536):
                old = self.cache.popitem(last=False)[1]
                self.cache_used -= 0 if old is None else old.nbytes
        return arr

    def check_still_there(self):
        """Absent chunks mean empty scan only while the scan's own description can still be read."""
        name = ".zarray" if self.meta["zarr_format"] == 2 else "zarr.json"
        try:
            if self.remote:
                self._http(self.level_base + name, patience=60.0 * _AWAY_MIN)
            else:
                open(self.level_base + name, "rb").close()
        except OSError as e:
            raise IOError("the scan can no longer be read (drive, network share or server gone?). The current block is not "
                          f"kept, finished blocks are: run the same command again when the scan is back ({e})") from e

    def read_crop(self, origin_zyx, edge):
        """uint8 (edge,edge,edge) at origin; zeros outside the volume or where chunks are absent."""
        out, cut = self.read_crop_noting_cuts(origin_zyx, edge)
        self.cut_off |= cut
        return out

    def read_crop_noting_cuts(self, origin_zyx, edge):
        """read_crop, and the chunks that belong in cut_off, not yet added to it."""
        cut = set()
        o = [int(v) for v in origin_zyx]
        out = np.zeros((edge, edge, edge), np.uint8)
        c3 = [int(v) for v in self.meta["chunk"]]
        rng = [range(max(0, o[d] // c3[d]), (o[d] + edge - 1) // c3[d] + 1) for d in range(3)]
        shp = self.shape
        gone = []
        absent0 = self.n_absent
        if self.remote:  # fetch the missing chunks side by side; the loop below finds them in the cache
            with self._lock:
                miss = [key for key in itertools.product(*rng) if key not in self.cache]
            if len(miss) > 1:
                with ThreadPoolExecutor(_FETCH_THREADS) as ex:
                    list(ex.map(lambda key: self.get_chunk(*key), miss))
        for i in rng[0]:
            for j in rng[1]:
                for k in rng[2]:
                    ch = self.get_chunk(i, j, k)
                    lo = [i * c3[0], j * c3[1], k * c3[2]]
                    a = [max(lo[d], o[d], 0) for d in range(3)]
                    b = [min(lo[d] + c3[d], o[d] + edge, shp[d]) for d in range(3)]
                    if any(b[d] <= a[d] for d in range(3)):
                        continue
                    if ch is None or not ch.any():
                        gone.append(((i, j, k), [slice(a[d] - o[d], b[d] - o[d]) for d in range(3)]))
                        continue
                    out[a[0] - o[0]:b[0] - o[0], a[1] - o[1]:b[1] - o[1], a[2] - o[2]:b[2] - o[2]] = \
                        ch[a[0] - lo[0]:b[0] - lo[0], a[1] - lo[1]:b[1] - lo[1], a[2] - lo[2]:b[2] - lo[2]]
        if self.n_absent > absent0:  # a scan that is away for a moment also looks absent
            self.check_still_there()
        for key, box in gone:
            for d in range(3):
                for v in (box[d].start - 1, box[d].stop):
                    if 0 <= v < edge:
                        face = out[tuple(v if e == d else box[e] for e in range(3))]
                        if face.size >= 1024 and (face != 0).mean() > 0.9:
                            cut.add(key)
        return out, cut


class Umbilicus:
    """Organisers' umbilicus JSON: ``control_points`` list of {x, y, z} in input-volume voxels.

    Coordinates are x, y, z as in the file; the pipeline needs centre (y, x) per z."""

    def __init__(self, path: str):
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        pts = raw.get("control_points") if isinstance(raw, dict) else raw
        if not isinstance(pts, list) or not pts:
            raise ValueError(f"{path}: no non-empty 'control_points'")
        rows = []
        for i, p in enumerate(pts):
            if not isinstance(p, dict) or not all(k in p for k in ("x", "y", "z")):
                raise ValueError(f"{path}: control point {i} needs x, y and z")
            x, y, z = float(p["x"]), float(p["y"]), float(p["z"])
            if not all(np.isfinite(v) for v in (x, y, z)):
                raise ValueError(f"{path}: control point {i} is not finite")
            rows.append((z, y, x))
        rows.sort()
        a = np.asarray(rows, np.float64)
        uniq, inv = np.unique(a[:, 0], return_inverse=True)
        if len(uniq) != len(a):
            sums = np.zeros((len(uniq), 2))
            cnt = np.zeros(len(uniq))
            np.add.at(sums, inv, a[:, 1:3])
            np.add.at(cnt, inv, 1.0)
            a = np.concatenate([uniq[:, None], sums / np.maximum(cnt, 1)[:, None]], 1)
        self.z = a[:, 0]
        self.y = a[:, 1]
        self.x = a[:, 2]
        self.meta = raw.get("metadata") if isinstance(raw, dict) else None
        self._lines = {}

    def centre_yx(self, z):
        return float(np.interp(z, self.z, self.y)), float(np.interp(z, self.z, self.x))

    def centre_line(self, smooth_z=150.0, pad=3000):
        """(M, 3) zyx, one point per slice, smoothed, extended straight beyond both ends."""
        key = (float(smooth_z), int(pad))
        if key not in self._lines:
            from scipy.ndimage import gaussian_filter1d
            zz = np.arange(int(self.z[0]), int(self.z[-1]) + 1, dtype=float)
            yx = np.stack([gaussian_filter1d(np.interp(zz, self.z, v), key[0], mode="nearest") for v in (self.y, self.x)], 1)
            a, b = np.arange(zz[0] - key[1], zz[0]), np.arange(zz[-1] + 1, zz[-1] + 1 + key[1])
            self._lines[key] = np.concatenate([np.c_[a, np.repeat(yx[:1], len(a), 0)], np.c_[zz, yx],
                                               np.c_[b, np.repeat(yx[-1:], len(b), 0)]])
        return self._lines[key]

    def axis_dir(self, z, smooth_z=150.0):
        """Unit vector (zyx) along the smoothed centre line at height z."""
        line = self.centre_line(smooth_z)
        i = int(np.clip(z - line[0, 0], 0, len(line) - 1))
        t = line[min(i + 100, len(line) - 1)] - line[max(i - 100, 0)]
        return t / np.linalg.norm(t)

    def r_axis(self, point_zyx, smooth_z=150.0):
        """Unit vector (zyx) from a point to the nearest 3D point of the smoothed centre line."""
        d = self.centre_line(smooth_z) - np.asarray(point_zyx, float)[None]
        v = d[np.argmin((d ** 2).sum(1))]
        return v / np.linalg.norm(v)


def axis_origins(size, edge, stride):
    """Crop origins covering [0, size): 0, stride, ... plus size-edge if needed."""
    size, edge, stride = int(size), int(edge), int(stride)
    if size <= edge:
        return [0]
    out = list(range(0, size - edge + 1, stride))
    if out[-1] != size - edge:
        out.append(size - edge)
    return out


def axis_groups(origins, size):
    """Group crop origins in pairs; each group owns the output region until the next group starts.

    Returns list of (crop_origins_in_group, region_start, region_end). Every voxel in the region is
    covered by at least one crop of its group."""
    out = []
    i = 0
    n = len(origins)
    while i < n:
        if i + 1 < n:
            g = (origins[i], origins[i + 1])
            i += 2
        else:
            g = (origins[i],)
            i += 1
        start = origins[i - len(g)]
        end = origins[i] if i < n else int(size)
        out.append((g, int(start), int(end)))
    return out


def _replace(tmp, path):
    """os.replace; on Windows a virus scanner or indexer can hold a new file for a moment, so try for up to 10 seconds."""
    end = time.monotonic() + 10
    while True:
        try:
            return os.replace(tmp, path)
        except PermissionError:
            if time.monotonic() > end:
                raise
            time.sleep(0.05)


class ZarrWriter:
    """Minimal raw uint8 OME-Zarr v2 writer with per-region chunk read-modify-write."""

    def __init__(self, path: str, shape, chunk=(128, 128, 128), offset_zyx=(0, 0, 0)):
        self.path = os.path.abspath(path)
        self.shape = tuple(int(v) for v in shape)
        self.chunk = tuple(int(v) for v in chunk)
        self.offset = tuple(int(v) for v in offset_zyx)
        os.makedirs(os.path.join(self.path, "0"), exist_ok=True)
        with open(os.path.join(self.path, ".zgroup"), "w") as f:
            json.dump({"zarr_format": 2}, f)
        zarray = dict(zarr_format=2, shape=list(self.shape), chunks=list(self.chunk), dtype="|u1", compressor=None,
                      fill_value=0, order="C", filters=None, dimension_separator="/")
        with open(os.path.join(self.path, "0", ".zarray"), "w") as f:
            json.dump(zarray, f, indent=1)
        zattrs = dict(multiscales=[dict(version="0.4", name="/", axes=[dict(name=a, type="space") for a in ("z", "y", "x")],
                                        datasets=[dict(path="0", coordinateTransformations=[
                                            dict(type="scale", scale=[1.0, 1.0, 1.0])])])],
                      roi_offset_zyx=list(self.offset))
        with open(os.path.join(self.path, ".zattrs"), "w") as f:
            json.dump(zattrs, f, indent=1)

    def _chunk_path(self, i, j, k):
        return os.path.join(self.path, "0", str(i), str(j), str(k))

    def _read_chunk(self, i, j, k):
        p = self._chunk_path(i, j, k)
        if os.path.exists(p):
            with open(p, "rb") as f:
                b = f.read()
            return np.frombuffer(b, np.uint8).reshape(self.chunk).copy()
        return np.zeros(self.chunk, np.uint8)

    def _write_chunk(self, i, j, k, arr):
        p = self._chunk_path(i, j, k)
        if not os.path.exists(p) and not np.any(arr):
            return  # fill_value 0: an absent chunk reads as zeros
        os.makedirs(os.path.dirname(p), exist_ok=True)
        tmp = p + ".tmp"
        with open(tmp, "wb") as f:
            f.write(np.ascontiguousarray(arr, np.uint8).tobytes())
            f.flush()
            os.fsync(f.fileno())  # on disk before the journal calls the block finished
        _replace(tmp, p)

    def broken_chunks(self):
        """[(path, start, end)] of chunk files with a wrong size (left by a power cut); start and end in volume voxels."""
        out, size = [], int(np.prod(self.chunk))
        for folder, _, names in os.walk(os.path.join(self.path, "0")):
            for name in names:
                p = os.path.join(folder, name)
                if name.isdigit() and os.path.getsize(p) != size:
                    ijk = [int(v) for v in os.path.relpath(p, os.path.join(self.path, "0")).split(os.sep)]
                    lo = [ijk[d] * self.chunk[d] + self.offset[d] for d in range(3)]
                    out.append((p, lo, [lo[d] + self.chunk[d] for d in range(3)]))
        return out

    def read_region(self, start_zyx, size):
        """uint8 array of `size` at global start coordinates (inside this zarr's bounds)."""
        lo = [int(a) - o for a, o in zip(start_zyx, self.offset)]
        out = np.zeros(size, np.uint8)
        c = self.chunk
        for ijk in itertools.product(*(range(a // n, (a + m - 1) // n + 1) for a, m, n in zip(lo, size, c))):
            at = [i * n for i, n in zip(ijk, c)]
            a = [max(p, q) for p, q in zip(at, lo)]
            b = [min(p + n, q + m) for p, n, q, m in zip(at, c, lo, size)]
            out[tuple(slice(p - q, e - q) for p, e, q in zip(a, b, lo))] = \
                self._read_chunk(*ijk)[tuple(slice(p - q, e - q) for p, e, q in zip(a, b, at))]
        return out

    def write_region(self, start_zyx, arr):
        """Write a uint8 array at global start coordinates (array may extend outside this zarr's bounds)."""
        arr = np.asarray(arr, np.uint8)
        if arr.ndim != 3:
            raise ValueError("write_region expects a 3D array")
        lo = [max(int(start_zyx[d]) - self.offset[d], 0) for d in range(3)]
        hi = [min(int(start_zyx[d]) - self.offset[d] + arr.shape[d], self.shape[d]) for d in range(3)]
        if any(hi[d] <= lo[d] for d in range(3)):
            return
        src_lo = [lo[d] - (int(start_zyx[d]) - self.offset[d]) for d in range(3)]
        src_hi = [src_lo[d] + (hi[d] - lo[d]) for d in range(3)]
        sub = arr[src_lo[0]:src_hi[0], src_lo[1]:src_hi[1], src_lo[2]:src_hi[2]]
        c = self.chunk
        for i in range(lo[0] // c[0], (hi[0] - 1) // c[0] + 1):
            for j in range(lo[1] // c[1], (hi[1] - 1) // c[1] + 1):
                for k in range(lo[2] // c[2], (hi[2] - 1) // c[2] + 1):
                    clo = [i * c[0], j * c[1], k * c[2]]
                    a = [max(clo[d], lo[d]) for d in range(3)]
                    b = [min(clo[d] + c[d], hi[d]) for d in range(3)]
                    ch = self._read_chunk(i, j, k)
                    ch[a[0] - clo[0]:b[0] - clo[0], a[1] - clo[1]:b[1] - clo[1], a[2] - clo[2]:b[2] - clo[2]] = \
                        sub[a[0] - lo[0]:b[0] - lo[0], a[1] - lo[1]:b[1] - lo[1], a[2] - lo[2]:b[2] - lo[2]]
                    self._write_chunk(i, j, k, ch)


def blend_weight(edge, floor=0.5):
    """Fixed face-distance weight window for a crop of side `edge`."""
    v = np.arange(edge, dtype=np.float32)
    w1 = np.maximum(np.minimum(v + 0.5, edge - v - 0.5), float(floor))
    return np.minimum(np.minimum(w1[:, None, None], w1[None, :, None]), w1[None, None, :])


def check_scan(source, cfg, log=print):
    """Refuse a scan whose crops would be larger than the 2.5 mm a side the prize rules allow: any level but 0, or a voxel size
    (from the scan's folder name, else its metadata.json) that makes crop_edge voxels too long."""
    E = int(cfg.get("volume", {}).get("crop_edge", cfg.get("cube", 192)))
    parts = str(source.base if source.remote else source.root).replace("\\", "/").rstrip("/").split("/")
    level = int(getattr(source, "level", 0))
    if re.fullmatch(r"s?[0-9]{1,2}", parts[-1]):  # a level folder was given directly
        level = level or int(parts[-1].lstrip("s"))
        parts.pop()
    if level != 0:
        raise ValueError(f"scan level {level} refused: only level 0 (full resolution) may be read. Every level doubles the voxel, so "
                         f"on the prize scans a crop of {E} voxels would be larger than the 2.5 mm the rules allow. Leave out --level and give "
                         "the scan's main folder")
    found = re.search(r"(?<![0-9.])([0-9]+\.[0-9]+)um", parts[-1])
    um = float(found[1]) if found else None
    if um is None and hasattr(source, "_meta_file"):
        try:
            um = 1000 * float(source._meta_file("metadata.json")["scan"]["tomo"]["acquisition"]["detector"]["samplePixelSize"])
        except (KeyError, TypeError, ValueError):
            pass
    if um is None:
        log(f"  the scan does not state its voxel size (folder name, metadata.json): taken as {cfg.get('voxel_size_um', 9.362)} um")
    elif E * um / 1000.0 > 2.5:
        raise ValueError(f"scan refused: at {um} um a voxel, a crop of {E} voxels is {E * um / 1000.0:.2f} mm a side, above the "
                         "2.5 mm the prize rules allow. Use a scan with smaller voxels")


def is_papyrus(crop, cfg):
    """Cheap skip rule for crops with no papyrus, fixed settings from config.json."""
    vc = cfg.get("volume", {})
    nz = float((crop != 0).mean())
    if nz < float(vc.get("skip_crop_nonzero_fraction_below", 0.001)):
        return False
    if float(crop.std()) < float(vc.get("skip_crop_std_below", 0.5)):
        return False
    return True


# settings that may differ after a restart: they decide when a run stops, not what it paints
_FREE_TO_CHANGE = ("runtime.threads", "runtime.workers", "reader.batch_size", "page_finder.chunk_points", "volume.max_failed_crop_fraction", "volume.max_failed_crops_before_stop",
                   "volume.first_crops_all_failed_stop", "volume.failed_crop_fraction_for_error_exit")


def _flat(d, prefix=""):
    """{"a": {"b": 1}} -> {"a.b": 1}, without the private keys load_config adds."""
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flat(v, f"{prefix}{k}."))
        elif not str(k).startswith("_"):
            out[f"{prefix}{k}"] = v
    return out


def _run_settings(source, cfg, input_files, offset, shape):
    """What decides the output: config.json, scan shape, range, and the contents of the model and centre files."""
    d = _flat(cfg)
    if d.get("surfaces.complete") is False:  # the same as not set, also for a folder started before this setting existed
        del d["surfaces.complete"]
    d.update({"scan.shape": source.shape, "range.offset_zyx": offset, "range.shape": shape})
    d.update(input_files or {})  # SHA-256 instead of a path, under the same name
    return json.loads(json.dumps({k: v for k, v in d.items() if k not in _FREE_TO_CHANGE}))


def _settings_id(settings):
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]


def _read_json_or_none(path):
    """The JSON object in a file, or None if the file is empty or broken (a power cut can leave it so)."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
    except ValueError:
        return None
    return d if isinstance(d, dict) else None


def _journal_append(path, d):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(d) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _read_journal(path):
    """Finished blocks of earlier runs, block -> its latest line. Broken lines are ignored: that block is run again."""
    records = {}
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()
        if text and not text.endswith("\n"):  # half a line at the end: keep it apart from the next one
            with open(path, "a", encoding="utf-8") as f:
                f.write("\n")
        for line in text.splitlines():
            try:
                d = json.loads(line)
                if d.get("redo"):
                    records.pop(d["block"], None)
                else:
                    records[d["block"]] = d
            except Exception:
                pass
    return records


def _refuse_changed_settings(out, old, new):
    """A restart may only continue a run made with the same settings; anything else would mix two outputs."""
    if old is None:
        raise ValueError(f"{out} was started by an older version of this program that did not record its settings, so a restart "
                         "cannot be checked. Finish it with that version, or give a new --out folder")
    changed = [f"{k}: was {old.get(k)!r}, now {new.get(k)!r}" for k in sorted(old.keys() | new.keys()) if old.get(k) != new.get(k)]
    if changed:
        raise ValueError(f"{out} was started with other settings or model files, and going on would mix two outputs. Nothing was "
                         "changed. Either undo the change and run again, or give a new --out folder. Changed: " + "; ".join(changed))


def _refuse_other_scan(out, source, edge, records):
    """Each finished block kept the checksum of one crop it read. Read the last such crop again: another scan, or one changed in
    place, gives another checksum; the same scan under a new path or address passes."""
    last = next((d["sample"] for d in reversed(list(records.values())) if d.get("sample")), None)
    if last and zlib.crc32(source.read_crop(last[0], edge).tobytes()) != last[1]:
        raise ValueError(f"the input scan is not the one the finished blocks in {out} were read from (the crop at {last[0]} differs), "
                         "and going on would mix two outputs. Give the original scan, or a new --out folder")


def _finished(record):
    """Is a block with this journal line done? No if there is none, or if a crop failed and the block may be tried again."""
    return record is not None and not (int(record.get("failed", 0)) > 0 and int(record.get("attempts", 1)) < _CROP_ATTEMPTS)


_BLANK_CROPS = 50  # so many crops with papyrus and not one painted voxel: say so


def _painted(records):
    """Crops with at least one ink value; journal lines of older versions do not say, and count as painted."""
    return sum(int(d.get("painted", d.get("run", 0))) for d in records.values())


class TooManyFailedCrops(RuntimeError):
    """So many crops failed that the output would be largely blank: a systematic fault, not one odd crop."""


def _one_run_per_folder(fn):
    """Hold a lock on <out>/.p3d_lock during the run. The operating system frees it when the process ends, however it ends."""
    @functools.wraps(fn)
    def run(source, umb, cfg, z0, z1, out, *args, **kw):
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, ".p3d_lock"), "a+b") as f:
            try:
                if os.name == "nt":
                    import msvcrt
                    f.seek(0)
                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as e:
                if e.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                    print(f"  note: this file system has no locks ({e}): do not start a second run into {out}", flush=True)
                else:
                    raise RuntimeError(f"another process is already writing to {out}. Nothing was changed. Wait for it, or stop it "
                                       "and run again. To split the work, give each process its own --z0/--z1 range and its own "
                                       "--out folder") from e
            try:
                return fn(source, umb, cfg, z0, z1, out, *args, **kw)
            finally:
                if os.name == "nt":  # Windows frees it late when the file is only closed
                    f.seek(0)
                    try:
                        msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
                    except OSError:
                        pass
    return run


@_one_run_per_folder
@closes_helpers
def run_volume(source: ArraySource, umb: Umbilicus, cfg: dict, z0: int, z1: int, out: str,
               reader=None, pagefinder=None, device="cpu", y0=None, y1=None, x0=None, x1=None,
               log=print, crop_predictor=None, input_files=None, workers=0, helpers=None):
    """Run the tiled pipeline over a z-range of `source` and write a uint8 probability OME-Zarr.

    crop_predictor(crop, centre_yx_crop) -> float16 ink array is for tests; by default the real
    pipeline.infer_crop is used with the supplied reader and pagefinder. input_files: {name: SHA-256} of the model and
    centre files, recorded so that a restart with other files is refused. workers: helper processes that do the processor part
    of the crops ahead of time (0: none; pool.py); the output is the same for every number."""
    check_scan(source, cfg, log)
    if painting_half_width(cfg) == 1.0:
        log("  painting.half_width is 1 or not set in config.json: thin ink")
    completes_sheets(cfg)  # refuse a wrong setting before any work
    shape = source.shape
    E = int(cfg.get("volume", {}).get("crop_edge", cfg.get("cube", 192)))
    stride = int(cfg.get("volume", {}).get("stride", 128))
    if E > 192:
        raise ValueError("crop edge above 192 would change the page-finder input size")
    voxel_um = float(cfg.get("voxel_size_um", 9.362))
    if E * voxel_um / 1000.0 > 2.5:
        raise ValueError(f"crop edge {E} at {voxel_um} um is above the 2.5 mm limit")
    z0, z1 = int(z0), int(z1)
    z0 = max(0, z0)
    z1 = min(shape[0], z1)
    if not (0 <= z0 < z1 <= shape[0]):
        raise ValueError(f"bad z range {z0}..{z1} for shape {shape}")
    y0 = 0 if y0 is None else int(y0)
    y1 = shape[1] if y1 is None else int(y1)
    x0 = 0 if x0 is None else int(x0)
    x1 = shape[2] if x1 is None else int(x1)
    if not (0 <= y0 < y1 <= shape[1] and 0 <= x0 < x1 <= shape[2]):
        raise ValueError("bad y/x range")
    os.makedirs(out, exist_ok=True)
    chunk = tuple(int(v) for v in cfg.get("volume", {}).get("output_chunk", [128, 128, 128]))
    meta_path = os.path.join(out, "p3d_entry.json")
    out_shape = (z1 - z0, y1 - y0, x1 - x0)
    offset = (z0, y0, x0)
    settings = _run_settings(source, cfg, input_files, offset, out_shape)
    progress_path = os.path.join(out, ".p3d_progress.jsonl")
    records = _read_journal(progress_path)  # block -> its latest journal line
    old = _read_json_or_none(meta_path) if os.path.exists(meta_path) else None
    if old is not None:
        if tuple(old.get("shape", [])) != out_shape or tuple(old.get("offset_zyx", [])) != offset:
            raise ValueError(f"existing output {out} has shape {old.get('shape')} offset {old.get('offset_zyx')}; "
                             f"requested shape {out_shape} offset {offset}")
        _refuse_changed_settings(out, old.get("settings"), settings)
    else:
        if not records and not os.path.exists(meta_path) and any(
                os.path.exists(os.path.join(out, *p)) for p in ((".zarray",), ("zarr.json",), ("0", ".zarray"), ("0", "zarr.json"))):
            raise ValueError(f"{out} already holds a zarr that this program did not make (the scan itself?). Nothing was changed. "
                             "Give a new --out folder")
        if any(d.get("settings") != _settings_id(settings) for d in records.values()):
            raise ValueError(f"{meta_path} is missing or broken, and the finished blocks in this folder were not made with the "
                             "settings, scan and files given now. Run the command they were made with, or give a new --out folder")
        with open(meta_path + ".tmp", "w") as f:
            json.dump(dict(shape=list(out_shape), offset_zyx=list(offset), source=scan_name(source),
                           crop_edge=E, stride=stride, settings=settings), f, indent=1)
            f.flush()
            os.fsync(f.fileno())
        _replace(meta_path + ".tmp", meta_path)
    writer = ZarrWriter(out, out_shape, chunk=chunk, offset_zyx=offset)
    for path, lo, hi in writer.broken_chunks():
        redo = [k for k, d in records.items() if all(d[a][0] < hi[n] and d[a][1] > lo[n] for n, a in enumerate("zyx"))]
        log(f"  broken chunk file {path} (power cut?): removed, {len(redo)} finished block(s) are run again")
        for k in redo:  # noted in the journal first, so that a second interruption cannot leave a hole
            _journal_append(progress_path, dict(block=k, redo=True))
            del records[k]
        os.remove(path)
    n_failed = n_tried = 0  # carried over a restart through the progress journal, so restarting cannot reset the cap
    if records:
        if hasattr(source, "n_chunks_read") and not any(d.get("chunks_so_far") for d in records.values()):
            log("  no scan chunk was found by the earlier run(s) into this folder: starting again from the first block")
            records.clear()
            os.remove(progress_path)  # else a second interruption would bring the blank blocks back as finished
        n_tried = sum(int(d.get("run", 0)) for d in records.values())
        n_failed = sum(int(d.get("failed", 0)) for d in records.values())
        _refuse_other_scan(out, source, E, records)
    n_blocks_retried = 0
    failed_path = os.path.join(out, "failed_crops.jsonl")
    failed_lines = {}  # crop origin -> its record, so that a crop is written once however often it is run
    if os.path.exists(failed_path):
        for line in open(failed_path, "r", encoding="utf-8", errors="replace"):
            try:
                failed_lines[tuple(json.loads(line)["origin"])] = line
            except Exception:
                pass
    w_cube = blend_weight(E, float(cfg.get("volume", {}).get("blend_floor_voxels", 0.5)))
    zgroups = axis_groups(axis_origins(shape[0], E, stride), shape[0])
    ygroups = axis_groups(axis_origins(shape[1], E, stride), shape[1])
    xgroups = axis_groups(axis_origins(shape[2], E, stride), shape[2])
    borders = None
    margin = cfg.get("volume", {}).get("crop_margin")
    if margin is not None:
        if isinstance(margin, bool) or not isinstance(margin, int) or not 0 <= 2 * margin < E - stride:
            raise ValueError(f"config.json: volume.crop_margin must be a whole number from 0 to {(E - stride - 1) // 2}, not {margin!r}")
        borders = Borders(out, shape, [axis_origins(n, E, stride) for n in shape], E, margin,
                          ((z0, y0, x0), (z1, y1, x1)), records.get, _finished)
        zgroups, ygroups, xgroups = borders.axes
        if records and not os.path.isdir(borders.dir) and any(k not in records for k in borders.at):
            with open(progress_path, encoding="utf-8", errors="replace") as f:
                if '"redo"' not in f.read():  # a block run again after the end has no folder either, and needs none
                    raise ValueError(f"{borders.dir} is gone. It holds what the finished blocks say about the voxels they share with the "
                                     "others, and without it the rest would be blended wrongly. Put it back, or give a new --out folder")
    n_blocks = n_crops_run = n_crops_skipped = n_blocks_skipped = 0
    max_failed_frac = float(cfg.get("volume", {}).get("max_failed_crop_fraction", 0.20))
    min_failed = int(cfg.get("volume", {}).get("max_failed_crops_before_stop", 20))
    first_all = int(cfg.get("volume", {}).get("first_crops_all_failed_stop", 50))
    n_blocks_total = sum(1 for _, a, b in zgroups if b > z0 and a < z1) * \
        sum(1 for _, a, b in ygroups if b > y0 and a < y1) * sum(1 for _, a, b in xgroups if b > x0 and a < x1)
    t_start = time.time()
    ahead = None
    if workers > 0 and crop_predictor is None:
        whole = lambda o: [[a + b for a, b in zip(o, side)] for side in borders.need_box(o)]  # in volume voxels
        plan = []  # (crop origin, block region) of every crop still to run, in the order of the loop below
        for (gz, *rz), (gy, *ry), (gx, *rx) in itertools.product(zgroups, ygroups, xgroups):
            lo, hi = (max(rz[0], z0), max(ry[0], y0), max(rx[0], x0)), (min(rz[1], z1), min(ry[1], y1), min(rx[1], x1))
            if all(b > a for a, b in zip(lo, hi)) and not _finished(records.get(f"{rz[0]}_{ry[0]}_{rx[0]}")):
                plan += [((int(cz), int(cy), int(cx)), (lo, hi) if borders is None else whole((cz, cy, cx)))
                         for cz in gz for cy in gy for cx in gx]
        if plan:
            ahead = CropsAhead(min(int(workers), len(plan)), source, umb, cfg, plan, E, is_papyrus, pagefinder, reader)
            helpers.append(ahead)
    for gz, rz0, rz1 in zgroups:
        if rz1 <= z0 or rz0 >= z1:
            continue
        for gy, ry0, ry1 in ygroups:
            if ry1 <= y0 or ry0 >= y1:
                continue
            for gx, rx0, rx1 in xgroups:
                if rx1 <= x0 or rx0 >= x1:
                    continue
                n_blocks += 1
                key = f"{rz0}_{ry0}_{rx0}"
                attempts = 1
                if key in records:
                    prev = records[key]
                    if _finished(prev):
                        n_blocks_skipped += 1
                        continue
                    attempts = int(prev.get("attempts", 1)) + 1
                    n_tried -= int(prev.get("run", 0))  # the new result replaces the old one in the counts
                    n_failed -= int(prev.get("failed", 0))
                    n_blocks_retried += 1
                    log(f"  block {key}: {prev['failed']} failed crop(s) last time, attempt {attempts} of {_CROP_ATTEMPTS}")
                bz0, bz1 = max(rz0, z0), min(rz1, z1)
                by0, by1 = max(ry0, y0), min(ry1, y1)
                bx0, bx1 = max(rx0, x0), min(rx1, x1)
                if bz1 <= bz0 or by1 <= by0 or bx1 <= bx0:
                    continue
                region = (bz1 - bz0, by1 - by0, bx1 - bx0)
                acc = np.zeros(region, np.float32)
                wacc = np.zeros(region, np.float32)
                tried0, failed0, painted = n_tried, n_failed, 0
                block_failed = []
                shares = []  # with crop_margin: (crop origin, its ink) of this block
                sample = None  # [origin, checksum] of the first crop with papyrus, to recognise the scan at a restart
                for cz in gz:
                    for cy in gy:
                        for cx in gx:
                            origin = (int(cz), int(cy), int(cx))
                            if ahead is None:
                                crop = source.read_crop(origin, E)
                                papyrus = is_papyrus(crop, cfg)
                            else:
                                crop, papyrus = ahead.read(origin)
                            if not papyrus:
                                n_crops_skipped += 1
                                continue
                            if sample is None:
                                sample = [list(origin), zlib.crc32(crop.tobytes())]
                            zc = origin[0] + (E - 1) / 2.0
                            gyx, gxx = umb.centre_yx(zc)
                            centre_crop = (gyx - origin[1], gxx - origin[2])
                            t0 = time.perf_counter()
                            n_tried += 1
                            try:
                              if ahead is not None:
                                ink = ahead.ink(log)
                              elif crop_predictor is None:
                                extra = dict(need_box=need_box_of(origin, E, ((bz0, by0, bx0), (bz1, by1, bx1))) if borders is None
                                             else borders.need_box(origin))
                                if str(cfg.get("surfaces", {}).get("variant", "base")).lower() == "axis":
                                    extra["r_axis"] = umb.r_axis([v + (E - 1) / 2.0 for v in origin],
                                                                 cfg["surfaces"].get("axis_smooth_z", 150.0))
                                    extra["axis_dir"] = umb.axis_dir(zc)
                                res = infer_crop(crop, centre_crop, cfg, dense=None, reader=reader,
                                                 pagefinder=pagefinder, device=device, out=None, log=log, **extra)
                                ink = res["ink"]
                              else:
                                ink = crop_predictor(crop, centre_crop)
                            except CROP_ERRORS as e:
                                # one crop's geometry must not end a run of days; every other error still stops it
                                n_failed += 1
                                block_failed.append(list(origin))
                                log(f"  CROP FAILED {origin}: {type(e).__name__}: {e}")
                                if origin not in failed_lines:
                                    failed_lines[origin] = json.dumps(dict(origin=origin, error=repr(e),
                                                                           traceback=traceback.format_exc())) + "\n"
                                    with open(failed_path, "a", encoding="utf-8") as f:
                                        f.write(failed_lines[origin])
                                if (n_failed >= min_failed and n_failed > max_failed_frac * n_tried) or \
                                        (n_tried >= first_all and n_failed == n_tried):
                                    raise TooManyFailedCrops(
                                        f"{n_failed} of {n_tried} crops failed (limit: {min_failed} failed and over "
                                        f"{max_failed_frac:.0%}, or the first {first_all} all failed): stopping, "
                                        "see failed_crops.jsonl") from e
                                ink = np.full((E, E, E), np.nan, np.float16)
                            dt = time.perf_counter() - t0
                            n_crops_run += 1
                            ink = np.asarray(ink, np.float32)
                            finite = np.isfinite(ink)
                            painted += bool(finite.any())
                            if borders is not None:
                                if finite.any():
                                    lo, hi = borders.crop_region(origin)
                                    shares.append((origin, pack(ink[tuple(slice(a - o, b - o) for a, b, o in zip(lo, hi, origin))])))
                            elif finite.any():
                                # intersection of crop box with this block's output region
                                lo = [max(origin[0], bz0), max(origin[1], by0), max(origin[2], bx0)]
                                hi = [min(origin[0] + E, bz1), min(origin[1] + E, by1), min(origin[2] + E, bx1)]
                                if all(hi[d] > lo[d] for d in range(3)):
                                    cl = [lo[d] - origin[d] for d in range(3)]
                                    chh = [hi[d] - origin[d] for d in range(3)]
                                    bl = [lo[d] - [bz0, by0, bx0][d] for d in range(3)]
                                    bh = [hi[d] - [bz0, by0, bx0][d] for d in range(3)]
                                    m = finite[cl[0]:chh[0], cl[1]:chh[1], cl[2]:chh[2]]
                                    v = ink[cl[0]:chh[0], cl[1]:chh[1], cl[2]:chh[2]]
                                    w = w_cube[cl[0]:chh[0], cl[1]:chh[1], cl[2]:chh[2]]
                                    acc[bl[0]:bh[0], bl[1]:bh[1], bl[2]:bh[2]] += np.where(m, v * w, 0.0)
                                    wacc[bl[0]:bh[0], bl[1]:bh[1], bl[2]:bh[2]] += np.where(m, w, 0.0)
                            log(f"  crop {origin} centre {tuple(round(float(v), 2) for v in centre_crop)} "
                                f"{dt:.1f}s painted {int(finite.sum())}")
                if hasattr(source, "check_still_there"):
                    source.check_still_there()
                if borders is None:
                    prob = np.where(wacc > 0, acc / np.maximum(wacc, 1e-12), 0.0)
                    out8 = np.clip(np.rint(prob * 255.0), 0, 255).astype(np.uint8)
                    writer.write_region((bz0, by0, bx0), out8)
                else:
                    borders.finish(key, shares, writer, _replace)
                records[key] = dict(block=key, z=[int(bz0), int(bz1)], y=[int(by0), int(by1)], x=[int(bx0), int(bx1)],
                                    run=n_tried - tried0, failed=n_failed - failed0, painted=painted, attempts=attempts,
                                    failed_origins=block_failed, chunks_so_far=getattr(source, "n_chunks_read", 0), sample=sample,
                                    cut_off=[list(c) for c in sorted(getattr(source, "cut_off", ()))],
                                    settings=_settings_id(settings), t=round(time.time(), 1))
                _journal_append(progress_path, records[key])
                if tried0 - failed0 < _BLANK_CROPS <= n_tried - n_failed and not _painted(records):
                    log(f"!!! no ink value at all in the first {n_tried - n_failed} crops with papyrus: wrong scan, or a fault of the GPU?")
                if borders is not None:
                    borders.tidy(key)
                if hasattr(source, "cut_off"):
                    source.cut_off.clear()  # each block lists its own, so the journal stays small
                if n_blocks % 10 == 0 or n_blocks <= 2:
                    log(f"  block {n_blocks}/{n_blocks_total} key {key} crops_run {n_crops_run} skipped {n_crops_skipped} "
                        f"elapsed {time.time() - t_start:.0f}s")
    if borders is not None:
        borders.tidy()
    if n_failed and n_failed >= 0.5 * n_tried:  # small runs, where the count limit above is never reached
        raise TooManyFailedCrops(f"{n_failed} of {n_tried} crops failed: the output is largely blank, see failed_crops.jsonl")
    holes = [o for d in records.values() for o in d.get("failed_origins", [])]
    given_up = [o for d in records.values() if int(d.get("attempts", 1)) >= _CROP_ATTEMPTS for o in d.get("failed_origins", [])]
    if holes:
        log(f"  {len(holes)} crop(s) left unpainted ({len(given_up)} after {_CROP_ATTEMPTS} attempts)"
            + ("" if len(holes) == len(given_up) else "; run the same command again to retry the others once"))
    summary = dict(failed_origins=holes, crops_given_up=len(given_up), blocks_retried=n_blocks_retried, crops_failed=n_failed, blocks=n_blocks, blocks_skipped=n_blocks_skipped, crops_run=n_crops_run, crops_skipped=n_crops_skipped,
                   seconds=round(time.time() - t_start, 1), shape=list(out_shape), offset_zyx=list(offset))
    if failed_lines:  # at the end the file lists exactly the crops still unpainted
        left = {tuple(o) for o in holes}
        with open(failed_path + ".tmp", "w", encoding="utf-8") as f:
            f.writelines(line for o, line in failed_lines.items() if o in left)
        _replace(failed_path + ".tmp", failed_path)
    exit_frac = float(cfg.get("volume", {}).get("failed_crop_fraction_for_error_exit", 0.01))
    problems = []
    if n_failed > exit_frac * n_tried:
        problems.append(f"{n_failed} of {n_tried} crops failed and are unpainted ({n_failed / n_tried:.1%}, limit {exit_frac:.1%}); "
                        "see failed_crops.jsonl")
    if hasattr(source, "n_chunks_read") and not any(d.get("chunks_so_far") for d in records.values()):
        problems.append(f"not one scan chunk was found in this range of {scan_name(source)}, so the output "
                        "is blank: wrong path or an unfinished copy? Correct it and run the same command again")
    if n_tried - n_failed >= _BLANK_CROPS and not _painted(records):
        problems.append(f"no sheet was found in any of the {n_tried - n_failed} crops with papyrus, so the output is blank: wrong scan, or a "
                        "fault of the GPU? Correct it and use a new --out folder")
    cut = sorted({tuple(c) for d in records.values() for c in d.get("cut_off", [])})
    summary["scan_chunks_maybe_missing"] = [list(c) for c in cut]
    if cut:
        log(f"!!! {len(cut)} absent or empty scan chunk(s) border directly on papyrus, e.g. {cut[:3]}: is the copy of the scan complete? "
            "They were read as empty; the list is in run_summary.json")
    return _finish(out, summary, problems, log)


def _finish(out, summary, problems, log):
    """Write run_summary.json and say loudly if the output is not complete (predict.py then exits with code 3)."""
    summary.update(status="INCOMPLETE" if problems else "ok", problems=problems)
    with open(os.path.join(out, "run_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    log("volume done: " + str({k: (v if not isinstance(v, list) or len(v) <= 5 else f"{len(v)} entries, see run_summary.json")
                               for k, v in summary.items()}))
    for p in problems:
        log(f"!!! OUTPUT INCOMPLETE: {p}")
    return summary
