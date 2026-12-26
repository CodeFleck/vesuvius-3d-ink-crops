# 3D ink prediction entry

`predict.py volume` reads a scroll scan (uint8 OME-Zarr) and the scroll's umbilicus file and writes a 3D ink probability volume
on the scan's own voxel grid. One model and one `config.json` serve every scroll; nothing is set per scroll.

```
python -m pip install -r requirements.txt
python fetch_weights.py
python predict.py volume --device cuda --workers 3 --zarr SCAN.zarr --umbilicus umbilicus.json --z0 Z0 --out out.zarr
```

- **The highest third:** `--z0` from the table below; leave out `--z1` (the default is the top of the scan).
- **Use a GPU.** Without one the program says so and runs on the processor, which is far too slow for a scroll.
- **Result:** `out.zarr/0`, uint8, ink probability x 255, 0 = no ink or no prediction. Voxel (0,0,0) is scan voxel (Z0, 0, 0).
- **Rendering:** ink is painted up to 3 voxels (0.03 mm) to each side of the predicted sheet surface.
  **Preferred slab: 7 layers, from 3 voxels behind to 3 voxels in front of the recto, showing the highest value.** All our own pictures
  were made this way.
- **Needs:** an NVIDIA GPU with 12 GB, and about 1 GB of memory per helper.
- **Time:** we estimate 1.5 to 5.6 days for one scroll's highest third on one RTX 5080. This is counted from 4.3 s a crop, measured with
  `--workers 8` in a densely packed place (4.7 s with 3 helpers and the scan read from the internet). The work can be split over several GPUs, see `--z0/--z1` under "Options".
- **Disk:** chunks without ink are not written. We estimate up to 70 GB for PHerc1545 and 220 GB for PHerc0800; no scroll can need more
  than 1 byte per voxel of the range (PHerc0125: 489 GB). Do not delete the hidden files in the output folder while a run is unfinished.
- **After any stop,** give the same command again. It continues where it was.
- **Training:** we trained one small part, on PHerc0139, PHerc0500P2 and PHerc0814 only. See "Training data and licences".

## Which scan and which umbilicus file

Give the scan's main folder, as a local path or an `https://` / `s3://` address (no sign-in). Readable are uint8 OME-Zarr v2, raw
or compressed with blosc, zstd, zlib or gzip, and the organisers' sharded `...vcd3d.zarr` volumes.

- **Use the scans in the table below,** the original volumes of the prize page, for every scroll. All our settings were chosen on scans of
  this kind. The reconstructions of December 2026 can be read too, but we did not test them, and they need a centre file in their own
  coordinates. Only full resolution is read: a
  crop is 192 voxels (1.80 mm at 9.362 um), and a scan or level that would make it larger than 2.5 mm is refused (above 13.02 um). A
  finer scan, such as 2.4 um, is **not** refused, but the models are not meant for it. The voxel size comes from the folder name
  (`...-9.362um-...`), else from `metadata.json`; if neither gives it, `config.json`'s value is assumed and a line says so.
- **The umbilicus file must belong to the scan you give.** Its coordinates are used as they are, not rescaled. `umbilicus/` holds a file
  for the scans in the table; sources and licences are in `umbilicus/README.md`. The program refuses a file whose centre lies outside the
  scan, and warns if the file names another scan under `metadata.volume`.
- Format: the organisers' JSON, `{"control_points": [{"x": ..., "y": ..., "z": ...}, ...]}` in full-resolution voxels of the scan.
  Other keys are ignored. Between points the centre is interpolated; beyond the first and last point it stays where it was.
- A missing chunk counts as empty, as the zarr format says. Check that a local copy is complete before you start.

| scroll | scan | slices | `--z0` | crop side |
|---|---|---:|---:|---:|
| PHerc0125 | 20250821151825 | 20840 | 13893 | 1.80 mm |
| PHerc0191 | 20250821151635 | 18977 | 12651 | 1.80 mm |
| PHerc0211 | 20250821151803 | 19416 | 12944 | 1.80 mm |
| PHerc0257 | 20250821151750 | 18872 | 12581 | 1.80 mm |
| PHerc0268 | 20251110183117 | 14833 | 9888 | 1.66 mm |
| PHerc0358 | 20250821151737 | 14744 | 9829 | 1.80 mm |
| PHerc0800 | 20250521135224 | 24298 | 16198 | 1.66 mm |
| PHerc0813 | 20250821151723 | 16993 | 11328 | 1.80 mm |
| PHerc0826 | 20250821151701 | 16920 | 11280 | 1.80 mm |
| PHerc1203 | 20250820131727 | 18977 | 12651 | 1.80 mm |
| PHerc1218 | 20250521120456 | 23247 | 15498 | 1.66 mm |
| PHerc1447 | 20250521151220 | 24297 | 16198 | 1.66 mm |
| PHerc1545 | 20250821151648 | 20961 | 13974 | 1.80 mm |

For example:

```
python predict.py volume --device cuda --workers 3 \
    --zarr https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0358/volumes/20250821151737-9.362um-1.2m-113keV-masked.zarr \
    --umbilicus umbilicus/PHerc0358.json --z0 9829 --out PHerc0358_ink.zarr
```

## Install

Python 3.12, 64 bit, in an environment of its own. (3.13 has all packages too, but we did not test it; older versions and 3.14 cannot
install all of them as pinned.) On Linux glibc 2.28 or newer is needed.

```
python3.12 -m venv venv
. venv/bin/activate                 # Windows: venv\Scripts\activate
python -m pip install -r requirements.txt
```

On Linux this installs PyTorch with GPU support. On Windows, for a GPU, use:

```
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

Tested on Windows 11 and on Linux (Debian 13), both with an RTX 5080, and on both without a GPU.

`fetch_weights.py` downloads two public model files (1.5 GB) into `weights/` and checks all three files; the third, our own, is
in this package. If a download breaks off, run it again. `python fetch_weights.py --check` only checks.

## Options of `volume`

- `--workers N`: helper processes that prepare crops so that the GPU does not wait. 3 suits one GPU and 8 processor cores; with 24 threads 8 is faster. The
  output is the same for every N, and N may change at a restart.
- `--y0 --y1 --x0 --x1`: a smaller y/x range, for tests.
- To split a scroll over several machines, give each its own `--z0/--z1` **and its own** `--out`. The parts fit together without a seam.

`out.zarr` also holds `run_summary.json` (`status` is `ok` or `INCOMPLETE`, with the reasons in `problems`), `p3d_entry.json` (range and
settings), `failed_crops.jsonl` if a crop failed, and hidden files that a restart needs. Only level 0 is written.

## If it stops

| exit code | meaning |
|---:|---|
| 0 | finished; at most 1% of the crops left blank (`failed_origins` in `run_summary.json`, normally none) |
| 3 | finished but INCOMPLETE; see `problems` in `run_summary.json` |
| 2 | wrong command line |
| 1 or other | stopped early; finished blocks are kept, and the last line says why. No message at all can mean out of memory |

| message contains | what to do |
|---|---|
| `URLError`, `HTTP Error 429` or `5xx`, timeouts, `can no longer be read` | network, server or drive was away: run again. During a run the program waits up to an hour for a server |
| `HTTP 403`, `PermissionError` | get access to the scan, run again. If the server answers 403 for chunks that do not exist, use a copy that answers 404 |
| `no readable .zarray / zarr.json` | wrong `--zarr` path or address, or no access |
| `bytes, expected`, `truncated or corrupt`, `short chunk` | that scan chunk is damaged: fetch it again, run again |
| `scan level N refused`, `scan refused` | see "Which scan" |
| `a helper process ended`, `no word from any helper` | run again with fewer `--workers`, or 0 |
| `out of memory`, `not enough memory` | lower `reader.batch_size` or `page_finder.chunk_points` in `config.json`, run again |
| `other settings or model files`, `not the one the finished blocks`, `has shape`, `p3d_entry.json is missing or broken`, `older version` | the `--out` folder belongs to another run: repeat that run's command, or use a new folder |
| `already holds a zarr that this program did not make` | `--out` points at the scan or at other data: give a new folder |
| `no sheet was found in any` | nothing found in at least 50 crops with papyrus: check the scan and the GPU, use a new `--out` folder |
| `.p3d_borders is gone` | that folder was deleted between a stop and a restart: put it back, or use a new `--out` folder |
| `another process is already writing` | wait for the other run, or stop it |
| `crops failed ... stopping`, `largely blank` | usually a wrong umbilicus file or scan; see `failed_crops.jsonl` |
| `OUTPUT INCOMPLETE: ... crops failed` | run again once: each such block gets one more try. What is left stays blank |
| `OUTPUT INCOMPLETE: not one scan chunk was found` | wrong path, unfinished copy, or an empty range |
| `border directly on papyrus` (a warning) | the copy of the scan may have gaps: compare it, complete it, use a new `--out` folder. The check can miss gaps |
| `broken chunk file ... removed` | nothing: the run repairs it |

A restart refuses changed settings, except `runtime.threads`, `runtime.workers`, `reader.batch_size`, `page_finder.chunk_points` and the
limits for failed crops (`volume.max_failed_*`, `first_crops_all_failed_stop`, `failed_crop_fraction_for_error_exit`).

## How it works, and the prize rules

Each model call sees one 192^3 crop, its position relative to the umbilicus, and nothing else.

1. **Page-finder** (`pagefinder.py`): the public DINOVOL network, unchanged, plus our small trained head mark where papyrus sheets lie.
2. **Surfaces** (`surfaces*.py`): the marks are grown into sheet surfaces. Pieces of a torn sheet are joined, and each sheet is
   continued across the crop (`surfaces.complete`, on).
3. **Written side** (`written_side.py`): the side facing the umbilicus. Where sheets run almost straight at it, the papyrus fibres
   decide: they run around the roll on the written side, along its axis on the back.
4. **Reader** (`reader.py`): each surface is cut out of the crop as a thin slab and read by the public Studio ink model.
5. **Painting** (`meshfree.py`): each surface pixel's probability is written to the nearest voxels, up to 3 to each side
   (`painting.half_width`). Where two sheets of a crop reach the same voxel, the closer one counts.

Crops lie 128 voxels apart and overlap by 64. Overlaps are averaged with one fixed weight, the distance to the crop's nearest face
(`volume.py`, `borders.py`). Crops without papyrus are skipped.

**Known limits.**
- Continuing sheets paints more, about 1.5 and 1.9 times as many voxels on two test scrolls, so more false ink is possible. Where the page-finder saw nothing, a sheet follows the layers around the gap and can be wrong.
- In tight places ink can touch the neighbouring sheet: 1 to 2% of the ink voxels in tests on PHerc0358 and PHerc0211.
  `half_width` 1 paints thinner.
- In a crop with a sharp fold, or one that holds the scroll's centre, both sides can occur, and one is then read from the back. On some scrolls the fibres do not
  tell the sides apart.

## Single crops and tests

```
# sheet logits of one 192^3 uint8 .npy cube
python predict.py pagefinder --crop cube.npy --out dense.npz --device cuda

# ink of one cube: out_dir/ink.npy, float16, NaN where nothing was predicted
python predict.py crop --crop cube.npy --origin Z Y X --centre-yx CY CX --umbilicus umbilicus.json --out out_dir --device cuda

python -m unittest discover -s tests        # about 5 minutes; no weights, no scan; writes to tests/_tmp
```

`--origin` is the cube's first voxel in the scan. `--centre-yx` is the umbilicus at the cube's middle slice minus the origin's y and x.
`--dense dense.npz` reuses a page-finder result. Without a GPU one 192^3 crop needs 10 to 14 GB of memory and about 10 minutes on 4 threads. The arrays named `ink` in `dense.npz` are an untrained output: ignore them.

## Training data and licences

- **Trained by us:** only the page-finder head, on 892 cubes of PHerc0139 (229), PHerc0500P2 (519) and PHerc0814 (144). No cube is from
  any of the 13 judged scrolls. Coordinates: `training/cubes.csv`; details: `TRAINING_DATA.md`; check: `python tests/check_training_data.py`.
- **Retraining:** `training/README.md` has the commands. From public data we rebuilt the teaching points byte for byte and trained a
  second head: its scores differ from those of the head in `weights/` by at most 0.004.
- **Used as published:** the DINOVOL checkpoint, which the prize rules name as allowed, and the
  [Studio reader](https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt). Its author lists the training data there: no judged
  scroll is among it, and PHerc0211 was "excluded from training". Details: `TRAINING_DATA.md`.
- **Licences:** our code MIT, our weights and training lists CC BY-NC 4.0. Third-party parts keep theirs: `LICENSES.md`.
  Checksums and sources of the model files: `weights/README.md`.
- This work uses DINO Materials from Meta (DINOv3) and scan data of the Vesuvius Challenge.

The method, its results and its weak points are described in `WRITEUP.md`.
How to swap the reader, the other surface settings and the details of the tiling: `NOTES.md`.
