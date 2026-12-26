# Training the page-finder head

The page-finder head is the only part of this entry that we trained. These steps make it again from public data. What it was trained on
is listed in `TRAINING_DATA.md`.

You need the package installed (main `README.md`), the model files (`python fetch_weights.py`), an NVIDIA card with about 6 GB free, and
up to 36 GB of downloads for the scan cubes (8 GB on disk).

```
mkdir DATA                                                     # any folder; put points.npz there (link in TRAINING_DATA.md)
python training/train_head.py fetch --data DATA                # scan cubes from the public bucket
python training/train_head.py score --data DATA                # scores the head in weights/
python training/train_head.py train --data DATA --out RUN      # 2400 steps, then scores the new head
```

`RUN/last.pt` is the new head. To use it, put its path in `config.json` under `page_finder.head_checkpoint`.

**What to expect.** AUC on cubes the head was not trained on (0.5 is chance, 1 is perfect). `eval_seg` are new segments of two training
scrolls, `eval_scroll` is a scroll that was not used for training.

| | `eval_seg` sheet | `eval_seg` face | `eval_scroll` sheet | `eval_scroll` face |
|---|---:|---:|---:|---:|
| the head in `weights/` | 0.8642 | 0.8585 | 0.8283 | 0.8073 |
| our second training with this script | 0.8648 | 0.8605 | 0.8272 | 0.8104 |

On an RTX 5080 the training took about 12 minutes and the scoring about 1 minute.

**You will get an equally good head, not the same file.** When we trained the head in `weights/`, the random start of its last layer was
not recorded. Everything else (cubes, points, order, settings) is fixed and the same here. This script also fixes that start, but a graphics
card may still round differently. We ran the whole program once with the second head, on one block of 27 crops: seen along the papyrus
sheet, the ink agreed to 0.98 (correlation) with the head in `weights/`; compared voxel by voxel in the 3D output, to 0.85.

Ten of the 1125 cubes (8 for training, 2 for scoring) lie where the scan holds only zeros, but carry points. They were part of the first
training, so they are kept.

## Where the teaching points come from

`points.npz` is published with this package; `make_points.py` rebuilds it from public data, so nobody has to take it on trust:

    python training/make_points.py --data DIR --out DIR/rebuilt.npz        # 2.1 GB of downloads, then about 10 minutes on a CPU
    python training/compare_points.py DIR/rebuilt.npz DIR/points.npz

It downloads 121 segment meshes and the transforms between the fine and the coarse scans of four scrolls from the open bucket, carries
the mesh vertices into the coarse scan and writes the `sheet` and `face` labels of the 1125 cubes. No scan voxels, no ink labels and
none of our own model outputs go into it. On our machine the result is the published file, byte for byte.

Two small lists are part of the package because they are our choices and cannot be derived again. `points_cubes.csv` holds the places
of the 1422 cubes we drew (up to 12 per segment, centred on a random mesh vertex and shifted by up to 40 voxels; the seed of one step
of that draw was not kept) and the number of vertices found in each. `points_segments.csv` holds the 121 meshes we used, with their
sha256; the script stops if the bucket serves other files. The direction of the written side is one sign per scroll, set in the script:
it is the side facing the scroll's centre, which we worked out once from the mesh normals. On another type of processor
positions may differ by about 0.001 voxel (`compare_points.py` calls such cubes close), and a vertex on the border of a cube may fall in
or out (such a cube is listed as different, usually by a few points).
