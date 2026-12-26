# Training data

This entry uses three networks. We trained only the page-finder head. The other two are public and are used unchanged.

| network | trained by | training data |
|---|---|---|
| page-finder head (`weights/student2_frozen_s0_last.pt`) | us, with `training/train_head.py` | sections 1 to 3 |
| page-finder body (DINOVOL) | the Vesuvius Challenge team | section 4 |
| ink reader (Studio) | its author | section 5 |

## 1. Page-finder head: files

- `training/cubes.csv`: every cube with its scan, its origin, its use (`split`) and its number of points.
- `training_segments.txt`: the 100 public segments whose meshes gave the training points, written `scroll__segment`. In the public
  bucket `vesuvius-challenge-open-data` a segment is the folder `scroll/segments/segment/`.
- `points.npz` (714,330,056 bytes, SHA-256 `54c21641bf3fe50c2dec83b248d29dc5af8051cf6497d256a27ed5a99b188a76`): the points and their
  labels. It is a separate download: https://github.com/CodeFleck/vesuvius-3d-ink-crops/releases/download/v1.0/points.npz
- `training/make_points.py` makes the points from the public meshes, `training/train_head.py` trains the head, and
  `training/README.md` says how to run both.

The scan cubes themselves are not included. `train_head.py fetch` gets them from the public bucket.

The shipped head was trained for 2400 steps with seed 0 on one NVIDIA L4. The body stayed frozen.

**Labels.** Each point lies at a fixed distance from a segment mesh, along the mesh normal that points to the scroll's centre line
(the written side). `sheet` is 1 on the mesh and 0 at +8 and -9 voxels; `face` is 1 at +4 and 0 at -4 voxels. A 0 point of `sheet`
within 3 voxels of another mesh in the same cube is left out. Meshes outside the cube are not looked at for this. The third output
of the head, `ink`, is not trained and not used.

## 2. Page-finder head: volumes and regions

A cube has 192 voxels a side: origin `o` covers `o` to `o + 192` (exclusive) on each axis. Coordinates are z, y, x at full resolution.
Paths are in the public bucket.

Used for training (892 cubes, 44,520,152 points):

| scroll | volume | cubes | smallest origin | largest origin | z covered |
|---|---|---:|---|---|---|
| PHerc0139 | `PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr` | 229 | 1695, 1705, 1382 | 10583, 4808, 4709 | 1695 to 10775 |
| PHerc0814 | `PHerc0814/volumes/20250804134230-9.362um-1.2m-113keV-masked.zarr` | 144 | 1451, 1737, 932 | 5328, 4210, 4253 | 1451 to 5520 |
| PHerc0500P2 | `PHerc0500P2/volumes/20250820143440-9.362um-1.2m-113keV-masked.zarr` | 519 | 1202, 1050, 160 | 6476, 2095, 3259 | 1202 to 6668 |

Used only for scoring (233 cubes, 6,487,336 points):

| `split` | scroll | cubes | what |
|---|---|---:|---|
| `eval_scroll` | PHerc0009B, `PHerc0009B/volumes/20250521125136-8.640um-1.2m-116keV-masked.zarr` | 197 | a scroll the head was not trained on |
| `eval_seg` | PHerc0139 (24), PHerc0814 (12), same volumes as above | 36 | three segments the head was not trained on |

The three segments are `20250108000004-w029_2025010827` and `20260317000000-w035_2026031718` of PHerc0139 and
`20260226000000-46527_2um_try2` of PHerc0814. No training cube holds a point of them. Seven of the 36 cubes share some voxels with a
training cube (0.3 to 6.4% of the cube in six of them, 21.2% in one), so `eval_scroll` is the stricter score.

## 3. Page-finder head: no judged scroll

The judged scrolls are PHerc0125, PHerc0191, PHerc0211, PHerc0257, PHerc0268, PHerc0358, PHerc0800, PHerc0813, PHerc0826, PHerc1203,
PHerc1218, PHerc1447 and PHerc1545. None of them is in `training/cubes.csv` or `training_segments.txt`, neither for training nor for
scoring, so no region reserved for judging is either. `python tests/check_training_data.py` checks this.

## 4. Page-finder body (DINOVOL)

The public checkpoint `teacher_step_640000.pt` of `scrollprize/dinovol_8um_ps192_102126`, trained by the Vesuvius Challenge team. The
settings stored in the checkpoint name 39 volumes, and these include all 13 judged scrolls. `p3d_entry/vendor/dinovol_2/configs/pretrain_8_9um.json`
(`dataset.datasets`) holds the same list. The prize rules allow the DINOVOL checkpoints by name, as an exception to the rule about
reserved regions. Our head starts from the point head stored in the same checkpoint; only its last layer is new.

## 5. Ink reader (Studio)

The public file `studio-softloss-20261023-ema.safetensors` of
[priyankaranke/vesuvius-studio-multiscroll-cpt](https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt). By its author's
description it was trained on labelled surfaces of PHerc0814, PHerc0841 and PHerc0009B, then on PHerc0139, PHerc0172, PHerc0343P,
PHerc0500P2, PHerc1667, PHercParis4, PHercMAN5 and fragments. None of the judged scrolls is among them; the author used PHerc0211 for
evaluation only. The author's `README.md` says "PHerc0211 is excluded from training".

Its complete training data is public, named there under "All training datasets", and shows every region used:

- https://huggingface.co/datasets/paranke/vesuvius-814-841-9b-studio-training-data (PHerc0814, PHerc0841, PHerc0009B)
- https://huggingface.co/datasets/paranke/vesuvius-expanded9-training-data (69 rows of other scrolls and of opened fragments)
- https://huggingface.co/datasets/domenicor046/reader-v2-labels (47 segments of PHerc0139, PHerc0500P2, PHerc0343P, PHerc0172)

We did not copy the coordinates of those regions into this file. No reserved region can be among them, because no judged scroll is.
