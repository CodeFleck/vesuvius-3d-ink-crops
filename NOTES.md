# Notes for people who change the program

To run it, `README.md` is enough.

## Tiling and blending

- Crop edge is 192 voxels (`volume.crop_edge`), lattice stride 128 (`volume.stride`), overlap 64.
- Crops without signal are skipped when the fraction of non-zero voxels is below
  `volume.skip_crop_nonzero_fraction_below` or the standard deviation is below
  `volume.skip_crop_std_below`.
- Every crop counts in all of its voxels, with the weight `w = min over axes of min(v + 0.5, 192 - v - 0.5)` for crop-local voxel
  index `v` (a face at the scan's own edge does not count). Neighbouring crops so fade into each other over their 64 shared voxels,
  everywhere. Only finite predictions count; weighted sum / weight sum is written as the probability. `volume.crop_margin` (0) can
  leave out that many voxels at each face.
- The work is done in blocks of 2x2x2 crop positions, and neighbouring blocks share a rim of voxels. While a run is going, the
  folder `.p3d_borders` in the output holds what each finished block said about its rim; a file goes away when all blocks around it
  are done, the folder at the end. Do not delete it before a restart: the same command needs it. Memory: one block's accumulator
  (about 260 MB float32 for two 320^3 arrays).
- The output does not depend on the order of the work: whole runs, restarted runs, runs with helpers and runs split into
  `--z0/--z1` ranges give the same bytes. A split reads the crops at the cut twice.
- `reader.only_needed_tiles`: tiles that no painted voxel needs are not read.
- `reader.trim_overhang`: the last tile of a row or column ends at the edge of the sheet. With `false` further tiles hang over the
  edge, which costs about 1.8 times the reader time and changed nothing we could measure.
- Without `crop_margin` in config.json, blocks do not fade into each other: a visible step every 256 voxels.
- Only voxels in the requested z-range and y/x range are written. The volume is never held in
  memory: crops are read chunk by chunk and blocks are streamed to their output chunks.

## Swapping the reader

`p3d_entry/reader.py` defines `SlabReader.predict(slab21) -> float32 (H, W)` (slab in, probability
map out). `make_reader(cfg, device)` is the only entry point the pipeline uses. To use another
reader, replace the implementation in that one file and change `reader.weights` (and the other
`reader.*` settings) in `config.json`. The default reader is Studio with 16 planes (indices 3..18
of the 21-plane slab), `order: "fwd"`, 128 px tiles.

## Optional surface variants

`surfaces.variant` is `axis` by default: the depth axis is the crop's own sheet normal, and its sign
comes from the nearest point of the umbilicus line, smoothed over `surfaces.axis_smooth_z` voxels
(150 if not set). The other variants are kept for comparison. `base` points the depth axis at the
scroll centre in the same z slice. `tilt` uses the sheet normal with the sign from that same-slice
centre. `weak` keeps weak ridges attached to strong surfaces (`thr_weak`, `min_attach`); `tiltweak`
combines `tilt` and `weak`.

## Joined and completed sheets

`surfaces.complete` in `config.json` is `true` or `false` (not set: `false`; then nothing of this step runs and the output is the
same as without it). Where layers are pressed together the page-finder's signal is weak, and one papyrus sheet is found as several
pieces with gaps between them. With `true`, one smooth depth function is fitted to the crop's own page-finder output, so that its
level sets run along the layers. Pieces on the same level are joined, and each sheet is continued along its level over the whole
crop and read as one. The step uses the crop's own voxels and the direction to the umbilicus, and has the same two fixed numbers
for every scroll (`SIGMA`, `JOIN` in the file).

It is on in `config.json`. What to know about it: every sheet piece that is found, even a small one, is continued over the whole crop. Much
more is painted than without the step: about 1.5 times as many voxels on one test scroll and 1.9 times on the other, and up to 2.9
times in a single crop. So more false ink is possible too. Where the page-finder saw nothing the sheet follows the layers around
the gap and can be wrong. A crop took about 1.2 times as long. A crop that holds the scroll centre at its middle height, or for which no
depth function is found, keeps its pieces as they are; the run's output says so. The crop edge must be a multiple of 8, at least 48;
`crop` and `volume` refuse another size, or a setting that is not `true` or `false`, before the page-finder runs. The setting may
not be changed between a stop and a restart into the same `--out` folder.

## Which side is written

The written side is taken to be the one that faces the scroll's centre line. Where the sheets of a crop run almost straight at
the centre, that says little. For such crops the program looks at the papyrus fibres (`p3d_entry/written_side.py`): on the
written side they run around the roll, on the back along its axis. All sheets of the crop vote, and the crop is turned if the
vote is clearly against the side first taken. Only the crop's own voxels and the centre line file are used, with the same
settings for every scroll: `surfaces.fibre_side_max_cos` (0.4; 0 switches the step off) and `surfaces.fibre_side_min_vote`
(0.03). If the fibres give no answer, the crop keeps the side facing the centre.

Known limits: a crop with a sharp fold can hold both sides, and one side is then wrong. On some scrolls the fibres are not clear
enough to tell the sides apart.
