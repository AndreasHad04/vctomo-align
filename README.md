# Old segments on the new volumes

On December 23, 2026 the Vesuvius Challenge published new reconstructions of 19 scroll scans. In them the papyrus sits up to 73 slices higher or lower than in the old volumes, so segments, ink labels and points no longer fit. This repository moves them, in both directions, to within about a third of a voxel. The 103 published segments of these scrolls are already moved, see below.

![ink of one published segment read on the new volume along the old mesh and along the moved one](pictures/moved_ink.jpg)

*Segment 20260226000000 of PHerc. 814. Left the ink map that the team published from its fine scan. Middle and right the ink that the open model Studio finds on the new 9.4 µm volume, with the outline of the published map in red. Along the old mesh the letters sit 32 voxels off and seven eighths of the strong ink is missing, because the mesh no longer lies on its sheet. After moving the mesh they fall into the outline.*

![the same piece of a published segment in the old volume, in the new volume without moving it, and in the new volume after moving it](pictures/moved.jpg)

*Papyrus on a piece of the published segment 20260928183145 of PHerc1447, 1.2 cm wide, read from the scan along the mesh. Here the new volume sits 40 voxels away from the old one. The first and the last picture agree with a correlation of 0.98, the first and the second with 0.05.*

## Use it

    pip install numpy tifffile imagecodecs
    python align.py transforms/PHerc1447/20261223155235-to-20250521151220/transform.json my_segment my_segment_new

`my_segment` is a tifxyz folder, an `.obj` file, or a folder with many of them, in full resolution voxels of the old volume. Masks and ink labels in the folder belong to the nodes of the mesh, so they come along unchanged. `--back` goes from the new volume to the old one, `--point 4000 3500 9000` moves a single point.

<!-- segments -->
## Every published segment, already moved

[segments_on_the_new_volumes.zip](https://github.com/AndreasHad04/vctomo-align/releases/latest/download/segments_on_the_new_volumes.zip) holds the 103 published segments of these scrolls that have a mesh on the old volume, 2,546 cm² in 7 scrolls. Every folder is a tifxyz on the new volume and opens in VC3D as it is. `meta.json` names the volume and links the ink map that the team made from the fine scan of the same segment. These maps belong to the nodes of the mesh, so they fit without any change: 83 segments with 2,391 cm² of papyrus with the ink found in a finer scan, ready to train ink models on the new volumes.

| scroll | segments | cm² | with a fine ink map | off, median | off, 90 percent under | without moving |
|---|---|---|---|---|---|---|
| PHerc0009B | 18 | 350 | 18 | 0.27 | 0.49 | 11.7 |
| PHerc0139 | 38 | 1,526 | 38 | 0.51 | 0.80 | 12.3 |
| PHerc0211 | 1 | 8 | 0 | 0.49 | 0.62 | 21.7 |
| PHerc0343P | 8 | 33 | 8 | 0.19 | 0.53 | 7.8 |
| PHerc0343 | 1 | 8 | 0 | 0.40 | 0.98 | 21.8 |
| PHerc0814 | 19 | 483 | 19 | 0.42 | 0.63 | 42.5 |
| PHerc1447 | 18 | 140 | 0 | 0.27 | 0.56 | 4.8 |

Voxels, median over the segments of a scroll. Every segment was checked by itself: a piece of papyrus round up to 30 random nodes is cut from the old volume and searched in the new one (10 places or more for each). The worst segment is off by 0.63 voxels in the median. [segments.csv](segments.csv) lists all of them with the links to their ink maps. The `raw` traces in the bucket and two folders without a finished mesh are not in it.

One training pair, the scan along the sheet and the ink on the same pixels:

    pip install zarr vc-delta3d fsspec aiohttp
    python pair.py segments/PHerc0814/20260226000000 pair.npz --row 500 --col 100 --size 512 --layers 32

It fetches only the cubes it needs, this one takes about 12 seconds.
<!-- /segments -->

## How exact it is

| scroll | shift, lowest to highest slices | matrix alone, median | align.py, median | align.py, 90 percent under |
|---|---|---|---|---|
| PHerc0009B | -25 to -3 | 0.53 | 0.29 | 0.58 |
| PHerc0125 | +3 to +54 | 0.48 | 0.34 | 0.62 |
| PHerc0139 | +2 to +52 | 0.65 | 0.47 | 0.88 |
| PHerc0175B | -46 to 0 | 0.76 | 0.39 | 0.83 |
| PHerc0191 | +5 to +50 | 0.55 | 0.38 | 0.87 |
| PHerc0211 | +3 to +52 | 0.53 | 0.39 | 0.76 |
| PHerc0257 | +4 to +49 | 0.37 | 0.20 | 0.38 |
| PHerc0268 | -40 to +2 | 0.81 | 0.51 | 0.95 |
| PHerc0343 | -51 to 0 | 0.72 | 0.42 | 0.89 |
| PHerc0343P | -11 to -1 | 0.32 | 0.28 | 0.71 |
| PHerc0358 | -34 to +1 | 0.76 | 0.39 | 0.97 |
| PHerc0483A | -46 to 0 | 0.72 | 0.40 | 0.95 |
| PHerc0490A | -32 to 0 | 0.63 | 0.34 | 0.69 |
| PHerc0490B | -28 to +1 | 0.59 | 0.33 | 0.62 |
| PHerc0813 | +2 to +42 | 0.22 | 0.21 | 0.49 |
| PHerc0814 | -48 to -1 | 0.40 | 0.29 | 0.57 |
| PHerc1203 | +3 to +47 | 0.43 | 0.38 | 0.75 |
| PHerc1218 | -70 to -1 | 0.64 | 0.32 | 0.75 |
| PHerc1447 | -73 to 0 | 0.60 | 0.29 | 0.55 |

Voxels of 8.64 or 9.36 µm. The last three columns are the distance between where a piece of papyrus is in the new volume and where the file puts it, at 100 random places per scroll (68 in the small PHerc0343P), drawn apart from the places of the fit. The worst single place is 4.1 voxels off (PHerc0211). Repeat it on places of your own, straight from the open data bucket:

    pip install zarr vc-delta3d fsspec aiohttp
    python check.py PHerc1447 --places 100

17 published segments of 7 scrolls, moved the same way, land 0.33 voxels from the papyrus they were on (median), 0.11 across the sheet. Left as they are they would be 13 voxels off.

## What the files are

Every `transform.json` is in the format of [volume-registration](https://github.com/ScrollPrize/villa/tree/main/foundation/volume-registration), made and checked with that code (old = matrix @ new, order x y z). All 19 are far inside its bar for publishing, which asks for a median of 2 voxels and 90 percent under 4 on places left out. Tools that read this format get the matrix, and for six scrolls a smooth bend. `align.py` also uses the record `fit.fine` in the same file, which holds what the old scans do along the way (next section). The module `vesuvius.data.affine` only accepts files marked as version 1.0.0, so change that field if you load them there.

## What the comparison shows about the old volumes

**A spiral.** The ten scans at 8.64 µm were taken in a spiral of 9.072 mm a turn, which is 1,050 slices (`metadata.json` of each volume). In the old volumes the papyrus is shifted along z by up to one voxel up or down, depending on the angle round the scroll, and this pattern turns once every 1,050 slices. One formula describes all ten.

![shift along z against the angle on the spiral, 5,017 places of ten scrolls and one curve](pictures/spiral.png)

The pattern belongs to the old volumes, the new ones are free of it. The team's own landmark pairs between two of the old scans and finer scans show that: with the formula taken out, their median error along z falls from 0.46 to 0.27 voxels in PHerc0009B and from 0.23 to 0.16 in PHerc0343P, and a pattern turned by 90 degrees or upside down makes both worse.

What has to be added to z to straighten an old volume, in voxels:

    turn = angle(y - c, x - c) / 360 - z / 1050 - 0.5804       c = middle of the slice, turn taken from 0 to 1
    shift = 1.98 * (turn / 0.683 - 0.5)                  while turn < 0.683
    shift = 1.98 * ((1 - turn) / 0.317 - 0.5)            after that

**Missing slices.** In the old volumes one slice is missing after slice 10,485 of PHerc0125, after slices 4,993, 9,987 and 14,981 of PHerc0211, and after slice 9,491 of PHerc0257. Every slice of all 38 volumes was compared with the next one. Nowhere else inside a scroll do two neighbours differ that much, and at these places the shift to the new volume jumps by one. The new volumes are whole.

**A fixed warp.** The nine scans at 9.36 µm differ from their new versions by a smooth pattern across the slice that is the same at every height, up to about one voxel, most in PHerc0358.

All of this is small, a papyrus sheet is some 20 voxels thick, and old segments stay good. It is the reason why no single matrix gets below half a voxel.

## How it was measured

Five places for every 128 slices, from the bottom of each scroll to the top. At each place a cube of 41 voxels is cut from the old volume and searched in the new one by normalised correlation, to a fraction of a voxel. A quarter of the places was put aside before anything was fitted. `holdout/` lists them with their errors, `summary.csv` holds all numbers.

Not covered: the new scans at 8.14 µm published the same day (they are other scans, not new versions of old ones), and scrolls without a new reconstruction so far.

MIT licence for the code and the transforms. `pictures/moved.jpg` shows scan data, which is CC BY-NC 4.0. The scans belong to the [Vesuvius Challenge](https://scrollprize.org) and its partners.
