# HARMOS: move your segments between the old Herculaneum scans and the new volumes

On December 23, 2026 the Vesuvius Challenge published new reconstructions of 19 scroll scans. In them the papyrus sits up to 73 slices higher or lower than in the old volumes, so segments, ink labels and points no longer fit. HARMOS moves them, in both directions. At 3,606 test points it is 0.11 voxels off in the median, and nine points in ten are less than 0.38 off. The name is Greek for a joint, the place where two parts fit together.

![ink of one published segment read on the new volume along the old mesh and along the moved one](pictures/moved_ink.jpg)

*Segment 20260226000000 of PHerc0814. Left the ink map that the team published from its fine scan. Middle and right the ink that the open model Studio finds on the new 9.4 µm volume, with the outline of the published map in red. Along the old mesh the letters sit 32 voxels off and most of the ink is missing, because the mesh no longer lies on its sheet. After moving the mesh they fall into the outline. (Moved with the files of December 24, at this size the new ones look the same.)*

## Use it

    git clone https://github.com/AndreasHad04/vctomo-align
    cd vctomo-align
    pip install numpy tifffile

Old volume to new volume, new volume to old volume, one point:

    python align.py transforms/PHerc1447/20261223155235-to-20250521151220/transform.json my_segment my_segment_new
    python align.py transforms/PHerc1447/20261223155235-to-20250521151220/transform.json my_segment_new my_segment_old --back
    python align.py transforms/PHerc1447/20261223155235-to-20250521151220/transform.json --point 4000 3500 9000

`my_segment` is a tifxyz folder, an `.obj` file, or a folder with many of them, in full resolution voxels. Masks and ink labels in the folder belong to the nodes of the mesh, so they come along unchanged. A segment that is stored compressed also needs `pip install imagecodecs`.

**Files and program belong together:** an `align.py` from before December 25 cannot read these files, and this one refuses the older files. What you moved with the files of December 24 is 0.23 voxels off in the median. Nothing breaks, but the better place is one command away: move the segment of the old volume again. If you only kept the moved one, take it back with the old program first.

## The 19 scrolls

| scroll | shift, lowest to highest slices | matrix alone | HARMOS | HARMOS, all over the scroll |
|---|---|---|---|---|
| PHerc0009B | -25 to -3 | 0.56 / 0.87 | 0.13 / 0.36 | 0.12 / 0.36 |
| PHerc0125 | +3 to +54 | 0.41 / 0.74 | 0.05 / 0.15 | 0.05 / 0.20 |
| PHerc0139 | +2 to +52 | 0.63 / 0.83 | 0.11 / 0.45 | 0.15 / 0.43 |
| PHerc0175B | -46 to 0 | 0.70 / 1.11 | 0.19 / 0.48 | 0.19 / 0.51 |
| PHerc0191 | +5 to +50 | 0.38 / 0.70 | 0.05 / 0.37 | 0.05 / 0.30 |
| PHerc0211 | +3 to +52 | 0.33 / 0.47 | 0.05 / 0.09 | 0.06 / 0.22 |
| PHerc0257 | +4 to +49 | 0.33 / 0.61 | 0.05 / 0.15 | 0.06 / 0.18 |
| PHerc0268 | -40 to +2 | 0.87 / 1.27 | 0.25 / 0.66 | 0.25 / 0.66 |
| PHerc0343 | -51 to 0 | 0.61 / 0.92 | 0.19 / 0.49 | 0.18 / 0.47 |
| PHerc0343P | -11 to -1 | 0.31 / 0.73 | 0.11 / 0.35 | 0.14 / 0.35 |
| PHerc0358 | -34 to +1 | 0.74 / 1.49 | 0.20 / 0.52 | 0.25 / 0.67 |
| PHerc0483A | -46 to 0 | 0.65 / 1.06 | 0.17 / 0.55 | 0.17 / 0.48 |
| PHerc0490A | -32 to 0 | 0.61 / 0.92 | 0.15 / 0.47 | 0.16 / 0.44 |
| PHerc0490B | -28 to +1 | 0.55 / 0.92 | 0.17 / 0.39 | 0.17 / 0.46 |
| PHerc0813 | +2 to +42 | 0.18 / 0.35 | 0.05 / 0.16 | 0.06 / 0.17 |
| PHerc0814 | -48 to -1 | 0.30 / 0.49 | 0.08 / 0.21 | 0.08 / 0.18 |
| PHerc1203 | +3 to +47 | 0.31 / 0.58 | 0.10 / 0.24 | 0.09 / 0.25 |
| PHerc1218 | -70 to -1 | 0.63 / 0.96 | 0.17 / 0.44 | 0.17 / 0.51 |
| PHerc1447 | -73 to 0 | 0.63 / 0.97 | 0.16 / 0.39 | 0.16 / 0.47 |

Distance from the true place, median / 90 percent, in voxels of 8.64 or 9.36 µm. The first two columns with errors are measured at the test points of the next section. *Matrix alone* is what the matrix in the file does without the rest. The last column comes from places all over the scroll that were left out of the fit in turn, 426 to 6,064 a scroll. It counts most for PHerc0211 and PHerc0343, where the test points lie on one small segment. In PHerc0139 and PHerc0358 half of these places are the hard ones described below.

## How exact it is, and the other tools

Three other repositories move segments between the same volumes: [scroll-relink](https://github.com/milosontheGIT/scroll-relink), [scan-bridge](https://github.com/Tyleresch/scan-bridge) and [carryover](https://github.com/vidigoat/carryover). carryover also converts whole volumes, and it covers two more pairs of scans, PHerc0172 and PHerc0306B, which are not in this repository. Everybody had measured his own files in his own way. So we measured all of them with one program at the same points: 300 random points on the published segments of each of 7 scrolls, 150 random points on papyrus in each of the other 12. At every point a block of 64 voxels is cut from the old volume and searched in the new one by correlation, to about 0.01 voxels.

carryover was as good as our files of December 24 or better on 14 of the 19 scrolls. That is why there are new files.

Distance from the true place in voxels, median / 90 percent:

| | scroll-relink | scan-bridge | carryover | our files of December 24 | HARMOS |
|---|---|---|---|---|---|
| all 3,606 points | 0.44 / 0.90 | 0.47 / 1.09 | 0.20 / 0.62 | 0.23 / 0.53 | **0.11 / 0.38** |
| the same, only across the sheet | 0.14 / 0.50 | 0.16 / 0.58 | 0.09 / 0.31 | 0.10 / 0.30 | **0.05 / 0.20** |
| all points, phase correlation | 0.47 / 1.01 | 0.51 / 1.18 | 0.16 / 0.36 | 0.22 / 0.59 | **0.07 / 0.25** |
| PHerc0009B alone, phase correlation | 0.71 / 1.06 | 0.72 / 1.10 | 0.14 / 0.31 | 0.23 / 0.64 | **0.09 / 0.34** |
| 4,660 later places | 0.71 / 1.59 | 0.77 / 1.76 | 0.37 / 0.82 | 0.38 / 0.91 | **0.26 / 0.67** |
| 4,660 later places, phase correlation | 0.58 / 1.42 | 0.69 / 1.75 | 0.15 / 0.38 | 0.29 / 0.77 | **0.14 / 0.34** |

The last three rows are where the lead is thin. The later places are 4,660 places of PHerc0139 and PHerc0358 that were measured after the fit, chosen where our own fit missed most (they are part of the files now). With phase correlation as the judge carryover is almost level there, and on PHerc0009B it is better at 90 percent. On the 11,966 matched points that carryover publishes with its files, and was fitted to, both are 0.10 voxels off in the median.

A second test does without any search. 1,560 random blocks of 40 voxels in six scrolls, every voxel sent to the new volume by each set, and the plain correlation of the two pictures there. Median: HARMOS 0.9699, our files of December 24 0.9641, carryover 0.9639, scroll-relink 0.9594, scan-bridge 0.9584, and HARMOS moved by 0.3 voxels on purpose 0.9591. HARMOS is first of the five on 61 percent of the blocks and ahead of carryover on 83 percent. The script is [program/correlation.py](program/correlation.py).

The points with their true places are in [test/points.csv](test/points.csv). The tables come out of them in a minute, for every scroll and for files of your own too:

    python program/getsets.py
    python program/score.py

`python check.py PHerc1447` measures fresh random places straight from the open data bucket (`pip install scipy zarr vc-delta3d fsspec aiohttp`). How to repeat the whole test and the fit: [program/README.md](program/README.md).

## Why the old volumes are bent

![left: level rings on a scroll come out bent in the old volume, right: how far the X-ray pictures of one turn are off](pictures/turn.png)

*Left: rings that lie level on the scroll, at the height at which the old volume of PHerc1447 shows them. Right: how far off the X-ray pictures of one turn are, one line for each scan, read from the files of this repository.*

In the scanner the scroll turned in front of the X-ray camera and climbed at the same time, like a screw. The old reconstructions took the climb from the log of the scan. In truth it was 0.32 percent more, 3.4 slices in every turn ([measured by the team](https://github.com/ScrollPrize/villa/blob/main/foundation/vc_tomography/docs/explained/helical_pair.html) on PHerc0343P). So each picture puts the papyrus at a slightly different height than the one before, until the next turn takes over and it starts again.

A piece of papyrus is put together from half a turn of such pictures, and on each side of the scroll from another half. That is why level rings come out bent, why the bend winds up the scroll once every 1,050 slices, and why fibres that cross in the same piece are displaced by different amounts. No single matrix can undo that.

The nine scans at 9.36 µm have very little of it, the grey lines. All scans share some smaller faults: the lens bends the picture, the rows of the camera are read one after the other, and every volume is joined from two scans side by side (three for PHerc0268) that did not stand in quite the same place. The new reconstructions correct all of this.

HARMOS keeps for every scroll how far the pictures are off, by the place on the camera and by the moment in the turn. `align.py` adds up the pictures that see a place. What is then left goes into a small smooth field.

Five slices are missing in the old volumes, and the files know that too: one after slice 10,485 of PHerc0125, after slices 4,993, 9,987 and 14,981 of PHerc0211, and after slice 9,491 of PHerc0257.

## Limits

- Only these 19 pairs of volumes. The new scans at 8.14 µm of the same day are other scans, not new versions of the old ones.
- One test point in 130 is more than a voxel off, the worst by 1.6. The least exact scrolls in the median are PHerc0268 (0.25), PHerc0358 (0.20), PHerc0175B (0.19), PHerc0343 (0.19).
- "Where is this piece now" has more than one answer, because fibres of different directions are displaced by different amounts. Two ways of measuring differ by 0.05 to 0.34 voxels, depending on the scroll. The files aim at the middle. With `--sheet` the program takes the direction of the sheet from the segment and goes to where the sheet itself lies: 0.08 / 0.25 in the first row of the table, but 0.14 / 0.49 with phase correlation, no better than carryover there (0.16 / 0.36).
- Programs that read only the matrix and the bend of the files are 0.39 / 0.87 voxels off. The exact place needs `align.py`.
- A segment that was not on its sheet in the old volume is as far off it in the new one.

## Every published segment, already moved

[segments_on_the_new_volumes.zip](https://github.com/AndreasHad04/vctomo-align/releases/latest/download/segments_on_the_new_volumes.zip) holds the 103 published segments of these scrolls that have a mesh on the old volume, 2,546 cm² in 7 scrolls, moved with these files. Every folder is a tifxyz on the new volume and opens in VC3D as it is. `meta.json` names the volume and links the ink map that the team made from the fine scan of the same segment. These maps belong to the nodes of the mesh, so they fit without any change: 83 segments with 2,392 cm² of papyrus, ready to train ink models on the new volumes.

| scroll | segments | cm² | with a fine ink map | off, median | off, 90 percent under | without moving |
|---|---|---|---|---|---|---|
| PHerc0009B | 18 | 350 | 18 | 0.13 | 0.36 | 11.7 |
| PHerc0139 | 38 | 1,526 | 38 | 0.11 | 0.45 | 12.3 |
| PHerc0211 | 1 | 8 | 0 | 0.05 | 0.09 | 21.7 |
| PHerc0343P | 8 | 33 | 8 | 0.11 | 0.35 | 7.8 |
| PHerc0343 | 1 | 8 | 0 | 0.19 | 0.49 | 21.8 |
| PHerc0814 | 19 | 483 | 19 | 0.08 | 0.21 | 42.5 |
| PHerc1447 | 18 | 140 | 0 | 0.16 | 0.39 | 4.8 |

Voxels, at the test points on the segments of each scroll. [segments.csv](segments.csv) lists all segments with the links to their ink maps. The `raw` traces in the bucket and two folders without a finished mesh are not in it.

One training pair, the scan along the sheet and the ink on the same pixels:

    pip install imagecodecs zarr vc-delta3d fsspec aiohttp
    python pair.py segments/PHerc0814/20260226000000 pair.npz --row 500 --col 100 --size 512 --layers 32

## The files

Every `transform.json` is in the format of [volume-registration](https://github.com/ScrollPrize/villa/tree/main/foundation/volume-registration) (old = matrix @ new, order x y z), and the reader of that package takes all 19. Tools that know the format get the matrix, and for 6 scrolls a smooth bend. `align.py` also uses the record `fit.fine` in the same file. The module `vesuvius.data.affine` only accepts files marked as version 1.0.0, so change that field if you load them there. `summary.csv` holds the numbers of every scroll.

MIT licence for the code and the transforms. The scans belong to the [Vesuvius Challenge](https://scrollprize.org) and its partners.
