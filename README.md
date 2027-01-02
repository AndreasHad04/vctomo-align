# HARMOS: move your segments between the old Herculaneum scans and the new volumes

On December 23, 2026 the Vesuvius Challenge published new reconstructions of 19 scroll scans. In them the papyrus sits up to 73 slices higher or lower than in the old volumes, so segments, ink labels and points no longer fit. HARMOS moves them, in both directions. (The name is Greek for a joint, the place where two parts fit together.)

At 3,606 test points the moved place is 0.11 voxels off in the median, nine in ten are less than 0.38 off, and one in 130 is more than a voxel off. That is my own test, [below](#how-i-measured) stands how it works and what it cannot see.

![ink of one published segment read on the new volume along the old mesh and along the moved one](pictures/moved_ink.jpg)

*Segment 20260226000000 of PHerc0814. Left the ink map that the team published from its fine scan. Middle and right the ink that the open model Studio finds on the new 9.4 µm volume, with the outline of the published map in red. Along the old mesh the letters sit 32 voxels off and most of the ink is missing, because the mesh no longer lies on its sheet. After moving the mesh they fall into the outline. (Moved with the files of December 24, at this size the new ones look the same.)*

<details>
<summary><b>Which old and new volumes belong together (19 pairs)</b></summary>

| scroll | old volume | new volume | folder in transforms/ |
|---|---|---|---|
| PHerc. 0009B | 20250521125136 | 20261223152530 | [20261223152530-to-20250521125136](transforms/PHerc0009B/20261223152530-to-20250521125136) |
| PHerc. 0125 | 20250821151825 | 20261223220532 | [20261223220532-to-20250821151825](transforms/PHerc0125/20261223220532-to-20250821151825) |
| PHerc. 0139 | 20250728140407 | 20261223220525 | [20261223220525-to-20250728140407](transforms/PHerc0139/20261223220525-to-20250728140407) |
| PHerc. 0175B | 20250521125822 | 20261223152650 | [20261223152650-to-20250521125822](transforms/PHerc0175B/20261223152650-to-20250521125822) |
| PHerc. 0191 | 20250821151635 | 20261223220531 | [20261223220531-to-20250821151635](transforms/PHerc0191/20261223220531-to-20250821151635) |
| PHerc. 0211 | 20250821151803 | 20261223201402 | [20261223201402-to-20250821151803](transforms/PHerc0211/20261223201402-to-20250821151803) |
| PHerc. 0257 | 20250821151750 | 20261223202814 | [20261223202814-to-20250821151750](transforms/PHerc0257/20261223202814-to-20250821151750) |
| PHerc. 0268 | 20251110183117 | 20261223214137 | [20261223214137-to-20251110183117](transforms/PHerc0268/20261223214137-to-20251110183117) |
| PHerc. 0343 | 20250521140437 | 20261223155043 | [20261223155043-to-20250521140437](transforms/PHerc0343/20261223155043-to-20250521140437) |
| PHerc. 0343P | 20250521134555 | 20261223151716 | [20261223151716-to-20250521134555](transforms/PHerc0343P/20261223151716-to-20250521134555) |
| PHerc. 0358 | 20250821151737 | 20261223203033 | [20261223203033-to-20250821151737](transforms/PHerc0358/20261223203033-to-20250821151737) |
| PHerc. 0483A | 20250521140913 | 20261223153213 | [20261223153213-to-20250521140913](transforms/PHerc0483A/20261223153213-to-20250521140913) |
| PHerc. 0490A | 20250521151210 | 20261223153121 | [20261223153121-to-20250521151210](transforms/PHerc0490A/20261223153121-to-20250521151210) |
| PHerc. 0490B | 20250521151215 | 20261223160523 | [20261223160523-to-20250521151215](transforms/PHerc0490B/20261223160523-to-20250521151215) |
| PHerc. 0813 | 20250821151723 | 20261223203449 | [20261223203449-to-20250821151723](transforms/PHerc0813/20261223203449-to-20250821151723) |
| PHerc. 0814 | 20250804134230 | 20261223201937 | [20261223201937-to-20250804134230](transforms/PHerc0814/20261223201937-to-20250804134230) |
| PHerc. 1203 | 20250820131727 | 20261223201356 | [20261223201356-to-20250820131727](transforms/PHerc1203/20261223201356-to-20250820131727) |
| PHerc. 1218 | 20250521120456 | 20261223210333 | [20261223210333-to-20250521120456](transforms/PHerc1218/20261223210333-to-20250521120456) |
| PHerc. 1447 | 20250521151220 | 20261223155235 | [20261223155235-to-20250521151220](transforms/PHerc1447/20261223155235-to-20250521151220) |

</details>

**Six more, made by [cabbry](https://github.com/cabbry).** More new volumes came out on December 29 and 30, and cabbry made the files for these six with the programs of this repository. I measured them at 60 places of my own on every scroll. The last column says how far off they are in voxels, median / 90 percent:

| scroll | old volume | new volume | file | off |
|---|---|---|---|---|
| PHerc. 0175A | 20250521115057 | 20261229115027 | [20261229115027-to-20250521115057](transforms/PHerc0175A/20261229115027-to-20250521115057) | 0.19 / 0.57 |
| PHerc. 0483B | 20251124083638 | 20261229231512 | [20261229231512-to-20251124083638](transforms/PHerc0483B/20261229231512-to-20251124083638) | 0.16 / 0.37 |
| PHerc. 0800 | 20250521135224 | 20261230164357 | [20261230164357-to-20250521135224](transforms/PHerc0800/20261230164357-to-20250521135224) | 0.21 / 0.59 |
| PHerc. 0841 | 20250821151531 | 20261230161804 | [20261230161804-to-20250821151531](transforms/PHerc0841/20261230161804-to-20250821151531) | 0.18 / 0.62 |
| PHerc. 0846B | 20250804142305 | 20261230161805 | [20261230161805-to-20250804142305](transforms/PHerc0846B/20261230161805-to-20250804142305) | 0.04 / 5.59 |
| PHerc. 1451 | 20250521151225 | 20261230165643 | [20261230165643-to-20250521151225](transforms/PHerc1451/20261230165643-to-20250521151225) | 0.15 / 0.53 |

Careful at the rim of PHerc. 0846B. There the old volume shows the papyrus twice. Up to 2,200 voxels from the axis none of my 170 places is more than 2 voxels off, but from 2,600 voxels on all 25 places I could match are off by about 7 voxels, always the same way round the axis.

## Who uses it

- [vctomo-retraining](https://github.com/nerln/vctomo-retraining) trained ink readers on the team's surfaces after HARMOS had moved them onto the new volumes.
- [HercuLabels](https://github.com/dreamskid/herculabels) moves the points and normals of its label sets with it.
- [straight-from-projections](https://github.com/samvsnvsn/straight-from-projections) checked 80 places of its own patches on PHerc. 191 and found them 0.06 voxels off in the median.
- [vctomo-ink](https://github.com/keethesh/vctomo-ink) uses its sampler.
- [cropink](https://github.com/keithgpembertonii/cropink) moves the centre lines and the reserved top thirds of ten scrolls with it.
- campbelltron1 checked ten of the scrolls on 163 points of their own and found it 0.27 voxels off in the median ([villa #3139](https://github.com/ScrollPrize/villa/issues/3139)).
- jeremyam checked the same ten on 475 other points and found it 0.26 voxels off in the median ([their comment](https://github.com/ScrollPrize/villa/issues/3139#issuecomment-8240199825)).

## Why one matrix is not enough

![left: level rings on a scroll come out bent in the old volume, right: how far the X-ray pictures of one turn are off](pictures/turn.png)

*Left: rings that lie level on the scroll, at the height at which the old volume of PHerc1447 shows them. Right: how far off the X-ray pictures of one turn are, one line for each scan, read from the files of this repository.*

In the scanner the scroll turned in front of the X-ray camera and climbed at the same time, like a screw. The old reconstructions took the climb from the log of the scan. In truth it was 0.32 percent more, 3.4 slices in every turn ([measured by the team](https://github.com/ScrollPrize/villa/blob/main/foundation/vc_tomography/docs/explained/helical_pair.html) on PHerc0343P). So each picture puts the papyrus at a slightly different height than the one before, until the next turn takes over and it starts again.

A piece of papyrus is put together from half a turn of such pictures, and on each side of the scroll from another half. That is why level rings come out bent, why the bend winds up the scroll once every 1,050 slices, and why fibres that cross in the same piece are displaced by different amounts. No single matrix can undo that.

The nine scans at 9.36 µm have very little of it, the grey lines. All scans share some smaller faults: the lens bends the picture, the rows of the camera are read one after the other, and every volume is joined from two scans side by side (three for PHerc0268) that did not stand in quite the same place. The new reconstructions correct all of this.

HARMOS keeps for every scroll how far the pictures are off, by the place on the camera and by the moment in the turn. `align.py` adds up the pictures that see a place. What is then left goes into a small smooth field.

Five slices are missing in the old volumes, and the files know that too: one after slice 10,485 of PHerc0125, after slices 4,993, 9,987 and 14,981 of PHerc0211, and after slice 9,491 of PHerc0257.

## Use it

    git clone https://github.com/AndreasHad04/vctomo-align
    cd vctomo-align
    pip install -r requirements.txt

Old volume to new volume, new volume to old volume, one point:

    python align.py transforms/PHerc1447/20261223155235-to-20250521151220/transform.json my_segment my_segment_new
    python align.py transforms/PHerc1447/20261223155235-to-20250521151220/transform.json my_segment_new my_segment_old --back
    python align.py transforms/PHerc1447/20261223155235-to-20250521151220/transform.json --point 4000 3500 9000

`my_segment` is a tifxyz folder, an `.obj` file, or a folder with many of them, in full resolution voxels. Masks and ink labels in the folder belong to the nodes of the mesh, so they come along unchanged. `target_volume` in `meta.json`, the field the grow tools of VC3D write, names the volume the segment lies on after the move, and a segment that says it's there already isn't moved a second time. To move a segment `numpy` and `tifffile` are enough, and `imagecodecs` when it is stored compressed. The rest of the list is for `check.py`, `pair.py` and the two options below, and it needs Python 3.12 or newer.

**Files and program belong together:** an `align.py` from before December 25 cannot read these files, and this one refuses the older files. What you moved with the files of December 24 is 0.23 voxels off in the median. Nothing breaks, but the better place is one command away: move the segment of the old volume again. If you only kept the moved one, take it back with the old program first.

**Papyrus that is missing in the other scan.** At a few places the new volumes are empty where the old ones had papyrus, and the mesh would go on through nothing. `--mask-empty-ct` looks at the volume the segment is moved to, about every 80 voxels along the sheet, and takes out the cells that lie more than 200 voxels away from the nearest papyrus, in the mesh and in its mask:

    python align.py transforms/PHerc0343P/20261223151716-to-20250521134555/transform.json my_segment my_segment_new --mask-empty-ct VOLUME --verify-local-ct

`VOLUME` is a folder or an address, like the ones of the open data server. `--verify-local-ct` also lays small blocks of both scans on each other at up to 32 places and tells how far they are off. The numbers go into `ct_occupancy_report.json` beside the mesh. For 10 cm² about 1 GB of the scan is looked at, so this takes minutes. If a piece of the scan can't be read, the program stops, names the piece and writes no mesh. Some servers answer 403 for a file that isn't there, it stops there too. Without the two options nothing changes and no scan is read. Both were written by [mh0pe](https://github.com/mh0pe), the method is from [marks-between-scans](https://github.com/mh0pe/marks-between-scans).

## What came out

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

Distance from the true place, median / 90 percent, in voxels of 8.64 or 9.36 µm. The first two columns with errors are measured at the test points described below. *Matrix alone* is what the matrix in the file does without the rest. The last column comes from places all over the scroll that were left out of the fit in turn, 426 to 6,064 a scroll. It counts most for PHerc0211 and PHerc0343, where the test points lie on one small segment. In PHerc0139 and PHerc0358 half of these places are the hard ones described below.

## How I measured

300 random points on the published segments of each of 7 scrolls, 150 random points on papyrus in each of the other 12. At every point a block of 64 voxels is cut from the old volume and searched in the new one by correlation, to about 0.01 voxels. The place where it is found is taken as the true one. Distance from it in voxels, median / 90 percent:

| | matrix and bend alone | first files, December 24 | HARMOS |
|---|---|---|---|
| all 3,606 points | 0.39 / 0.87 | 0.23 / 0.53 | 0.11 / 0.38 |
| the same, only across the sheet | | 0.10 / 0.30 | 0.05 / 0.20 |
| the same points, found by phase correlation | | 0.22 / 0.59 | 0.07 / 0.25 |
| 4,660 hard places, measured after the fit | | 0.38 / 0.91 | 0.26 / 0.67 |
| the hard places by phase correlation | | 0.29 / 0.77 | 0.14 / 0.34 |

The hard places are 4,660 places of PHerc0139 and PHerc0358 where the fit had missed most. They are part of the files now.

A second test does without any search. 1,560 random blocks of 40 voxels in six scrolls, every voxel sent to the new volume, and the plain correlation of the two pictures there, median: 0.9699 with these files, 0.9641 with the first ones, 0.9591 when I move the result by 0.3 voxels on purpose, so the test does see such a step. The script is [program/correlation.py](program/correlation.py).

**Place by place.** 30 random places on the published segments (the seed was written down first), each one a raw cut of both volumes with the line before and after. Three of them lie where both volumes are masked out and one on the wall of the sample holder. In the other 26 the moved line lies on the same strand as in the old volume, beside the same grains and gaps. In 7 of these 26 the line that was not moved runs through air or through another sheet. All 30 are in [test/eye](test/eye), so you can judge for yourself.

What these tests cannot see:

- They follow the scan and not the sheet. A segment that was not on its sheet in the old volume is as far off it in the new one.
- "Where is this piece now" has more than one answer, because fibres of different directions are displaced by different amounts. Two ways of measuring differ by 0.05 to 0.34 voxels, depending on the scroll. The files aim at the middle.
- In PHerc0211 and PHerc0343 the points lie on one small segment, so the last column of the first table counts there.

The points with their true places are in [test/points.csv](test/points.csv). The numbers come out of them in a minute, for every scroll and for files of your own too:

    python program/score.py

`python check.py PHerc1447` measures fresh random places straight from the open data bucket. How to repeat the whole test and the fit: [program/README.md](program/README.md).

## Where it is weak

- Only these 19 pairs of volumes. The new scans at 8.14 µm of the same day are other scans, not new versions of the old ones.
- One test point in 130 is more than a voxel off, the worst by 1.6. The least exact scrolls in the median are PHerc0268 (0.25), PHerc0358 (0.20), PHerc0175B (0.19), PHerc0343 (0.19).
- With `--sheet` the program takes the direction of the sheet from the segment and goes to where the sheet itself lies. That gives 0.08 / 0.25 at the test points but 0.14 / 0.49 with phase correlation, so I do not know yet whether it is better.
- Programs that read only the matrix and the bend of the files are 0.39 / 0.87 voxels off. The exact place needs `align.py`.

## Other tools for the same volumes

[scroll-relink](https://github.com/milosontheGIT/scroll-relink), [scan-bridge](https://github.com/Tyleresch/scan-bridge) and [carryover](https://github.com/vidigoat/carryover) move segments between these volumes too. carryover also converts whole volumes, and it covers PHerc0172 and PHerc0306B, which are not in here. It was also what showed me that my first files were not good enough, many thanks for that. `program/score.py` takes any set of files, so you can look at each of them at the same points.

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

    python pair.py segments/PHerc0814/20260226000000 pair.npz --row 500 --col 100 --size 512 --layers 32

## The files

Every `transform.json` is in the format of [volume-registration](https://github.com/ScrollPrize/villa/tree/main/foundation/volume-registration) (old = matrix @ new, order x y z), and the reader of that package takes all 19. Tools that know the format get the matrix, and for 6 scrolls a smooth bend. `align.py` also uses the record `fit.fine` in the same file. The module `vesuvius.data.affine` only accepts files marked as version 1.0.0, so change that field if you load them there. `summary.csv` holds the numbers of every scroll.

**What stays.** The files of version 2.0 are not replaced, and `align.py` goes on reading them. Better files would come as a new version beside them.

MIT licence for the code and the transforms. The scans belong to the [Vesuvius Challenge](https://scrollprize.org) and its partners.
