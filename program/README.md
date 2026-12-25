# Repeat the test and the fit

There are two versions of the files: December 24, 2026 (a matrix, a smooth bend for some scrolls, one formula for the ten scans at 8.64 um) and December 25, 2026 (HARMOS, a table of how far the pictures of the scan are off). Both are ours. The programs here measure how far a version is from where the papyrus lies in the new volume.

## In a minute, without scan data

    pip install numpy
    python program/score.py         # distance of both versions from the measured places, all points and every scroll

The first run fetches the files of December 24 from the history of this repository, 39 small files.

Put yours beside it: `python program/score.py mine=FOLDER`. The folder holds one file for each scroll in the format of volume-registration, as `SCROLL/PAIR/transform.json` or `SCROLL_PAIR.json`.

The measured places are in `test/`. `points.csv` has 3,896 points, 300 on the published segments of each of 7 scrolls and 150 on papyrus of each of the other 12 (148 for two of them). `new_places.csv` has 4,660 places of PHerc0139 and PHerc0358 that were measured after the fit of December 25, where that fit missed most. They were used in the fit afterwards, so `score.py` judges HARMOS there by the two files from before (`test/before`).

`correlation.py` is a check without any search: random blocks of 40 voxels, every voxel sent to the new volume, and the plain correlation of the two pictures. Its settings are the first lines of the file. It reads the open data bucket, or a folder with local copies of the volumes, which is much faster.

## From the scans

`run.sh` holds all steps in order. Python 3.12 with the packages of `requirements.txt`, Linux or macOS. Everything goes into `program/work`, or into the folder named in the variable `HARMOS_WORK`. `WORKERS` sets the number of processes. Only the pieces of the volumes that are needed get fetched.

| part | download | what it does |
|---|---|---|
| test | 14 GB | `places.py` and `place12.py` draw the points (seed 1225). `measure.py test` searches each one from five starting places and `phase.py` and `patch.py` measure it in two other ways. `table.py` prints the distances and the controls |
| fit | 22 GB | `fitplaces.py` draws up to 4,000 places a scroll, none closer than 128 voxels to a test point. `measure.py fit` and `phasefit.py fit` measure them in two ways, `moments.py` and `facing.py` find how a sheet shows in the pictures of the scan, `fit.py` fits and writes the files |
| second round | 2 GB | `more.py` draws further places where the fit misses most (PHerc0139 and PHerc0358 in the published files), `fresh.py` measures the first files on them, then `fit.py` runs again |

The five starting places are where four published sets of transforms put the point (ours of December 24, scroll-relink, scan-bridge and carryover, fetched by `getsets.py all`) and a place moved by exactly one voxel, which is the control: the search has to find that voxel. A point counts when the first four searches end at the same place within 0.1 voxels with a correlation over 0.5, and nothing 4 voxels or more away comes close. Otherwise it is dropped, whatever the files say about it.

The published files were fitted on the places that had been fetched by then, 426 to 6,064 a scroll, so a full run gives very similar files and not the same bytes.

## The three ways of measuring

In the old volumes fibres of different directions are displaced by different amounts, so "where is this piece now" has more than one answer. `block` is the normalised correlation of a block of 64 voxels, where strong sheets decide. `phase` is phase correlation of the same block, where every direction and every fineness counts the same. `piece` is the sheet itself, 41 x 41 voxels along the segment and 19 across. By scroll the first two are 0.05 to 0.34 voxels apart in the median. The files aim at the middle of both, `--sheet` aims at `block`.

## The model

`viewfit.py` holds it: a view of the scan (an angle) puts what it sees off by a part across the beam and a part along z. Both are tables over the place on the camera and the height in the turn. The shift of a place is the mean over the views that see it, so everything is linear and one penalised least squares fit finds the tables. `rest.py` is the smooth field for what is left, `fitdata.py` a small table for the jump between two turns, `model.py` what the scan logs say about each scroll.
