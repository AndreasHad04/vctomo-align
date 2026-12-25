# Repeat the test and the fit

## In a minute, without scan data

    pip install numpy
    python program/getsets.py       # the files of the three other repositories and ours of December 24, at the commits that were tested
    python program/score.py         # the tables of the README and one for every scroll, from test/points.csv
    python program/theirs.py        # all sets on the matched points that each author published with his files

To score files of your own, add a function from old to new places to what `load()` in `sets.py` returns.

`correlation.py` is the second test of the README. Its settings are the first lines of the file. It reads the open data bucket, or a folder with local copies of the volumes, which is much faster.

## From the scans

`run.sh` holds all steps in order. Python 3.12 with the packages of `requirements.txt`, Linux or macOS. Everything goes into `program/work`, or into the folder named in the variable `HARMOS_WORK`. `WORKERS` sets the number of processes. Only the pieces of the volumes that are needed get fetched.

| part | download | what it does |
|---|---|---|
| test | 14 GB | `places.py` and `place12.py` draw the points (seed 1225), `measure.py test` finds each one from the place where every set puts it and from ours moved by one voxel, `phase.py` and `patch.py` measure the same points in two other ways, `table.py` prints the tables and the controls |
| fit | 22 GB | `fitplaces.py` draws up to 4,000 places a scroll, none closer than 128 voxels to a test point. `measure.py fit` and `phasefit.py fit` measure them in two ways, `moments.py` and `facing.py` find how a sheet shows in the pictures of the scan, `fit.py` fits and writes the files |
| second round | 2 GB | `more.py` draws further places where the fit misses most (PHerc0139 and PHerc0358 in the published files), `fresh.py` tests the first files on them, then `fit.py` runs again |

The published files were fitted on the places that had been fetched by then, 426 to 6,064 a scroll, so a full run gives very similar files and not the same bytes.

A point counts when it is found from all four sets with a correlation over 0.5, the four results agree within 0.1 voxels, and nothing 4 voxels or more away comes close. A point is dropped for all sets or for none.

## The model

`viewfit.py` holds it: a view of the scan (an angle) puts what it sees off by a part across the beam and a part along z. Both are tables over the place on the camera and the height in the turn. The shift of a place is the mean over the views that see it, so everything is linear and one penalised least squares fit finds the tables. `rest.py` is the smooth field for what is left, `fitdata.py` a small table for the jump between two turns, `model.py` what the scan logs say about each scroll.
