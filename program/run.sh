#!/bin/bash
# run.sh: the whole test and the whole fit from the open data. Steps that are done get skipped or give the same result again, so it can be started anew
set -e
cd "$(dirname "$0")"
export HARMOS_WORK="${HARMOS_WORK:-$PWD/work}" WORKERS="${WORKERS:-4}" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
W="$HARMOS_WORK"
fetch() { python fetchpack.py "$W/places/$1.json" "$W/pack"; }

# the test
python getsets.py all
python fetchmesh.py
python places.py small
fetch jobs0
python places.py
fetch jobs1
python place12.py
fetch jobs3
python measure.py test
python phase.py
python patch.py
for way in block piece phase; do TRUTH=$way python table.py; done

# the fit
python fitplaces.py
fetch jobs2
python measure.py fit
python moments.py fit
python facing.py
python phasefit.py fit
python fit.py "$W/files1"

# the second round, for the two scrolls that were least regular
python more.py "$W/files1" 500:PHerc0139=3000:PHerc0358=2000 add1 PHerc0139 PHerc0358
fetch jobs_add1
START="$W/files1" python measure.py add1 PHerc0139 PHerc0358
python phasefit.py add1 PHerc0139 PHerc0358
python fresh.py "$W/files1:PHerc0139" "$W/files1:PHerc0358"
python fit.py "$W/files2"
TRUTH=block python table.py again="$W/files2"
