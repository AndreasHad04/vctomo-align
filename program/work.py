"""where things lie: this repository, and a folder for everything that is fetched and measured.
That is program/work, or the folder named in the variable HARMOS_WORK. The whole test and the whole fit need about 40 GB there."""
import importlib.util
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
WORK = Path(os.environ.get('HARMOS_WORK', HERE / 'work'))


def module(file):
    """an align.py from its file: the one of this repository, or the one of December 24, 2026 that getsets.py fetches"""
    spec = importlib.util.spec_from_file_location('align_in_' + Path(file).parent.name.replace('-', '_'), file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def now():
    return module(REPO / 'align.py')


def file_of(folder, scroll):
    return next((Path(folder) / scroll).glob('*/transform.json'))
