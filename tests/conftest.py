import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

REFERENCE = "py:examples/reference_fsw/fsw.py:ReferenceFSW"
FIXTURES = os.path.join(ROOT, "tests", "fixtures_fsw.py")


def minimal(duration=5.0, **sections):
    sc = {"scenario": {"name": "t", "duration": duration, "seed": 1}}
    sc.update(sections)
    return sc
