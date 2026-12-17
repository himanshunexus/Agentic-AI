import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
for p in [ROOT, *sorted(ROOT.glob("0*_*"))]:
    sys.path.insert(0, str(p))
