"""Common setup of the scripts in experiments/: makes the package bhfp importable whatever the current directory, and
gives the directory results/, where the scripts read and write their data files."""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
