import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fp8_delivery import require_reservation, setup


require_reservation()
setup()
