import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nsa_delivery import setup


def pytest_sessionstart(session):
    setup()
