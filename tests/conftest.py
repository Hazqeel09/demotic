"""Shared session-scoped pytest fixtures for Demotic experimental crystal structures.

Avoids redundantly reloading and re-parsing PDB/mmCIF fixtures across test modules,
keeping full-suite execution fast and peak RSS low on single-node workstations.
"""

from __future__ import annotations

import gc
from collections.abc import Generator
from pathlib import Path

import pytest

FIXTURES_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def fixtures_dir() -> Path:
    return FIXTURES_DIR


@pytest.fixture(scope="session")
def ptc_pose() -> Generator[object, None, None]:
    import demotic as dm

    pose = dm.Pose.from_file(FIXTURES_DIR / "2PTC.pdb", device="cpu")
    yield pose
    del pose
    gc.collect()


@pytest.fixture(scope="session")
def ubq_pose() -> Generator[object, None, None]:
    import demotic as dm

    pose = dm.Pose.from_file(FIXTURES_DIR / "1UBQ.pdb", device="cpu")
    yield pose
    del pose
    gc.collect()


@pytest.fixture(scope="session")
def brs_pose() -> Generator[object, None, None]:
    import demotic as dm

    pose = dm.Pose.from_file(FIXTURES_DIR / "1BRS.pdb", device="cpu")
    yield pose
    del pose
    gc.collect()


@pytest.fixture(scope="session")
def stp_pose() -> Generator[object, None, None]:
    import demotic as dm

    pose = dm.Pose.from_file(FIXTURES_DIR / "1STP.cif", device="cpu")
    yield pose
    del pose
    gc.collect()
