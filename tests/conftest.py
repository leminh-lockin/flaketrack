from pathlib import Path

import pytest

from flaketrack.eval.synthetic import generate


@pytest.fixture(scope="session")
def synth30(tmp_path_factory) -> Path:
    """30-frame synthetic clip shared by the init and end-to-end tests."""
    out = tmp_path_factory.mktemp("synth30")
    generate(out, seed=0, n_frames=30)
    return out


@pytest.fixture(scope="session")
def synth300(tmp_path_factory) -> Path:
    """The full default synthetic clip (contact at frame 180)."""
    out = tmp_path_factory.mktemp("synth300")
    generate(out, seed=0, n_frames=300)
    return out
