"""Shared pytest fixtures."""
import os
import sys
from pathlib import Path

# Make the repo root importable so `import rodbn_transformer` works.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Disable HF telemetry and set a deterministic cache location for tests.
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import pytest


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def csv_path(repo_root) -> Path:
    return repo_root / "mapped_dataset.csv"


def pytest_configure(config):
    config.addinivalue_line("markers", "network: requires network access (HF Hub)")
    config.addinivalue_line("markers", "slow: end-to-end run with real BERT (>1 min)")


def pytest_addoption(parser):
    parser.addoption("--run-slow", action="store_true", default=False,
                     help="Run slow end-to-end tests")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-slow"):
        return
    skip_slow = pytest.mark.skip(reason="needs --run-slow to run")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip_slow)
