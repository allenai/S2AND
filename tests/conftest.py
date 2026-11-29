"""Common runtime isolation for the Python orchestration test suite."""

import os

# Set these before a library starts its thread pool. Each xdist worker otherwise
# starts one OpenMP thread for each core, and the workers compete for the cores.
os.environ.setdefault("OMP_NUM_THREADS", "2")
# A known count stops the joblib physical-core probe, which costs about 2 s in each worker.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))
# Email obfuscation needs a release HMAC key; tests use a fixed, test-only one.
os.environ.setdefault("S2AND_EMAIL_HMAC_KEY", "test-only-email-hmac-key-0123456789abcdef")

import random  # noqa: E402
from collections.abc import Iterator  # noqa: E402

import numpy as np  # noqa: E402
import pytest

from tests.rust_build_freshness import duplicate_package_metadata_message, stale_rust_extension_message


def pytest_configure(config: pytest.Config) -> None:
    """Register the marker here: a pyproject.toml edit would make uv rebuild the extension."""
    config.addinivalue_line(
        "markers",
        'tooling: tests of scripts/ release, data-prep, training, and dev tooling; skip with -m "not tooling"',
    )


def pytest_sessionstart(session: pytest.Session) -> None:
    """Stop before collection when package metadata or the native extension is stale."""
    message = duplicate_package_metadata_message() or stale_rust_extension_message()
    if message is not None:
        pytest.exit(message, returncode=pytest.ExitCode.USAGE_ERROR)


@pytest.fixture(autouse=True)
def restore_global_rng_state() -> Iterator[None]:
    """Restore global Python/NumPy RNG state after each test.

    Local RNG instances are preferred; legacy tests still seed global RNGs.
    """
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    yield
    random.setstate(python_state)
    np.random.set_state(numpy_state)
