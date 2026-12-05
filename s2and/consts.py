import functools
import json
import logging
import operator
import os
import threading
from collections.abc import Iterator, MutableMapping
from typing import Any

import numpy as np

logger = logging.getLogger("s2and")

try:
    PROJECT_ROOT_PATH = os.path.abspath(os.path.join(__file__, os.pardir, os.pardir))
except NameError:
    PROJECT_ROOT_PATH = os.path.abspath(os.path.join(os.getcwd()))

# Package-level data directory (s2and/data/) ships with pip install
_PACKAGE_DIR = os.path.abspath(os.path.dirname(__file__))
_PACKAGE_DATA_DIR = os.path.join(_PACKAGE_DIR, "data")

CONFIG_LOCATION_ENV = "S2AND_PATH_CONFIG"
CONFIG_LOCATION = os.path.join(_PACKAGE_DATA_DIR, "path_config.json")
_MAIN_DATA_DIR_PLACEHOLDER = "absolute path of wherever you downloaded the data to"
_CONFIG: dict[str, Any] | None = None
_CONFIG_LOCK = threading.Lock()


def _resolved_config_location() -> str:
    env_override = os.environ.get(CONFIG_LOCATION_ENV)
    if env_override:
        return env_override
    return CONFIG_LOCATION


def _load_config() -> dict[str, Any]:
    config_location = _resolved_config_location()
    try:
        with open(config_location, encoding="utf-8") as json_file:
            raw_config = json.load(json_file)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Could not find S2AND path config at {config_location!r}. "
            f"Set {CONFIG_LOCATION_ENV} or ensure s2and/data/path_config.json exists in the package."
        ) from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in S2AND path config {config_location!r}: {exc.msg}") from exc

    if not isinstance(raw_config, dict):
        raise ValueError(f"Invalid S2AND path config at {config_location!r}: expected a JSON object.")

    config = dict(raw_config)
    main_data_dir = config.get("main_data_dir")
    if main_data_dir is None:
        raise ValueError(f"Invalid S2AND path config at {config_location!r}: missing 'main_data_dir'.")

    if main_data_dir == _MAIN_DATA_DIR_PLACEHOLDER:
        logger.warning(
            "You haven't set `main_data_dir` in s2and/data/path_config.json! "
            "Using s2and/data/ as default data directory."
        )
        main_data_dir = _PACKAGE_DATA_DIR

    resolved_main_data_dir = os.path.abspath(str(main_data_dir))
    if not os.path.exists(resolved_main_data_dir):
        raise FileNotFoundError(
            f"The `main_data_dir` specified in path_config.json doesn't exist: {resolved_main_data_dir!r}."
        )
    config["main_data_dir"] = resolved_main_data_dir
    return config


def _get_config() -> dict[str, Any]:
    global _CONFIG
    if _CONFIG is None:
        with _CONFIG_LOCK:
            if _CONFIG is None:
                _CONFIG = _load_config()
    return _CONFIG


class _LazyConfig(MutableMapping[str, Any]):
    def _state(self) -> dict[str, Any]:
        return _get_config()

    def __getitem__(self, key: str) -> Any:
        return self._state()[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self._state()[key] = value

    def __delitem__(self, key: str) -> None:
        del self._state()[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._state())

    def __len__(self) -> int:
        return len(self._state())


class _LazyDataPath(os.PathLike[str]):
    def __init__(self, filename: str):
        self._filename = filename

    def _resolve(self) -> str:
        main_data_dir = str(CONFIG["main_data_dir"])
        return os.path.join(main_data_dir, self._filename)

    def __fspath__(self) -> str:
        return self._resolve()

    def __str__(self) -> str:
        return self._resolve()

    def __repr__(self) -> str:
        return f"_LazyDataPath(filename={self._filename!r})"


# Lazily-loaded path config to avoid import-time file I/O.
CONFIG: MutableMapping[str, Any] = _LazyConfig()

# Lazily-resolved artifact paths
NAME_COUNTS_INDEX_PATH = _LazyDataPath("name_counts_index")

# Independently consumed Arrow and name-count data format.
PUBLIC_DATA_FORMAT_VERSION = 1

NUMPY_NAN = np.nan
LARGE_DISTANCE = 1e4
# The pair model sees at most this many years between two papers (Rust features.rs year_diff too).
YEAR_DIFF_CAP = 50
LARGE_INTEGER = 10 * LARGE_DISTANCE
CLUSTER_SEEDS_LOOKUP = {"require": 0, "disallow": LARGE_DISTANCE}
# Average linkage dilutes a hard pair below EPS once two clusters exceed about
# this value / (EPS + close-pair bonus) pairs. That needs a block of about two
# million signatures, or about 700 thousand with a bonus of 8. No condensed
# matrix can hold either.
HARD_LINKAGE_DISTANCE = 1e12

# Native scoring has fast plans only for trees with at most this many leaves
# (`MAX_LOCKSTEP_LEAVES` in s2and_rust/src/lightgbm_booster/fast.rs). Larger trees
# fall back to slow traversal, so no trained LightGBM model may use them.
MAX_FAST_PLAN_LEAVES = 256
# QuickScorer (`MAX_QUICKSCORER_LEAVES` in s2and_rust/src/lightgbm_booster/fast.rs)
# handles trees up to this many leaves at ~2x lower per-tree cost than lockstep.
MAX_QUICKSCORER_LEAVES = 32


_I64_MAX = 2**63 - 1


def normalize_paper_year(year: int | None) -> int | None:
    """Return ``year`` when it is a known publication year, else None.

    Missing dates, years at or below zero and the corpus placeholder stamps (``PLACEHOLDER_YEARS``)
    are unknown. The rule is the extension's (``features::normalize_paper_year``), the one pair
    features use. The input object is returned unchanged, so a float or NumPy year stays one.
    """
    if year is None:
        return None
    try:
        integral = operator.index(year)
    except TypeError:
        if not (isinstance(year, float) and year.is_integer()):
            # A non-integral real can never be a placeholder stamp; strings raise as before.
            return year if year > 0 else None
        integral = int(year)
    return year if _is_known_year(integral) else None


@functools.lru_cache(maxsize=65536)
def _is_known_year(integral: int) -> bool:
    # The extension decides; papers carry few distinct years, so per-signature callers pay a
    # dictionary lookup instead of a call into the extension. 64-bit years: larger magnitudes
    # decide like the nearest one.
    return _native_years().normalize_paper_year(min(max(integral, -_I64_MAX), _I64_MAX)) is not None


@functools.cache
def _native_years():  # noqa: ANN202 - the extension module has no stubs
    # Cached: per-year callers (year-gap split, splits) must not re-check the extension each call.
    from s2and.runtime import load_s2and_rust_extension

    return load_s2and_rust_extension()


@functools.cache
def _placeholder_years() -> frozenset[int]:
    return frozenset(_native_years().PLACEHOLDER_YEARS)


def __getattr__(name: str):  # noqa: ANN202
    # The corpus placeholder years live in the extension; reading them loads it, so importing
    # this module alone does not.
    if name == "PLACEHOLDER_YEARS":
        return _placeholder_years()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
