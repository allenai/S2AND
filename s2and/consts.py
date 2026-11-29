import json
import logging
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
DEFAULT_CHUNK_SIZE = 100
LARGE_DISTANCE = 1e4
# The pair model sees at most this many years between two papers (Rust features.rs year_diff too).
YEAR_DIFF_CAP = 50
# The corpus uses these years when the publication date is unknown.
PLACEHOLDER_YEARS = frozenset({1601, 1800})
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


def normalize_paper_year(year: int | None) -> int | None:
    """Return a known publication year or None for missing dates and corpus stamps."""
    return year if year is not None and year > 0 and year not in PLACEHOLDER_YEARS else None
