#!/usr/bin/env python
"""Validate a local Arrow release root without network access.

The library code lives in `scripts.common.release_root_checks`.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from s2and._atomic_io import replace_json  # noqa: E402
from scripts.common.release_root_checks import validate_release_root  # noqa: E402


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate a merged inference and dataset release without network access."
    )
    parser.add_argument("--release-root", type=Path, default=Path("s2and/data"))
    parser.add_argument("--write-json", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        metrics = validate_release_root(args.release_root)
    except (KeyError, OSError, TypeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1

    if args.write_json is not None:
        replace_json(args.write_json, metrics)
    print(json.dumps(metrics, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
