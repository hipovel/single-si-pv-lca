"""Shared, side-effect-safe paths for the AIMS v3 reproduction package.

Every executable accepts ``--run-dir``.  The value is detected early so that
modules imported by another script all read and write the same isolated run.
Reference results and submission assets are never used as output locations.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
INPUTS = PACKAGE_ROOT / "inputs"
NASA_CACHE = INPUTS / "nasa_power"
MATERIAL_WORKBOOK = INPUTS / "single_si_pv_material_emission_factors.xlsx"
CONFIG = PACKAGE_ROOT / "config"
RANDOM_STREAM_REGISTRY = CONFIG / "random_stream_registry.json"
REFERENCE_RESULTS = PACKAGE_ROOT / "reference_results"
REFERENCE_DATA = REFERENCE_RESULTS / "data"
REFERENCE_FIGURES = REFERENCE_RESULTS / "figures"


def _argument_value(name: str) -> str | None:
    """Read an option from argv without consuming it from the real parser."""
    for index, value in enumerate(sys.argv[1:], start=1):
        if value == name and index + 1 < len(sys.argv):
            return sys.argv[index + 1]
        prefix = name + "="
        if value.startswith(prefix):
            return value[len(prefix):]
    return None


def resolve_run_dir(value: str | Path | None = None) -> Path:
    raw = value if value is not None else _argument_value("--run-dir")
    path = Path(raw) if raw else Path("runs/default")
    if not path.is_absolute():
        path = PACKAGE_ROOT / path
    return path.expanduser().resolve()


RUN_DIR = resolve_run_dir()
PROCESSED = RUN_DIR / "data_processed"
RUN_FIGURES = RUN_DIR / "figures"
RUN_DOCS = RUN_DIR / "docs"
RUN_LOGS = RUN_DIR / "logs"


def prepare_run_dirs() -> None:
    for path in (RUN_DIR, PROCESSED, RUN_FIGURES, RUN_DOCS, RUN_LOGS):
        path.mkdir(parents=True, exist_ok=True)

    cache_root = RUN_DIR / ".cache"
    matplotlib_cache = cache_root / "matplotlib"
    matplotlib_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_cache))
    os.environ.setdefault("XDG_CACHE_HOME", str(cache_root))


def add_run_dir_argument(parser) -> None:
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=RUN_DIR,
        help="isolated output directory (default: reproducibility/runs/default)",
    )


if Path(sys.argv[0]).stem != "validate_aims_submission":
    prepare_run_dirs()
