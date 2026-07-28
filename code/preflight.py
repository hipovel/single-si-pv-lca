#!/usr/bin/env python3
"""Check the environment and immutable inputs before a reproduction run."""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path
import shutil
import sys

from runtime_paths import (
    MATERIAL_WORKBOOK,
    NASA_CACHE,
    RANDOM_STREAM_REGISTRY,
    RUN_DIR,
    add_run_dir_argument,
)
from factor_data import load_material_factors


REQUIRED_MODULES = {
    "numpy": "NumPy",
    "pandas": "pandas",
    "openpyxl": "openpyxl",
    "pypdf": "pypdf",
    "fitz": "PyMuPDF",
    "reportlab": "ReportLab",
    "requests": "requests",
    "seaborn": "seaborn",
    "matplotlib": "Matplotlib",
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_run_dir_argument(parser)
    parser.parse_args()

    checks: list[tuple[str, bool, str]] = []
    checks.append(("python_3_11_to_3_12", (3, 11) <= sys.version_info[:2] <= (3, 12), sys.version.split()[0]))

    versions: list[str] = []
    missing: list[str] = []
    for module_name, label in REQUIRED_MODULES.items():
        try:
            module = importlib.import_module(module_name)
            versions.append(f"{label}={getattr(module, '__version__', 'unknown')}")
        except Exception as exc:
            missing.append(f"{label}: {exc}")
    checks.append(("python_dependencies", not missing, "; ".join(missing or versions)))

    try:
        material_count = len(load_material_factors())
        material_detail = f"{material_count} validated rows; {MATERIAL_WORKBOOK}"
        material_ok = material_count == 13
    except Exception as exc:
        material_ok = False
        material_detail = str(exc)
    checks.append(("material_factor_workbook_13", material_ok, material_detail))
    checks.append(("random_stream_registry", RANDOM_STREAM_REGISTRY.is_file(), str(RANDOM_STREAM_REGISTRY)))

    nasa_files = sorted(NASA_CACHE.glob("nasa_power_monthly_[0-9][0-9]_2014_2023.json"))
    expected_names = {f"nasa_power_monthly_{index:02d}_2014_2023.json" for index in range(1, 32)}
    actual_names = {path.name for path in nasa_files}
    checks.append(
        ("nasa_power_cache_31", actual_names == expected_names, f"{len(nasa_files)} files"),
    )

    free_bytes = shutil.disk_usage(RUN_DIR.parent).free
    checks.append(("free_disk_space", free_bytes >= 500 * 1024 * 1024, f"{free_bytes / 1024**3:.2f} GiB"))

    failed = []
    for name, passed, detail in checks:
        print(f"{'PASS' if passed else 'FAIL'}\t{name}\t{detail}")
        if not passed:
            failed.append(name)
    print(f"\n{len(checks) - len(failed)}/{len(checks)} preflight checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
