#!/usr/bin/env python3
"""Validate a regenerated run against the audited v3 reference results."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import fitz
import numpy as np
import pandas as pd

from runtime_paths import (
    PROCESSED,
    REFERENCE_DATA,
    REFERENCE_FIGURES,
    REFERENCE_RESULTS,
    RUN_DIR,
    RUN_FIGURES,
    add_run_dir_argument,
)


EXPECTED_ROWS = {
    "pv_cf_scenario_results.csv": 31,
    "advanced_deterministic_technology_factor_results.csv": 9,
    "monte_carlo_uncertainty_summary_canonical.csv": 9,
    "province_pv_yield_nasa_power_summary.csv": 31,
    "production_use_lifecycle_carbon_intensity_matrix.csv": 930,
    "efficiency_green_power_scenarios.csv": 620,
    "tornado_perc_ecoinvent.csv": 16,
    "tornado_spearman_perc_ecoinvent.csv": 30,
}

MANUSCRIPT_FIGURES = [
    "publication_integrated_dashboard.pdf",
    "publication_production_use_bubble.pdf",
    "efficiency_green_power_scenario_heatmap.pdf",
    "advanced_tornado_sensitivity.pdf",
    "advanced_hotspot_stacked_share.pdf",
    "publication_decarbonization_waterfall.pdf",
]


class Checks:
    def __init__(self) -> None:
        self.rows: list[tuple[str, bool, str]] = []

    def add(self, name: str, passed: bool, detail: object) -> None:
        self.rows.append((name, bool(passed), str(detail)))

    def finish(self) -> int:
        failed = []
        for name, passed, detail in self.rows:
            print(f"{'PASS' if passed else 'FAIL'}\t{name}\t{detail}")
            if not passed:
                failed.append(name)
        print(f"\n{len(self.rows) - len(failed)}/{len(self.rows)} reproduction checks passed")
        return 1 if failed else 0


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rendered_page_hash(path: Path) -> str:
    """Hash rendered pixels, ignoring harmless PDF metadata/library changes."""
    document = fitz.open(path)
    if len(document) != 1:
        return ""
    pixmap = document[0].get_pixmap(matrix=fitz.Matrix(1.5, 1.5), alpha=False)
    payload = (
        f"{pixmap.width}x{pixmap.height}x{pixmap.n}:".encode("ascii")
        + pixmap.samples
    )
    return hashlib.sha256(payload).hexdigest()


def compare_csv(reference: Path, regenerated: Path) -> tuple[bool, str]:
    if not regenerated.is_file():
        return False, "missing regenerated file"
    expected = pd.read_csv(reference, encoding="utf-8-sig")
    actual = pd.read_csv(regenerated, encoding="utf-8-sig")
    if list(expected.columns) != list(actual.columns):
        return False, "column mismatch"
    if len(expected) != len(actual):
        return False, f"row mismatch {len(actual)} != {len(expected)}"

    maximum = 0.0
    for column in expected.columns:
        if pd.api.types.is_numeric_dtype(expected[column]):
            left = pd.to_numeric(expected[column], errors="coerce").to_numpy(float)
            right = pd.to_numeric(actual[column], errors="coerce").to_numpy(float)
            if not np.array_equal(np.isnan(left), np.isnan(right)):
                return False, f"NaN pattern mismatch in {column}"
            if left.size:
                delta = np.abs(left - right)
                column_max = float(np.nanmax(delta)) if not np.all(np.isnan(delta)) else 0.0
                maximum = max(maximum, column_max)
        else:
            left = expected[column].fillna("").astype(str).tolist()
            right = actual[column].fillna("").astype(str).tolist()
            if left != right:
                return False, f"text mismatch in {column}"
    return maximum <= 1e-9, f"max numeric difference={maximum:.3e}"


def validate_reference_manifest(checks: Checks) -> None:
    manifest = REFERENCE_RESULTS / "SHA256SUMS.txt"
    if not manifest.is_file():
        checks.add("reference_manifest", False, "missing SHA256SUMS.txt")
        return
    failures: list[str] = []
    count = 0
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, relative = line.split("  ", 1)
        target = REFERENCE_RESULTS / relative
        count += 1
        if not target.is_file() or sha256(target) != digest:
            failures.append(relative)
    checks.add("reference_manifest", not failures, f"{count} files; failures={failures}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_run_dir_argument(parser)
    parser.parse_args()

    checks = Checks()
    validate_reference_manifest(checks)

    for filename, row_count in EXPECTED_ROWS.items():
        path = PROCESSED / filename
        if not path.is_file():
            checks.add(f"rows_{filename}", False, "missing")
            continue
        rows = len(pd.read_csv(path, encoding="utf-8-sig"))
        checks.add(f"rows_{filename}", rows == row_count, rows)
        same, detail = compare_csv(REFERENCE_DATA / filename, path)
        checks.add(f"reference_{filename}", same, detail)

    material_path = PROCESSED / "pv_cf_material_intensity.csv"
    materials = pd.read_csv(material_path, encoding="utf-8-sig") if material_path.is_file() else pd.DataFrame()
    checks.add("material_count", len(materials) == 13, len(materials))

    mc_dir = PROCESSED / "monte_carlo_samples_v4"
    input_files = sorted(mc_dir.glob("mc_inputs_*.csv"))
    sample_files = sorted(mc_dir.glob("mc_samples_*.csv"))
    input_counts = [len(pd.read_csv(path, encoding="utf-8-sig")) for path in input_files]
    sample_counts = [len(pd.read_csv(path, encoding="utf-8-sig")) for path in sample_files]
    checks.add("mc_input_groups", len(input_files) == 9 and input_counts == [20_000] * 9, input_counts)
    checks.add("mc_sample_groups", len(sample_files) == 9 and sample_counts == [2_500] * 9, sample_counts)

    scenario_path = PROCESSED / "pv_cf_scenario_results.csv"
    national_value = None
    if scenario_path.is_file():
        scenarios = pd.read_csv(scenario_path, encoding="utf-8-sig")
        selected = scenarios.loc[scenarios["region"].eq("全国"), "total_kgCO2e_per_kWp"]
        if not selected.empty:
            national_value = float(selected.iloc[0])
    checks.add("national_reference_result", national_value is not None and abs(national_value - 494.3792190752513) <= 1e-9, national_value)

    manuscript_dir = RUN_FIGURES / "manuscript"
    missing_figures = [
        name for name in MANUSCRIPT_FIGURES
        if not (manuscript_dir / name).is_file() or (manuscript_dir / name).stat().st_size == 0
    ]
    checks.add("manuscript_figures_6", not missing_figures, missing_figures)

    # Compare rendered pixels instead of PDF container bytes. ReportLab version
    # metadata may change while the visible vector figure stays identical. The
    # Matplotlib tornado is validated through its source CSVs because fonts can
    # vary across operating systems.
    invariant_names = [name for name in MANUSCRIPT_FIGURES if name != "advanced_tornado_sensitivity.pdf"]
    hash_mismatches = [
        name for name in invariant_names
        if (manuscript_dir / name).is_file()
        and rendered_page_hash(manuscript_dir / name) != rendered_page_hash(REFERENCE_FIGURES / name)
    ]
    checks.add("verified_figure_rendering", not hash_mismatches, hash_mismatches)

    print(f"run_dir={RUN_DIR}")
    return checks.finish()


if __name__ == "__main__":
    raise SystemExit(main())
