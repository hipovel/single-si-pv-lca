"""Validated material emission-factor input for ``change_factor_v3_factor_reaudited``.

The workbook is the authoritative source for the thirteen material factors used
by this revision. EVA and PVF were re-audited against exact ecoinvent foil/film
production processes; all other factor values retain the v2 basis. This module
contains no model calculations and only validates and normalises the input.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import pandas as pd

from project_utils import markdown_table


BASE = Path(__file__).resolve().parents[1]
DEFAULT_WORKBOOK = BASE / "data_input" / "单晶硅光伏材料排放因子1.xlsx"
SOURCE_SHEET = "材料排放因子"

# The order follows the material-input table supplied by the teacher.  Exact
# set equality is checked below; silently accepting an extra row would risk
# double counting in the model.
EXPECTED_MATERIAL_IDS = (
    "silicon_pv_mix",
    "aluminium_alloy_frame",
    "solar_glass",
    "eva",
    "pvf",
    "pet",
    "hdpe",
    "silicone",
    "copper",
    "silver",
    "tin",
    "lead",
    "aluminium_primary_paste",
)

SOURCE_COLUMNS = {
    "材料编号（material_id）": "material_id",
    "材料中文名称": "material_name_cn",
    "ecoinvent过程名称": "process_name",
    "数据库/版本": "database_label",
    "系统模型": "system_model",
    "地区": "location",
    "参考产品": "reference_product",
    "LCIA方法": "lcia_method",
    "影响类别": "impact_category",
    "材料排放因子值": "value",
    "单位": "unit",
    "匹配/代理类型": "match_type",
    "可靠性": "reliability",
    "中文备注": "note",
}

FULL_COLUMNS = (
    "material_id",
    "material_name_cn",
    "process_name",
    "database",
    "database_version",
    "database_label",
    "system_model",
    "location",
    "reference_product",
    "lcia_method",
    "impact_category",
    "value",
    "unit",
    "match_type",
    "reliability",
    "note",
    "source_file",
    "source_sheet",
)

MODEL_COLUMNS = (
    "material_id",
    "ef_value",
    "ef_unit",
    "data_quality",
    "note",
)

MODEL_UNIT = "kg CO2-eq/kg material"


class FactorDataError(ValueError):
    """Raised when the authoritative factor workbook fails validation."""


def _text(value: object) -> str:
    """Return trimmed text and collapse spreadsheet line-break whitespace."""
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def _normalise_unit(value: object) -> str:
    """Normalise spelling only for validation; do not convert factor values."""
    unit = _text(value).lower()
    unit = unit.replace("co₂", "co2").replace("−", "-").replace("–", "-")
    unit = unit.replace("equivalent", "eq").replace("co2e", "co2-eq")
    unit = re.sub(r"\s+", "", unit)
    unit = unit.replace("kgmaterial", "kg")
    return unit


def _valid_unit(value: object) -> bool:
    # All accepted spellings mean kg CO2 equivalent per kg material; there is
    # intentionally no mass conversion in this loader.
    return _normalise_unit(value) in {
        "kgco2-eq/kg",
        "kgco2-eq/kgmaterial",
    }


def _read_source_table(workbook: Path) -> pd.DataFrame:
    if not workbook.is_file():
        raise FileNotFoundError(f"Material-factor workbook not found: {workbook}")

    try:
        sheet_names = pd.ExcelFile(workbook).sheet_names
    except Exception as exc:  # pragma: no cover - engine error is environment-specific
        raise FactorDataError(f"Cannot open material-factor workbook: {workbook}") from exc
    if SOURCE_SHEET not in sheet_names:
        raise FactorDataError(
            f"Required sheet {SOURCE_SHEET!r} is missing; found {sheet_names!r}"
        )

    # In the teacher-ready workbook the title/definition occupy rows 1--3 and
    # the actual field names are on row 4.
    raw = pd.read_excel(workbook, sheet_name=SOURCE_SHEET, header=3)
    missing_columns = [name for name in SOURCE_COLUMNS if name not in raw.columns]
    if missing_columns:
        raise FactorDataError(
            "Missing required source column(s): " + ", ".join(missing_columns)
        )
    return raw.loc[:, list(SOURCE_COLUMNS)].rename(columns=SOURCE_COLUMNS)


def _validate(df: pd.DataFrame) -> None:
    issues: list[str] = []

    blank_ids = df.index[df["material_id"].eq("")].tolist()
    if blank_ids:
        issues.append(f"blank material_id at source row(s) {[row + 5 for row in blank_ids]}")

    duplicated = sorted(df.loc[df["material_id"].duplicated(keep=False), "material_id"].unique())
    if duplicated:
        issues.append("duplicate material_id: " + ", ".join(duplicated))

    actual_ids = set(df["material_id"])
    expected_ids = set(EXPECTED_MATERIAL_IDS)
    missing_ids = sorted(expected_ids - actual_ids)
    extra_ids = sorted(actual_ids - expected_ids)
    if missing_ids:
        issues.append("missing material_id: " + ", ".join(missing_ids))
    if extra_ids:
        issues.append("unexpected material_id: " + ", ".join(extra_ids))
    if len(df) != len(EXPECTED_MATERIAL_IDS):
        issues.append(f"expected 13 rows, found {len(df)}")

    numeric_values = pd.to_numeric(df["value"], errors="coerce")
    invalid_values = [
        material_id
        for material_id, value in zip(df["material_id"], numeric_values)
        if pd.isna(value) or not math.isfinite(float(value)) or float(value) <= 0
    ]
    if invalid_values:
        issues.append("non-numeric, non-finite or non-positive factor: " + ", ".join(invalid_values))

    invalid_units = df.loc[~df["unit"].map(_valid_unit), ["material_id", "unit"]]
    if not invalid_units.empty:
        details = ", ".join(
            f"{row.material_id}={row.unit!r}" for row in invalid_units.itertuples(index=False)
        )
        issues.append("unsupported unit (expected kg CO2-eq/kg material): " + details)

    if issues:
        raise FactorDataError("Material-factor validation failed:\n- " + "\n- ".join(issues))


def _split_database_label(label: str) -> tuple[str, str]:
    match = re.fullmatch(r"(.+?)\s+(\d+(?:\.\d+)+)", label.strip())
    if match:
        return match.group(1), match.group(2)
    return label, ""


def load_material_factors(workbook: str | Path | None = None) -> pd.DataFrame:
    """Load the full, validated 13-row factor table.

    The returned table preserves every provenance field from the workbook and
    adds separate ``database``/``database_version`` fields plus the source file
    and sheet.  Values remain in their source unit; validation guarantees that
    unit is kg CO2 equivalent per kg material.
    """
    source = Path(workbook).expanduser().resolve() if workbook else DEFAULT_WORKBOOK
    df = _read_source_table(source)

    text_columns = [column for column in df.columns if column != "value"]
    for column in text_columns:
        df[column] = df[column].map(_text)
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    _validate(df)

    database_parts = df["database_label"].map(_split_database_label)
    df.insert(3, "database", database_parts.map(lambda item: item[0]))
    df.insert(4, "database_version", database_parts.map(lambda item: item[1]))
    df["source_file"] = source.name
    df["source_sheet"] = SOURCE_SHEET

    order = {material_id: index for index, material_id in enumerate(EXPECTED_MATERIAL_IDS)}
    df["_sort_order"] = df["material_id"].map(order)
    df = df.sort_values("_sort_order", kind="stable").drop(columns="_sort_order")
    return df.loc[:, FULL_COLUMNS].reset_index(drop=True)


def model_factor_view(df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return the compact input schema expected by the existing model.

    ``ef_unit`` is the legacy model spelling of the fully validated source unit;
    no factor value is rescaled.  The complete provenance remains available via
    :func:`load_material_factors`.
    """
    full = load_material_factors() if df is None else df.copy()
    required = {"material_id", "value", "unit", "reliability", "match_type", "note"}
    missing = sorted(required - set(full.columns))
    if missing:
        raise FactorDataError("Full factor table lacks field(s): " + ", ".join(missing))
    _validate(full.loc[:, [
        "material_id", "value", "unit", "material_name_cn", "process_name",
        "database_label", "system_model", "location", "reference_product",
        "lcia_method", "impact_category", "match_type", "reliability", "note",
    ]])

    out = pd.DataFrame(
        {
            "material_id": full["material_id"],
            "ef_value": pd.to_numeric(full["value"], errors="raise"),
            "ef_unit": MODEL_UNIT,
            "data_quality": full["reliability"],
            "note": full.apply(
                lambda row: f"[{row['match_type']}; 可靠性{row['reliability']}] {row['note']}",
                axis=1,
            ),
        }
    )
    return out.loc[:, MODEL_COLUMNS].reset_index(drop=True)


def factor_audit(df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return one transparent validation/audit record per material."""
    full = load_material_factors() if df is None else df.copy()
    model = model_factor_view(full)
    counts = full["material_id"].value_counts()
    audit = full.loc[:, [
        "material_id",
        "material_name_cn",
        "value",
        "unit",
        "database_label",
        "system_model",
        "location",
        "match_type",
        "reliability",
    ]].copy()
    audit = audit.rename(columns={"value": "ef_value", "unit": "source_unit"})
    audit["ef_unit"] = model["ef_unit"]
    audit["id_required"] = audit["material_id"].isin(EXPECTED_MATERIAL_IDS)
    audit["id_unique"] = audit["material_id"].map(counts).eq(1)
    audit["value_positive"] = pd.to_numeric(audit["ef_value"], errors="coerce").gt(0)
    audit["unit_valid"] = audit["source_unit"].map(_valid_unit)
    audit["validation_status"] = audit[
        ["id_required", "id_unique", "value_positive", "unit_valid"]
    ].all(axis=1).map({True: "PASS", False: "FAIL"})
    return audit.reset_index(drop=True)


__all__ = [
    "DEFAULT_WORKBOOK",
    "EXPECTED_MATERIAL_IDS",
    "FactorDataError",
    "factor_audit",
    "load_material_factors",
    "markdown_table",
    "model_factor_view",
]
