"""Small dependency-free helpers shared by project scripts."""

from __future__ import annotations

from typing import Iterable

import pandas as pd


# Fraction of manufacturing-grid emissions retained in the Low-carbon scenario
# after green-power substitution (i.e. a 90% reduction leaves a 10% residual).
# Centralised so every scenario script scales process electricity consistently.
LOW_CARBON_GRID_RESIDUAL = 0.10

# MEE/NBS 2023 national electricity CO2 emission factor, kgCO2/kWh.
# Centralised so the build, scenario and figure-rendering scripts all convert
# foreground electricity to CO2 with the same factor.
NATIONAL_GRID_EF = 0.5306


def _markdown_cell(value: object) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, float):
        text = f"{value:.10g}"
    else:
        text = str(value)
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\r", " ").replace("\n", "<br>")


def _markdown_row(values: Iterable[object]) -> str:
    return "| " + " | ".join(_markdown_cell(value) for value in values) + " |"


def markdown_table(df: pd.DataFrame) -> str:
    """Render a DataFrame as a GitHub Markdown table without ``tabulate``.

    This intentionally implements the small subset needed by the project and
    avoids pandas' optional ``tabulate`` dependency.  An empty DataFrame still
    returns a header and separator when columns are defined.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("markdown_table expects a pandas DataFrame")
    if len(df.columns) == 0:
        return ""
    lines = [
        _markdown_row(df.columns),
        "| " + " | ".join("---" for _ in df.columns) + " |",
    ]
    lines.extend(_markdown_row(row) for row in df.itertuples(index=False, name=None))
    return "\n".join(lines)


__all__ = ["markdown_table", "LOW_CARBON_GRID_RESIDUAL", "NATIONAL_GRID_EF"]
