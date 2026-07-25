"""Shared semantic ordering for technology and material-factor scenarios.

The helpers in this module are intentionally applied only after model
calculation.  This keeps the v2 Monte Carlo group traversal and random-number
stream unchanged while making CSV, report, and figure ordering stable.
"""

from __future__ import annotations

import pandas as pd


TECHNOLOGY_ORDER = ("PERC", "TOPCon", "HJT")
FACTOR_SCENARIO_ORDER = (
    "Ecoinvent_3_9_1_Cutoff",
    "China_adjusted_literature",
    "Low_carbon_scenario",
)


def sort_technology_scenarios(df: pd.DataFrame) -> pd.DataFrame:
    """Return rows in technology-first, factor-scenario-second order."""

    required = {"technology", "factor_scenario"}
    missing = required.difference(df.columns)
    if missing:
        raise KeyError(f"Missing ordering column(s): {sorted(missing)}")

    result = df.copy()
    technology_rank = {value: idx for idx, value in enumerate(TECHNOLOGY_ORDER)}
    scenario_rank = {value: idx for idx, value in enumerate(FACTOR_SCENARIO_ORDER)}
    result["_technology_rank"] = result["technology"].map(technology_rank).fillna(len(technology_rank))
    result["_scenario_rank"] = result["factor_scenario"].map(scenario_rank).fillna(len(scenario_rank))
    result = result.sort_values(
        ["_technology_rank", "_scenario_rank", "technology", "factor_scenario"],
        kind="stable",
    )
    return result.drop(columns=["_technology_rank", "_scenario_rank"]).reset_index(drop=True)
