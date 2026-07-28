"""Input-level tornado (sensitivity) analysis for the cradle-to-gate PV CF model.

This script implements the reviewer-requested F6 item properly: instead of only
scenario/technology sensitivity, it builds a genuine *input-level* tornado from
the model's uncertain inputs. Two complementary views are produced:

1. One-At-a-Time (OAT) tornado -- each uncertain input is perturbed to its own
   P5/P95 (the same lognormal / normal assumptions used inside the Monte Carlo)
   while all other inputs stay at their deterministic point values. The swing of
   the cradle-to-gate footprint identifies the dominant drivers. The OAT model is
   the *exact* arithmetic used by ``advanced_lca_scenarios.deterministic_results``;
   it is asserted to reproduce the published 9-case deterministic table to 1e-6
   before any tornado is drawn, so the figure can never disagree with the paper.

2. Monte-Carlo Spearman cross-check -- the per-sample input vectors emitted by the
   refactored ``monte_carlo`` (``mc_inputs_*.csv``) are correlated against the
   realized output, confirming the OAT ranking on the *actual* joint draws.

Outputs (under the selected RUN_DIR):
  - tornado_<tech>_<scenario>.csv          OAT tornado table (sorted by swing)
  - tornado_spearman_<tech>_<scenario>.csv MC Spearman rho per input
  - advanced_tornado_sensitivity.pdf/.png  the tornado diagram
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from runtime_paths import (
    PROCESSED as RUN_PROCESSED,
    RUN_FIGURES,
    add_run_dir_argument,
)

# Reproducible PDF output: pin the timestamp matplotlib embeds so re-running the
# script does not change the figure's SHA256 (and thus the integrity manifest).
os.environ.setdefault("SOURCE_DATE_EPOCH", "0")

# Make sibling modules importable when run as `python code/sensitivity_tornado.py`.
CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE))

from advanced_lca_scenarios import (  # noqa: E402
    factor_sets,
    grid_factors,
    included_process_energy,
    technology_bom,
)
from project_utils import LOW_CARBON_GRID_RESIDUAL  # noqa: E402

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception as exc:  # pragma: no cover - matplotlib is optional for CSVs only
    plt = None
    print(f"[warn] matplotlib unavailable ({exc}); tornado CSVs will still be written.")


PROCESSED = RUN_PROCESSED
FIGURES = RUN_FIGURES / "manuscript"
MC_SAMPLE_DIR = PROCESSED / "monte_carlo_samples_v4"

# P5 / P95 standard-normal quantile (matches the MC's perturbation percentiles).
Z = 1.6448536269514722

# Short English labels for the figure (avoids CJK font dependency in matplotlib).
EF_LABEL = {
    "silicon_pv_mix": "Silicon feedstock (EF)",
    "aluminium_alloy_frame": "Al frame (EF)",
    "solar_glass": "Solar glass (EF)",
    "eva": "EVA (EF)",
    "pvf": "PVF / backsheet (EF)",
    "pet": "PET (EF)",
    "hdpe": "HDPE (EF)",
    "silicone": "Silicone (EF)",
    "copper": "Copper (EF)",
    "silver": "Silver (EF)",
    "tin": "Tin (EF)",
    "lead": "Lead (EF)",
    "aluminium_primary_paste": "Al paste (EF)",
}
OTHER_LABEL = {
    "grid_factor": "Grid electricity factor",
    "efficiency": "Module efficiency",
    "process_energy_scale": "Process energy scale",
}

# Short tokens for file names / MC input-vector lookup (match the model's internal
# snake_case scenario ids, not the display names used in the paper tables).
SCENARIO_SHORT = {
    "Ecoinvent_3_9_1_Cutoff": "ecoinvent",
    "China_adjusted_literature": "china_adjusted",
    "Low_carbon_scenario": "low_carbon",
}


def _load_model() -> dict:
    bom = technology_bom()
    factors = factor_sets()
    energy = included_process_energy()
    grids = grid_factors()
    national_ef = float(
        grids.loc[grids["region"].astype(str).str.contains("全国", na=False), "grid_ef_kgCO2_per_kWh"].iloc[0]
    )
    return {
        "bom": bom,
        "factors": factors,
        "energy": energy,
        "national_ef": national_ef,
    }


def cf_point(model: dict, tech: str, scenario: str, *, ef_overrides=None,
             grid_ef=None, efficiency=None, process_scale=None) -> float:
    """Recompute the cradle-to-gate footprint with the *exact* deterministic formula.

    Mirrors ``advanced_lca_scenarios.deterministic_results`` so it reproduces the
    published deterministic table bit-for-bit.
    """
    bom, factors = model["bom"], model["factors"]
    sub = bom.merge(factors, on="material_id")
    g = sub[(sub["technology"] == tech) & (sub["factor_scenario"] == scenario)].copy()
    if ef_overrides:
        for mid, val in ef_overrides.items():
            g.loc[g["material_id"] == mid, "ef_value"] = val
    eff = float(efficiency if efficiency is not None else g["module_efficiency"].iloc[0])
    pscale = float(process_scale if process_scale is not None else g["process_energy_scale"].iloc[0])
    material_m2 = float((g["kg_per_m2"] * g["ef_value"]).sum())
    energy_kwh_m2 = float(model["energy"]["kWh_per_m2_panel"].sum() * pscale)
    grid = float(grid_ef if grid_ef is not None else model["national_ef"])
    if scenario == "Low_carbon_scenario":
        energy_kg_m2 = energy_kwh_m2 * grid * LOW_CARBON_GRID_RESIDUAL
    else:
        energy_kg_m2 = energy_kwh_m2 * grid
    total_m2 = material_m2 + energy_kg_m2
    return float(total_m2 / eff)


def verify_deterministic(model: dict) -> None:
    det = pd.read_csv(PROCESSED / "advanced_deterministic_technology_factor_results.csv", encoding="utf-8-sig")
    worst = 0.0
    for row in det.itertuples(index=False):
        got = cf_point(model, row.technology, row.factor_scenario)
        diff = abs(got - row.total_kgCO2e_per_kWp)
        worst = max(worst, diff)
        if diff > 1e-6:
            raise RuntimeError(
                f"cf_point disagrees with saved deterministic table for "
                f"{row.technology}/{row.factor_scenario}: {got:.6f} vs {row.total_kgCO2e_per_kWp:.6f}"
            )
    print(f"[ok] cf_point reproduces 9-case deterministic table (max diff = {worst:.2e} kgCO2e/kWp)")


def oat_tornado(model: dict, tech: str, scenario: str) -> pd.DataFrame:
    """One-At-a-Time tornado at each input's own P5/P95."""
    nominal = cf_point(model, tech, scenario)
    factors = model["factors"]
    ef_rows = factors[factors["factor_scenario"] == scenario]

    records = []
    # 13 material emission factors (lognormal around the point value, GSD as used in MC).
    for r in ef_rows.itertuples(index=False):
        mid = r.material_id
        gsd = float(r.uncertainty_gsd)
        ln_gsd = np.log(gsd)
        low = float(r.ef_value) * np.exp(-Z * ln_gsd)
        high = float(r.ef_value) * np.exp(+Z * ln_gsd)
        cf_low = cf_point(model, tech, scenario, ef_overrides={mid: low})
        cf_high = cf_point(model, tech, scenario, ef_overrides={mid: high})
        records.append({
            "input": f"ef__{mid}",
            "input_kind": "material_emission_factor",
            "nominal": float(r.ef_value),
            "p5": low,
            "p95": high,
            "cf_at_p5": cf_low,
            "cf_at_p95": cf_high,
            "bar_low": min(cf_low, cf_high),
            "bar_high": max(cf_low, cf_high),
            "swing": abs(cf_high - cf_low),
        })
    # Grid electricity factor (normal, sd = 6% of national as in MC).
    grid_nom = model["national_ef"]
    grid_sd = grid_nom * 0.06
    g_low = grid_nom - Z * grid_sd
    g_high = grid_nom + Z * grid_sd
    records.append(_oat_record(
        model, tech, scenario, "grid_factor", "grid_electricity_factor",
        grid_nom, g_low, g_high,
        grid_ef=g_low, grid_ef_hi=g_high,
    ))
    # Module efficiency (normal, sd = 0.006 as in MC).
    eff_nom = float(model["bom"].merge(model["factors"], on="material_id")
                    .query("technology == @tech and factor_scenario == @scenario")["module_efficiency"].iloc[0])
    e_low = eff_nom - Z * 0.006
    e_high = eff_nom + Z * 0.006
    records.append(_oat_record(
        model, tech, scenario, "efficiency", "module_efficiency",
        eff_nom, e_low, e_high,
        efficiency_lo=e_low, efficiency_hi=e_high,
    ))
    # Process energy scale (lognormal with LOG-space sigma = 0.08, as in MC:
    # ``energy_scale_samples = rng.lognormal(mean=log(scale), sigma=0.08)``).
    # The multiplicative spread is exp(+-Z*0.08), NOT a GSD of 0.08.
    pscale_nom = float(model["bom"].merge(model["factors"], on="material_id")
                       .query("technology == @tech and factor_scenario == @scenario")["process_energy_scale"].iloc[0])
    ps_sigma = 0.08
    ps_low = pscale_nom * np.exp(-Z * ps_sigma)
    ps_high = pscale_nom * np.exp(+Z * ps_sigma)
    records.append(_oat_record(
        model, tech, scenario, "process_energy_scale", "process_energy_scale",
        pscale_nom, ps_low, ps_high,
        process_lo=ps_low, process_hi=ps_high,
    ))

    df = pd.DataFrame(records).sort_values("swing", ascending=False).reset_index(drop=True)
    df.insert(0, "nominal_total_kwp", nominal)
    return df


def _oat_record(model, tech, scenario, input_name, kind, nominal, lo, hi,
                grid_ef=None, grid_ef_hi=None, efficiency_lo=None, efficiency_hi=None,
                process_lo=None, process_hi=None):
    if grid_ef is not None:
        cf_lo = cf_point(model, tech, scenario, grid_ef=grid_ef)
        cf_hi = cf_point(model, tech, scenario, grid_ef=grid_ef_hi)
    elif efficiency_lo is not None:
        cf_lo = cf_point(model, tech, scenario, efficiency=efficiency_lo)
        cf_hi = cf_point(model, tech, scenario, efficiency=efficiency_hi)
    else:
        cf_lo = cf_point(model, tech, scenario, process_scale=process_lo)
        cf_hi = cf_point(model, tech, scenario, process_scale=process_hi)
    return {
        "input": input_name,
        "input_kind": kind,
        "nominal": nominal,
        "p5": lo,
        "p95": hi,
        "cf_at_p5": cf_lo,
        "cf_at_p95": cf_hi,
        "bar_low": min(cf_lo, cf_hi),
        "bar_high": max(cf_lo, cf_hi),
        "swing": abs(cf_hi - cf_lo),
    }


def spearman_crosscheck(tech: str, scenario: str) -> pd.DataFrame | None:
    scenario_id = SCENARIO_SHORT.get(scenario, scenario.lower())
    tech_id = tech.lower()
    path = MC_SAMPLE_DIR / f"mc_inputs_{tech_id}_{scenario_id}.csv"
    if not path.exists():
        print(f"[skip] MC input vectors not found at {path}; run advanced_lca_scenarios.monte_carlo() first.")
        return None
    df = pd.read_csv(path, encoding="utf-8-sig")
    y = df["total_kgCO2e_per_kWp"].to_numpy(dtype=float)
    rows = []
    for col in df.columns:
        if col == "total_kgCO2e_per_kWp":
            continue
        x = df[col].to_numpy(dtype=float)
        if np.allclose(x, x[0]):
            rho = 0.0
        else:
            rho = float(np.corrcoef(np.argsort(np.argsort(x)), np.argsort(np.argsort(y)))[0, 1])
        rows.append({"input": col, "spearman_rho": rho, "abs_rho": abs(rho)})
    out = pd.DataFrame(rows).sort_values("abs_rho", ascending=False).reset_index(drop=True)
    return out


def render_tornado(df: pd.DataFrame, tech: str, scenario: str, out_dir: Path) -> Path | None:
    if plt is None:
        return None
    labels, lows, highs = [], [], []
    for r in df.itertuples(index=False):
        mid = r.input
        if mid.startswith("ef__"):
            labels.append(EF_LABEL.get(mid[4:], mid))
        else:
            labels.append(OTHER_LABEL.get(mid, mid))
        lows.append(r.bar_low)
        highs.append(r.bar_high)
    lows = np.asarray(lows)
    highs = np.asarray(highs)
    nominal = float(df["nominal_total_kwp"].iloc[0])

    fig, ax = plt.subplots(figsize=(8.6, 6.2))
    ypos = np.arange(len(labels))[::-1]
    for y, lo, hi in zip(ypos, lows, highs):
        ax.plot([lo, hi], [y, y], color="#2b6cb0", lw=6, solid_capstyle="butt")
    ax.axvline(nominal, color="#c53030", lw=1.4, ls="--", label=f"point value = {nominal:.1f}")
    ax.set_yticks(ypos)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("kgCO2e/kWp (cradle-to-gate)")
    display_scenario = {
        "Ecoinvent_3_9_1_Cutoff": "ecoinvent 3.9.1 Cutoff",
        "China_adjusted_literature": "China-adjusted",
        "Low_carbon_scenario": "Low-carbon",
    }.get(scenario, scenario)
    ax.set_title(f"Input-level tornado — {display_scenario}, {tech}")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(axis="x", ls=":", alpha=0.4)
    fig.tight_layout()
    out_pdf = out_dir / "advanced_tornado_sensitivity.pdf"
    out_png = out_dir / "advanced_tornado_sensitivity.png"
    fig.savefig(out_pdf, bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_pdf


def main() -> None:
    ap = argparse.ArgumentParser(description="Input-level tornado sensitivity for the PV CF model.")
    add_run_dir_argument(ap)
    ap.add_argument("--technology", default="PERC")
    ap.add_argument("--scenario", default="Ecoinvent_3_9_1_Cutoff")
    ap.add_argument("--output-dir", default=str(FIGURES))
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = _load_model()
    verify_deterministic(model)

    tornado = oat_tornado(model, args.technology, args.scenario)
    short = SCENARIO_SHORT.get(args.scenario, args.scenario.lower())
    fname = f"tornado_{args.technology.lower()}_{short}.csv"
    tornado.to_csv(PROCESSED / fname, index=False, encoding="utf-8-sig")

    spearman = spearman_crosscheck(args.technology, args.scenario)
    if spearman is not None:
        sname = f"tornado_spearman_{args.technology.lower()}_{short}.csv"
        spearman.to_csv(PROCESSED / sname, index=False, encoding="utf-8-sig")

    pdf = render_tornado(tornado, args.technology, args.scenario, out_dir)

    print("\n=== OAT tornado (top drivers) ===")
    show = tornado[["input", "nominal", "p5", "p95", "cf_at_p5", "cf_at_p95", "swing"]].head(12)
    with pd.option_context("display.max_columns", None, "display.width", 160):
        print(show.to_string(index=False))
    if spearman is not None:
        print("\n=== MC Spearman rho (top drivers) ===")
        print(spearman.head(12).to_string(index=False))
    if pdf is not None:
        print(f"\n[ok] tornado figure -> {pdf}")
    print(f"[ok] tornado table   -> {PROCESSED / fname}")


if __name__ == "__main__":
    main()
