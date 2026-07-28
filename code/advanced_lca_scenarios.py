from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from build_pv_cf_model import included_process_energy
from factor_data import load_material_factors
from project_utils import LOW_CARBON_GRID_RESIDUAL, markdown_table
from random_stream_registry import (
    BASE_SEED,
    CANONICAL_CASES,
    DEFAULT_N,
    ID_TO_CURRENT_SCENARIO,
    ID_TO_TECHNOLOGY,
    array_hashes,
    canonical_order_frame,
    load_registry,
    registered_group_draw,
    summarize_draw,
)
from scenario_ordering import FACTOR_SCENARIO_ORDER, TECHNOLOGY_ORDER, sort_technology_scenarios
from runtime_paths import (
    PACKAGE_ROOT,
    PROCESSED as RUN_PROCESSED,
    RANDOM_STREAM_REGISTRY,
    RUN_DOCS,
    RUN_FIGURES,
)


BASE = PACKAGE_ROOT
PROCESSED = RUN_PROCESSED
FIGURES = RUN_FIGURES / "intermediate"
DOCS = RUN_DOCS
for directory in [PROCESSED, FIGURES, DOCS]:
    directory.mkdir(parents=True, exist_ok=True)


BASE_EFF = 0.195
BASE_CELL_AREA = 0.935415
ECOINVENT_SCENARIO = FACTOR_SCENARIO_ORDER[0]
NATIVE_PLOTS_ENABLED = False  # v4 uses the dedicated ReportLab renderer.
REGISTRY_PATH = RANDOM_STREAM_REGISTRY
MC_SAMPLE_DIR = PROCESSED / "monte_carlo_samples_v4"
MC_CANONICAL_PATH = PROCESSED / "monte_carlo_uncertainty_summary_canonical.csv"
MC_BY_P50_PATH = PROCESSED / "monte_carlo_uncertainty_summary_by_p50.csv"


def base_materials() -> pd.DataFrame:
    return pd.read_csv(PROCESSED / "pv_cf_material_intensity.csv", encoding="utf-8-sig")


def grid_factors() -> pd.DataFrame:
    return pd.read_csv(PROCESSED / "china_2023_power_co2_factors.csv", encoding="utf-8-sig")


def factor_sets() -> pd.DataFrame:
    """Ecoinvent baseline plus the unchanged literature/low-carbon scenarios."""
    rows = []

    def add(scenario, material_id, value, source_type, source_note, uncertainty_gsd=1.25):
        rows.append(
            {
                "factor_scenario": scenario,
                "material_id": material_id,
                "ef_value": value,
                "ef_unit": "kg CO2-eq/kg material",
                "source_type": source_type,
                "source_note": source_note,
                "uncertainty_gsd": uncertainty_gsd,
            }
        )

    queried = load_material_factors()
    baseline = {
        row.material_id: (
            float(row.value),
            f"ecoinvent 3.9.1 Cutoff; {row.process_name}; {row.location}; "
            f"IPCC 2021 GWP100; reliability={row.reliability}; {row.note}",
        )
        for row in queried.itertuples(index=False)
    }
    china = {
        "silicon_pv_mix": (85.00, "China-adjusted proxy: higher coal-grid sensitivity for polysilicon"),
        "aluminium_alloy_frame": (20.00, "China-adjusted coal-power aluminium proxy; literature notes primary Al can exceed 20 kgCO2e/kg in coal regions"),
        "solar_glass": (3.08, "China building/flat-glass literature proxy"),
        "eva": (3.00, "China-adjusted polymer proxy"),
        "pvf": (8.00, "China-adjusted fluoropolymer proxy"),
        "pet": (3.40, "China-adjusted PET proxy"),
        "hdpe": (2.30, "China-adjusted HDPE proxy"),
        "silicone": (6.80, "China-adjusted silicone proxy"),
        "copper": (5.00, "China-adjusted copper proxy"),
        "silver": (120.00, "China-adjusted precious metal proxy"),
        "tin": (8.00, "China-adjusted tin proxy"),
        "lead": (1.80, "China-adjusted lead proxy"),
        "aluminium_primary_paste": (20.00, "China-adjusted aluminium paste proxy"),
    }
    low = {
        "silicon_pv_mix": (11.20, "low-carbon silicon proxy from REC/EPD-style low-carbon silicon claim"),
        "aluminium_alloy_frame": (0.52, "recycled aluminium proxy from International Aluminium Institute"),
        "solar_glass": (0.55, "low-carbon glass proxy: high cullet/low-carbon heat/electricity"),
        "eva": (1.80, "low-carbon polymer proxy"),
        "pvf": (4.50, "low-carbon fluoropolymer/backsheet proxy"),
        "pet": (1.80, "recycled/low-carbon PET proxy"),
        "hdpe": (1.20, "low-carbon HDPE proxy"),
        "silicone": (4.00, "low-carbon silicone proxy"),
        "copper": (1.50, "secondary copper proxy"),
        "silver": (70.00, "low-carbon precious metal proxy plus metallization reduction handled in BOM"),
        "tin": (4.00, "low-carbon tin proxy"),
        "lead": (1.00, "low-carbon lead proxy"),
        "aluminium_primary_paste": (0.52, "recycled/low-carbon aluminium proxy"),
    }
    for scenario, values, source_type in [
        (ECOINVENT_SCENARIO, baseline, "ecoinvent_query"),
        ("China_adjusted_literature", china, "public_proxy"),
        ("Low_carbon_scenario", low, "public_proxy"),
    ]:
        for material_id, (value, note) in values.items():
            gsd = 1.18 if scenario == ECOINVENT_SCENARIO else 1.28
            if material_id in {"silver", "silicon_pv_mix", "solar_glass"}:
                gsd += 0.10
            add(scenario, material_id, value, source_type, note, gsd)

    df = pd.DataFrame(rows)
    df.to_csv(PROCESSED / "advanced_material_factor_sets.csv", index=False, encoding="utf-8-sig")
    return df


def technology_bom() -> pd.DataFrame:
    """Build approximate PERC/TOPCon/HJT BOM variants from IEA base BOM and public roadmap proxies."""
    base = base_materials()[["material_id", "material_name", "stage", "kg_per_m2"]].copy()
    techs = [
        {
            "technology": "PERC",
            "module_efficiency": 0.205,
            "silicon_scale": 0.94,
            "glass_scale": 1.00,
            "frame_scale": 0.95,
            "polymer_scale": 1.00,
            "silver_mg_per_W": 8.0,
            "process_energy_scale": 0.95,
            "degradation_rate": 0.0055,
            "note": "PERC proxy: mature p-type technology, lower silver than old IEA BOM, moderate efficiency.",
        },
        {
            "technology": "TOPCon",
            "module_efficiency": 0.228,
            "silicon_scale": 0.86,
            "glass_scale": 0.98,
            "frame_scale": 0.92,
            "polymer_scale": 0.98,
            "silver_mg_per_W": 13.0,
            "process_energy_scale": 0.98,
            "degradation_rate": 0.0050,
            "note": "TOPCon proxy: higher efficiency, thinner n-type wafer, higher silver than PERC.",
        },
        {
            "technology": "HJT",
            "module_efficiency": 0.235,
            "silicon_scale": 0.80,
            "glass_scale": 1.05,
            "frame_scale": 0.92,
            "polymer_scale": 0.95,
            "silver_mg_per_W": 18.0,
            "process_energy_scale": 0.90,
            "degradation_rate": 0.0040,
            "note": "HJT proxy: high efficiency, lower-temperature process, thin wafer, silver-intensive unless Cu substitution is used.",
        },
    ]
    rows = []
    for tech in techs:
        df = base.copy()
        df["technology"] = tech["technology"]
        for key in ["module_efficiency", "process_energy_scale", "degradation_rate"]:
            df[key] = tech[key]
        df["technology_note"] = tech["note"]

        def scale_row(row):
            material = row["material_id"]
            value = row["kg_per_m2"]
            if material == "silicon_pv_mix":
                value *= tech["silicon_scale"]
            elif material == "solar_glass":
                value *= tech["glass_scale"]
            elif material == "aluminium_alloy_frame":
                value *= tech["frame_scale"]
            elif material in {"eva", "pvf", "pet", "hdpe", "silicone"}:
                value *= tech["polymer_scale"]
            elif material == "silver":
                value = tech["silver_mg_per_W"] / 1_000_000 * 1000 * tech["module_efficiency"]
            return value

        df["kg_per_m2"] = df.apply(scale_row, axis=1)
        df["kg_per_kWp"] = df["kg_per_m2"] / df["module_efficiency"]
        rows.append(df)
    out = pd.concat(rows, ignore_index=True)
    out.to_csv(PROCESSED / "technology_bom_perc_topcon_hjt.csv", index=False, encoding="utf-8-sig")
    return out


def deterministic_results() -> pd.DataFrame:
    bom = technology_bom()
    factors = factor_sets()
    energy = included_process_energy()
    grids = grid_factors()
    national_ef = float(grids.loc[grids["region"].astype(str).str.contains("全国", na=False), "grid_ef_kgCO2_per_kWh"].iloc[0])
    rows = []
    for (tech, scenario), group in bom.merge(factors, on="material_id").groupby(["technology", "factor_scenario"]):
        eff = group["module_efficiency"].iloc[0]
        process_scale = group["process_energy_scale"].iloc[0]
        material_m2 = float((group["kg_per_m2"] * group["ef_value"]).sum())
        energy_kwh_m2 = float(energy["kWh_per_m2_panel"].sum() * process_scale)
        if scenario == "Low_carbon_scenario":
            energy_kg_m2 = energy_kwh_m2 * national_ef * LOW_CARBON_GRID_RESIDUAL
        else:
            energy_kg_m2 = energy_kwh_m2 * national_ef
        total_m2 = material_m2 + energy_kg_m2
        rows.append(
            {
                "technology": tech,
                "factor_scenario": scenario,
                "module_efficiency": eff,
                "material_kgCO2e_per_m2": material_m2,
                "foreground_energy_kWh_per_m2": energy_kwh_m2,
                "energy_kgCO2e_per_m2": energy_kg_m2,
                "total_kgCO2e_per_m2": total_m2,
                "total_kgCO2e_per_kWp": total_m2 / eff,
                "total_kgCO2e_per_Wp": total_m2 / eff / 1000,
            }
        )
    result = sort_technology_scenarios(pd.DataFrame(rows))
    result.to_csv(PROCESSED / "advanced_deterministic_technology_factor_results.csv", index=False, encoding="utf-8-sig")
    return result


def monte_carlo(n: int = DEFAULT_N, seed: int = BASE_SEED) -> pd.DataFrame:
    """Run v4 Monte Carlo with original-project streams bound by stable IDs."""

    registry = load_registry(REGISTRY_PATH)
    if seed != int(registry["base_seed"]):
        raise ValueError(
            f"Formal v4 run requires the registered base seed {registry['base_seed']}; received {seed}. "
            "Use the reproducibility test harness for alternate-seed tests."
        )
    if n != int(registry["n"]):
        raise ValueError(f"Formal v4 run requires n={registry['n']}; received n={n}")
    bom = technology_bom()
    factors = factor_sets()
    energy = included_process_energy()
    grids = grid_factors()
    national_ef = float(grids.loc[grids["region"].astype(str).str.contains("全国", na=False), "grid_ef_kgCO2_per_kWh"].iloc[0])
    rows = []
    run_audit = []
    sample_manifest = []
    merged = bom.merge(factors, on="material_id")
    energy_kwh = float(energy["kWh_per_m2_panel"].sum())
    MC_SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    for technology_id, scenario_id in CANONICAL_CASES:
        tech = ID_TO_TECHNOLOGY[technology_id]
        scenario = ID_TO_CURRENT_SCENARIO[scenario_id]
        group = merged[
            (merged["technology"] == tech) & (merged["factor_scenario"] == scenario)
        ].copy()
        draw = registered_group_draw(
            registry,
            group,
            technology_id,
            scenario_id,
            energy_kwh,
            national_ef,
            n,
        )
        rows.append(summarize_draw(draw, technology_id, scenario_id, n))
        hashes = array_hashes(draw)
        run_audit.append(
            {
                "technology_id": technology_id,
                "technology": tech,
                "scenario_id": scenario_id,
                "factor_scenario": scenario,
                "rng_start_state_sha256": draw["rng_start_state_sha256"],
                **{f"{name}_sha256": value for name, value in hashes.items()},
            }
        )

        sample_idx = draw["sample_idx"]
        sample_df = pd.DataFrame(
            {
                "technology_id": technology_id,
                "technology": tech,
                "scenario_id": scenario_id,
                "factor_scenario": scenario,
                "sample_index": sample_idx,
                "total_kgCO2e_per_kWp": draw["total_kwp"][sample_idx],
            }
        )
        sample_path = MC_SAMPLE_DIR / f"mc_samples_{technology_id}_{scenario_id}.csv"
        sample_df.to_csv(sample_path, index=False, encoding="utf-8-sig")

        # Persist the per-sample input vectors so an input-level tornado /
        # sensitivity analysis can be reconstructed from the realized draws.
        # File name is ``mc_inputs_*.csv`` (not ``mc_samples_*.csv``) so the
        # figure renderer's ``mc_samples_*.csv`` glob is unaffected.
        input_df = pd.DataFrame(draw["input_matrix"], columns=list(draw["input_labels"]))
        input_df.insert(0, "total_kgCO2e_per_kWp", draw["total_kwp"])
        input_path = MC_SAMPLE_DIR / f"mc_inputs_{technology_id}_{scenario_id}.csv"
        input_df.to_csv(input_path, index=False, encoding="utf-8-sig")

        sample_manifest.append(
            {
                "technology_id": technology_id,
                "scenario_id": scenario_id,
                "file": str(sample_path.relative_to(BASE)),
                "rows": len(sample_df),
                "sample_index_sha256": hashes["sample_idx"],
                "sample_values_sha256": hashes["saved_values"],
            }
        )

    canonical = canonical_order_frame(pd.DataFrame(rows))
    by_p50 = canonical.sort_values("p50", kind="stable").reset_index(drop=True)
    by_p50.insert(0, "p50_rank", np.arange(1, len(by_p50) + 1))
    canonical.to_csv(MC_CANONICAL_PATH, index=False, encoding="utf-8-sig")
    by_p50.to_csv(MC_BY_P50_PATH, index=False, encoding="utf-8-sig")
    # Legacy filename remains available for old consumers, but deliberately
    # contains the teacher-facing P50 display order.
    by_p50.to_csv(PROCESSED / "monte_carlo_uncertainty_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(run_audit).to_csv(
        PROCESSED / "monte_carlo_v4_run_audit.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(sample_manifest).to_csv(
        PROCESSED / "monte_carlo_samples_v4_manifest.csv", index=False, encoding="utf-8-sig"
    )
    return by_p50


def write_sources() -> None:
    rows = [
        ("ecoinvent material baseline", "13 queried factors; ecoinvent 3.9.1 Cutoff; IPCC 2021 GWP100", "inputs/single_si_pv_material_emission_factors.xlsx"),
        ("low-carbon silicon", "11.2 kg CO2-eq/kg silicon claim verified by EPD Norway, REC/Elkem Solar", "https://www.pv-tech.org/rec-group-claims-lowest-carbon-footprint-for-silicon/"),
        ("primary aluminium", "15.1 t CO2e/t global primary aluminium; recycled aluminium 0.52 t CO2e/t", "https://international-aluminium.org/landing/as-well-as-aluminium-recycling-saving-95-of-the-energy-needed-for-primary-aluminium-production-the-recycling-process-saves-a-similar-percentage-in-greenhouse-gas-emissions/"),
        ("low-carbon aluminium", "Hydro low-carbon aluminium below 4 kg CO2e/kg compared with 14.8 world average", "https://www.hydro.com/en/global/aluminium/products/low-carbon-and-recycled-aluminium/"),
        ("China flat glass proxy", "Flat glass production emission proxy 3.08 kg CO2/kg reported in literature", "https://www.researchgate.net/publication/288785551_CO2_emission_of_building_glass_production"),
        ("PV hotspot rules", "JRC PV carbon-footprint rules emphasize cells, glass, frame, electronics and manufacturing electricity hotspots", "https://publications.jrc.ec.europa.eu/repository/bitstream/JRC141275/JRC141275_01.pdf"),
        ("module thresholds", "EPEAT low-carbon and ultra-low-carbon PV module thresholds: 630 and 400 kg CO2e/kWp", "https://globalelectronicscouncil.org/wp-content/uploads/PVMI-SOSR-FINAL_11June2025-1.pdf"),
        ("silver TOPCon", "Fraunhofer ISE states current TOPCon silver consumption averages 10-12 mg/Wp", "https://www.ise.fraunhofer.de/en/press-media/news/2026/silver-consumption-in-topcon-solar-cells-reduced-by-factor-ten.html"),
        ("silver roadmap", "ITRPV 2024 presentation reports Tier 1 PERC 7-8 mg/W, TOPCon 12-16 mg/W, HJT 17-20 mg/W", "https://solar-media.s3.amazonaws.com/assets/PVCellTechEurope24/20240313_ITRPV_15th_edition_presentation_PVCellTech_MF_240313.pdf"),
    ]
    pd.DataFrame(rows, columns=["topic", "value_or_claim_used", "source_url"]).to_csv(
        PROCESSED / "advanced_factor_source_notes.csv", index=False, encoding="utf-8-sig"
    )


def plot_advanced(det: pd.DataFrame, mc: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.edgecolor": "#252525",
            "axes.linewidth": 0.8,
        }
    )
    sns.set_theme(style="whitegrid", context="paper")

    scenario_order = list(FACTOR_SCENARIO_ORDER)
    tech_order = list(TECHNOLOGY_ORDER)
    labels = {
        ECOINVENT_SCENARIO: "Ecoinvent 3.9.1\nCutoff",
        "China_adjusted_literature": "China-adjusted\n(literature)",
        "Low_carbon_scenario": "Low-carbon\nmaterials+power",
    }

    pivot = det.pivot(index="technology", columns="factor_scenario", values="total_kgCO2e_per_kWp").reindex(tech_order)[scenario_order]
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    sns.heatmap(
        pivot.rename(columns=labels),
        annot=True,
        fmt=".0f",
        cmap="RdYlGn_r",
        linewidths=0.7,
        cbar_kws={"label": "kgCO2e/kWp"},
        ax=ax,
    )
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title("Technology route x factor set: deterministic carbon footprint")
    fig.tight_layout()
    fig.savefig(FIGURES / "advanced_tech_factor_heatmap.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / "advanced_tech_factor_heatmap.png", dpi=360, bbox_inches="tight")
    plt.close()

    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    mc_plot = mc.copy()
    mc_plot["case"] = mc_plot["technology"] + "\n" + mc_plot["factor_scenario"].map(labels)
    mc_plot = mc_plot.sort_values("p50", kind="stable")
    y = np.arange(len(mc_plot))
    ax.hlines(y, mc_plot["p5"], mc_plot["p95"], color="#b8b8b8", linewidth=5, alpha=0.8, label="5-95%")
    ax.hlines(y, mc_plot["p25"], mc_plot["p75"], color="#477b9f", linewidth=9, alpha=0.75, label="25-75%")
    ax.scatter(mc_plot["p50"], y, color="#1f2d3a", zorder=3, s=28, label="median")
    ax.set_yticks(y)
    ax.set_yticklabels(mc_plot["case"], fontsize=8)
    ax.set_xlabel("kgCO2e/kWp")
    ax.set_title("Monte Carlo uncertainty intervals")
    ax.grid(axis="x", color="#e6e6e6")
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, loc="lower right")
    sns.despine(ax=ax, left=True, bottom=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "advanced_monte_carlo_intervals.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / "advanced_monte_carlo_intervals.png", dpi=360, bbox_inches="tight")
    plt.close()

    sample_files = sorted(MC_SAMPLE_DIR.glob("mc_samples_*.csv"))
    samples = pd.concat([pd.read_csv(f, encoding="utf-8-sig") for f in sample_files], ignore_index=True)
    samples = samples[samples["factor_scenario"].isin([ECOINVENT_SCENARIO, "China_adjusted_literature", "Low_carbon_scenario"])]
    fig, ax = plt.subplots(figsize=(8.4, 5.0))
    sns.kdeplot(
        data=samples,
        x="total_kgCO2e_per_kWp",
        hue="factor_scenario",
        fill=True,
        common_norm=False,
        alpha=0.25,
        linewidth=1.5,
        ax=ax,
    )
    ax.axvline(630, color="#777777", linestyle="--", linewidth=1, label="EPEAT low-carbon threshold")
    ax.axvline(400, color="#333333", linestyle=":", linewidth=1, label="EPEAT ultra-low-carbon threshold")
    ax.set_xlabel("kgCO2e/kWp")
    ax.set_title("Uncertainty distributions by factor set")
    ax.legend(frameon=False)
    sns.despine(ax=ax, left=False, bottom=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "advanced_uncertainty_density.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / "advanced_uncertainty_density.png", dpi=360, bbox_inches="tight")
    plt.close()

    contrib_rows = []
    bom = technology_bom()
    factors = factor_sets()
    merged = bom.merge(factors, on="material_id")
    for (tech, scenario), group in merged.groupby(["technology", "factor_scenario"]):
        total = (group["kg_per_m2"] * group["ef_value"]).sum()
        top = group.assign(contribution=group["kg_per_m2"] * group["ef_value"])
        for _, row in top.iterrows():
            contrib_rows.append(
                {
                    "technology": tech,
                    "factor_scenario": scenario,
                    "material_id": row["material_id"],
                    "share": row["contribution"] / total,
                }
            )
    contrib = pd.DataFrame(contrib_rows)
    selected = contrib[contrib["material_id"].isin(["silicon_pv_mix", "pvf", "aluminium_alloy_frame", "solar_glass", "eva", "silver"])]
    selected["case"] = selected["technology"] + " | " + selected["factor_scenario"].map(labels).str.replace("\n", " ", regex=False)
    pivot = selected.pivot_table(index="case", columns="material_id", values="share").fillna(0)
    fig, ax = plt.subplots(figsize=(9.0, 5.8))
    pivot.plot(kind="barh", stacked=True, ax=ax, colormap="Set2", width=0.72)
    ax.set_xlabel("Share of material-side footprint")
    ax.set_ylabel("")
    ax.set_title("Hotspot composition shifts across technologies and factor sets")
    ax.legend(frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left")
    sns.despine(ax=ax, left=True, bottom=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "advanced_hotspot_stacked_share.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / "advanced_hotspot_stacked_share.png", dpi=360, bbox_inches="tight")
    plt.close()


def write_report(det: pd.DataFrame, mc: pd.DataFrame) -> None:
    best = det.sort_values("total_kgCO2e_per_kWp").head(6)
    worst = det.sort_values("total_kgCO2e_per_kWp", ascending=False).head(6)
    lines = [
        "# 高级 LCA 情景分析说明",
        "",
        "本扩展分析加入三套材料排放因子、PERC/TOPCon/HJT 三种技术路线和 Monte Carlo 不确定性分析。",
        "",
        "## 三套因子",
        "",
        "- Ecoinvent_3_9_1_Cutoff：本次 openLCA 查询的 13 项 ecoinvent 材料因子，IPCC 2021 GWP100。",
        "- China_adjusted_literature：中国制造情景代理因子，突出煤电硅料、煤电铝和中国玻璃因子的影响。",
        "- Low_carbon_scenario：低碳硅料、再生铝、低碳玻璃和制造端 90% 绿电替代。",
        "",
        "## 确定性结果最低的组合",
        markdown_table(best[["technology", "factor_scenario", "total_kgCO2e_per_kWp", "total_kgCO2e_per_Wp"]]),
        "",
        "## 确定性结果最高的组合",
        markdown_table(worst[["technology", "factor_scenario", "total_kgCO2e_per_kWp", "total_kgCO2e_per_Wp"]]),
        "",
        "## Monte Carlo 摘要",
        markdown_table(mc.sort_values("p50", kind="stable")[["technology", "factor_scenario", "p5", "p50", "p95"]]),
        "",
        "## 重要说明",
        "",
        "v4保留v3全部因子和系统边界，仅将老师原始项目的九段PCG64随机流按稳定technology_id/scenario_id绑定。基础种子仍为42，每组20,000次；表格按P50展示排序，但排序不参与随机数分配。Monte Carlo GSD仍为项目假设，不代表ecoinvent官方不确定性。",
    ]
    (DOCS / "advanced_lca_mc_summary.md").write_text("\n".join(lines), encoding="utf-8-sig")


def main() -> None:
    write_sources()
    det = deterministic_results()
    mc = monte_carlo()
    if NATIVE_PLOTS_ENABLED:
        try:
            plot_advanced(det, mc)
        except ModuleNotFoundError as exc:
            (DOCS / "native_plot_backend_status.txt").write_text(
                f"Native matplotlib/seaborn plotting skipped: {exc}. "
                "Run code/render_figures_reportlab.py for the verified fallback figures.\n",
                encoding="utf-8",
            )
    else:
        (DOCS / "native_plot_backend_status.txt").write_text(
            "Native plotting intentionally skipped for the AIMS v3 workflow. "
            "Factor-updated figures are generated by code/render_figures_reportlab.py.\n",
            encoding="utf-8",
        )
    write_report(det, mc)
    print("Advanced LCA scenarios generated.")


if __name__ == "__main__":
    main()
