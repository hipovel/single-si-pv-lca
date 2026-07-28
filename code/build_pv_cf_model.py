from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from factor_data import factor_audit, load_material_factors, model_factor_view
from project_utils import markdown_table, NATIONAL_GRID_EF
from runtime_paths import PACKAGE_ROOT, PROCESSED, RUN_DIR, RUN_DOCS, RUN_FIGURES


BASE = PACKAGE_ROOT
DATA_PROCESSED = PROCESSED
FIGURES = RUN_FIGURES / "intermediate"
DOCS = RUN_DOCS
for directory in [DATA_PROCESSED, FIGURES, DOCS]:
    directory.mkdir(parents=True, exist_ok=True)


MODULE_EFFICIENCY = 0.195  # IEA PVPS Task 12 2020 BOM table: 195 Wp/m2
POWER_DENSITY_KWP_PER_M2 = MODULE_EFFICIENCY  # 1000 W/m2 standard test irradiance
CELL_AREA_PER_PANEL_M2 = 0.935415  # IEA X-Panel: cell input for CN single-Si panel, m2/m2 panel
NATIVE_PLOTS_ENABLED = False  # v3 figures use the dedicated ReportLab renderer.


def material_intensities() -> pd.DataFrame:
    """kg material per m2 mono-Si framed panel, from IEA PVPS Task 12 BOM."""
    rows = [
        ("silicon_pv_mix", "silicon, production mix, photovoltaics, at plant", "wafer_semiconductor", 0.573498),
        ("aluminium_primary_paste", "aluminium, primary, at plant", "cell_metallization", 0.041882),
        ("copper", "copper, at regional storage", "metals", 0.102500),
        ("lead", "lead, at regional storage", "metals", 0.000968),
        ("silver", "silver, at regional storage", "cell_metallization", 0.003348),
        ("tin", "tin, at regional storage", "metals", 0.012875),
        ("eva", "ethylvinylacetate, foil, at plant", "encapsulant", 0.875000),
        ("pvf", "polyvinylfluoride film, at plant", "backsheet", 0.111875),
        ("pet", "polyethylene terephthalate, granulate, amorphous, at plant", "backsheet", 0.345625),
        ("hdpe", "polyethylene, HDPE, granulate, at plant", "plastics", 0.023750),
        ("silicone", "silicone product, at plant", "sealant", 0.121875),
        ("solar_glass", "solar glass, low-iron, at regional storage", "glass", 8.812500),
        ("aluminium_alloy_frame", "aluminium alloy, AlMg3, at plant", "frame", 2.125000),
    ]
    df = pd.DataFrame(rows, columns=["material_id", "material_name", "stage", "kg_per_m2"])
    df["kg_per_kWp"] = df["kg_per_m2"] / POWER_DENSITY_KWP_PER_M2
    return df


def material_emission_factors() -> pd.DataFrame:
    """Validated ecoinvent 3.9.1 factors from the authoritative input workbook."""
    return model_factor_view()


def process_energy() -> pd.DataFrame:
    """All foreground electricity records, including boundary-excluded audit rows."""
    rows = [
        (
            "polysilicon_siemens",
            "Solar-grade silicon, modified Siemens",
            "kWh/kg_silicon",
            49.000000,
            "X-SoG-Siemens",
            False,
            "excluded_boundary_overlap",
            "Excluded because the ecoinvent solar-grade silicon production factor already includes Siemens-process energy inputs.",
        ),
        (
            "cz_ingot",
            "CZ single-crystalline silicon",
            "kWh/kg_silicon",
            32.000000,
            "X-Cz-Si",
            True,
            "included_downstream_process",
            "Included because CZ ingot production is downstream of the solar-grade silicon reference product.",
        ),
        (
            "wafering",
            "Single-Si wafering",
            "kWh/m2_cell",
            4.761905,
            "X-Wafer",
            True,
            "included_downstream_process",
            "Included because wafering is downstream of the solar-grade silicon reference product.",
        ),
        (
            "cell",
            "Single-Si cell production",
            "kWh/m2_cell",
            17.746571,
            "X-Cell",
            True,
            "included_downstream_process",
            "Included because cell production is downstream of the solar-grade silicon reference product.",
        ),
        (
            "module_assembly",
            "Framed panel assembly",
            "kWh/m2_panel",
            13.975425,
            "X-Panel",
            True,
            "included_downstream_process",
            "Included because module assembly is downstream of the solar-grade silicon reference product.",
        ),
    ]
    df = pd.DataFrame(
        rows,
        columns=[
            "process_id",
            "process_name",
            "unit",
            "electricity_demand",
            "iea_sheet",
            "included_in_baseline",
            "boundary_status",
            "boundary_note",
        ],
    )

    def to_m2(row):
        if row["unit"] == "kWh/kg_silicon":
            return row["electricity_demand"] * 0.573498
        if row["unit"] == "kWh/m2_cell":
            return row["electricity_demand"] * CELL_AREA_PER_PANEL_M2
        return row["electricity_demand"]

    df["kWh_per_m2_panel"] = df.apply(to_m2, axis=1)
    df["kWh_per_kWp"] = df["kWh_per_m2_panel"] / POWER_DENSITY_KWP_PER_M2
    return df


def included_process_energy(energy: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return the only process-energy rows allowed in formal v2 calculations."""
    table = process_energy() if energy is None else energy
    return table.loc[table["included_in_baseline"].eq(True)].copy()


def process_energy_boundary_audit(energy: pd.DataFrame | None = None) -> pd.DataFrame:
    """Document the v1-to-v2 inclusion decision without deleting source parameters."""
    table = process_energy() if energy is None else energy.copy()
    audit = table[
        [
            "process_id",
            "process_name",
            "electricity_demand",
            "unit",
            "kWh_per_m2_panel",
            "included_in_baseline",
            "boundary_status",
            "boundary_note",
            "iea_sheet",
        ]
    ].copy()
    audit.insert(5, "included_v1", True)
    audit = audit.rename(
        columns={
            "included_in_baseline": "included_v2",
            "boundary_note": "boundary_reason",
            "iea_sheet": "source",
        }
    )
    return audit


def china_power_factors() -> pd.DataFrame:
    """2023 electricity CO2 factors from MEE/NBS official PDF."""
    data = {
        "全国": NATIONAL_GRID_EF,
        "北京": 0.5554,
        "天津": 0.6796,
        "河北": 0.6516,
        "山西": 0.6634,
        "内蒙古": 0.6479,
        "辽宁": 0.4878,
        "吉林": 0.4671,
        "黑龙江": 0.5229,
        "上海": 0.5737,
        "江苏": 0.5827,
        "浙江": 0.4974,
        "安徽": 0.6553,
        "福建": 0.4211,
        "江西": 0.5836,
        "山东": 0.6191,
        "河南": 0.5897,
        "湖北": 0.4044,
        "湖南": 0.4976,
        "广东": 0.4419,
        "广西": 0.4476,
        "海南": 0.3648,
        "重庆": 0.5581,
        "四川": 0.1564,
        "贵州": 0.5683,
        "云南": 0.1333,
        "陕西": 0.6335,
        "甘肃": 0.4471,
        "青海": 0.1796,
        "宁夏": 0.6187,
        "新疆": 0.6021,
    }
    return pd.DataFrame(
        [{"region": k, "grid_ef_kgCO2_per_kWh": v, "year": 2023, "source": "MEE/NBS 2023 power CO2 factors"} for k, v in data.items()]
    )


def data_sources() -> pd.DataFrame:
    rows = [
        (
            "IEA PVPS Task 12 LCI spreadsheet",
            "IEA PVPS Task 12",
            2020,
            "Material bill of materials and process electricity demand",
            "https://iea-pvps.org/wp-content/uploads/2020/12/PVPS-Task12-19_2020_EcoSpold_LCI-PV-supplyChains-CC-BY-NC-SA-4.0.xlsx",
        ),
        (
            "IEA PVPS Task 12 LCI report",
            "IEA PVPS Task 12",
            2020,
            "Method background and LCI documentation",
            "https://iea-pvps.org/wp-content/uploads/2020/12/IEA-PVPS-LCI-report-2020.pdf",
        ),
        (
            "2023 power CO2 emission factors",
            "Ministry of Ecology and Environment; National Bureau of Statistics of China",
            2025,
            "National, regional and provincial electricity CO2 factors",
            "https://www.mee.gov.cn/xxgk2018/xxgk/xxgk01/202512/W020251231726284332528.pdf",
        ),
        (
            "Material emission factors",
            "ecoinvent 3.9.1 via openLCA query",
            2026,
            "Thirteen material emission factors; Cutoff; IPCC 2021 GWP100",
            "inputs/single_si_pv_material_emission_factors.xlsx",
        ),
    ]
    return pd.DataFrame(rows, columns=["dataset", "publisher", "year", "used_for", "download_url"])


def compute_scenarios() -> tuple[pd.DataFrame, ...]:
    materials = material_intensities().merge(material_emission_factors(), on="material_id", how="left")
    materials["kgCO2e_per_m2"] = materials["kg_per_m2"] * materials["ef_value"]
    materials["kgCO2e_per_kWp"] = materials["kgCO2e_per_m2"] / POWER_DENSITY_KWP_PER_M2

    energy_all = process_energy()
    energy = included_process_energy(energy_all)
    grids = china_power_factors()

    material_total_m2 = materials["kgCO2e_per_m2"].sum()
    energy_kwh_m2 = energy["kWh_per_m2_panel"].sum()

    scenarios = grids.copy()
    scenarios["module_efficiency"] = MODULE_EFFICIENCY
    scenarios["power_density_kWp_per_m2"] = POWER_DENSITY_KWP_PER_M2
    scenarios["material_kgCO2e_per_m2"] = material_total_m2
    scenarios["foreground_energy_kWh_per_m2"] = energy_kwh_m2
    scenarios["energy_kgCO2e_per_m2"] = energy_kwh_m2 * scenarios["grid_ef_kgCO2_per_kWh"]
    scenarios["total_kgCO2e_per_m2"] = scenarios["material_kgCO2e_per_m2"] + scenarios["energy_kgCO2e_per_m2"]
    scenarios["total_kgCO2e_per_kWp"] = scenarios["total_kgCO2e_per_m2"] / POWER_DENSITY_KWP_PER_M2
    scenarios["total_kgCO2e_per_Wp"] = scenarios["total_kgCO2e_per_kWp"] / 1000

    stage_energy = energy.assign(stage="foreground_electricity")
    stage_energy["kgCO2e_per_m2_national_grid"] = stage_energy["kWh_per_m2_panel"] * NATIONAL_GRID_EF
    stage_material = materials[["stage", "material_id", "material_name", "kg_per_m2", "kgCO2e_per_m2", "kgCO2e_per_kWp", "data_quality", "note"]]

    return scenarios, stage_material, stage_energy, materials, energy_all, grids, process_energy_boundary_audit(energy_all)


def format_excel_workbook(path: Path) -> None:
    """Apply a compact, readable workbook style after the data export."""
    from openpyxl import load_workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    workbook = load_workbook(path)
    header_fill = PatternFill("solid", fgColor="0B7F75")
    header_font = Font(color="FFFFFF", bold=True)
    alternate_fill = PatternFill("solid", fgColor="F2F8F7")
    preferred_widths = {
        "material_id": 27,
        "material_name": 46,
        "material_name_cn": 20,
        "process_name": 48,
        "database": 13,
        "database_version": 17,
        "database_label": 18,
        "system_model": 36,
        "location": 18,
        "reference_product": 34,
        "lcia_method": 32,
        "impact_category": 44,
        "unit": 24,
        "ef_unit": 24,
        "match_type": 20,
        "reliability": 12,
        "data_quality": 14,
        "note": 52,
        "source_file": 30,
        "source_sheet": 17,
        "process_id": 25,
        "stage": 22,
        "process_name": 46,
        "electricity_demand": 20,
        "iea_sheet": 18,
        "included_in_baseline": 22,
        "included_v1": 14,
        "included_v2": 14,
        "boundary_status": 30,
        "boundary_note": 68,
        "boundary_reason": 68,
        "kWh_per_m2_panel": 20,
        "kWh_per_kWp": 20,
        "kgCO2e_per_m2_national_grid": 28,
        "source": 34,
        "dataset": 34,
        "publisher": 34,
        "used_for": 48,
        "download_url": 58,
    }

    for sheet in workbook.worksheets:
        sheet.freeze_panes = "A2"
        sheet.auto_filter.ref = sheet.dimensions
        sheet.sheet_view.zoomScale = 85 if sheet.max_column <= 9 else 70
        sheet.row_dimensions[1].height = 30
        for cell in sheet[1]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

        headers = {cell.column: str(cell.value or "") for cell in sheet[1]}
        for col_idx, header in headers.items():
            sample_lengths = [len(str(sheet.cell(row, col_idx).value or "")) for row in range(1, min(sheet.max_row, 40) + 1)]
            inferred = min(max(max(sample_lengths, default=8) + 2, 12), 30)
            width = preferred_widths.get(header, inferred)
            sheet.column_dimensions[get_column_letter(col_idx)].width = width

        for row_idx in range(2, sheet.max_row + 1):
            if row_idx % 2 == 0:
                for cell in sheet[row_idx]:
                    cell.fill = alternate_fill
            has_long_text = False
            for cell in sheet[row_idx]:
                header = headers.get(cell.column, "")
                if isinstance(cell.value, bool):
                    cell.alignment = Alignment(horizontal="center", vertical="top")
                elif isinstance(cell.value, (int, float)) and header not in {"year"}:
                    cell.number_format = "0.000000"
                    cell.alignment = Alignment(horizontal="right", vertical="top")
                else:
                    wrap = header in {
                        "material_name", "process_name", "system_model", "reference_product",
                        "lcia_method", "impact_category", "note", "source", "publisher",
                        "used_for", "download_url", "boundary_status", "boundary_note",
                        "boundary_reason",
                    }
                    cell.alignment = Alignment(vertical="top", wrap_text=wrap)
                    has_long_text = has_long_text or (wrap and len(str(cell.value or "")) > 35)
            sheet.row_dimensions[row_idx].height = 42 if has_long_text else 21

    workbook.save(path)


def write_outputs() -> None:
    scenarios, stage_material, stage_energy, materials, energy_all, grids, boundary_audit = compute_scenarios()
    full_factors = load_material_factors()
    model_factors = model_factor_view(full_factors)

    files = {
        "pv_cf_material_intensity.csv": material_intensities(),
        "pv_cf_material_emission_factors_editable.csv": model_factors,
        "material_factors_ecoinvent_3_9_1.csv": full_factors,
        "factor_replacement_audit.csv": factor_audit(full_factors),
        "pv_cf_process_energy.csv": energy_all,
        "process_energy_boundary_audit.csv": boundary_audit,
        "data_sources_and_download_urls.csv": data_sources(),
        "china_2023_power_co2_factors.csv": grids,
        "pv_cf_scenario_results.csv": scenarios,
        "pv_cf_material_contributions.csv": stage_material.sort_values("kgCO2e_per_m2", ascending=False),
        "pv_cf_process_energy_contributions.csv": stage_energy,
    }
    for name, df in files.items():
        df.to_csv(DATA_PROCESSED / name, index=False, encoding="utf-8-sig")

    # Codex v3 refreshes the existing formatted model workbook separately with
    # artifact-tool. Keep the legacy writer available for ordinary local runs.
    if os.environ.get("SKIP_MODEL_XLSX") != "1":
        workbook_path = DATA_PROCESSED / "single_si_pv_carbon_footprint_model.xlsx"
        with pd.ExcelWriter(workbook_path, engine="openpyxl") as writer:
            material_intensities().to_excel(writer, sheet_name="01_material_intensity", index=False)
            full_factors.to_excel(writer, sheet_name="02_material_EF_edit", index=False)
            energy_all.to_excel(writer, sheet_name="03_process_energy", index=False)
            grids.to_excel(writer, sheet_name="04_grid_factors", index=False)
            data_sources().to_excel(writer, sheet_name="05_data_sources", index=False)
            scenarios.sort_values("total_kgCO2e_per_kWp").to_excel(
                writer, sheet_name="06_scenario_results", index=False
            )
            stage_material.sort_values("kgCO2e_per_m2", ascending=False).to_excel(
                writer, sheet_name="07_material_contrib", index=False
            )
            stage_energy.to_excel(writer, sheet_name="08_energy_contrib", index=False)
            boundary_audit.to_excel(writer, sheet_name="09_boundary_audit", index=False)
        format_excel_workbook(workbook_path)

    summary = scenarios[scenarios["region"].isin(["全国", "四川", "云南", "江苏", "内蒙古", "新疆"])].copy()
    summary = summary.sort_values("total_kgCO2e_per_kWp")
    (DOCS / "single_si_pv_cf_summary.md").write_text(markdown_table(summary), encoding="utf-8-sig")
    write_report(summary, stage_material, stage_energy)


def write_report(summary: pd.DataFrame, stage_material: pd.DataFrame, stage_energy: pd.DataFrame) -> None:
    material_top = stage_material.sort_values("kgCO2e_per_m2", ascending=False).head(5)
    national = summary[summary["region"] == "全国"].iloc[0]
    lines = [
        "# 单晶硅光伏组件碳足迹核算模型 AIMS v3",
        "",
        "## 1. 模型定位",
        "",
        "这是一个面向挑战杯和论文开题的 cradle-to-gate 筛选模型，产品对象为带铝边框的单晶硅光伏组件。v3保留v2太阳能级硅边界修正，并将EVA和PVF更新为ecoinvent精确薄膜生产过程。",
        "模型重点用于比较不同电力结构、材料用量和工艺电耗对组件碳足迹的影响，暂不作为正式产品碳足迹声明。",
        "",
        "## 2. 功能单位与边界",
        "",
        f"- 功能单位：1 m2 单晶硅光伏组件，以及 1 kWp 组件容量。",
        f"- 默认组件效率：{MODULE_EFFICIENCY:.1%}，即 {POWER_DENSITY_KWP_PER_M2:.3f} kWp/m2。",
        "- 系统边界：硅料、单晶拉棒、切片、电池片、组件封装及主要材料输入，截止到组件出厂。",
        "",
        "## 3. 默认结果",
        "",
        f"- 全国 2023 年电力因子场景：{national['total_kgCO2e_per_kWp']:.1f} kgCO2e/kWp，约 {national['total_kgCO2e_per_Wp']:.3f} kgCO2e/Wp。",
        f"- 材料贡献：{national['material_kgCO2e_per_m2']:.1f} kgCO2e/m2。",
        f"- 前景工艺电力：{national['foreground_energy_kWh_per_m2']:.1f} kWh/m2，对应 {national['energy_kgCO2e_per_m2']:.1f} kgCO2e/m2。",
        "",
        "## 4. 省份情景结果",
        "",
        markdown_table(summary[["region", "grid_ef_kgCO2_per_kWh", "total_kgCO2e_per_kWp", "total_kgCO2e_per_Wp"]]),
        "",
        "## 5. 主要材料贡献",
        "",
        markdown_table(material_top[["stage", "material_name", "kg_per_m2", "kgCO2e_per_m2", "kgCO2e_per_kWp"]]),
        "",
        "## 6. 前景电力需求",
        "",
        markdown_table(stage_energy[["process_id", "process_name", "kWh_per_m2_panel", "kWh_per_kWp", "kgCO2e_per_m2_national_grid"]]),
        "",
        "## 7. 后续论文升级建议",
        "",
        "1. ecoinvent 太阳能级硅生产因子已包含西门子法生产能源，因此 49 kWh/kg 参数仅保留在审计表中，不进入正式前景电力合计。",
        "2. EVA和PVF已采用精确薄膜生产过程；铝浆中的原铝组分仍为低可靠性代理，不能作为整浆因子使用。",
        "3. Monte Carlo 继续沿用原项目 GSD 假设，不代表 ecoinvent 官方不确定性。",
        "4. 正式投稿前仍需披露铝框、有机硅和铝浆原铝组分代理，并讨论地区/过程代表性。",
        "",
    ]
    (DOCS / "base_model_summary.md").write_text("\n".join(lines), encoding="utf-8-sig")

    if not NATIVE_PLOTS_ENABLED:
        (DOCS / "native_plot_backend_status.txt").write_text(
            "Native plotting intentionally skipped for the AIMS v3 workflow. "
            "Factor-updated figures are generated by code/render_figures_reportlab.py.\n",
            encoding="utf-8",
        )
        return

    try:
        import numpy as np
        import matplotlib.pyplot as plt
        import seaborn as sns

        plt.rcParams.update(
            {
                "font.family": "DejaVu Sans",
                "axes.titlesize": 13,
                "axes.labelsize": 11,
                "xtick.labelsize": 9,
                "ytick.labelsize": 9,
                "legend.fontsize": 9,
                "pdf.fonttype": 42,
                "ps.fonttype": 42,
                "axes.edgecolor": "#323232",
                "axes.linewidth": 0.8,
            }
        )
        sns.set_theme(style="whitegrid", context="paper")

        label_map = {
            "云南": "Yunnan",
            "四川": "Sichuan",
            "全国": "China avg.",
            "江苏": "Jiangsu",
            "新疆": "Xinjiang",
            "内蒙古": "Inner Mongolia",
        }
        plot_df = summary.sort_values("total_kgCO2e_per_kWp").copy()
        plot_df["plot_region"] = plot_df["region"].map(label_map).fillna(plot_df["region"])
        colors = ["#4cb391", "#6bb7c8", "#e4c557", "#d99152", "#c96b55", "#9d4f5c"]

        fig, ax = plt.subplots(figsize=(8.2, 4.8))
        bars = ax.bar(plot_df["plot_region"], plot_df["total_kgCO2e_per_kWp"], color=colors, width=0.68)
        ax.set_ylabel("Carbon footprint (kgCO$_2$e/kWp)")
        ax.set_title("Cradle-to-gate carbon footprint under representative grid scenarios", pad=12)
        ax.set_ylim(0, max(plot_df["total_kgCO2e_per_kWp"]) * 1.18)
        ax.grid(axis="y", color="#e8e8e8", linewidth=0.8)
        ax.grid(axis="x", visible=False)
        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 10,
                f"{bar.get_height():.0f}",
                ha="center",
                va="bottom",
                fontsize=9,
                color="#333333",
            )
        sns.despine(ax=ax, left=False, bottom=False)
        fig.tight_layout()
        fig.savefig(FIGURES / "scenario_comparison_kgCO2e_per_kWp.pdf", bbox_inches="tight")
        fig.savefig(FIGURES / "scenario_comparison_kgCO2e_per_kWp.png", dpi=360, bbox_inches="tight")
        plt.close()

        material_labels = {
            "silicon_pv_mix": "PV silicon",
            "aluminium_alloy_frame": "Al frame",
            "solar_glass": "Solar glass",
            "eva": "EVA",
            "pet": "PET",
            "pvf": "PVF",
            "silicone": "Silicone",
            "aluminium_primary_paste": "Al paste",
            "copper": "Copper",
            "silver": "Silver",
            "tin": "Tin",
            "hdpe": "HDPE",
            "lead": "Lead",
        }
        contrib = stage_material.sort_values("kgCO2e_per_m2", ascending=True).copy()
        contrib["label"] = contrib["material_id"].map(material_labels).fillna(contrib["material_id"])
        fig, ax = plt.subplots(figsize=(7.6, 5.8))
        ax.barh(contrib["label"], contrib["kgCO2e_per_m2"], color="#3c8d7d")
        ax.set_xlabel("Material contribution (kgCO$_2$e/m$^2$ module)")
        ax.set_title("Material-side carbon footprint contribution", pad=12)
        ax.grid(axis="x", color="#e8e8e8", linewidth=0.8)
        ax.grid(axis="y", visible=False)
        for y, value in enumerate(contrib["kgCO2e_per_m2"]):
            ax.text(value + 0.4, y, f"{value:.1f}", va="center", fontsize=8, color="#333333")
        sns.despine(ax=ax, left=True, bottom=False)
        fig.tight_layout()
        fig.savefig(FIGURES / "material_contribution_bar.pdf", bbox_inches="tight")
        fig.savefig(FIGURES / "material_contribution_bar.png", dpi=360, bbox_inches="tight")
        plt.close()

        top = material_top.copy()
        others = stage_material["kgCO2e_per_m2"].sum() - top["kgCO2e_per_m2"].sum()
        labels = [material_labels.get(x, x) for x in top["material_id"].tolist()] + ["Others"]
        values = top["kgCO2e_per_m2"].tolist() + [others]
        pie_colors = ["#2c7f7b", "#70b77e", "#e8c35d", "#d98953", "#b65d68", "#9fa6ad"]
        fig, ax = plt.subplots(figsize=(6.2, 6.2))
        wedges, _ = ax.pie(values, colors=pie_colors, startangle=90, wedgeprops={"linewidth": 1, "edgecolor": "white"})
        total = np.sum(values)
        legend_labels = [f"{label}: {value / total:.1%}" for label, value in zip(labels, values)]
        ax.legend(wedges, legend_labels, loc="center left", bbox_to_anchor=(0.94, 0.5), frameon=False)
        ax.set_title("Share of material-side carbon footprint", pad=12)
        fig.tight_layout()
        fig.savefig(FIGURES / "material_contribution_share.pdf", bbox_inches="tight")
        fig.savefig(FIGURES / "material_contribution_share.png", dpi=360, bbox_inches="tight")
        plt.close()

        process_labels = {
            "polysilicon_siemens": "Polysilicon",
            "cz_ingot": "CZ ingot",
            "wafering": "Wafering",
            "cell": "Cell",
            "module_assembly": "Module assembly",
        }
        energy_df = stage_energy.sort_values("kgCO2e_per_m2_national_grid", ascending=True).copy()
        energy_df["label"] = energy_df["process_id"].map(process_labels)
        fig, ax = plt.subplots(figsize=(7.4, 4.6))
        ax.barh(energy_df["label"], energy_df["kgCO2e_per_m2_national_grid"], color="#6b78b8")
        ax.set_xlabel("Electricity-related contribution (kgCO$_2$e/m$^2$, China avg. grid)")
        ax.set_title("Foreground electricity contribution by process", pad=12)
        ax.grid(axis="x", color="#e8e8e8", linewidth=0.8)
        ax.grid(axis="y", visible=False)
        for y, value in enumerate(energy_df["kgCO2e_per_m2_national_grid"]):
            ax.text(value + 0.15, y, f"{value:.1f}", va="center", fontsize=8, color="#333333")
        sns.despine(ax=ax, left=True, bottom=False)
        fig.tight_layout()
        fig.savefig(FIGURES / "process_electricity_contribution.pdf", bbox_inches="tight")
        fig.savefig(FIGURES / "process_electricity_contribution.png", dpi=360, bbox_inches="tight")
        plt.close()
    except Exception as exc:
        (DOCS / "native_plot_backend_status.txt").write_text(
            f"Native matplotlib/seaborn plotting skipped: {exc}. "
            "Run code/render_figures_reportlab.py for the verified fallback figures.\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    write_outputs()
    print(f"Wrote model outputs to {RUN_DIR}")
