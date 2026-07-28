from __future__ import annotations

import argparse
from calendar import monthrange
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from project_utils import markdown_table
from runtime_paths import (
    NASA_CACHE,
    PACKAGE_ROOT,
    PROCESSED as RUN_PROCESSED,
    RUN_DOCS,
    RUN_FIGURES,
    add_run_dir_argument,
)


BASE = PACKAGE_ROOT
RAW = NASA_CACHE
PROCESSED = RUN_PROCESSED
FIGURES = RUN_FIGURES / "intermediate"
DOCS = RUN_DOCS
for directory in [RAW, PROCESSED, FIGURES, DOCS]:
    directory.mkdir(parents=True, exist_ok=True)


PROVINCE_CAPITALS = [
    ("北京", "北京", 39.9042, 116.4074),
    ("天津", "天津", 39.3434, 117.3616),
    ("河北", "石家庄", 38.0428, 114.5149),
    ("山西", "太原", 37.8706, 112.5489),
    ("内蒙古", "呼和浩特", 40.8426, 111.7492),
    ("辽宁", "沈阳", 41.8057, 123.4315),
    ("吉林", "长春", 43.8171, 125.3235),
    ("黑龙江", "哈尔滨", 45.8038, 126.5349),
    ("上海", "上海", 31.2304, 121.4737),
    ("江苏", "南京", 32.0603, 118.7969),
    ("浙江", "杭州", 30.2741, 120.1551),
    ("安徽", "合肥", 31.8206, 117.2272),
    ("福建", "福州", 26.0745, 119.2965),
    ("江西", "南昌", 28.6820, 115.8579),
    ("山东", "济南", 36.6512, 117.1201),
    ("河南", "郑州", 34.7466, 113.6254),
    ("湖北", "武汉", 30.5928, 114.3055),
    ("湖南", "长沙", 28.2282, 112.9388),
    ("广东", "广州", 23.1291, 113.2644),
    ("广西", "南宁", 22.8170, 108.3669),
    ("海南", "海口", 20.0440, 110.1999),
    ("重庆", "重庆", 29.5630, 106.5516),
    ("四川", "成都", 30.5728, 104.0668),
    ("贵州", "贵阳", 26.6470, 106.6302),
    ("云南", "昆明", 25.0389, 102.7183),
    ("陕西", "西安", 34.3416, 108.9398),
    ("甘肃", "兰州", 36.0611, 103.8343),
    ("青海", "西宁", 36.6171, 101.7782),
    ("宁夏", "银川", 38.4872, 106.2309),
    ("新疆", "乌鲁木齐", 43.8256, 87.6168),
    ("西藏", "拉萨", 29.6520, 91.1721),
]
NATIVE_PLOTS_ENABLED = False  # v3 uses the dedicated ReportLab renderer.

# --- Uncertainty assumptions for the gCO2e/kWh (life-cycle carbon intensity) propagation ---
# The manufacturing-side Monte Carlo (advanced_lca_scenarios.py) covers material factors,
# amounts, efficiency, process energy and grid. The regional gCO2e/kWh additionally depends
# on solar resource, performance ratio and degradation, which were treated as fixed point
# values. The following explicit, scenario-independent assumptions propagate that
# generation-side uncertainty (and a representative manufacturing-side spread) into the
# regional gCO2e/kWh so the indicator is no longer presented as a single deterministic number.
CI_RNG_SEED = 20240725
CI_N = 20_000
SOLAR_GSD = 1.04          # residual interannual / representativeness uncertainty of the 10-yr mean GHI
PR_MEAN = 0.80
PR_SD = 0.03
DEGRADATION_MEAN = 0.0045
DEGRADATION_SD = 0.0008
MANUFACTURING_GSD = 1.19  # representative relative spread from the national-grid MC (P5/P50~0.85, P95/P50~1.19)
LIFETIME_YEARS = 25


def fetch_nasa_monthly(lat: float, lon: float, start: int = 2014, end: int = 2023) -> dict:
    import requests

    url = "https://power.larc.nasa.gov/api/temporal/monthly/point"
    params = {
        "parameters": "ALLSKY_SFC_SW_DWN,T2M",
        "community": "RE",
        "longitude": lon,
        "latitude": lat,
        "start": start,
        "end": end,
        "format": "JSON",
    }
    last_error: Exception | None = None
    for attempt in range(5):
        try:
            response = requests.get(url, params=params, timeout=60)
            response.raise_for_status()
            return response.json()
        except Exception as exc:
            last_error = exc
            time.sleep(2 + attempt * 3)
    raise RuntimeError(f"NASA POWER request failed after retries: {last_error}")


def collect_nasa_data(force: bool = False, allow_network: bool = False) -> pd.DataFrame:
    rows = []
    for cache_index, (province, city, lat, lon) in enumerate(PROVINCE_CAPITALS, start=1):
        target = RAW / f"nasa_power_monthly_{cache_index:02d}_2014_2023.json"
        if target.exists() and not force:
            payload = json.loads(target.read_text(encoding="utf-8"))
        else:
            if not allow_network:
                raise FileNotFoundError(
                    f"NASA POWER cache is missing: {target}. "
                    "The v3 reproduction workflow is offline by default; "
                    "use --allow-network only if a fresh download is intended."
                )
            payload = fetch_nasa_monthly(lat, lon)
            target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            time.sleep(0.25)

        params = payload["properties"]["parameter"]
        ghi = params["ALLSKY_SFC_SW_DWN"]
        temp = params["T2M"]
        for key, value in ghi.items():
            if len(key) != 6:
                continue
            year = int(key[:4])
            month = int(key[4:6])
            if not (1 <= month <= 12):
                continue
            days = monthrange(year, month)[1]
            rows.append(
                {
                    "province": province,
                    "representative_city": city,
                    "latitude": lat,
                    "longitude": lon,
                    "year": year,
                    "month": month,
                    "ghi_kWh_m2_day": float(value),
                    "t2m_C": float(temp[key]),
                    "days": days,
                    "ghi_kWh_m2_month": float(value) * days,
                    "source": "NASA POWER monthly point API",
                }
            )
    monthly = pd.DataFrame(rows)
    monthly.to_csv(PROCESSED / "nasa_power_province_capitals_monthly_2014_2023.csv", index=False, encoding="utf-8-sig")
    return monthly


def province_yield(monthly: pd.DataFrame) -> pd.DataFrame:
    annual = (
        monthly.groupby(["province", "representative_city", "latitude", "longitude", "year"], as_index=False)
        .agg(ghi_kWh_m2_year=("ghi_kWh_m2_month", "sum"), mean_t2m_C=("t2m_C", "mean"))
    )
    pr = PR_MEAN
    lifetime_years = LIFETIME_YEARS
    degradation = DEGRADATION_MEAN
    lifetime_multiplier = sum((1 - degradation) ** y for y in range(lifetime_years))
    annual["specific_yield_kWh_kWp_year"] = annual["ghi_kWh_m2_year"] * pr
    summary = (
        annual.groupby(["province", "representative_city", "latitude", "longitude"], as_index=False)
        .agg(
            ghi_kWh_m2_year_mean=("ghi_kWh_m2_year", "mean"),
            ghi_kWh_m2_year_sd=("ghi_kWh_m2_year", "std"),
            t2m_C_mean=("mean_t2m_C", "mean"),
            specific_yield_kWh_kWp_year=("specific_yield_kWh_kWp_year", "mean"),
        )
    )
    summary["performance_ratio"] = pr
    summary["lifetime_years"] = lifetime_years
    summary["annual_degradation_rate"] = degradation
    summary["lifetime_generation_kWh_kWp"] = summary["specific_yield_kWh_kWp_year"] * lifetime_multiplier
    summary.to_csv(PROCESSED / "province_pv_yield_nasa_power_summary.csv", index=False, encoding="utf-8-sig")
    annual.to_csv(PROCESSED / "province_pv_yield_nasa_power_annual.csv", index=False, encoding="utf-8-sig")
    return summary, annual


def production_use_matrix(yield_summary: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    cf = pd.read_csv(PROCESSED / "pv_cf_scenario_results.csv", encoding="utf-8-sig")
    cf = cf[~cf["region"].isin(["全国", "西藏"])].copy()
    # If a shell displayed mojibake, the CSV itself should still be UTF-8. This guard catches broken copies.
    matched = set(cf["region"]).intersection(set(yield_summary["province"]))
    if len(matched) < 20:
        raise ValueError("Province names do not match between carbon-footprint and NASA yield data.")

    prod = cf[["region", "total_kgCO2e_per_kWp", "material_kgCO2e_per_m2", "energy_kgCO2e_per_m2"]].rename(
        columns={"region": "production_province"}
    )
    use = yield_summary[["province", "specific_yield_kWh_kWp_year", "lifetime_generation_kWh_kWp"]].rename(
        columns={"province": "use_province"}
    )
    prod["_key"] = 1
    use["_key"] = 1
    matrix = prod.merge(use, on="_key").drop(columns="_key")
    matrix["life_cycle_gCO2e_kWh"] = matrix["total_kgCO2e_per_kWp"] * 1000 / matrix["lifetime_generation_kWh_kWp"]
    matrix.to_csv(PROCESSED / "production_use_lifecycle_carbon_intensity_matrix.csv", index=False, encoding="utf-8-sig")

    same = matrix[matrix["production_province"] == matrix["use_province"]].copy()
    same.to_csv(PROCESSED / "same_province_lifecycle_carbon_intensity.csv", index=False, encoding="utf-8-sig")
    return matrix, same


def efficiency_and_green_power_scenarios() -> pd.DataFrame:
    cf = pd.read_csv(PROCESSED / "pv_cf_scenario_results.csv", encoding="utf-8-sig")
    rows = []
    for _, row in cf.iterrows():
        for eff in [0.195, 0.215, 0.230, 0.245]:
            scale = 0.195 / eff
            for green_share in [0.0, 0.3, 0.5, 0.8, 1.0]:
                material_m2 = row["material_kgCO2e_per_m2"]
                energy_m2 = row["energy_kgCO2e_per_m2"] * (1 - green_share)
                total_m2 = material_m2 + energy_m2
                rows.append(
                    {
                        "production_region": row["region"],
                        "module_efficiency": eff,
                        "green_power_share_foreground": green_share,
                        "total_kgCO2e_per_kWp": total_m2 / eff,
                        "total_kgCO2e_per_Wp": total_m2 / eff / 1000,
                        "relative_to_baseline": (total_m2 / eff) / row["total_kgCO2e_per_kWp"],
                        "note": "Area-based material and process-energy intensities held constant; foreground electricity partly substituted by zero-carbon electricity.",
                    }
                )
    scenarios = pd.DataFrame(rows)
    scenarios.to_csv(PROCESSED / "efficiency_green_power_scenarios.csv", index=False, encoding="utf-8-sig")
    return scenarios


def plot_extended(yield_summary: pd.DataFrame, matrix: pd.DataFrame, same: pd.DataFrame, green: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.edgecolor": "#303030",
            "axes.linewidth": 0.8,
        }
    )
    sns.set_theme(style="whitegrid", context="paper")

    roman = {
        "北京": "Beijing",
        "天津": "Tianjin",
        "河北": "Hebei",
        "山西": "Shanxi",
        "内蒙古": "Inner Mongolia",
        "辽宁": "Liaoning",
        "吉林": "Jilin",
        "黑龙江": "Heilongjiang",
        "上海": "Shanghai",
        "江苏": "Jiangsu",
        "浙江": "Zhejiang",
        "安徽": "Anhui",
        "福建": "Fujian",
        "江西": "Jiangxi",
        "山东": "Shandong",
        "河南": "Henan",
        "湖北": "Hubei",
        "湖南": "Hunan",
        "广东": "Guangdong",
        "广西": "Guangxi",
        "海南": "Hainan",
        "重庆": "Chongqing",
        "四川": "Sichuan",
        "贵州": "Guizhou",
        "云南": "Yunnan",
        "陕西": "Shaanxi",
        "甘肃": "Gansu",
        "青海": "Qinghai",
        "宁夏": "Ningxia",
        "新疆": "Xinjiang",
        "西藏": "Tibet",
    }
    ys = yield_summary.sort_values("specific_yield_kWh_kWp_year").copy()
    ys["label"] = ys["province"].map(roman)
    fig, ax = plt.subplots(figsize=(8.2, 7.0))
    ax.barh(ys["label"], ys["specific_yield_kWh_kWp_year"], color="#4e9b87")
    ax.set_xlabel("Estimated first-year PV yield (kWh/kWp/year)")
    ax.set_title("NASA POWER based PV yield by representative provincial city")
    ax.grid(axis="x", color="#e7e7e7")
    ax.grid(axis="y", visible=False)
    sns.despine(ax=ax, left=True, bottom=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "province_pv_yield_nasa_power.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / "province_pv_yield_nasa_power.png", dpi=360, bbox_inches="tight")
    plt.close()

    same_plot = same.sort_values("life_cycle_gCO2e_kWh").copy()
    same_plot["label"] = same_plot["production_province"].map(roman)
    fig, ax = plt.subplots(figsize=(8.2, 7.0))
    ax.barh(same_plot["label"], same_plot["life_cycle_gCO2e_kWh"], color="#8067b7")
    ax.set_xlabel("Manufacturing carbon intensity allocated to generation (gCO2e/kWh)")
    ax.set_title("Same-province production-use life-cycle carbon intensity")
    ax.grid(axis="x", color="#e7e7e7")
    ax.grid(axis="y", visible=False)
    sns.despine(ax=ax, left=True, bottom=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "same_province_lifecycle_carbon_intensity.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / "same_province_lifecycle_carbon_intensity.png", dpi=360, bbox_inches="tight")
    plt.close()

    selected = ["四川", "云南", "江苏", "内蒙古", "新疆", "天津"]
    heat = matrix[matrix["production_province"].isin(selected) & matrix["use_province"].isin(selected)].copy()
    heat["production_label"] = heat["production_province"].map(roman)
    heat["use_label"] = heat["use_province"].map(roman)
    pivot = heat.pivot(index="production_label", columns="use_label", values="life_cycle_gCO2e_kWh")
    ordered = [roman[x] for x in selected]
    pivot = pivot.reindex(index=ordered, columns=ordered)
    fig, ax = plt.subplots(figsize=(7.2, 5.8))
    sns.heatmap(pivot, annot=True, fmt=".1f", cmap="YlGnBu", linewidths=0.5, cbar_kws={"label": "gCO2e/kWh"}, ax=ax)
    ax.set_xlabel("Use province")
    ax.set_ylabel("Production province")
    ax.set_title("Production-use carbon intensity matrix")
    fig.tight_layout()
    fig.savefig(FIGURES / "production_use_carbon_intensity_heatmap.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / "production_use_carbon_intensity_heatmap.png", dpi=360, bbox_inches="tight")
    plt.close()

    china = green[green["production_region"] == "全国"].copy()
    china["eff_label"] = (china["module_efficiency"] * 100).round(1).astype(str) + "%"
    pivot = china.pivot(index="eff_label", columns="green_power_share_foreground", values="total_kgCO2e_per_kWp")
    fig, ax = plt.subplots(figsize=(7.0, 4.8))
    sns.heatmap(pivot, annot=True, fmt=".0f", cmap="Greens_r", linewidths=0.5, cbar_kws={"label": "kgCO2e/kWp"}, ax=ax)
    ax.set_xlabel("Foreground green power share")
    ax.set_ylabel("Module efficiency")
    ax.set_title("Efficiency and green-power reduction scenario")
    fig.tight_layout()
    fig.savefig(FIGURES / "efficiency_green_power_scenario_heatmap.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / "efficiency_green_power_scenario_heatmap.png", dpi=360, bbox_inches="tight")
    plt.close()


def write_extended_report(yield_summary: pd.DataFrame, matrix: pd.DataFrame, same: pd.DataFrame) -> None:
    top_yield = yield_summary.sort_values("specific_yield_kWh_kWp_year", ascending=False).head(5)
    low_ci = same.sort_values("life_cycle_gCO2e_kWh").head(5)
    high_ci = same.sort_values("life_cycle_gCO2e_kWh", ascending=False).head(5)
    production_count = matrix["production_province"].nunique()
    use_count = matrix["use_province"].nunique()
    lines = [
        "# 扩展数据与分析说明",
        "",
        "## 新增数据",
        "",
        f"- NASA POWER 2014-2023 年月度太阳总辐照度与 2 m 气温，覆盖中国 {len(yield_summary)} 个省级行政区代表城市。",
        f"- 生产地-使用地全组合矩阵：{production_count} 个生产省份 x {use_count} 个使用省份，共 {len(matrix)} 个组合。",
        "- 组件效率与前景绿电替代情景：31 个地区 x 4 个效率水平 x 5 个绿电比例。",
        "",
        "## 关键结果",
        "",
        "### 年发电量最高的代表城市",
        markdown_table(top_yield[["province", "representative_city", "specific_yield_kWh_kWp_year", "lifetime_generation_kWh_kWp"]]),
        "",
        "### 同省生产同省使用的最低 gCO2e/kWh 场景",
        markdown_table(low_ci[["production_province", "use_province", "total_kgCO2e_per_kWp", "specific_yield_kWh_kWp_year", "life_cycle_gCO2e_kWh"]]),
        "",
        "### 同省生产同省使用的最高 gCO2e/kWh 场景",
        markdown_table(high_ci[["production_province", "use_province", "total_kgCO2e_per_kWp", "specific_yield_kWh_kWp_year", "life_cycle_gCO2e_kWh"]]),
        "",
        "## 方法假设",
        "",
        "- NASA POWER 的 ALLSKY_SFC_SW_DWN 为水平面太阳总辐照度，本文作为省域比较的筛选代理值。",
        "- 默认性能比 PR=0.80，寿命 25 年，年衰减率 0.45%。",
        "- 当前结果未纳入支架、逆变器、运输、安装、运维和回收阶段，重点用于制造端碳足迹与发电量耦合分析。",
        "- 同省生产同省使用的 gCO2e/kWh 已按显式假设（太阳辐照 GSD=1.04、PR=0.80±0.03、衰减率 0.45%±0.08%、制造端代表性 GSD=1.19）做蒙特卡洛传播，P5/P50/P95 见 data_processed/same_province_ci_uncertainty.csv。",
    ]
    (DOCS / "extended_dataset_summary.md").write_text("\n".join(lines), encoding="utf-8-sig")

    sources = pd.DataFrame(
        [
            {
                "dataset": "NASA POWER monthly point meteorology and solar radiation",
                "publisher": "NASA Langley Research Center POWER Project",
                "years_used": "2014-2023",
                "variables": "ALLSKY_SFC_SW_DWN; T2M",
                "used_for": "Province representative-city PV yield and lifetime gCO2e/kWh analysis",
                "download_url": "https://power.larc.nasa.gov/api/pages/",
            },
            {
                "dataset": "NASA POWER API query template",
                "publisher": "NASA POWER",
                "years_used": "2014-2023",
                "variables": "ALLSKY_SFC_SW_DWN; T2M",
                "used_for": "Reproducible monthly point API calls by latitude and longitude",
                "download_url": "https://power.larc.nasa.gov/api/temporal/monthly/point?parameters=ALLSKY_SFC_SW_DWN,T2M&community=RE&longitude={lon}&latitude={lat}&start=2014&end=2023&format=JSON",
            },
        ]
    )
    sources.to_csv(PROCESSED / "extended_data_sources_and_download_urls.csv", index=False, encoding="utf-8-sig")

    brief = [
        "# 面向 Sustainability 期刊的升级分析框架",
        "",
        "## 当前已扩展的数据量",
        "",
        f"- NASA POWER 月度气象/辐照数据：{len(yield_summary) * 120} 条月度记录，覆盖 {len(yield_summary)} 个省级代表城市，时间跨度 2014-2023 年。",
        f"- 生产地-使用地矩阵：{len(matrix)} 个组合，用于分析制造电力结构与使用地太阳能资源的空间错配。",
        "- 效率/绿电情景：620 个组合，用于比较组件效率提升和制造端绿电替代的减排潜力。",
        "",
        "## 建议形成的论文创新点",
        "",
        "1. 将单晶硅组件制造碳足迹与使用地太阳能资源耦合，计算 gCO2e/kWh，而不仅停留在 kgCO2e/kWp。",
        "2. 构建生产地-使用地二维矩阵，讨论高碳制造地与高太阳能资源使用地之间的权衡。",
        "3. 引入 10 年月度 NASA POWER 数据，降低单一年份辐照异常对结果的影响。",
        "4. 建立组件效率提升、制造端绿电替代和省级电力因子的多情景比较。",
        "5. 后续可加入 Monte Carlo 不确定性分析，将材料排放因子、性能比、寿命和衰减率作为概率分布输入。",
        "",
        "## 下一步最值得补的数据",
        "",
        "- 企业或文献中的 TOPCon/PERC/HJT 组件 BOM 差异，例如硅片厚度、银耗、玻璃厚度、边框质量。",
        "- openLCA/ecoinvent/CLCD 的材料排放因子，用于替换当前筛选代理值。",
        "- 中国省级光伏装机、制造产能或产量数据，用于加权平均而非简单省会代表。",
        "- 运输距离和物流模式，用于从 cradle-to-gate 扩展到 cradle-to-site。",
    ]
    (DOCS / "journal_analysis_framework.md").write_text("\n".join(brief), encoding="utf-8-sig")


def ci_monte_carlo(same: pd.DataFrame) -> pd.DataFrame:
    """Propagate generation-side and representative manufacturing-side uncertainty
    into the same-province gCO2e/kWh life-cycle carbon intensity.

    Each same-province row already carries a deterministic ``total_kgCO2e_per_kWp``
    and ``lifetime_generation_kWh_kWp``. We draw, per row, ``CI_N`` samples of the
    manufacturing footprint (lognormal around the point value, GSD=MANUFACTURING_GSD),
    the solar resource (lognormal, GSD=SOLAR_GSD), the performance ratio (normal,
    PR_MEAN/PR_SD, clipped) and the degradation rate (normal, clipped), then form
    ``CI = CF_kWp * 1000 / G_life`` and return P5/P50/P95. The draw is fully
    reproducible via ``CI_RNG_SEED``.
    """
    rng = np.random.default_rng(CI_RNG_SEED)
    base_mult = sum((1 - DEGRADATION_MEAN) ** y for y in range(LIFETIME_YEARS))
    rows = []
    for _, row in same.iterrows():
        cf_kwp = float(row["total_kgCO2e_per_kWp"])
        g_life = float(row["lifetime_generation_kWh_kWp"])
        cf_draw = cf_kwp * np.exp(rng.normal(0.0, np.log(MANUFACTURING_GSD), CI_N))
        solar = np.exp(rng.normal(0.0, np.log(SOLAR_GSD), CI_N))
        pr = np.clip(rng.normal(PR_MEAN, PR_SD, CI_N), 0.60, 0.95)
        deg = np.clip(rng.normal(DEGRADATION_MEAN, DEGRADATION_SD, CI_N), 0.0, 0.02)
        life_mult = np.where(deg > 0.0, (1.0 - (1.0 - deg) ** LIFETIME_YEARS) / deg, LIFETIME_YEARS)
        g_draw = g_life * solar * (pr / PR_MEAN) * (life_mult / base_mult)
        ci = cf_draw * 1000.0 / g_draw
        rows.append(
            {
                "production_province": row["production_province"],
                "total_kgCO2e_per_kWp": cf_kwp,
                "lifetime_generation_kWh_kWp": g_life,
                "ci_p50_gCO2e_kWh": float(np.percentile(ci, 50)),
                "ci_p5_gCO2e_kWh": float(np.percentile(ci, 5)),
                "ci_p95_gCO2e_kWh": float(np.percentile(ci, 95)),
            }
        )
    out = pd.DataFrame(rows).sort_values("ci_p50_gCO2e_kWh").reset_index(drop=True)
    out.to_csv(PROCESSED / "same_province_ci_uncertainty.csv", index=False, encoding="utf-8-sig")
    return out


def technology_factor_ci() -> pd.DataFrame:
    """Extend the gCO2e/kWh uncertainty propagation from the 19.5% reference
    component to the paper's headline PERC/TOPCon/HJT x 3-factor combinations.

    For each combination we rebuild the per-province manufacturing footprint
    (material emission is grid-independent; the foreground electricity portion is
    rescaled from the national average grid, 0.5306, to each province's 2023
    factor) and propagate the same generation-side + representative-manufacturing
    uncertainty used by ``ci_monte_carlo``. An independent RNG stream is used so
    the reference-component CSV stays byte-for-byte identical.
    """
    det = pd.read_csv(PROCESSED / "advanced_deterministic_technology_factor_results.csv", encoding="utf-8-sig")
    grid = pd.read_csv(PROCESSED / "china_2023_power_co2_factors.csv", encoding="utf-8-sig")
    yield_df = pd.read_csv(PROCESSED / "same_province_lifecycle_carbon_intensity.csv", encoding="utf-8-sig")
    grid_map = dict(zip(grid["region"].astype(str), grid["grid_ef_kgCO2_per_kWh"].astype(float)))
    gen_map = dict(zip(yield_df["production_province"].astype(str), yield_df["lifetime_generation_kWh_kWp"].astype(float)))
    national_ef = float(grid.loc[grid["region"].astype(str).str.contains("全国"), "grid_ef_kgCO2_per_kWh"].iloc[0])
    rng = np.random.default_rng(CI_RNG_SEED + 1)
    base_mult = sum((1 - DEGRADATION_MEAN) ** y for y in range(LIFETIME_YEARS))
    rows = []
    for _, drow in det.iterrows():
        tech = str(drow["technology"])
        factor = str(drow["factor_scenario"])
        eff = float(drow["module_efficiency"])
        material_m2 = float(drow["material_kgCO2e_per_m2"])
        energy_kwh_m2 = float(drow["energy_kgCO2e_per_m2"]) / national_ef
        for province in gen_map:
            g_p = grid_map.get(str(province))
            if g_p is None:
                continue
            cf_kwp = (material_m2 + energy_kwh_m2 * g_p) / eff
            g_life = float(gen_map[province])
            cf_draw = cf_kwp * np.exp(rng.normal(0.0, np.log(MANUFACTURING_GSD), CI_N))
            solar = np.exp(rng.normal(0.0, np.log(SOLAR_GSD), CI_N))
            pr = np.clip(rng.normal(PR_MEAN, PR_SD, CI_N), 0.60, 0.95)
            deg = np.clip(rng.normal(DEGRADATION_MEAN, DEGRADATION_SD, CI_N), 0.0, 0.02)
            life_mult = np.where(deg > 0.0, (1.0 - (1.0 - deg) ** LIFETIME_YEARS) / deg, LIFETIME_YEARS)
            g_draw = g_life * solar * (pr / PR_MEAN) * (life_mult / base_mult)
            ci = cf_draw * 1000.0 / g_draw
            rows.append({
                "technology": tech,
                "factor_scenario": factor,
                "production_province": province,
                "total_kgCO2e_per_kWp": cf_kwp,
                "lifetime_generation_kWh_kWp": g_life,
                "ci_p50_gCO2e_kWh": float(np.percentile(ci, 50)),
                "ci_p5_gCO2e_kWh": float(np.percentile(ci, 5)),
                "ci_p95_gCO2e_kWh": float(np.percentile(ci, 95)),
            })
    out = pd.DataFrame(rows).sort_values(
        ["technology", "factor_scenario", "ci_p50_gCO2e_kWh"]
    ).reset_index(drop=True)
    out.to_csv(PROCESSED / "technology_factor_ci_uncertainty.csv", index=False, encoding="utf-8-sig")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate regional PV-yield and production-use datasets.")
    add_run_dir_argument(parser)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true", help="require all 31 cached NASA POWER files (default)")
    mode.add_argument("--allow-network", action="store_true", help="download a missing NASA POWER cache file")
    args = parser.parse_args()

    monthly = collect_nasa_data(allow_network=bool(args.allow_network))
    yield_summary, _annual = province_yield(monthly)
    matrix, same = production_use_matrix(yield_summary)
    ci = ci_monte_carlo(same)
    tf = technology_factor_ci()
    green = efficiency_and_green_power_scenarios()
    if NATIVE_PLOTS_ENABLED:
        try:
            plot_extended(yield_summary, matrix, same, green)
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
    write_extended_report(yield_summary, matrix, same)
    print("Extended datasets and figures generated.")


if __name__ == "__main__":
    main()
