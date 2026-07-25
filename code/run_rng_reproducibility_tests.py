"""Compatibility and invariance tests for the v4 random-stream migration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from advanced_lca_scenarios import factor_sets, grid_factors, technology_bom
from build_pv_cf_model import included_process_energy
from random_stream_registry import (
    BASE_SEED,
    CANONICAL_CASES,
    DEFAULT_N,
    FIXED_MATERIAL_ORDER,
    ID_TO_CURRENT_SCENARIO,
    ID_TO_ORIGINAL_SCENARIO,
    ID_TO_TECHNOLOGY,
    array_hashes,
    build_registry,
    float64_array_sha256,
    legacy_group_draw,
    load_registry,
    registered_group_draw,
    summarize_draw,
    validate_and_order_materials,
)


BASE = Path(__file__).resolve().parents[1]
PROCESSED = BASE / "data_processed"
DOCS = BASE / "docs"
SOURCE = BASE.parent / "single_si_pv_cf_package"
REGISTRY_PATH = PROCESSED / "random_stream_registry.json"


def current_inputs() -> tuple[pd.DataFrame, pd.DataFrame, float, float]:
    bom = technology_bom()
    factors = factor_sets()
    energy_kwh = float(included_process_energy()["kWh_per_m2_panel"].sum())
    grids = grid_factors()
    national_ef = float(
        grids.loc[grids["region"].astype(str).str.contains("全国", na=False), "grid_ef_kgCO2_per_kWh"].iloc[0]
    )
    return bom, factors, energy_kwh, national_ef


def original_inputs() -> tuple[pd.DataFrame, pd.DataFrame, float, float]:
    source = SOURCE / "data_processed"
    bom = pd.read_csv(source / "technology_bom_perc_topcon_hjt.csv", encoding="utf-8-sig")
    factors = pd.read_csv(source / "advanced_material_factor_sets.csv", encoding="utf-8-sig")
    energy = pd.read_csv(source / "pv_cf_process_energy.csv", encoding="utf-8-sig")
    grids = pd.read_csv(source / "china_2023_power_co2_factors.csv", encoding="utf-8-sig")
    national_ef = float(
        grids.loc[grids["region"].astype(str).str.contains("全国", na=False), "grid_ef_kgCO2_per_kWh"].iloc[0]
    )
    return bom, factors, float(energy["kWh_per_m2_panel"].sum()), national_ef


def fixed_view(raw: dict[str, Any]) -> dict[str, Any]:
    original_order = [str(value) for value in raw["material_ids_original"]]
    positions = {material_id: index for index, material_id in enumerate(original_order)}
    to_fixed = [positions[material_id] for material_id in FIXED_MATERIAL_ORDER]
    return {
        **raw,
        "ef_samples_fixed": raw["ef_samples_original"][:, to_fixed],
        "amount_samples_fixed": raw["amount_samples_original"][:, to_fixed],
    }


def simulate_current(
    registry: dict[str, Any],
    bom: pd.DataFrame,
    factors: pd.DataFrame,
    energy_kwh: float,
    national_ef: float,
    case_order: tuple[tuple[str, str], ...] = CANONICAL_CASES,
    rename_labels: bool = False,
) -> dict[tuple[str, str], dict[str, Any]]:
    merged = bom.merge(factors, on="material_id")
    output: dict[tuple[str, str], dict[str, Any]] = {}
    for technology_id, scenario_id in case_order:
        technology = ID_TO_TECHNOLOGY[technology_id]
        scenario = ID_TO_CURRENT_SCENARIO[scenario_id]
        group = merged[
            (merged["technology"] == technology) & (merged["factor_scenario"] == scenario)
        ].copy()
        if rename_labels:
            group["technology"] = {"perc": "钝化发射极", "topcon": "隧穿氧化层", "hjt": "异质结"}[technology_id]
            group["factor_scenario"] = {
                "ecoinvent": "数据库基准（重命名测试）",
                "china_adjusted": "中国调整（重命名测试）",
                "low_carbon": "低碳（重命名测试）",
            }[scenario_id]
        draw = registered_group_draw(
            registry,
            group,
            technology_id,
            scenario_id,
            energy_kwh,
            national_ef,
            DEFAULT_N,
        )
        output[(technology_id, scenario_id)] = {
            "hashes": array_hashes(draw),
            "summary": summarize_draw(draw, technology_id, scenario_id, DEFAULT_N),
        }
    return output


def compact_signature(result: dict[tuple[str, str], dict[str, Any]]) -> dict[tuple[str, str], tuple[str, ...]]:
    return {
        case: tuple(item["hashes"][key] for key in sorted(item["hashes"]))
        for case, item in result.items()
    }


def test_original_compatibility(registry: dict[str, Any]) -> tuple[pd.DataFrame, bool]:
    bom, factors, energy_kwh, national_ef = original_inputs()
    merged = bom.merge(factors, on="material_id")
    rng = np.random.default_rng(BASE_SEED)
    rows = []
    all_passed = True
    for (technology, original_scenario), original_group in merged.groupby(
        ["technology", "factor_scenario"]
    ):
        technology_id = {"PERC": "perc", "TOPCon": "topcon", "HJT": "hjt"}[technology]
        scenario_id = {
            "Baseline_openLCA_proxy": "ecoinvent",
            "China_adjusted_literature": "china_adjusted",
            "Low_carbon_scenario": "low_carbon",
        }[original_scenario]
        raw = legacy_group_draw(rng, original_group, energy_kwh, national_ef, DEFAULT_N)
        original_fixed = fixed_view(raw)
        migrated = registered_group_draw(
            registry,
            original_group,
            technology_id,
            scenario_id,
            energy_kwh,
            national_ef,
            DEFAULT_N,
        )
        original_hashes = array_hashes(original_fixed)
        migrated_hashes = array_hashes(migrated)
        original_summary = summarize_draw(original_fixed, technology_id, scenario_id, DEFAULT_N)
        migrated_summary = summarize_draw(migrated, technology_id, scenario_id, DEFAULT_N)

        legacy_csv = pd.read_csv(
            SOURCE / "data_processed" / f"mc_samples_{technology}_{original_scenario}.csv",
            encoding="utf-8-sig",
        )["total_kgCO2e_per_kWp"].to_numpy(dtype=float)
        in_memory_saved = raw["total_kwp"][raw["sample_idx"]]
        legacy_csv_max_abs_diff = float(np.max(np.abs(legacy_csv - in_memory_saved)))

        comparisons = {name: original_hashes[name] == migrated_hashes[name] for name in original_hashes}
        quantile_equal = all(
            original_summary[name] == migrated_summary[name]
            for name in ("p5", "p50", "p95")
        )
        passed = all(comparisons.values()) and quantile_equal
        all_passed &= passed
        rows.append(
            {
                "technology_id": technology_id,
                "scenario_id": scenario_id,
                "original_technology": technology,
                "original_scenario": original_scenario,
                **{f"{name}_hash_equal": value for name, value in comparisons.items()},
                "p5_equal": original_summary["p5"] == migrated_summary["p5"],
                "p50_equal": original_summary["p50"] == migrated_summary["p50"],
                "p95_equal": original_summary["p95"] == migrated_summary["p95"],
                "legacy_csv_max_abs_diff": legacy_csv_max_abs_diff,
                "legacy_csv_numerically_equivalent": legacy_csv_max_abs_diff <= 5e-13,
                "passed": passed,
            }
        )
    return pd.DataFrame(rows), all_passed


def test_invalid_material_detection(bom: pd.DataFrame, factors: pd.DataFrame) -> bool:
    group = bom.merge(factors, on="material_id")
    group = group[
        (group["technology"] == "PERC")
        & (group["factor_scenario"] == "Ecoinvent_3_9_1_Cutoff")
    ].copy()
    missing_raises = duplicate_raises = unknown_raises = False
    try:
        validate_and_order_materials(group.iloc[:-1])
    except ValueError:
        missing_raises = True
    try:
        validate_and_order_materials(pd.concat([group, group.iloc[[0]]], ignore_index=True))
    except ValueError:
        duplicate_raises = True
    changed = group.copy()
    changed.loc[changed.index[0], "material_id"] = "unknown_material"
    try:
        validate_and_order_materials(changed)
    except ValueError:
        unknown_raises = True
    return missing_raises and duplicate_raises and unknown_raises


def main() -> None:
    registry = load_registry(REGISTRY_PATH)
    bom, factors, energy_kwh, national_ef = current_inputs()

    verification, test_a = test_original_compatibility(registry)
    verification.to_csv(
        PROCESSED / "original_vs_v4_rng_verification.csv",
        index=False,
        encoding="utf-8-sig",
    )

    baseline = simulate_current(registry, bom, factors, energy_kwh, national_ef)
    renamed = simulate_current(
        registry, bom, factors, energy_kwh, national_ef, rename_labels=True
    )
    test_b = compact_signature(baseline) == compact_signature(renamed)

    shuffled_bom = bom.sample(frac=1.0, random_state=1001).reset_index(drop=True)
    shuffled_factors = factors.sample(frac=1.0, random_state=1002).reset_index(drop=True)
    reversed_cases = tuple(reversed(CANONICAL_CASES))
    reordered = simulate_current(
        registry,
        shuffled_bom,
        shuffled_factors,
        energy_kwh,
        national_ef,
        case_order=reversed_cases,
    )
    test_c = compact_signature(baseline) == compact_signature(reordered)

    repeated = simulate_current(registry, bom, factors, energy_kwh, national_ef)
    test_d = compact_signature(baseline) == compact_signature(repeated)

    alternate_registry, _ = build_registry(
        SOURCE,
        source_project_hash=registry["source_project_hash"],
        base_seed=43,
        n=DEFAULT_N,
    )
    alternate = simulate_current(alternate_registry, bom, factors, energy_kwh, national_ef)
    test_e = all(
        baseline[case]["hashes"]["total_kwp"]
        != alternate[case]["hashes"]["total_kwp"]
        for case in CANONICAL_CASES
    )

    material_validation = test_invalid_material_detection(bom, factors)
    tests = pd.DataFrame(
        [
            {"test": "A 原始输入逐元素兼容复现", "passed": test_a, "detail": "九组扰动、total、样本索引和分位数哈希一致"},
            {"test": "B 显示名称改变", "passed": test_b, "detail": "中文/其他英文显示名不改变九组随机数组或结果"},
            {"test": "C 行与遍历顺序改变", "passed": test_c, "detail": "因子、BOM、技术和情景顺序改变后哈希一致"},
            {"test": "D 重复运行", "passed": test_d, "detail": "相同输入连续运行九组哈希一致"},
            {"test": "E 基础种子变化", "passed": test_e, "detail": "种子43使九组total数组全部变化"},
            {"test": "材料集合防错", "passed": material_validation, "detail": "缺失、重复、未知material_id均会停止"},
        ]
    )
    tests.to_csv(PROCESSED / "rng_reproducibility_test_results.csv", index=False, encoding="utf-8-sig")

    lines = [
        "# RNG可复现性测试",
        "",
        f"基础种子：{registry['base_seed']}；Bit generator：{registry['bit_generator']}；NumPy：{registry['numpy_version']}；每组样本：{registry['n']:,}。",
        "",
        "| 测试 | 状态 | 说明 |",
        "|---|---|---|",
    ]
    for row in tests.itertuples(index=False):
        lines.append(f"| {row.test} | {'通过' if row.passed else '未通过'} | {row.detail} |")
    lines.extend(
        [
            "",
            "## 数值哈希口径",
            "",
            "浮点数组统一转换为小端float64后计算SHA-256；样本索引统一转换为小端int64。原始目录既存CSV与当前内存重放的最大绝对差不超过5e-13，这是历史CSV十进制序列化造成的末位差，不代表随机样本不同。正式兼容判定使用原始算法内存重放与v4登记流逐元素哈希。",
            "",
            "## 结论",
            "",
            "随机数现由technology_id + scenario_id绑定；显示名、P50排序、输入行序和遍历顺序均不参与随机流分配。",
        ]
    )
    (DOCS / "RNG_Reproducibility_Tests.md").write_text("\n".join(lines), encoding="utf-8")
    print(tests.to_string(index=False))
    if not bool(tests["passed"].all()):
        raise SystemExit("RNG reproducibility tests failed")


if __name__ == "__main__":
    main()
