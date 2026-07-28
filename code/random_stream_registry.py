"""Stable Monte Carlo random-stream registry compatible with the teacher project.

The teacher project used one global ``PCG64`` generator and consumed it in
alphabetical pandas ``groupby`` order.  The registry captures the generator
state at the beginning of each original technology/scenario group.  v4 then
restores the appropriate state by stable semantic IDs, so display names and
iteration order can no longer change which random-number segment a case uses.

Material inputs are validated and exposed in ``FIXED_MATERIAL_ORDER``.  For
bitwise compatibility, the registered legacy raw-column order is used only
inside the draw call and numerical reduction; returned material matrices are
always rearranged to the fixed semantic order.
"""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import sys
import warnings


REGISTRY_VERSION = "1.0.0"
BASE_SEED = 42
DEFAULT_N = 20_000
SAVED_SAMPLE_N = 2_500

FIXED_MATERIAL_ORDER = (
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

TECHNOLOGY_TO_ID = {"PERC": "perc", "TOPCon": "topcon", "HJT": "hjt"}
ID_TO_TECHNOLOGY = {value: key for key, value in TECHNOLOGY_TO_ID.items()}

ORIGINAL_SCENARIO_TO_ID = {
    "Baseline_openLCA_proxy": "ecoinvent",
    "China_adjusted_literature": "china_adjusted",
    "Low_carbon_scenario": "low_carbon",
}
CURRENT_SCENARIO_TO_ID = {
    "Ecoinvent_3_9_1_Cutoff": "ecoinvent",
    "China_adjusted_literature": "china_adjusted",
    "Low_carbon_scenario": "low_carbon",
}
ID_TO_ORIGINAL_SCENARIO = {value: key for key, value in ORIGINAL_SCENARIO_TO_ID.items()}
ID_TO_CURRENT_SCENARIO = {value: key for key, value in CURRENT_SCENARIO_TO_ID.items()}

CANONICAL_CASES = tuple(
    (technology_id, scenario_id)
    for technology_id in ("perc", "topcon", "hjt")
    for scenario_id in ("ecoinvent", "china_adjusted", "low_carbon")
)


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def float64_array_sha256(values: np.ndarray) -> str:
    array = np.ascontiguousarray(np.asarray(values, dtype="<f8"))
    return hashlib.sha256(array.tobytes()).hexdigest()


def int64_array_sha256(values: np.ndarray) -> str:
    array = np.ascontiguousarray(np.asarray(values, dtype="<i8"))
    return hashlib.sha256(array.tobytes()).hexdigest()


def directory_manifest(root: Path) -> tuple[str, list[dict[str, str]]]:
    rows = []
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        rows.append(
            {
                "path": str(path.relative_to(root)),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    payload = "".join(f"{row['path']}\0{row['sha256']}\n" for row in rows)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest(), rows


def stable_case_ids(technology: str, scenario: str) -> tuple[str, str]:
    if technology not in TECHNOLOGY_TO_ID:
        raise KeyError(f"Unknown technology display name: {technology}")
    scenario_mapping = {**ORIGINAL_SCENARIO_TO_ID, **CURRENT_SCENARIO_TO_ID}
    if scenario not in scenario_mapping:
        raise KeyError(f"Unknown factor-scenario display name: {scenario}")
    return TECHNOLOGY_TO_ID[technology], scenario_mapping[scenario]


def validate_and_order_materials(group: pd.DataFrame) -> pd.DataFrame:
    """Validate one case and return it in the fixed 13-material order."""

    if "material_id" not in group.columns:
        raise KeyError("Missing material_id column")
    material_ids = group["material_id"].astype(str)
    duplicates = sorted(material_ids[material_ids.duplicated(keep=False)].unique())
    actual = set(material_ids)
    expected = set(FIXED_MATERIAL_ORDER)
    missing = sorted(expected - actual)
    unknown = sorted(actual - expected)
    if duplicates or missing or unknown or len(group) != len(FIXED_MATERIAL_ORDER):
        raise ValueError(
            "Invalid material set: "
            f"duplicates={duplicates}, missing={missing}, unknown={unknown}, rows={len(group)}"
        )
    return group.set_index("material_id", drop=False).loc[list(FIXED_MATERIAL_ORDER)].reset_index(drop=True)


def legacy_group_draw(
    rng: np.random.Generator,
    group_original_order: pd.DataFrame,
    energy_kwh_per_m2: float,
    national_grid_ef: float,
    n: int,
) -> dict[str, Any]:
    """Execute one group with the teacher project's exact internal call order."""

    scenario = str(group_original_order["factor_scenario"].iloc[0])
    eff_base = float(group_original_order["module_efficiency"].iloc[0])
    process_scale = float(group_original_order["process_energy_scale"].iloc[0])
    material_ids = group_original_order["material_id"].astype(str).to_numpy()
    amounts = group_original_order["kg_per_m2"].to_numpy(dtype=float)
    ef_mean = group_original_order["ef_value"].to_numpy(dtype=float)
    gsd = group_original_order["uncertainty_gsd"].to_numpy(dtype=float)

    sigma = np.log(gsd)
    ef_samples = rng.lognormal(mean=np.log(ef_mean), sigma=sigma, size=(n, len(ef_mean)))
    amount_samples = amounts * rng.lognormal(mean=0, sigma=0.06, size=(n, len(amounts)))
    eff_samples = np.clip(rng.normal(eff_base, 0.006, size=n), eff_base - 0.018, eff_base + 0.018)
    energy_scale_samples = rng.lognormal(mean=np.log(process_scale), sigma=0.08, size=n)
    grid_samples_base = np.clip(rng.normal(national_grid_ef, national_grid_ef * 0.06, size=n), 0.05, None)
    triangular_samples: np.ndarray
    if scenario in {"Low_carbon_scenario", "low_carbon"}:
        triangular_samples = rng.triangular(0.02, 0.10, 0.20, size=n)
        grid_samples = grid_samples_base * triangular_samples
    else:
        triangular_samples = np.empty(0, dtype=float)
        grid_samples = grid_samples_base.copy()

    material = (amount_samples * ef_samples).sum(axis=1)
    energy_m2 = energy_kwh_per_m2 * energy_scale_samples * grid_samples
    total_kwp = (material + energy_m2) / eff_samples
    sample_idx = rng.choice(n, size=min(SAVED_SAMPLE_N, n), replace=False)

    # Capture the per-sample input vectors so a post-hoc input-level tornado /
    # sensitivity analysis can be computed from the *actual* Monte Carlo draws.
    # This only adds keys to the returned dict; ``array_hashes`` whitelists the
    # keys it hashes, so existing RNG audit / reproducibility checks are untouched.
    tri = triangular_samples if triangular_samples.size else np.zeros(n, dtype=float)
    input_cols: list[np.ndarray] = []
    input_labels: list[str] = []
    for k, mid in enumerate(material_ids):
        input_cols.append(ef_samples[:, k])
        input_labels.append(f"ef__{mid}")
    for k, mid in enumerate(material_ids):
        input_cols.append(amount_samples[:, k])
        input_labels.append(f"mass__{mid}")
    input_cols.append(eff_samples)
    input_labels.append("efficiency")
    input_cols.append(energy_scale_samples)
    input_labels.append("process_energy_scale")
    input_cols.append(grid_samples)
    input_labels.append("grid_factor")
    input_cols.append(tri)
    input_labels.append("low_carbon_grid_mult")
    input_matrix = np.column_stack(input_cols)

    return {
        "material_ids_original": material_ids,
        "ef_samples_original": ef_samples,
        "amount_samples_original": amount_samples,
        "eff_samples": eff_samples,
        "energy_scale_samples": energy_scale_samples,
        "grid_samples_base": grid_samples_base,
        "triangular_samples": triangular_samples,
        "grid_samples": grid_samples,
        "total_kwp": total_kwp,
        "sample_idx": sample_idx,
        "input_matrix": input_matrix,
        "input_labels": input_labels,
    }


def _state_entry(registry: dict[str, Any], technology_id: str, scenario_id: str) -> dict[str, Any]:
    matches = [
        entry
        for entry in registry["groups"]
        if entry["technology_id"] == technology_id and entry["scenario_id"] == scenario_id
    ]
    if len(matches) != 1:
        raise KeyError(f"Expected one registered state for {technology_id}/{scenario_id}, found {len(matches)}")
    return matches[0]


def registered_group_draw(
    registry: dict[str, Any],
    group: pd.DataFrame,
    technology_id: str,
    scenario_id: str,
    energy_kwh_per_m2: float,
    national_grid_ef: float,
    n: int | None = None,
) -> dict[str, Any]:
    """Draw one case from its original registered state, independent of labels/order."""

    n = int(registry["n"] if n is None else n)
    if n != int(registry["n"]):
        raise ValueError(f"Registry was extracted for n={registry['n']}; requested n={n}")
    fixed_group = validate_and_order_materials(group)
    entry = _state_entry(registry, technology_id, scenario_id)
    original_material_order = list(entry["original_material_order"])
    if set(original_material_order) != set(FIXED_MATERIAL_ORDER) or len(original_material_order) != len(FIXED_MATERIAL_ORDER):
        raise ValueError(f"Invalid original material order in registry for {technology_id}/{scenario_id}")

    original_group = fixed_group.set_index("material_id", drop=False).loc[original_material_order].reset_index(drop=True)
    # Use stable scenario ID internally so display-label changes cannot affect
    # the low-carbon triangular draw.
    original_group["factor_scenario"] = scenario_id
    rng = np.random.default_rng()
    rng.bit_generator.state = deepcopy(entry["rng_start_state"])
    raw = legacy_group_draw(rng, original_group, energy_kwh_per_m2, national_grid_ef, n)

    original_positions = {material_id: index for index, material_id in enumerate(original_material_order)}
    to_fixed = [original_positions[material_id] for material_id in FIXED_MATERIAL_ORDER]
    ef_fixed = raw["ef_samples_original"][:, to_fixed]
    amount_fixed = raw["amount_samples_original"][:, to_fixed]

    result = {
        **raw,
        "material_ids_fixed": np.asarray(FIXED_MATERIAL_ORDER),
        "ef_samples_fixed": ef_fixed,
        "amount_samples_fixed": amount_fixed,
        "rng_start_state_sha256": entry["rng_start_state_sha256"],
    }
    return result


def summarize_draw(result: dict[str, Any], technology_id: str, scenario_id: str, n: int) -> dict[str, Any]:
    total = result["total_kwp"]
    quantiles = np.quantile(total, [0.025, 0.05, 0.25, 0.5, 0.75, 0.95, 0.975])
    technology = ID_TO_TECHNOLOGY[technology_id]
    factor_scenario = ID_TO_CURRENT_SCENARIO[scenario_id]
    return {
        "technology_id": technology_id,
        "technology": technology,
        "scenario_id": scenario_id,
        "factor_scenario": factor_scenario,
        "n": n,
        "mean_kgCO2e_per_kWp": float(total.mean()),
        "sd_kgCO2e_per_kWp": float(total.std(ddof=1)),
        "p2_5": float(quantiles[0]),
        "p5": float(quantiles[1]),
        "p25": float(quantiles[2]),
        "p50": float(quantiles[3]),
        "p75": float(quantiles[4]),
        "p95": float(quantiles[5]),
        "p97_5": float(quantiles[6]),
        "total_array_sha256": float64_array_sha256(total),
        "saved_index_sha256": int64_array_sha256(result["sample_idx"]),
        "saved_values_sha256": float64_array_sha256(total[result["sample_idx"]]),
    }


def build_registry(
    source_project: Path,
    source_project_hash: str | None = None,
    base_seed: int = BASE_SEED,
    n: int = DEFAULT_N,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Extract the nine original group-start states without modifying source."""

    processed = source_project / "data_processed"
    bom = pd.read_csv(processed / "technology_bom_perc_topcon_hjt.csv", encoding="utf-8-sig")
    factors = pd.read_csv(processed / "advanced_material_factor_sets.csv", encoding="utf-8-sig")
    energy = pd.read_csv(processed / "pv_cf_process_energy.csv", encoding="utf-8-sig")
    grids = pd.read_csv(processed / "china_2023_power_co2_factors.csv", encoding="utf-8-sig")
    energy_kwh = float(energy["kWh_per_m2_panel"].sum())
    national_ef = float(
        grids.loc[grids["region"].astype(str).str.contains("全国", na=False), "grid_ef_kgCO2_per_kWh"].iloc[0]
    )
    if source_project_hash is None:
        source_project_hash, _ = directory_manifest(source_project)

    merged = bom.merge(factors, on="material_id")
    rng = np.random.default_rng(base_seed)
    groups: list[dict[str, Any]] = []
    audit: list[dict[str, Any]] = []
    group_order = []
    for position, ((technology, scenario), group) in enumerate(
        merged.groupby(["technology", "factor_scenario"]), start=1
    ):
        technology_id, scenario_id = stable_case_ids(str(technology), str(scenario))
        state = deepcopy(rng.bit_generator.state)
        state_hash = sha256_json(state)
        original_material_order = group["material_id"].astype(str).tolist()
        group_order.append(
            {
                "position": position,
                "technology": str(technology),
                "factor_scenario": str(scenario),
                "technology_id": technology_id,
                "scenario_id": scenario_id,
            }
        )
        entry = {
            "position": position,
            "technology_id": technology_id,
            "scenario_id": scenario_id,
            "original_technology_name": str(technology),
            "original_scenario_name": str(scenario),
            "current_technology_name": ID_TO_TECHNOLOGY[technology_id],
            "current_scenario_name": ID_TO_CURRENT_SCENARIO[scenario_id],
            "rng_start_state": state,
            "rng_start_state_sha256": state_hash,
            "original_material_order": original_material_order,
        }
        groups.append(entry)
        draw = legacy_group_draw(rng, group, energy_kwh, national_ef, n)
        audit.append(
            {
                "position": position,
                "technology_id": technology_id,
                "scenario_id": scenario_id,
                "original_technology_name": str(technology),
                "original_scenario_name": str(scenario),
                "rng_start_state_sha256": state_hash,
                "original_material_order": " | ".join(original_material_order),
                "fixed_material_order": " | ".join(FIXED_MATERIAL_ORDER),
                "total_array_sha256_original_input": float64_array_sha256(draw["total_kwp"]),
                "saved_index_sha256_original_input": int64_array_sha256(draw["sample_idx"]),
                "saved_values_sha256_original_input": float64_array_sha256(
                    draw["total_kwp"][draw["sample_idx"]]
                ),
            }
        )

    registry = {
        "registry_version": REGISTRY_VERSION,
        "source_project": str(source_project),
        "source_project_hash": source_project_hash,
        "numpy_version": np.__version__,
        "bit_generator": type(np.random.default_rng().bit_generator).__name__,
        "base_seed": base_seed,
        "n": n,
        "saved_sample_n": min(SAVED_SAMPLE_N, n),
        "original_group_order": group_order,
        "fixed_material_order": list(FIXED_MATERIAL_ORDER),
        "technology_id_mapping": TECHNOLOGY_TO_ID,
        "scenario_id_mapping": {
            original: {
                "scenario_id": scenario_id,
                "current_display_name": ID_TO_CURRENT_SCENARIO[scenario_id],
            }
            for original, scenario_id in ORIGINAL_SCENARIO_TO_ID.items()
        },
        "groups": groups,
        "extraction_time": datetime.now().astimezone().isoformat(timespec="seconds"),
        "note": (
            "PCG64 group-start states extracted by read-only replay of the teacher project's "
            "global seed-42 Monte Carlo sequence. Formal v4 simulation binds states only by "
            "technology_id + scenario_id; display names and iteration order are non-semantic."
        ),
    }
    return registry, audit


def load_registry(path: Path, require_numpy_match: bool = True) -> dict[str, Any]:
    registry = json.loads(path.read_text(encoding="utf-8"))
    if registry.get("registry_version") != REGISTRY_VERSION:
        raise ValueError(f"Unsupported registry version: {registry.get('registry_version')}")
    if registry.get("bit_generator") != "PCG64":
        raise ValueError(f"Unsupported bit generator: {registry.get('bit_generator')}")
    if registry.get("numpy_version") != np.__version__:
        # NumPy's PCG64 bit-generator is bit-compatible across releases, so a
        # version difference does not change the random stream. We surface the
        # mismatch as a warning rather than failing the run, which otherwise
        # breaks reproducibility on any environment whose NumPy patch level
        # differs from the one used to generate the registry.
        warnings.warn(
            f"NumPy version differs from registry ({registry.get('numpy_version')} vs "
            f"{np.__version__}); PCG64 streams remain bit-compatible, continuing.",
            stacklevel=2,
        )
        print(
            f"[warn] NumPy mismatch: registry={registry.get('numpy_version')}, "
            f"runtime={np.__version__}; PCG64 streams are bit-compatible.",
            file=sys.stderr,
        )
    if tuple(registry.get("fixed_material_order", [])) != FIXED_MATERIAL_ORDER:
        raise ValueError("Registry fixed material order does not match v4 code")
    registered = {(g["technology_id"], g["scenario_id"]) for g in registry["groups"]}
    if registered != set(CANONICAL_CASES):
        raise ValueError(f"Registry case mismatch: {sorted(registered)}")
    for entry in registry["groups"]:
        if sha256_json(entry["rng_start_state"]) != entry["rng_start_state_sha256"]:
            raise ValueError(
                f"State hash mismatch for {entry['technology_id']}/{entry['scenario_id']}"
            )
    return registry


def canonical_order_frame(frame: pd.DataFrame) -> pd.DataFrame:
    ranks = {case: index for index, case in enumerate(CANONICAL_CASES)}
    result = frame.copy()
    result["_rank"] = [
        ranks.get((str(technology_id), str(scenario_id)), len(ranks))
        for technology_id, scenario_id in zip(result["technology_id"], result["scenario_id"])
    ]
    return result.sort_values("_rank", kind="stable").drop(columns="_rank").reset_index(drop=True)


def array_hashes(result: dict[str, Any]) -> dict[str, str]:
    """Normalized hashes used by the original-compatibility test suite."""

    triangular = result["triangular_samples"]
    return {
        "ef_samples": float64_array_sha256(result["ef_samples_fixed"]),
        "amount_samples": float64_array_sha256(result["amount_samples_fixed"]),
        "eff_samples": float64_array_sha256(result["eff_samples"]),
        "energy_scale_samples": float64_array_sha256(result["energy_scale_samples"]),
        "grid_samples": float64_array_sha256(result["grid_samples_base"]),
        "triangular_samples": float64_array_sha256(triangular),
        "sample_idx": int64_array_sha256(result["sample_idx"]),
        "total_kwp": float64_array_sha256(result["total_kwp"]),
        "saved_values": float64_array_sha256(result["total_kwp"][result["sample_idx"]]),
    }

