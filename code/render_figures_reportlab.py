#!/usr/bin/env python3
"""Render v4 RNG-stabilized figures without Matplotlib.

The script intentionally reads the model's generated CSV files.  It therefore
belongs at the end of the calculation chain, after ``build_pv_cf_model.py``,
``collect_extended_datasets.py`` and ``advanced_lca_scenarios.py``.  PDFs are
drawn as vectors with ReportLab and macOS ``sips`` creates 300 dpi PNG copies.

By default, PDFs and PNGs are written to the dedicated v4 verification
directory and carry a stage watermark.  ``--final`` removes all stage marks;
``--output-dir`` allows clean files to be rendered and checked before they
replace the canonical project figures.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
import subprocess
from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab import rl_config
from reportlab.pdfgen import canvas

# Produce byte-identical PDFs across runs: suppress timestamps, creator and
# other volatile metadata so that re-rendering never breaks SHA256 comparisons.
rl_config.invariant = 1

from scenario_ordering import FACTOR_SCENARIO_ORDER, TECHNOLOGY_ORDER, sort_technology_scenarios
from project_utils import NATIONAL_GRID_EF
from runtime_paths import (
    PROCESSED as RUN_PROCESSED,
    RUN_FIGURES,
    add_run_dir_argument,
)


PROCESSED = RUN_PROCESSED
FIGURES = RUN_FIGURES / "all"
FIGURES.mkdir(parents=True, exist_ok=True)
MC_SAMPLE_DIR = PROCESSED / "monte_carlo_samples_v4"
FINAL_MODE = False

PT = 72.0
FONT = "Helvetica"
BOLD = "Helvetica-Bold"
TEXT = colors.HexColor("#2b2b2b")
GRID = colors.HexColor("#e8e8e8")
AXIS = colors.HexColor("#353535")
INTERIM_LABEL = "RNG-stabilized v4 result - not a final paper figure"

ROMAN = {
    "全国": "China avg.", "北京": "Beijing", "天津": "Tianjin", "河北": "Hebei",
    "山西": "Shanxi", "内蒙古": "Inner Mongolia", "辽宁": "Liaoning", "吉林": "Jilin",
    "黑龙江": "Heilongjiang", "上海": "Shanghai", "江苏": "Jiangsu", "浙江": "Zhejiang",
    "安徽": "Anhui", "福建": "Fujian", "江西": "Jiangxi", "山东": "Shandong",
    "河南": "Henan", "湖北": "Hubei", "湖南": "Hunan", "广东": "Guangdong",
    "广西": "Guangxi", "海南": "Hainan", "重庆": "Chongqing", "四川": "Sichuan",
    "贵州": "Guizhou", "云南": "Yunnan", "陕西": "Shaanxi", "甘肃": "Gansu",
    "青海": "Qinghai", "宁夏": "Ningxia", "新疆": "Xinjiang", "西藏": "Tibet",
}

MATERIAL_LABELS = {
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
    "other_materials": "Other materials",
}

MATERIAL_COLORS = {
    "silicon_pv_mix": "#66c2a5",
    "pvf": "#d95f9f",
    "aluminium_alloy_frame": "#fc8d62",
    "solar_glass": "#8da0cb",
    "eva": "#e78ac3",
    "silver": "#a6d854",
    "other_materials": "#c7c7c7",
}

CURRENT_FACTOR_SCENARIOS = {
    "Ecoinvent_3_9_1_Cutoff",
    "China_adjusted_literature",
    "Low_carbon_scenario",
}


def read_csv(name: str) -> pd.DataFrame:
    path = PROCESSED / name
    if not path.exists():
        raise FileNotFoundError(f"Required model output is missing: {path}")
    return pd.read_csv(path, encoding="utf-8-sig")


def scenario_order(values: Iterable[str]) -> list[str]:
    available = list(dict.fromkeys(str(v) for v in values))
    preferred = [
        FACTOR_SCENARIO_ORDER[0],
        "Baseline_openLCA_proxy",
        *FACTOR_SCENARIO_ORDER[1:],
    ]
    ordered = [x for x in preferred if x in available]
    return ordered + [x for x in available if x not in ordered]


def scenario_label(value: str, multiline: bool = False) -> str:
    labels = {
        "Ecoinvent_3_9_1_Cutoff": "Ecoinvent 3.9.1\nCutoff",
        "Baseline_openLCA_proxy": "Baseline\n(openLCA proxy)",
        "China_adjusted_literature": "China-adjusted\n(literature)",
        "Low_carbon_scenario": "Low-carbon\nmaterials+power",
    }
    label = labels.get(value, value.replace("_", " "))
    return label if multiline else label.replace("\n", " ")


def rgb(hex_value: str) -> colors.Color:
    return colors.HexColor(hex_value)


def mix(a: str | colors.Color, b: str | colors.Color, t: float) -> colors.Color:
    ca = rgb(a) if isinstance(a, str) else a
    cb = rgb(b) if isinstance(b, str) else b
    t = float(np.clip(t, 0.0, 1.0))
    return colors.Color(
        ca.red + (cb.red - ca.red) * t,
        ca.green + (cb.green - ca.green) * t,
        ca.blue + (cb.blue - ca.blue) * t,
    )


def palette_color(t: float, stops: Sequence[str]) -> colors.Color:
    t = float(np.clip(t, 0.0, 1.0))
    if len(stops) == 1:
        return rgb(stops[0])
    position = t * (len(stops) - 1)
    left = min(int(position), len(stops) - 2)
    return mix(stops[left], stops[left + 1], position - left)


def set_stroke(c: canvas.Canvas, color: colors.Color = AXIS, width: float = 0.7) -> None:
    c.setStrokeColor(color)
    c.setLineWidth(width)


def text_lines(
    c: canvas.Canvas,
    x: float,
    y: float,
    value: object,
    size: float = 8,
    font: str = FONT,
    align: str = "left",
    leading: float | None = None,
    color: colors.Color = TEXT,
) -> None:
    lines = str(value).split("\n")
    leading = leading or size * 1.18
    c.setFillColor(color)
    c.setFont(font, size)
    for i, line in enumerate(lines):
        yy = y - i * leading
        if align == "center":
            c.drawCentredString(x, yy, line)
        elif align == "right":
            c.drawRightString(x, yy, line)
        else:
            c.drawString(x, yy, line)


def title(c: canvas.Canvas, width: float, height: float, value: str, size: float = 13) -> None:
    text_lines(c, width / 2, height - 25, value, size=size, font=BOLD, align="center")


def rotated_text(c: canvas.Canvas, x: float, y: float, value: str, angle: float, size: float = 7) -> None:
    c.saveState()
    c.translate(x, y)
    c.rotate(angle)
    text_lines(c, 0, 0, value, size=size, align="right")
    c.restoreState()


def nice_ticks(vmin: float, vmax: float, count: int = 5) -> np.ndarray:
    if not np.isfinite(vmin + vmax) or vmax <= vmin:
        return np.array([vmin])
    raw = (vmax - vmin) / max(count, 1)
    power = 10 ** np.floor(np.log10(raw))
    scaled = raw / power
    step = (1 if scaled <= 1 else 2 if scaled <= 2 else 2.5 if scaled <= 2.5 else 5 if scaled <= 5 else 10) * power
    first = np.ceil(vmin / step) * step
    return np.arange(first, vmax + step * 0.25, step)


def draw_x_axis(
    c: canvas.Canvas,
    x: float,
    y: float,
    w: float,
    h: float,
    vmin: float,
    vmax: float,
    label: str,
    grid: bool = True,
    fmt: Callable[[float], str] | None = None,
) -> Callable[[float], float]:
    fmt = fmt or (lambda v: f"{v:g}")
    scale = lambda value: x + (float(value) - vmin) / (vmax - vmin) * w
    ticks = nice_ticks(vmin, vmax, 5)
    for tick in ticks:
        xx = scale(tick)
        if grid:
            set_stroke(c, GRID, 0.6)
            c.line(xx, y, xx, y + h)
        text_lines(c, xx, y - 13, fmt(float(tick)), 7.2, align="center")
    set_stroke(c)
    c.line(x, y, x + w, y)
    text_lines(c, x + w / 2, y - 28, label, 9, align="center")
    return scale


def draw_y_axis_label(c: canvas.Canvas, x: float, y: float, value: str, size: float = 9) -> None:
    c.saveState()
    c.translate(x, y)
    c.rotate(90)
    text_lines(c, 0, 0, value, size=size, align="center")
    c.restoreState()


def new_pdf(name: str, inches: tuple[float, float]) -> tuple[canvas.Canvas, Path, float, float]:
    path = FIGURES / f"{name}.pdf"
    width, height = inches[0] * PT, inches[1] * PT
    c = canvas.Canvas(str(path), pagesize=(width, height), pageCompression=1)
    c.setTitle(name)
    author_suffix = "final renderer" if FINAL_MODE else "verification renderer"
    c.setAuthor(f"AIMS v3 reproducibility package / ReportLab {author_suffix}")
    c.setFillColor(colors.white)
    c.rect(0, 0, width, height, stroke=0, fill=1)
    return c, path, width, height


def finish(c: canvas.Canvas) -> None:
    width, height = c._pagesize
    if not FINAL_MODE:
        c.saveState()
        c.setFillColor(rgb("#b86a6a"))
        if hasattr(c, "setFillAlpha"):
            c.setFillAlpha(0.12)
        c.setFont(BOLD, min(width, height) / 19)
        c.translate(width / 2, height / 2)
        c.rotate(24)
        c.drawCentredString(0, 0, "RNG-STABILIZED V4")
        c.restoreState()
        c.setFillColor(rgb("#9c2f2f"))
        c.setFont(BOLD, 7.5)
        c.drawRightString(width - 12, height - 13, INTERIM_LABEL)
    c.showPage()
    c.save()


def pdf_to_png(pdf_path: Path, width_in: float, height_in: float, dpi: int) -> None:
    """Create a raster PNG copy of a vector PDF figure.

    The paper only consumes the PDF; PNG copies are supplementary previews.
    Rendering is done with whatever rasteriser the platform provides so the
    script no longer crashes on non-macOS hosts:
      * macOS with ``/usr/bin/sips`` available -> sips (original behaviour);
      * any host with poppler's ``pdftoppm`` on PATH -> pdftoppm;
      * any host with PyMuPDF (``fitz``) installed -> fitz (typical on Windows);
      * otherwise the PNG copy is skipped with a warning (PDF is unaffected).
    """
    png_path = pdf_path.with_suffix(".png")
    pixel_w = max(1, int(round(width_in * dpi)))
    pixel_h = max(1, int(round(height_in * dpi)))
    if sys.platform == "darwin" and Path("/usr/bin/sips").exists():
        command = [
            "/usr/bin/sips", "-s", "format", "png", "-z", str(pixel_h), str(pixel_w),
            str(pdf_path), "--out", str(png_path),
        ]
        result = subprocess.run(command, check=False, capture_output=True, text=True)
        if result.returncode:
            print(f"[warn] sips failed for {pdf_path.name}; PNG copy skipped", file=sys.stderr)
        return png_path.exists()
    pdftoppm = shutil.which("pdftoppm")
    if pdftoppm:
        result = subprocess.run(
            [pdftoppm, "-r", str(dpi), "-png", str(pdf_path), str(png_path.with_suffix(""))],
            check=False, capture_output=True, text=True,
        )
        if result.returncode == 0 and png_path.exists():
            return True
    try:
        import fitz  # PyMuPDF
    except ImportError:
        fitz = None
    if fitz is not None:
        try:
            zoom = dpi / 72.0
            doc = fitz.open(str(pdf_path))
            page = doc[0]
            pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
            pix.save(str(png_path))
            doc.close()
            if png_path.exists():
                return True
        except Exception as exc:  # noqa: BLE001 - rasteriser is best-effort
            print(f"[warn] PyMuPDF failed for {pdf_path.name}: {exc}", file=sys.stderr)
    print(
        f"[warn] No PDF-to-PNG rasteriser (sips/pdftoppm/PyMuPDF) on this platform; "
        f"skipped PNG copy for {pdf_path.name}. The paper uses the PDF figure.",
        file=sys.stderr,
    )
    return False


def barh_figure(
    name: str,
    labels: Sequence[str],
    values: Sequence[float],
    chart_title: str,
    xlabel: str,
    color: str,
    inches: tuple[float, float],
    value_labels: bool = False,
) -> tuple[Path, tuple[float, float]]:
    c, path, width, height = new_pdf(name, inches)
    title(c, width, height, chart_title)
    left, right, bottom, top = 120, 34, 52, 52
    x, y, w, h = left, bottom, width - left - right, height - bottom - top
    vals = np.asarray(values, dtype=float)
    vmax = max(float(vals.max()) * (1.17 if value_labels else 1.06), 1.0)
    sx = draw_x_axis(c, x, y, w, h, 0.0, vmax, xlabel)
    slot = h / max(len(vals), 1)
    bar_h = slot * 0.66
    for i, (label, value) in enumerate(zip(labels, vals)):
        yy = y + i * slot + (slot - bar_h) / 2
        c.setFillColor(rgb(color))
        c.rect(x, yy, max(0, sx(value) - x), bar_h, stroke=0, fill=1)
        text_lines(c, x - 8, yy + bar_h / 2 - 2.6, label, 7.3, align="right")
        if value_labels:
            text_lines(c, sx(value) + 4, yy + bar_h / 2 - 2.6, f"{value:.1f}", 7.2)
    finish(c)
    return path, inches


def render_scenario_comparison() -> tuple[Path, tuple[float, float]]:
    scenarios = read_csv("pv_cf_scenario_results.csv")
    selected = ["云南", "四川", "全国", "江苏", "新疆", "内蒙古"]
    df = scenarios[scenarios["region"].isin(selected)].sort_values("total_kgCO2e_per_kWp")
    c, path, width, height = new_pdf("scenario_comparison_kgCO2e_per_kWp", (8.2, 4.8))
    title(c, width, height, "Cradle-to-gate carbon footprint under representative grid scenarios")
    x, y, w, h = 62, 57, width - 88, height - 112
    values = df["total_kgCO2e_per_kWp"].to_numpy(float)
    ymax = float(values.max()) * 1.18
    sy = lambda value: y + float(value) / ymax * h
    for tick in nice_ticks(0, ymax, 5):
        yy = sy(tick)
        set_stroke(c, GRID, 0.6)
        c.line(x, yy, x + w, yy)
        text_lines(c, x - 7, yy - 2.5, f"{tick:.0f}", 7.5, align="right")
    colors_list = ["#4cb391", "#6bb7c8", "#e4c557", "#d99152", "#c96b55", "#9d4f5c"]
    slot, bar_w = w / len(df), w / len(df) * 0.68
    for i, (_, row) in enumerate(df.iterrows()):
        xx = x + i * slot + (slot - bar_w) / 2
        yy = sy(row["total_kgCO2e_per_kWp"])
        c.setFillColor(rgb(colors_list[i]))
        c.rect(xx, y, bar_w, yy - y, stroke=0, fill=1)
        text_lines(c, xx + bar_w / 2, yy + 8, f"{row['total_kgCO2e_per_kWp']:.0f}", 8, align="center")
        text_lines(c, xx + bar_w / 2, y - 15, ROMAN.get(row["region"], row["region"]), 7.5, align="center")
    set_stroke(c)
    c.line(x, y, x + w, y)
    draw_y_axis_label(c, 17, y + h / 2, "Carbon footprint (kgCO2e/kWp)")
    finish(c)
    return path, (8.2, 4.8)


def render_material_bar() -> tuple[Path, tuple[float, float]]:
    df = read_csv("pv_cf_material_contributions.csv").sort_values("kgCO2e_per_m2")
    return barh_figure(
        "material_contribution_bar",
        [MATERIAL_LABELS.get(x, x) for x in df["material_id"]],
        df["kgCO2e_per_m2"],
        "Material-side carbon footprint contribution",
        "Material contribution (kgCO2e/m2 module)",
        "#3c8d7d",
        (7.6, 5.8),
        True,
    )


def render_process_energy() -> tuple[Path, tuple[float, float]]:
    df = read_csv("process_energy_boundary_audit.csv").copy()
    df["raw_kgCO2e_per_m2_national_grid"] = df["kWh_per_m2_panel"].astype(float) * NATIONAL_GRID_EF
    labels = {
        "polysilicon_siemens": "Polysilicon (excluded)",
        "cz_ingot": "CZ ingot",
        "wafering": "Wafering",
        "cell": "Cell",
        "module_assembly": "Module assembly",
    }
    df["label"] = df["process_id"].map(labels).fillna(df["process_id"])
    df = df.sort_values(["included_v2", "raw_kgCO2e_per_m2_national_grid"])

    c, path, width, height = new_pdf("process_electricity_contribution", (7.8, 4.8))
    title(c, width, height, "Boundary-screened foreground electricity contribution")
    x, y, w, h = 142, 64, width - 176, height - 124
    values = df["raw_kgCO2e_per_m2_national_grid"].to_numpy(float)
    vmax = max(float(values.max()) * 1.25, 1.0)
    sx = draw_x_axis(
        c,
        x,
        y,
        w,
        h,
        0.0,
        vmax,
        "Electricity contribution (kgCO2e/m2, China average grid)",
    )
    slot = h / len(df)
    bar_h = slot * 0.60
    for i, (_, row) in enumerate(df.iterrows()):
        yy = y + i * slot + (slot - bar_h) / 2
        included = str(row["included_v2"]).strip().lower() in {"true", "1", "yes"}
        c.setFillColor(rgb("#6b78b8" if included else "#b9b9b9"))
        c.rect(x, yy, sx(row["raw_kgCO2e_per_m2_national_grid"]) - x, bar_h, stroke=0, fill=1)
        text_lines(c, x - 8, yy + bar_h / 2 - 2.6, row["label"], 7.3, align="right")
        suffix = f"{row['raw_kgCO2e_per_m2_national_grid']:.1f}"
        if not included:
            suffix += " potential, excluded"
        text_lines(c, sx(row["raw_kgCO2e_per_m2_national_grid"]) + 4, yy + bar_h / 2 - 2.6, suffix, 7.0)
    text_lines(
        c,
        x,
        26,
        "Grey Siemens-process electricity is retained for audit only and is excluded from all formal v4 totals.",
        7.3,
        color=rgb("#666666"),
    )
    finish(c)
    return path, (7.8, 4.8)


def render_decarbonization_waterfall() -> tuple[Path, tuple[float, float]]:
    """Render the v4-consistent pathway from China-adjusted PERC to low-carbon HJT."""

    bom = read_csv("technology_bom_perc_topcon_hjt.csv")
    factors = read_csv("advanced_material_factor_sets.csv")
    energy = read_csv("pv_cf_process_energy_contributions.csv")
    grid = read_csv("china_2023_power_co2_factors.csv")
    deterministic = read_csv("advanced_deterministic_technology_factor_results.csv")

    national_rows = grid.loc[
        grid["region"].astype(str).str.contains("全国", na=False),
        "grid_ef_kgCO2_per_kWh",
    ]
    if len(national_rows) != 1:
        raise ValueError(f"Expected one national grid factor, found {len(national_rows)}")
    national_ef = float(national_rows.iloc[0])
    included_energy_kwh_m2 = float(energy["kWh_per_m2_panel"].astype(float).sum())

    china = (
        factors.loc[factors["factor_scenario"] == "China_adjusted_literature"]
        .set_index("material_id")["ef_value"]
        .astype(float)
        .to_dict()
    )
    low = (
        factors.loc[factors["factor_scenario"] == "Low_carbon_scenario"]
        .set_index("material_id")["ef_value"]
        .astype(float)
        .to_dict()
    )

    def pathway_value(
        technology: str,
        overrides: dict[str, float] | None = None,
        green_power_share: float = 0.0,
    ) -> float:
        tech = bom.loc[bom["technology"] == technology].copy()
        if tech.empty:
            raise ValueError(f"Missing technology BOM: {technology}")
        efficiency = float(tech["module_efficiency"].iloc[0])
        process_scale = float(tech["process_energy_scale"].iloc[0])
        factor_map = china.copy()
        factor_map.update(overrides or {})
        missing = sorted(set(tech["material_id"].astype(str)) - set(factor_map))
        if missing:
            raise ValueError(f"Missing pathway factors for {technology}: {missing}")
        material = sum(
            float(row.kg_per_m2) * float(factor_map[str(row.material_id)])
            for row in tech.itertuples()
        )
        energy_kg = (
            included_energy_kwh_m2
            * process_scale
            * national_ef
            * (1.0 - green_power_share)
        )
        return (material + energy_kg) / efficiency

    pathway = [
        ("China-adjusted\nPERC", pathway_value("PERC")),
        ("TOPCon\nroute", pathway_value("TOPCon")),
        ("HJT\nroute", pathway_value("HJT")),
        ("Low-carbon\nsilicon", pathway_value("HJT", {"silicon_pv_mix": low["silicon_pv_mix"]})),
        (
            "Recycled\naluminium",
            pathway_value(
                "HJT",
                {
                    "silicon_pv_mix": low["silicon_pv_mix"],
                    "aluminium_alloy_frame": low["aluminium_alloy_frame"],
                    "aluminium_primary_paste": low["aluminium_primary_paste"],
                },
            ),
        ),
        (
            "Low-carbon\nglass",
            pathway_value(
                "HJT",
                {
                    "silicon_pv_mix": low["silicon_pv_mix"],
                    "aluminium_alloy_frame": low["aluminium_alloy_frame"],
                    "aluminium_primary_paste": low["aluminium_primary_paste"],
                    "solar_glass": low["solar_glass"],
                },
            ),
        ),
        ("Low-carbon\nmaterials", pathway_value("HJT", low)),
        ("90% green\nmanufacturing\npower", pathway_value("HJT", low, green_power_share=0.90)),
    ]

    expected_start = float(
        deterministic.loc[
            (deterministic["technology"] == "PERC")
            & (deterministic["factor_scenario"] == "China_adjusted_literature"),
            "total_kgCO2e_per_kWp",
        ].iloc[0]
    )
    expected_final = float(
        deterministic.loc[
            (deterministic["technology"] == "HJT")
            & (deterministic["factor_scenario"] == "Low_carbon_scenario"),
            "total_kgCO2e_per_kWp",
        ].iloc[0]
    )
    if not np.isclose(pathway[0][1], expected_start, rtol=0, atol=1e-9):
        raise ValueError(f"Waterfall start mismatch: {pathway[0][1]} vs {expected_start}")
    if not np.isclose(pathway[-1][1], expected_final, rtol=0, atol=1e-9):
        raise ValueError(f"Waterfall final mismatch: {pathway[-1][1]} vs {expected_final}")

    steps: list[tuple[str, float, float | None]] = [(pathway[0][0], pathway[0][1], None)]
    for (label, current), (_, previous) in zip(pathway[1:], pathway[:-1]):
        steps.append((label, current, current - previous))
    steps.append(("Final\nlow-carbon HJT", pathway[-1][1], None))

    c, path, width, height = new_pdf("publication_decarbonization_waterfall", (8.8, 5.2))
    title(c, width, height, "Stepwise reduction from China-adjusted PERC to low-carbon HJT")
    x, y, w, h = 48, 82, width - 68, height - 142
    ymax = max(value for _, value, _ in steps) * 1.12
    sy = lambda value: y + float(value) / ymax * h

    for tick in nice_ticks(0.0, ymax, 5):
        yy = sy(tick)
        set_stroke(c, GRID, 0.6)
        c.line(x, yy, x + w, yy)
        text_lines(c, x - 7, yy - 2.5, f"{tick:.0f}", 7, align="right")
    set_stroke(c)
    c.line(x, y, x + w, y)
    draw_y_axis_label(c, 14, y + h / 2, "kgCO2e/kWp")

    slot = w / len(steps)
    bar_w = slot * 0.62
    for i, (label, current, delta) in enumerate(steps):
        cx = x + (i + 0.5) * slot
        left = cx - bar_w / 2
        if i == 0:
            bottom, top, fill = 0.0, current, "#c45b4d"
            value_label = f"{current:.0f}"
            label_y = sy(top) + 7
        elif i == len(steps) - 1:
            bottom, top, fill = 0.0, current, "#2c9c6b"
            value_label = f"{current:.0f}"
            label_y = sy(top) + 7
        else:
            previous = pathway[i - 1][1]
            bottom, top, fill = min(previous, current), max(previous, current), "#2f80b7" if current < previous else "#c45b4d"
            value_label = f"{delta:+.0f}"
            label_y = (sy(bottom) + sy(top)) / 2 - 2.7
            connector_left = x + (i - 0.5) * slot + bar_w / 2
            set_stroke(c, rgb("#555555"), 0.7)
            c.line(connector_left, sy(previous), left, sy(previous))
        c.setFillColor(rgb(fill))
        c.rect(left, sy(bottom), bar_w, max(sy(top) - sy(bottom), 0.7), stroke=0, fill=1)
        text_lines(c, cx, label_y, value_label, 7.5, BOLD, align="center")
        text_lines(c, cx, y - 13, label, 6.2, align="center", leading=7.0)

    finish(c)
    return path, (8.8, 5.2)


def render_material_share() -> tuple[Path, tuple[float, float]]:
    df = read_csv("pv_cf_material_contributions.csv").sort_values("kgCO2e_per_m2", ascending=False)
    top = df.head(5)
    values = list(top["kgCO2e_per_m2"].astype(float)) + [float(df["kgCO2e_per_m2"].sum() - top["kgCO2e_per_m2"].sum())]
    labels = [MATERIAL_LABELS.get(x, x) for x in top["material_id"]] + ["Others"]
    palette = ["#2c7f7b", "#70b77e", "#e8c35d", "#d98953", "#b65d68", "#9fa6ad"]
    c, path, width, height = new_pdf("material_contribution_share", (6.2, 6.2))
    title(c, width, height, "Share of material-side carbon footprint")
    cx, cy, radius = width * 0.39, height * 0.50, min(width, height) * 0.29
    total = sum(values)
    angle = 90.0
    for value, color in zip(values, palette):
        extent = value / total * 360
        c.setFillColor(rgb(color)); c.setStrokeColor(colors.white); c.setLineWidth(1)
        c.wedge(cx - radius, cy - radius, cx + radius, cy + radius, angle, extent, stroke=1, fill=1)
        angle += extent
    legend_x, legend_y = width * 0.72, height * 0.68
    for i, (label, value, color) in enumerate(zip(labels, values, palette)):
        yy = legend_y - i * 24
        c.setFillColor(rgb(color)); c.rect(legend_x, yy - 6, 10, 10, stroke=0, fill=1)
        text_lines(c, legend_x + 15, yy - 4, f"{label}: {value / total:.1%}", 7.5)
    finish(c)
    return path, (6.2, 6.2)


def render_same_province() -> tuple[Path, tuple[float, float]]:
    df = read_csv("same_province_lifecycle_carbon_intensity.csv").sort_values("life_cycle_gCO2e_kWh")
    return barh_figure(
        "same_province_lifecycle_carbon_intensity",
        [ROMAN.get(x, x) for x in df["production_province"]],
        df["life_cycle_gCO2e_kWh"],
        "Same-province production-use life-cycle carbon intensity",
        "Manufacturing carbon intensity allocated to generation (gCO2e/kWh)",
        "#8067b7",
        (8.2, 7.0),
    )


def draw_heatmap(
    name: str,
    matrix: pd.DataFrame,
    chart_title: str,
    xlabel: str,
    ylabel: str,
    legend_label: str,
    inches: tuple[float, float],
    stops: Sequence[str],
    fmt: str,
    x_rotation: float = 0,
) -> tuple[Path, tuple[float, float]]:
    c, path, width, height = new_pdf(name, inches)
    title(c, width, height, chart_title)
    left, right, bottom, top = 100, 75, 72, 58
    x, y, w, h = left, bottom, width - left - right, height - bottom - top
    values = matrix.to_numpy(float)
    vmin, vmax = float(np.nanmin(values)), float(np.nanmax(values))
    rows, cols = values.shape
    cw, ch = w / cols, h / rows
    for r in range(rows):
        for col in range(cols):
            value = values[r, col]
            norm = 0.5 if vmax == vmin else (value - vmin) / (vmax - vmin)
            fill = palette_color(norm, stops)
            xx, yy = x + col * cw, y + (rows - 1 - r) * ch
            c.setFillColor(fill); c.setStrokeColor(colors.white); c.setLineWidth(0.5)
            c.rect(xx, yy, cw, ch, stroke=1, fill=1)
            brightness = fill.red * 0.299 + fill.green * 0.587 + fill.blue * 0.114
            text_lines(c, xx + cw / 2, yy + ch / 2 - 2.5, format(value, fmt), 7.5, align="center", color=colors.white if brightness < 0.46 else TEXT)
    for col, label in enumerate(matrix.columns):
        xx = x + (col + 0.5) * cw
        if x_rotation:
            rotated_text(c, xx + 2, y - 8, str(label), x_rotation, 7)
        else:
            text_lines(c, xx, y - 15, label, 7.3, align="center")
    for r, label in enumerate(matrix.index):
        yy = y + (rows - r - 0.5) * ch - 2.5
        text_lines(c, x - 7, yy, label, 7.2, align="right")
    text_lines(c, x + w / 2, 25, xlabel, 9, align="center")
    draw_y_axis_label(c, 21, y + h / 2, ylabel)
    cbx, cbw = x + w + 20, 12
    slices = 80
    for i in range(slices):
        c.setFillColor(palette_color(i / (slices - 1), stops))
        c.rect(cbx, y + i * h / slices, cbw, h / slices + 0.2, stroke=0, fill=1)
    text_lines(c, cbx + cbw + 5, y - 2, f"{vmin:.1f}", 6.5)
    text_lines(c, cbx + cbw + 5, y + h - 2, f"{vmax:.1f}", 6.5)
    c.saveState(); c.translate(cbx + 44, y + h / 2); c.rotate(90)
    text_lines(c, 0, 0, legend_label, 8, align="center")
    c.restoreState()
    finish(c)
    return path, inches


def render_production_use_heatmap() -> tuple[Path, tuple[float, float]]:
    df = read_csv("production_use_lifecycle_carbon_intensity_matrix.csv")
    selected = ["四川", "云南", "江苏", "内蒙古", "新疆", "天津"]
    subset = df[df["production_province"].isin(selected) & df["use_province"].isin(selected)].copy()
    pivot = subset.pivot(index="production_province", columns="use_province", values="life_cycle_gCO2e_kWh")
    labels = [ROMAN[x] for x in selected]
    pivot = pivot.reindex(index=selected, columns=selected)
    pivot.index, pivot.columns = labels, labels
    return draw_heatmap(
        "production_use_carbon_intensity_heatmap", pivot, "Production-use carbon intensity matrix",
        "Use province", "Production province", "gCO2e/kWh", (7.2, 5.8),
        ["#ffffd9", "#c7e9b4", "#41b6c4", "#225ea8", "#081d58"], ".1f", 28,
    )


def render_efficiency_green_heatmap() -> tuple[Path, tuple[float, float]]:
    df = read_csv("efficiency_green_power_scenarios.csv")
    china = df[df["production_region"].astype(str).str.contains("全国", na=False)].copy()
    china["eff_label"] = (china["module_efficiency"] * 100).round(1).map(lambda x: f"{x:g}%")
    pivot = china.pivot(index="eff_label", columns="green_power_share_foreground", values="total_kgCO2e_per_kWp")
    pivot.columns = [f"{float(x):.0%}" for x in pivot.columns]
    return draw_heatmap(
        "efficiency_green_power_scenario_heatmap", pivot, "Efficiency and green-power reduction scenario",
        "Foreground green power share", "Module efficiency", "kgCO2e/kWp", (7.0, 4.8),
        ["#00441b", "#238b45", "#a1d99b", "#e5f5e0", "#f7fcf5"], ".0f",
    )


def advanced_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    return (
        read_csv("advanced_deterministic_technology_factor_results.csv"),
        read_csv("monte_carlo_uncertainty_summary_by_p50.csv"),
    )


def render_advanced_heatmap() -> tuple[Path, tuple[float, float]]:
    det, _ = advanced_data()
    scenarios = scenario_order(det["factor_scenario"])
    techs = [x for x in TECHNOLOGY_ORDER if x in set(det["technology"])]
    pivot = det.pivot(index="technology", columns="factor_scenario", values="total_kgCO2e_per_kWp").reindex(index=techs, columns=scenarios)
    pivot.columns = [scenario_label(x, True) for x in scenarios]
    return draw_heatmap(
        "advanced_tech_factor_heatmap", pivot, "Technology route x factor set: deterministic carbon footprint",
        "", "", "kgCO2e/kWp", (8.2, 4.8),
        ["#1a9850", "#91cf60", "#ffffbf", "#fc8d59", "#d73027"], ".0f",
    )


def interval_panel(
    c: canvas.Canvas,
    df: pd.DataFrame,
    x: float,
    y: float,
    w: float,
    h: float,
    panel_title: str | None = None,
    compact: bool = False,
) -> None:
    # ReportLab draws from the bottom upwards. Draw the descending-P50 rows
    # bottom-up so the visible top-to-bottom order is increasing P50, matching
    # the teacher-facing table without coupling display order to RNG streams.
    plot = df.sort_values("p50", ascending=False, kind="stable").reset_index(drop=True)
    xmin = max(0.0, float(plot["p5"].min()) * 0.90)
    xmax = float(plot["p95"].max()) * 1.06
    sx = draw_x_axis(c, x, y, w, h, xmin, xmax, "kgCO2e/kWp")
    if panel_title:
        text_lines(c, x, y + h + 15, panel_title, 10, BOLD)
    slot = h / max(len(plot), 1)
    for i, (_, row) in enumerate(plot.iterrows()):
        yy = y + (i + 0.5) * slot
        set_stroke(c, rgb("#b8b8b8"), 5)
        c.line(sx(row["p5"]), yy, sx(row["p95"]), yy)
        set_stroke(c, rgb("#477b9f"), 8)
        c.line(sx(row["p25"]), yy, sx(row["p75"]), yy)
        c.setFillColor(rgb("#1f2d3a")); c.circle(sx(row["p50"]), yy, 2.8, stroke=0, fill=1)
        if compact:
            compact_scenarios = {
                "Ecoinvent_3_9_1_Cutoff": "Ecoinvent",
                "China_adjusted_literature": "China-adjusted",
                "Low_carbon_scenario": "Low-carbon",
            }
            label = f"{row['technology']} | {compact_scenarios.get(row['factor_scenario'], row['factor_scenario'])}"
        else:
            label = f"{row['technology']} | {scenario_label(row['factor_scenario'])}"
        text_lines(c, x - 7, yy - 2.5, label, 6.4 if compact else 7.2, align="right")


def render_advanced_intervals() -> tuple[Path, tuple[float, float]]:
    _, mc = advanced_data()
    c, path, width, height = new_pdf("advanced_monte_carlo_intervals", (8.6, 5.0))
    title(c, width, height, "Monte Carlo uncertainty intervals")
    interval_panel(c, mc, 178, 52, width - 210, height - 112)
    text_lines(c, width - 140, 22, "5-95%", 7, color=rgb("#777777"))
    text_lines(c, width - 92, 22, "25-75%", 7, color=rgb("#477b9f"))
    text_lines(c, width - 36, 22, "median", 7, align="right")
    finish(c)
    return path, (8.6, 5.0)


def density_curves() -> tuple[np.ndarray, dict[str, np.ndarray]]:
    files = sorted(MC_SAMPLE_DIR.glob("mc_samples_*.csv"))
    if not files:
        raise FileNotFoundError(f"No Monte Carlo sample CSV files found in {PROCESSED}")
    samples = pd.concat([pd.read_csv(path, encoding="utf-8-sig") for path in files], ignore_index=True)
    value_col = "total_kgCO2e_per_kWp"
    samples[value_col] = pd.to_numeric(samples[value_col], errors="coerce")
    samples = samples.dropna(subset=[value_col, "factor_scenario"])
    # The copied project intentionally retains legacy Monte Carlo CSV files for
    # traceability. Only the three current v4 scenarios belong in the chart.
    samples = samples[samples["factor_scenario"].isin(CURRENT_FACTOR_SCENARIOS)].copy()
    if samples.empty:
        raise ValueError("No Monte Carlo samples found in monte_carlo_samples_v4")
    low, high = np.quantile(samples[value_col], [0.002, 0.998])
    edges = np.linspace(max(0, low * 0.92), high * 1.04, 181)
    x = (edges[:-1] + edges[1:]) / 2
    kernel_x = np.arange(-15, 16)
    kernel = np.exp(-0.5 * (kernel_x / 5.0) ** 2); kernel /= kernel.sum()
    curves: dict[str, np.ndarray] = {}
    for scenario in scenario_order(samples["factor_scenario"]):
        values = samples.loc[samples["factor_scenario"] == scenario, value_col].to_numpy(float)
        hist, _ = np.histogram(values, bins=edges, density=True)
        curves[scenario] = np.convolve(hist, kernel, mode="same")
    return x, curves


def render_uncertainty_density() -> tuple[Path, tuple[float, float]]:
    xs, curves = density_curves()
    palette = ["#4a76a8", "#c45b4d", "#2c9c6b", "#8067b7"]
    c, path, width, height = new_pdf("advanced_uncertainty_density", (8.4, 5.0))
    title(c, width, height, "Uncertainty distributions by factor set")
    x, y, w, h = 65, 55, width - 95, height - 116
    ymax = max(float(v.max()) for v in curves.values()) * 1.12
    sx = draw_x_axis(c, x, y, w, h, float(xs.min()), float(xs.max()), "kgCO2e/kWp")
    sy = lambda value: y + float(value) / ymax * h
    for idx, (scenario, density) in enumerate(curves.items()):
        color = rgb(palette[idx % len(palette)])
        path_fill = c.beginPath(); path_fill.moveTo(sx(xs[0]), y)
        for xx, yy in zip(xs, density): path_fill.lineTo(sx(xx), sy(yy))
        path_fill.lineTo(sx(xs[-1]), y); path_fill.close()
        c.saveState(); c.setFillColor(colors.Color(color.red, color.green, color.blue, alpha=0.22)); c.drawPath(path_fill, stroke=0, fill=1); c.restoreState()
        line = c.beginPath(); line.moveTo(sx(xs[0]), sy(density[0]))
        for xx, yy in zip(xs[1:], density[1:]): line.lineTo(sx(xx), sy(yy))
        set_stroke(c, color, 1.4); c.drawPath(line, stroke=1, fill=0)
        legend_y = height - 52 - idx * 16
        set_stroke(c, color, 2.5); c.line(width - 190, legend_y, width - 170, legend_y)
        text_lines(c, width - 164, legend_y - 3, scenario_label(scenario), 7)
    for threshold, style, label in [(400, "#333333", "EPEAT ultra-low-carbon"), (630, "#777777", "EPEAT low-carbon")]:
        if xs.min() <= threshold <= xs.max():
            set_stroke(c, rgb(style), 0.8); c.setDash(3, 2); c.line(sx(threshold), y, sx(threshold), y + h); c.setDash()
            text_lines(c, sx(threshold) + 3, y + h - 10, label, 6.2)
    draw_y_axis_label(c, 20, y + h / 2, "Density")
    finish(c)
    return path, (8.4, 5.0)


def hotspot_table() -> pd.DataFrame:
    bom = read_csv("technology_bom_perc_topcon_hjt.csv")
    factors = read_csv("advanced_material_factor_sets.csv")
    merged = bom.merge(factors[["factor_scenario", "material_id", "ef_value"]], on="material_id", how="inner")
    merged["contribution"] = merged["kg_per_m2"] * merged["ef_value"]
    merged["total"] = merged.groupby(["technology", "factor_scenario"])["contribution"].transform("sum")
    merged["share"] = merged["contribution"] / merged["total"]
    keep = [material for material in MATERIAL_COLORS if material != "other_materials"]
    selected = merged[merged["material_id"].isin(keep)].copy()
    selected["case"] = selected["technology"] + " | " + selected["factor_scenario"].map(scenario_label)
    table = selected.pivot_table(index="case", columns="material_id", values="share", fill_value=0)
    table = table.reindex(columns=keep, fill_value=0)
    table["other_materials"] = (1.0 - table.sum(axis=1)).clip(lower=0.0)
    case_order = [
        f"{technology} | {scenario_label(scenario)}"
        for technology in TECHNOLOGY_ORDER
        for scenario in FACTOR_SCENARIO_ORDER
    ]
    table = table.reindex([case for case in case_order if case in table.index])
    return table


def render_hotspot_share() -> tuple[Path, tuple[float, float]]:
    table = hotspot_table()
    c, path, width, height = new_pdf("advanced_hotspot_stacked_share", (9.0, 5.8))
    title(c, width, height, "Hotspot composition shifts across technologies and factor sets")
    x, y, w, h = 190, 57, width - 315, height - 112
    sx = draw_x_axis(c, x, y, w, h, 0.0, 1.0, "Share of material-side footprint", fmt=lambda v: f"{v:.0%}")
    slot, bar_h = h / len(table), h / len(table) * 0.70
    # ReportLab draws horizontal bars from the bottom upwards. Reverse the
    # semantically sorted cases so the visible top-to-bottom order remains
    # PERC -> TOPCon -> HJT, with each technology ordered by factor scenario.
    plot_table = table.iloc[::-1]
    for i, (case, row) in enumerate(plot_table.iterrows()):
        yy = y + i * slot + (slot - bar_h) / 2
        current = 0.0
        for material in table.columns:
            share = float(row[material])
            c.setFillColor(rgb(MATERIAL_COLORS[material]))
            c.rect(sx(current), yy, max(0, sx(current + share) - sx(current)), bar_h, stroke=0, fill=1)
            current += share
        text_lines(c, x - 7, yy + bar_h / 2 - 2.5, case, 6.7, align="right")
    lx, ly = x + w + 18, y + h - 5
    for i, material in enumerate(table.columns):
        yy = ly - i * 20
        c.setFillColor(rgb(MATERIAL_COLORS[material])); c.rect(lx, yy - 5, 9, 9, stroke=0, fill=1)
        text_lines(c, lx + 14, yy - 3, MATERIAL_LABELS.get(material, material), 7)
    finish(c)
    return path, (9.0, 5.8)


def mini_heatmap(c: canvas.Canvas, det: pd.DataFrame, x: float, y: float, w: float, h: float) -> None:
    scenarios = scenario_order(det["factor_scenario"])
    techs = [x for x in TECHNOLOGY_ORDER if x in set(det["technology"])]
    matrix = det.pivot(index="technology", columns="factor_scenario", values="total_kgCO2e_per_kWp").reindex(index=techs, columns=scenarios)
    values = matrix.to_numpy(float); vmin, vmax = values.min(), values.max()
    cw, ch = w / len(scenarios), h / len(techs)
    for r, tech in enumerate(techs):
        for col, scenario in enumerate(scenarios):
            value = values[r, col]; norm = (value - vmin) / (vmax - vmin)
            fill = palette_color(norm, ["#1a9850", "#ffffbf", "#d73027"])
            xx, yy = x + col * cw, y + (len(techs) - r - 1) * ch
            c.setFillColor(fill); c.setStrokeColor(colors.white); c.rect(xx, yy, cw, ch, stroke=1, fill=1)
            text_lines(c, xx + cw / 2, yy + ch / 2 - 3, f"{value:.0f}", 8, BOLD, "center")
        text_lines(c, x - 7, y + (len(techs) - r - 0.5) * ch - 3, tech, 7.3, align="right")
    for col, scenario in enumerate(scenarios):
        text_lines(c, x + (col + 0.5) * cw, y - 13, scenario_label(scenario).replace(" (", "\n("), 6.3, align="center")


def render_dashboard() -> tuple[Path, tuple[float, float]]:
    det, mc = advanced_data()
    same = read_csv("same_province_lifecycle_carbon_intensity.csv")
    c, path, width, height = new_pdf("publication_integrated_dashboard", (11.2, 7.0))
    title(c, width, height, "Integrated LCA evidence: factor choice, uncertainty and regional use-phase dilution", 14)
    text_lines(c, 36, height - 63, "A. Factor set x technology", 10, BOLD)
    mini_heatmap(c, det, 92, 91, 258, height - 175)
    text_lines(c, 405, height - 63, "B. Monte Carlo median and 5-95% interval", 10, BOLD)
    interval_panel(c, mc, 548, height / 2 + 5, width - 580, height / 2 - 82, compact=True)
    # Keep panel C clear of panel B's x-axis caption.
    text_lines(c, 405, height / 2 - 35, "C. Same-province best and worst cases", 10, BOLD)
    same = same.sort_values("life_cycle_gCO2e_kWh")
    rows = pd.concat([same.head(5), same.tail(5)]).reset_index(drop=True)
    labels = [ROMAN.get(x, x) for x in rows["production_province"]]
    values = rows["life_cycle_gCO2e_kWh"].to_numpy(float)
    x, y, w, h = 505, 45, width - 535, height / 2 - 87
    sx = draw_x_axis(c, x, y, w, h, 0, float(values.max()) * 1.07, "gCO2e/kWh")
    slot, bar_h = h / 10, h / 10 * 0.63
    for i, (label, value) in enumerate(zip(labels, values)):
        yy = y + (9 - i) * slot + (slot - bar_h) / 2
        c.setFillColor(rgb("#2c9c6b" if i < 5 else "#c45b4d")); c.rect(x, yy, sx(value) - x, bar_h, stroke=0, fill=1)
        text_lines(c, x - 7, yy + bar_h / 2 - 2.5, label, 6.5, align="right")
    finish(c)
    return path, (11.2, 7.0)


def render_bubble() -> tuple[Path, tuple[float, float]]:
    matrix = read_csv("production_use_lifecycle_carbon_intensity_matrix.csv")
    selected_prod = ["云南", "四川", "江苏", "内蒙古", "新疆", "天津"]
    selected_use = ["西藏", "宁夏", "云南", "江苏", "重庆", "广东"]
    plot = matrix[matrix["production_province"].isin(selected_prod) & matrix["use_province"].isin(selected_use)].copy()
    c, path, width, height = new_pdf("publication_production_use_bubble", (8.0, 5.6))
    title(c, width, height, "Production-use matrix as carbon-intensity bubble map")
    x, y, w, h = 92, 66, width - 150, height - 125
    values = plot["life_cycle_gCO2e_kWh"].to_numpy(float); vmin, vmax = values.min(), values.max()
    for i in range(6):
        xx = x + (i + 0.5) * w / 6
        set_stroke(c, rgb("#efefef"), 0.6); c.line(xx, y, xx, y + h)
        rotated_text(c, xx + 4, y - 15, ROMAN[selected_prod[i]], 20, 7)
    for j in range(6):
        yy = y + (j + 0.5) * h / 6
        set_stroke(c, rgb("#efefef"), 0.6); c.line(x, yy, x + w, yy)
        text_lines(c, x - 8, yy - 2.5, ROMAN[selected_use[j]], 7, align="right")
    for _, row in plot.iterrows():
        i, j = selected_prod.index(row["production_province"]), selected_use.index(row["use_province"])
        xx, yy = x + (i + 0.5) * w / 6, y + (j + 0.5) * h / 6
        value = float(row["life_cycle_gCO2e_kWh"]); norm = (value - vmin) / (vmax - vmin)
        radius = 8 + 10 * np.sqrt(norm)
        fill = palette_color(norm, ["#440154", "#31688e", "#35b779", "#fde725"])
        c.setFillColor(fill); c.setStrokeColor(colors.white); c.setLineWidth(0.8); c.circle(xx, yy, radius, stroke=1, fill=1)
        brightness = fill.red * 0.299 + fill.green * 0.587 + fill.blue * 0.114
        text_lines(c, xx, yy - 2.5, f"{value:.1f}", 6.4, align="center", color=colors.white if brightness < 0.55 else TEXT)
    text_lines(c, x + w / 2, 19, "Production province", 9, align="center")
    draw_y_axis_label(c, 18, y + h / 2, "Use province")
    finish(c)
    return path, (8.0, 5.6)


RENDERERS: dict[str, Callable[[], tuple[Path, tuple[float, float]]]] = {
    "scenario_comparison_kgCO2e_per_kWp": render_scenario_comparison,
    "process_electricity_contribution": render_process_energy,
    "material_contribution_bar": render_material_bar,
    "material_contribution_share": render_material_share,
    "same_province_lifecycle_carbon_intensity": render_same_province,
    "production_use_carbon_intensity_heatmap": render_production_use_heatmap,
    "efficiency_green_power_scenario_heatmap": render_efficiency_green_heatmap,
    "advanced_tech_factor_heatmap": render_advanced_heatmap,
    "advanced_monte_carlo_intervals": render_advanced_intervals,
    "advanced_uncertainty_density": render_uncertainty_density,
    "advanced_hotspot_stacked_share": render_hotspot_share,
    "publication_integrated_dashboard": render_dashboard,
    "publication_decarbonization_waterfall": render_decarbonization_waterfall,
    "publication_production_use_bubble": render_bubble,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_run_dir_argument(parser)
    parser.add_argument("--only", nargs="*", choices=sorted(RENDERERS), help="Render only selected figure basenames")
    parser.add_argument("--pdf-only", action="store_true", help="Do not create PNG copies with sips")
    parser.add_argument("--dpi", type=int, default=300, help="PNG rasterisation dpi (default: 300)")
    parser.add_argument("--final", action="store_true", help="Render clean figures without stage watermark/status text")
    parser.add_argument("--output-dir", type=Path, help="Output directory (default: RUN_DIR/figures/all)")
    return parser.parse_args()


def main() -> None:
    global FIGURES, FINAL_MODE
    args = parse_args()
    FINAL_MODE = bool(args.final)
    if args.output_dir is not None:
        FIGURES = args.output_dir.expanduser().resolve()
    FIGURES.mkdir(parents=True, exist_ok=True)
    names = args.only or list(RENDERERS)
    completed: list[str] = []
    for name in names:
        pdf_path, inches = RENDERERS[name]()
        made_png = False
        if not args.pdf_only:
            made_png = pdf_to_png(pdf_path, inches[0], inches[1], args.dpi)
        completed.append(name)
        print(f"Rendered {name}.pdf" + (f" and {name}.png" if made_png else ""))
    print(f"Completed {len(completed)} factor-sensitive figure(s) in {FIGURES}")


if __name__ == "__main__":
    main()
