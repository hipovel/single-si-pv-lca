#!/usr/bin/env python3
"""Render the author-verified manuscript figure styles.

The accepted CSV outputs are read without modification.  This renderer reuses
the established vector drawing helpers while preserving the later manuscript
corrections: the soft continuous dashboard scale, grouped uncertainty markers,
the production-use continuous colorbar, and the accepted hotspot palette.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from runtime_paths import RUN_FIGURES, add_run_dir_argument


HERE = Path(__file__).resolve().parent
BASE = HERE.parent
OUT = RUN_FIGURES / "manuscript"

sys.path.insert(0, str(HERE))
import render_figures_reportlab as fig  # noqa: E402

fig.FIGURES = OUT
fig.FINAL_MODE = True

SCENARIO_COLORS = {
    "China_adjusted_literature": "#c45b4d",
    "Ecoinvent_3_9_1_Cutoff": "#4a76a8",
    "Low_carbon_scenario": "#2c9c6b",
}
SCENARIO_LABELS = {
    "China_adjusted_literature": "China-adjusted",
    "Ecoinvent_3_9_1_Cutoff": "Ecoinvent 3.9.1",
    "Low_carbon_scenario": "Low-carbon",
}
SCENARIO_ORDER = [
    "China_adjusted_literature",
    "Ecoinvent_3_9_1_Cutoff",
    "Low_carbon_scenario",
]
TECHNOLOGY_ORDER = ["PERC", "TOPCon", "HJT"]
BUBBLE_COLOR_STOPS = ["#ffffd9", "#c7e9b4", "#41b6c4", "#225ea8", "#081d58"]
HEATMAP_COLOR_STOPS = ["#f4f1df", "#d5e7d4", "#9fcbc1", "#5b9fa0", "#2f6f7d"]
HOTSPOT_MATERIAL_COLORS = {
    "silicon_pv_mix": "#a6d854",
    "pvf": "#e78ac3",
    "aluminium_alloy_frame": "#66c2a5",
    "solar_glass": "#b3b3b3",
    "eva": "#8da0cb",
    "silver": "#e5c494",
    "other_materials": "#d9d9d9",
}


def draw_heatmap_panel(
    canvas,
    det,
    x: float,
    y: float,
    width: float,
    height: float,
) -> None:
    """Draw a single-scale heatmap with a labelled continuous colourbar."""
    scenarios = fig.scenario_order(det["factor_scenario"])
    techs = [name for name in fig.TECHNOLOGY_ORDER if name in set(det["technology"])]
    matrix = (
        det.pivot(
            index="technology",
            columns="factor_scenario",
            values="total_kgCO2e_per_kWp",
        )
        .reindex(index=techs, columns=scenarios)
    )
    values = matrix.to_numpy(float)
    vmin, vmax = float(values.min()), float(values.max())
    cell_width = width / len(scenarios)
    cell_height = height / len(techs)

    for row_index, technology in enumerate(techs):
        for column_index, scenario in enumerate(scenarios):
            value = float(values[row_index, column_index])
            norm = (value - vmin) / (vmax - vmin)
            fill = fig.palette_color(norm, HEATMAP_COLOR_STOPS)
            xx = x + column_index * cell_width
            yy = y + (len(techs) - row_index - 1) * cell_height
            canvas.setFillColor(fill)
            canvas.setStrokeColor(fig.colors.white)
            canvas.rect(xx, yy, cell_width, cell_height, stroke=1, fill=1)
            brightness = fill.red * 0.299 + fill.green * 0.587 + fill.blue * 0.114
            fig.text_lines(
                canvas,
                xx + cell_width / 2,
                yy + cell_height / 2 - 3,
                f"{value:.0f}",
                8,
                fig.BOLD,
                "center",
                color=fig.colors.white if brightness < 0.58 else fig.TEXT,
            )
        fig.text_lines(
            canvas,
            x - 7,
            y + (len(techs) - row_index - 0.5) * cell_height - 3,
            technology,
            7.3,
            align="right",
        )

    for column_index, scenario in enumerate(scenarios):
        fig.text_lines(
            canvas,
            x + (column_index + 0.5) * cell_width,
            y - 13,
            fig.scenario_label(scenario).replace(" (", "\n("),
            6.1,
            align="center",
        )

    colorbar_x = x + width + 13
    colorbar_width = 9
    slices = 120
    for index in range(slices):
        norm = index / (slices - 1)
        canvas.setFillColor(fig.palette_color(norm, HEATMAP_COLOR_STOPS))
        canvas.rect(
            colorbar_x,
            y + index * height / slices,
            colorbar_width,
            height / slices + 0.2,
            stroke=0,
            fill=1,
        )
    for tick in [vmin, 200.0, 400.0, 600.0, vmax]:
        norm = (tick - vmin) / (vmax - vmin)
        tick_y = y + norm * height
        fig.set_stroke(canvas, fig.rgb("#777777"), 0.5)
        canvas.line(
            colorbar_x + colorbar_width,
            tick_y,
            colorbar_x + colorbar_width + 3,
            tick_y,
        )
        fig.text_lines(
            canvas,
            colorbar_x + colorbar_width + 5,
            tick_y - 2.1,
            f"{tick:.0f}",
            5.8,
        )
    canvas.saveState()
    canvas.translate(colorbar_x + 37, y + height / 2)
    canvas.rotate(90)
    fig.text_lines(canvas, 0, 0, "kgCO2e/kWp", 6.6, align="center")
    canvas.restoreState()
    fig.text_lines(
        canvas,
        colorbar_x + colorbar_width / 2,
        y - 11,
        "Low",
        5.8,
        align="center",
        color=fig.rgb("#666666"),
    )
    fig.text_lines(
        canvas,
        colorbar_x + colorbar_width / 2,
        y + height + 6,
        "High",
        5.8,
        align="center",
        color=fig.rgb("#666666"),
    )


def draw_mc_legend(canvas, x: float, y: float) -> None:
    """Explain categorical median colours and the grey uncertainty interval."""
    items = [
        ("China-adjusted", SCENARIO_COLORS["China_adjusted_literature"]),
        ("Ecoinvent 3.9.1", SCENARIO_COLORS["Ecoinvent_3_9_1_Cutoff"]),
        ("Low-carbon", SCENARIO_COLORS["Low_carbon_scenario"]),
    ]
    cursor = x
    for label, colour in items:
        canvas.setFillColor(fig.rgb(colour))
        canvas.circle(cursor, y, 2.8, stroke=0, fill=1)
        fig.text_lines(canvas, cursor + 6, y - 2.2, label, 5.7)
        cursor += 88 if label != "Ecoinvent 3.9.1" else 103
    fig.set_stroke(canvas, fig.rgb("#d5d5d5"), 4.0)
    canvas.line(x, y - 12, x + 18, y - 12)
    fig.text_lines(canvas, x + 24, y - 14.2, "5-95% interval", 5.7)


def draw_same_province_legend(canvas, x: float, y: float) -> None:
    """Explain the two categorical groups used in panel C."""
    canvas.setFillColor(fig.rgb("#2c9c6b"))
    canvas.rect(x, y - 4, 9, 7, stroke=0, fill=1)
    fig.text_lines(canvas, x + 13, y - 3, "Lower five", 5.8)
    canvas.setFillColor(fig.rgb("#c45b4d"))
    canvas.rect(x + 70, y - 4, 9, 7, stroke=0, fill=1)
    fig.text_lines(canvas, x + 83, y - 3, "Higher five", 5.8)


def semantic_mc_rows(mc):
    indexed = mc.set_index(["technology", "factor_scenario"])
    return [
        indexed.loc[(technology, scenario)]
        for scenario in SCENARIO_ORDER
        for technology in TECHNOLOGY_ORDER
    ]


def grouped_y_positions(y: float, height: float) -> list[float]:
    """Top-to-bottom positions with a modest gap between scenario groups."""
    gap_ratio = 0.55
    unit = height / (9 + 2 * gap_ratio)
    cursor = y + height - unit / 2
    positions: list[float] = []
    for index in range(9):
        positions.append(cursor)
        cursor -= unit
        if index in {2, 5}:
            cursor -= unit * gap_ratio
    return positions


def draw_mc_panel(
    canvas,
    mc,
    x: float,
    y: float,
    width: float,
    height: float,
    *,
    compact: bool,
) -> None:
    rows = semantic_mc_rows(mc)
    xmax = max(1000.0, max(float(row["p95"]) for row in rows) * 1.03)
    scale = fig.draw_x_axis(canvas, x, y, width, height, 0.0, xmax, "kgCO2e/kWp")
    for row, yy in zip(rows, grouped_y_positions(y, height)):
        fig.set_stroke(canvas, fig.rgb("#d5d5d5"), 5.0 if compact else 6.0)
        canvas.line(scale(row["p5"]), yy, scale(row["p95"]), yy)
        color = fig.rgb(SCENARIO_COLORS[row.name[1]])
        canvas.setFillColor(color)
        canvas.circle(scale(row["p50"]), yy, 2.8 if compact else 3.5, stroke=0, fill=1)
        scenario = SCENARIO_LABELS[row.name[1]]
        if compact and scenario == "Ecoinvent 3.9.1":
            scenario = "Ecoinvent"
        label = f"{row.name[0]} | {scenario}"
        fig.text_lines(
            canvas,
            x - 7,
            yy - (2.4 if compact else 2.7),
            label,
            6.1 if compact else 7.3,
            align="right",
        )


def same_province_rows():
    same = fig.read_csv("same_province_lifecycle_carbon_intensity.csv").sort_values(
        "life_cycle_gCO2e_kWh"
    )
    return same.head(5), same.tail(5)


def draw_same_province_panel(
    canvas,
    x: float,
    y: float,
    width: float,
    height: float,
    *,
    compact: bool,
) -> None:
    best, worst = same_province_rows()
    rows = list(best.itertuples(index=False)) + list(worst.itertuples(index=False))
    values = [float(row.life_cycle_gCO2e_kWh) for row in rows]
    xmax = max(values) * 1.06
    scale = fig.draw_x_axis(canvas, x, y, width, height, 0.0, xmax, "gCO2e/kWh")
    slot = height / 10
    bar_height = slot * 0.62
    for index, row in enumerate(rows):
        yy = y + (9 - index) * slot + (slot - bar_height) / 2
        color = "#2c9c6b" if index < 5 else "#c45b4d"
        canvas.setFillColor(fig.rgb(color))
        canvas.rect(x, yy, scale(row.life_cycle_gCO2e_kWh) - x, bar_height, stroke=0, fill=1)
        label = fig.ROMAN.get(row.production_province, row.production_province)
        fig.text_lines(
            canvas,
            x - 7,
            yy + bar_height / 2 - (2.4 if compact else 2.8),
            label,
            6.4 if compact else 7.4,
            align="right",
        )


def render_dashboard() -> tuple[Path, tuple[float, float]]:
    det, mc = fig.advanced_data()
    canvas, path, width, height = fig.new_pdf("publication_integrated_dashboard", (11.2, 7.0))
    fig.title(
        canvas,
        width,
        height,
        "Integrated LCA evidence: factor choice, uncertainty and regional use-phase dilution",
        14,
    )
    fig.text_lines(canvas, 36, height - 63, "A. Factor set x technology", 10, fig.BOLD)
    draw_heatmap_panel(canvas, det, 92, 91, 238, height - 175)
    fig.text_lines(
        canvas,
        405,
        height - 63,
        "B. Monte Carlo median and 5-95% interval",
        10,
        fig.BOLD,
    )
    draw_mc_legend(canvas, 510, height - 84)
    draw_mc_panel(canvas, mc, 548, height / 2 + 7, width - 580, height / 2 - 113, compact=True)
    fig.text_lines(
        canvas,
        405,
        height / 2 - 35,
        "C. Same-province best and worst cases",
        10,
        fig.BOLD,
    )
    draw_same_province_legend(canvas, 650, height / 2 - 32)
    draw_same_province_panel(canvas, 505, 45, width - 535, height / 2 - 87, compact=True)
    fig.finish(canvas)
    return path, (11.2, 7.0)


def render_mc_standalone() -> tuple[Path, tuple[float, float]]:
    _, mc = fig.advanced_data()
    canvas, path, width, height = fig.new_pdf("advanced_monte_carlo_intervals_v5_2", (8.6, 5.0))
    fig.title(canvas, width, height, "Monte Carlo median and 5-95% interval", 13)
    draw_mc_panel(canvas, mc, 190, 54, width - 225, height - 116, compact=False)
    fig.finish(canvas)
    return path, (8.6, 5.0)


def render_same_standalone() -> tuple[Path, tuple[float, float]]:
    canvas, path, width, height = fig.new_pdf("same_province_best_worst_v5_2", (7.6, 4.8))
    fig.title(canvas, width, height, "Same-province best and worst cases", 13)
    draw_same_province_panel(canvas, 120, 54, width - 150, height - 116, compact=False)
    fig.finish(canvas)
    return path, (7.6, 4.8)


def render_production_use_bubble() -> tuple[Path, tuple[float, float]]:
    """Render Figure 2 with an initial-draft-style continuous colour scale."""
    matrix = fig.read_csv("production_use_lifecycle_carbon_intensity_matrix.csv")
    selected_prod = ["云南", "四川", "江苏", "内蒙古", "新疆", "天津"]
    selected_use = ["西藏", "宁夏", "云南", "江苏", "重庆", "广东"]
    plot = matrix[
        matrix["production_province"].isin(selected_prod)
        & matrix["use_province"].isin(selected_use)
    ].copy()

    canvas, path, width, height = fig.new_pdf(
        "publication_production_use_bubble", (8.4, 5.6)
    )
    fig.title(
        canvas,
        width,
        height,
        "Production-use matrix as carbon-intensity bubble map",
    )

    x, y = 92, 66
    right_legend_space = 96
    plot_width = width - x - right_legend_space
    plot_height = height - 125
    values = plot["life_cycle_gCO2e_kWh"].to_numpy(float)
    vmin, vmax = float(values.min()), float(values.max())

    for index, province in enumerate(selected_prod):
        xx = x + (index + 0.5) * plot_width / 6
        fig.set_stroke(canvas, fig.rgb("#efefef"), 0.6)
        canvas.line(xx, y, xx, y + plot_height)
        fig.rotated_text(canvas, xx + 4, y - 15, fig.ROMAN[province], 20, 7)
    for index, province in enumerate(selected_use):
        yy = y + (index + 0.5) * plot_height / 6
        fig.set_stroke(canvas, fig.rgb("#efefef"), 0.6)
        canvas.line(x, yy, x + plot_width, yy)
        fig.text_lines(
            canvas,
            x - 8,
            yy - 2.5,
            fig.ROMAN[province],
            7,
            align="right",
        )

    for _, row in plot.iterrows():
        prod_index = selected_prod.index(row["production_province"])
        use_index = selected_use.index(row["use_province"])
        xx = x + (prod_index + 0.5) * plot_width / 6
        yy = y + (use_index + 0.5) * plot_height / 6
        value = float(row["life_cycle_gCO2e_kWh"])
        norm = 0.5 if vmax == vmin else (value - vmin) / (vmax - vmin)
        radius = max(8, min(18, np.sqrt(900 / value) * 3.8))
        fill = fig.palette_color(norm, BUBBLE_COLOR_STOPS)
        canvas.setFillColor(fill)
        canvas.setStrokeColor(fig.colors.white)
        canvas.setLineWidth(0.8)
        canvas.circle(xx, yy, radius, stroke=1, fill=1)
        brightness = fill.red * 0.299 + fill.green * 0.587 + fill.blue * 0.114
        fig.text_lines(
            canvas,
            xx,
            yy - 2.5,
            f"{value:.1f}",
            6.4,
            align="center",
            color=fig.colors.white if brightness < 0.50 else fig.TEXT,
        )

    # Continuous legend: low values are light, high values are dark, matching
    # the initial heatmap and making the numerical colour encoding explicit.
    colorbar_x = x + plot_width + 22
    colorbar_width = 12
    slices = 100
    for index in range(slices):
        norm = index / (slices - 1)
        canvas.setFillColor(fig.palette_color(norm, BUBBLE_COLOR_STOPS))
        canvas.rect(
            colorbar_x,
            y + index * plot_height / slices,
            colorbar_width,
            plot_height / slices + 0.2,
            stroke=0,
            fill=1,
        )
    for tick in [vmin, 15.0, 20.0, vmax]:
        norm = (tick - vmin) / (vmax - vmin)
        tick_y = y + norm * plot_height
        fig.set_stroke(canvas, fig.rgb("#777777"), 0.5)
        canvas.line(
            colorbar_x + colorbar_width,
            tick_y,
            colorbar_x + colorbar_width + 4,
            tick_y,
        )
        fig.text_lines(
            canvas,
            colorbar_x + colorbar_width + 7,
            tick_y - 2.3,
            f"{tick:.1f}",
            6.4,
        )
    canvas.saveState()
    canvas.translate(colorbar_x + 48, y + plot_height / 2)
    canvas.rotate(90)
    fig.text_lines(canvas, 0, 0, "gCO2e/kWh", 8, align="center")
    canvas.restoreState()
    fig.text_lines(
        canvas,
        colorbar_x + colorbar_width / 2,
        y - 13,
        "Low",
        6.2,
        align="center",
        color=fig.rgb("#666666"),
    )
    fig.text_lines(
        canvas,
        colorbar_x + colorbar_width / 2,
        y + plot_height + 7,
        "High",
        6.2,
        align="center",
        color=fig.rgb("#666666"),
    )

    fig.text_lines(
        canvas,
        x + plot_width / 2,
        19,
        "Production province",
        9,
        align="center",
    )
    fig.draw_y_axis_label(canvas, 18, y + plot_height / 2, "Use province")
    fig.finish(canvas)
    return path, (8.4, 5.6)


def render_hotspot_initial_draft_palette() -> tuple[Path, tuple[float, float]]:
    """Render Figure 3 with the initial draft's Set2 material semantics."""
    original_colors = fig.MATERIAL_COLORS
    try:
        fig.MATERIAL_COLORS = HOTSPOT_MATERIAL_COLORS
        return fig.render_hotspot_share()
    finally:
        fig.MATERIAL_COLORS = original_colors


def main() -> None:
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    add_run_dir_argument(parser)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUT,
        help="Output directory (default: RUN_DIR/figures/manuscript)",
    )
    parser.add_argument("--pdf-only", action="store_true", help="Do not create PNG preview copies")
    parser.add_argument("--dpi", type=int, default=300, help="PNG preview resolution")
    args = parser.parse_args()

    OUT = args.output_dir.expanduser().resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.FIGURES = OUT
    fig.FINAL_MODE = True
    outputs = [
        render_dashboard(),
        render_production_use_bubble(),
        fig.render_efficiency_green_heatmap(),
        render_hotspot_initial_draft_palette(),
        fig.render_decarbonization_waterfall(),
    ]
    for pdf_path, inches in outputs:
        if not args.pdf_only:
            fig.pdf_to_png(pdf_path, inches[0], inches[1], args.dpi)
        print(pdf_path)


if __name__ == "__main__":
    main()
