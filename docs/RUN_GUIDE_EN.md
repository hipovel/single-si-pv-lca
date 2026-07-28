# AIMS v4 reproduction guide

## Environment

Use Python 3.12 (Python 3.11 is compatible) and run all commands from the
repository root:

```bash
python3.12 -m venv /an/external/path/aims_v3_py312
source /an/external/path/aims_v3_py312/bin/activate
export PYTHONDONTWRITEBYTECODE=1
python -m pip install --upgrade pip
python -m pip install -r requirements-lock.txt
python code/preflight.py --run-dir runs/manual_review
```

The public repository intentionally omits the licensed material-factor
workbook. Before preflight, an authorized user must place it at
`inputs/single_si_pv_material_emission_factors.xlsx`. Without that file,
preflight is expected to fail at the material-workbook check and the
scientific calculation must not be started.

## Individual scientific steps

```bash
python code/build_pv_cf_model.py --run-dir runs/manual_review
python code/advanced_lca_scenarios.py --run-dir runs/manual_review
python code/collect_extended_datasets.py --run-dir runs/manual_review --offline
python code/sensitivity_tornado.py --run-dir runs/manual_review
python code/render_verified_manuscript_figures.py --run-dir runs/manual_review --pdf-only
python code/render_figures_reportlab.py --run-dir runs/manual_review --final --pdf-only
python code/validate_reproduction.py --run-dir runs/manual_review
```

The first three scripts generate the base model, the 9
technology-by-factor-scenario cases and Monte Carlo samples, and the 31-region
solar/930-combination production-use results. The sensitivity script generates
the OAT and Spearman results. The verified renderer generates five accepted
manuscript figures; the tornado is the sixth. The 14-figure renderer is
optional.

With the authorized workbook present, the final validator should report 23/23
checks passed.

## One-command reproduction

```bash
python run_pipeline.py --run-dir runs/full_review --offline
```

Use `--include-all-figures` to render the supplementary figure set. The
workflow is offline by default and never overwrites `reference_results/`.

`PYTHONDONTWRITEBYTECODE=1` prevents Python from creating `__pycache__` beside
the source modules. The one-command pipeline sets the same variable for every
subprocess automatically.

## Shared modules

`factor_data.py`, `project_utils.py`, `random_stream_registry.py`,
`scenario_ordering.py` and `runtime_paths.py` are required dependencies and
are not command-line entry points.

The journal manuscript and its AIMS-specific validator are distributed
separately and are not part of this public code repository.
