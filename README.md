# Single-crystalline silicon PV LCA

Public reproducibility package for the AIMS Environmental Science manuscript
on manufacturing-attributed generation carbon intensity of framed
single-crystalline silicon photovoltaic modules.

## What is included

- `code/`: calculation, Monte Carlo, sensitivity, plotting and validation code.
- `config/`: fixed PCG64 random-stream registry for the nine
  technology-by-factor-scenario combinations.
- `inputs/nasa_power/`: 31 cached NASA POWER responses used by the regional
  analysis.
- `reference_results/data/`: audited, publication-level summary outputs.
- `reference_results/figures/`: the six accepted manuscript figures.
- `docs/`: English and Chinese reproduction guides.
- `runs/`: isolated destination for user-generated outputs.

The journal manuscript, TeXPage files, full Monte Carlo draws, internal audit
reports and third-party source documents are intentionally not part of this
public code repository.

Some internal source comments and deterministic PDF metadata still identify
the calculation core as `AIMS v3`. This is intentional: manuscript package v4
changed editorial tables and one visible figure annotation, while the
validated numerical model remained the v3 calculation core.

## Licensed material-factor input

The model uses 13 material emission factors derived from an authorized
ecoinvent 3.9.1 Cutoff/openLCA workflow. The source workbook is not
redistributed here.

To perform a complete numerical reproduction, an authorized user must place
the workbook at:

```text
inputs/single_si_pv_material_emission_factors.xlsx
```

See `inputs/README.md` for the required file role and restrictions. Without
this licensed input, the repository remains suitable for code inspection,
public-file integrity checks and review of the supplied summary results, but
`preflight.py` and the full pipeline are expected to stop at the material
workbook check.

## Environment

The audited environment uses Python 3.12:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-lock.txt
```

Use `requirements.txt` instead when compatible version ranges are preferred.

## Complete reproduction with an authorized workbook

After placing the workbook at the required path:

```bash
python code/preflight.py --run-dir runs/manual_review

python run_pipeline.py \
  --run-dir runs/full_review \
  --offline
```

Expected validation status for the complete authorized workflow:

```text
6/6 preflight checks passed
23/23 reproduction checks passed
```

All generated files are written under the selected `runs/` directory. The
pipeline does not overwrite `reference_results/`.

For individual program roles and manual commands, see:

- `docs/RUN_GUIDE_EN.md`
- `docs/RUN_GUIDE_ZH.md`
- `docs/MANUAL_REPRODUCTION_ISOLATED_ZH.md`

## Public-package integrity

`PUBLIC_SHA256SUMS.txt` covers every distributed file except itself. On macOS
or Linux:

```bash
shasum -a 256 -c PUBLIC_SHA256SUMS.txt
```

## Data and scope notes

- NASA POWER calculations use the bundled 2014--2023 monthly cache and should
  normally be run with `--offline`.
- The reference results include 31 use regions, a 30-by-31 production--use
  matrix, nine route/scenario combinations and Monte Carlo summary statistics.
- Full Monte Carlo draws are reproducible from code but are not stored in the
  Git history.
- URLs and provenance descriptions for public data sources are included in
  `reference_results/data/`.

## License and citation

No software or data reuse license is granted by this repository at present.
Code ownership and the final open-source license must be confirmed by the
authors and their institution before reuse beyond inspection and academic
review. Third-party data remain subject to their original licenses.
