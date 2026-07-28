# Runtime inputs

## NASA POWER cache

`nasa_power/` contains the 31 monthly NASA POWER responses used by the
published regional calculations. Normal reproduction should use the cached
files with the `--offline` option.

## Licensed material-factor workbook

Complete calculation requires:

```text
inputs/single_si_pv_material_emission_factors.xlsx
```

The workbook contains 13 material emission factors derived from an authorized
ecoinvent 3.9.1 Cutoff/openLCA workflow characterized with IPCC 2021 GWP100.
It is intentionally omitted from this public repository and ignored by Git.

Authorized users should copy their validated workbook to the exact path above.
Do not rename the file. `code/preflight.py` validates that the workbook exists
and contains the expected 13 rows before calculation.

The omission is a redistribution/licensing precaution; it does not indicate a
missing file in the authors' archived full project.
