#!/usr/bin/env python3
"""Run the AIMS v4 calculation chain without touching reference results.

Examples
--------
python run_pipeline.py --run-dir runs/full_review --offline
python run_pipeline.py --run-dir runs/full_review --offline --include-all-figures
python run_pipeline.py --run-dir runs/full_review --offline --from advanced_lca_scenarios
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
CODE = ROOT / "code"


def step_list(run_dir: Path, allow_network: bool, include_all_figures: bool):
    common = ["--run-dir", str(run_dir)]
    steps = [
        ("preflight", "preflight.py", common),
        ("build_pv_cf_model", "build_pv_cf_model.py", common),
        ("advanced_lca_scenarios", "advanced_lca_scenarios.py", common),
        (
            "collect_extended_datasets",
            "collect_extended_datasets.py",
            [*common, "--allow-network" if allow_network else "--offline"],
        ),
        ("sensitivity_tornado", "sensitivity_tornado.py", common),
    ]
    if include_all_figures:
        steps.append(
            (
                "render_figures_reportlab",
                "render_figures_reportlab.py",
                [*common, "--final", "--pdf-only"],
            )
        )
    steps.extend(
        [
            (
                "render_verified_manuscript_figures",
                "render_verified_manuscript_figures.py",
                [*common, "--pdf-only"],
            ),
            ("validate_reproduction", "validate_reproduction.py", common),
        ]
    )
    return steps


def run_step(name: str, script: str, args: list[str], run_dir: Path, env: dict[str, str]) -> int:
    command = [sys.executable, str(CODE / script), *args]
    log_dir = run_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{name}.log"

    print("=" * 78)
    print(f"[RUN ] {name}")
    print("       " + " ".join(command))
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            cwd=str(ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="")
            log.write(line)
        return_code = process.wait()
    print(f"[{' OK ' if return_code == 0 else 'FAIL'}] {name}; log={log_path}")
    return return_code


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, default=Path("runs/full_review"))
    parser.add_argument("--from", dest="start", help="resume from a named step")
    network = parser.add_mutually_exclusive_group()
    network.add_argument("--offline", action="store_true", help="require the bundled NASA POWER cache (default)")
    network.add_argument("--allow-network", action="store_true", help="allow NASA POWER downloads if cache files are missing")
    parser.add_argument(
        "--include-all-figures",
        action="store_true",
        help="also render the 14 analytical/supplementary figures",
    )
    args = parser.parse_args()

    run_dir = args.run_dir
    if not run_dir.is_absolute():
        run_dir = ROOT / run_dir
    run_dir = run_dir.expanduser().resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    steps = step_list(run_dir, bool(args.allow_network), bool(args.include_all_figures))
    names = [item[0] for item in steps]
    if args.start:
        if args.start not in names:
            print(f"Unknown step {args.start!r}. Choose from: {', '.join(names)}", file=sys.stderr)
            return 2
        steps = steps[names.index(args.start):]

    cache_root = run_dir / ".cache"
    env = os.environ.copy()
    env.setdefault("MPLBACKEND", "Agg")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["MPLCONFIGDIR"] = str(cache_root / "matplotlib")
    env["XDG_CACHE_HOME"] = str(cache_root)

    print(f"package root : {ROOT}")
    print(f"run directory: {run_dir}")
    print(f"interpreter  : {sys.executable}")
    print("network mode : " + ("allowed" if args.allow_network else "offline"))

    for name, script, step_args in steps:
        return_code = run_step(name, script, step_args, run_dir, env)
        if return_code:
            return return_code

    print("=" * 78)
    print("Pipeline and post-run validation finished successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
