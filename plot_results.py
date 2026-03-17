#!/usr/bin/env python3
"""Plot paper-style charts from experiment outputs."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from generate_paper_style_report import DATASET_ORDER, build_figures, build_tables


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot accuracy charts and reports from experiment CSV outputs."
    )
    parser.add_argument("--results-dir", type=Path, default=Path("results_custom"))
    parser.add_argument("--output-dir", type=Path, default=Path("results_custom/plots"))
    return parser.parse_args()


def generate_plots(results_dir: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    exp_path = results_dir / "experiment_results.csv"
    if not exp_path.exists():
        raise FileNotFoundError(f"Missing required file: {exp_path}")
    exp = pd.read_csv(exp_path)
    exp["t"] = exp["t"].astype("Int64")

    paper_path = results_dir / "paper_figure3_values.csv"
    if paper_path.exists():
        paper = pd.read_csv(paper_path)
        paper["t"] = paper["t"].astype("Int64")
    else:
        paper = pd.DataFrame(columns=["dataset", "model", "t", "words", "paper_accuracy"])
        paper["t"] = paper["t"].astype("Int64")

    comp_path = results_dir / "paper_comparison.csv"
    if comp_path.exists():
        comp = pd.read_csv(comp_path)
        comp["t"] = comp["t"].astype("Int64")
    else:
        comp = pd.DataFrame(
            columns=[
                "dataset",
                "model",
                "t",
                "words",
                "accuracy",
                "paper_accuracy",
                "abs_error",
                "error_pct_point",
                "within_10pct",
            ]
        )
        comp["t"] = comp["t"].astype("Int64")

    datasets_present = [d for d in DATASET_ORDER if d in set(exp["dataset"].unique())]
    build_figures(exp, paper, output_dir, dataset_order=datasets_present or DATASET_ORDER)
    if not comp.empty:
        build_tables(comp, output_dir)

    print("=== Plot generation complete ===")
    print("Output:", output_dir)


def main() -> None:
    args = parse_args()
    generate_plots(args.results_dir, args.output_dir)


if __name__ == "__main__":
    main()
