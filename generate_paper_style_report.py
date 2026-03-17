#!/usr/bin/env python3
"""Generate paper-style figures and accuracy-difference analysis tables."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DEFAULT_WORD_COUNTS = [5, 15, 20, 30]
DATASET_ORDER = ["SCI", "REC", "TALK", "COMP"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot paper-style charts and summarize accuracy gaps."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results_full5"),
        help="Directory containing experiment_results.csv/paper_figure3_values.csv/paper_comparison.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results_full5/plots"),
        help="Output directory for images/tables/report",
    )
    return parser.parse_args()


def group_spec() -> List[Tuple[str, Optional[int], str]]:
    specs: List[Tuple[str, Optional[int], str]] = []
    for t in [16, 50, 84, 100]:
        specs.extend(
            [
                ("NB", t, f"NB\n{t}%"),
                ("EM-hard", t, f"EM-hard\n{t}%"),
                ("EM-soft", t, f"EM-soft\n{t}%"),
            ]
        )
    specs.extend(
        [
            ("Original", None, "Original"),
            ("R-words", None, "R-words"),
            ("W.sim", None, "W.sim"),
            ("pure NB", None, "pure NB"),
        ]
    )
    return specs


def to_t_nullable(value: Optional[int]) -> pd._libs.missing.NAType | int:
    return pd.NA if value is None else int(value)


def value_matrix(df: pd.DataFrame, dataset: str, value_col: str, word_counts: List[int]) -> np.ndarray:
    specs = group_spec()
    matrix = np.zeros((len(specs), len(word_counts)), dtype=np.float64)
    for gi, (model, t, _label) in enumerate(specs):
        t_key = to_t_nullable(t)
        for wi, w in enumerate(word_counts):
            row = df[
                (df["dataset"] == dataset)
                & (df["model"] == model)
                & (df["words"] == w)
                & (df["t"].isna() if pd.isna(t_key) else (df["t"] == t_key))
            ]
            if row.empty:
                matrix[gi, wi] = np.nan
            else:
                matrix[gi, wi] = float(row.iloc[0][value_col])
    return matrix


def draw_grouped_bars(
    ax: plt.Axes,
    matrix: np.ndarray,
    title: str,
    y_min: float,
    y_max: float,
    word_counts: List[int],
) -> None:
    specs = group_spec()
    x = np.arange(len(specs))
    n_words = max(1, len(word_counts))
    width = min(0.72 / n_words, 0.18)
    offsets = (np.arange(n_words) - ((n_words - 1) / 2.0)) * width
    colors = plt.cm.Greys(np.linspace(0.75, 0.25, n_words))
    labels = [f"{w} words" for w in word_counts]

    for wi in range(n_words):
        ax.bar(
            x + offsets[wi],
            matrix[:, wi],
            width=width,
            color=colors[wi],
            edgecolor="black",
            linewidth=0.6,
            label=labels[wi],
        )

    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_ylim(y_min, y_max)
    ax.set_xlim(-0.8, len(specs) - 0.2)
    ax.set_xticks(x)
    ax.set_xticklabels([s[2] for s in specs], rotation=90, fontsize=7)
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)


def build_figures(
    exp: pd.DataFrame,
    paper: pd.DataFrame,
    output_dir: Path,
    dataset_order: Optional[List[str]] = None,
    word_counts: Optional[List[int]] = None,
) -> None:
    dataset_order = dataset_order or DATASET_ORDER
    if word_counts is None:
        words = (
            pd.to_numeric(exp["words"], errors="coerce")
            .dropna()
            .astype(int)
            .unique()
            .tolist()
        )
        word_counts = sorted(words) if words else list(DEFAULT_WORD_COUNTS)
    n_rows = len(dataset_order)

    # Figure A: reproduction only, paper-like layout (4 rows x 1 col)
    fig, axes = plt.subplots(n_rows, 1, figsize=(18, max(4, 3.5 * n_rows)), constrained_layout=True)
    axes = np.atleast_1d(axes)
    for i, dataset in enumerate(dataset_order):
        mat = value_matrix(exp, dataset, "accuracy", word_counts)
        y_min = 0.5 if dataset in {"SCI", "REC"} else 0.3
        draw_grouped_bars(axes[i], mat, f"{dataset} (Reproduced)", y_min, 1.0, word_counts)
        if i == 0:
            axes[i].legend(ncol=4, fontsize=8, loc="upper right")
    fig.suptitle("Paper-Style Accuracy Bars (Reproduced Results)", fontsize=14, fontweight="bold")
    fig.savefig(output_dir / "figure3_style_reproduced.png", dpi=300)
    plt.close(fig)

    # Figure B: side-by-side paper vs reproduction for each dataset (4 rows x 2 cols)
    fig, axes = plt.subplots(n_rows, 2, figsize=(22, max(4, 4 * n_rows)), constrained_layout=True)
    axes = np.atleast_2d(axes)
    for i, dataset in enumerate(dataset_order):
        y_min = 0.5 if dataset in {"SCI", "REC"} else 0.3
        mat_paper = value_matrix(paper, dataset, "paper_accuracy", word_counts)
        mat_exp = value_matrix(exp, dataset, "accuracy", word_counts)
        draw_grouped_bars(axes[i, 0], mat_paper, f"{dataset} (Paper)", y_min, 1.0, word_counts)
        draw_grouped_bars(axes[i, 1], mat_exp, f"{dataset} (Reproduced)", y_min, 1.0, word_counts)
        if i == 0:
            axes[i, 0].legend(ncol=4, fontsize=8, loc="upper right")
            axes[i, 1].legend(ncol=4, fontsize=8, loc="upper right")
    fig.suptitle("Paper vs Reproduced (Paper-Style Bar Layout)", fontsize=14, fontweight="bold")
    fig.savefig(output_dir / "figure3_style_paper_vs_reproduced.png", dpi=300)
    plt.close(fig)


def build_tables(comp: pd.DataFrame, output_dir: Path) -> None:
    comp = comp.copy()
    comp["signed_error"] = comp["accuracy"] - comp["paper_accuracy"]

    by_dataset = (
        comp.groupby("dataset")
        .agg(
            points=("abs_error", "size"),
            mean_abs_error=("abs_error", "mean"),
            max_abs_error=("abs_error", "max"),
            within_10pct_ratio=("within_10pct", "mean"),
            mean_signed_error=("signed_error", "mean"),
        )
        .reset_index()
        .sort_values("dataset")
    )
    by_model = (
        comp.groupby("model")
        .agg(
            points=("abs_error", "size"),
            mean_abs_error=("abs_error", "mean"),
            max_abs_error=("abs_error", "max"),
            within_10pct_ratio=("within_10pct", "mean"),
            mean_signed_error=("signed_error", "mean"),
        )
        .reset_index()
        .sort_values("mean_abs_error", ascending=False)
    )
    by_dataset_model = (
        comp.groupby(["dataset", "model"])
        .agg(
            points=("abs_error", "size"),
            mean_abs_error=("abs_error", "mean"),
            max_abs_error=("abs_error", "max"),
            within_10pct_ratio=("within_10pct", "mean"),
            mean_signed_error=("signed_error", "mean"),
        )
        .reset_index()
        .sort_values(["dataset", "mean_abs_error"], ascending=[True, False])
    )
    top20 = (
        comp.sort_values("abs_error", ascending=False)
        .head(20)
        .reset_index(drop=True)
    )

    by_dataset.to_csv(output_dir / "accuracy_gap_by_dataset.csv", index=False)
    by_model.to_csv(output_dir / "accuracy_gap_by_model.csv", index=False)
    by_dataset_model.to_csv(output_dir / "accuracy_gap_by_dataset_model.csv", index=False)
    top20.to_csv(output_dir / "accuracy_gap_top20.csv", index=False)

    overall_points = int(len(comp))
    overall_mean = float(comp["abs_error"].mean())
    overall_max = float(comp["abs_error"].max())
    within10 = float(comp["within_10pct"].mean())

    report_lines = [
        "# Accuracy Gap Analysis (Paper vs Reproduction)",
        "",
        "## Overall",
        f"- Compared points: {overall_points}",
        f"- Mean absolute error: {overall_mean:.4f} ({overall_mean * 100:.2f} pct points)",
        f"- Max absolute error: {overall_max:.4f} ({overall_max * 100:.2f} pct points)",
        f"- Within 10% threshold: {within10 * 100:.2f}%",
        "",
        "## Dataset Summary",
        by_dataset.to_string(index=False),
        "",
        "## Model Summary",
        by_model.to_string(index=False),
        "",
        "## Top 20 Largest Gaps",
        top20[
            [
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
        ].to_string(index=False),
        "",
        "## Output Files",
        "- figure3_style_reproduced.png",
        "- figure3_style_paper_vs_reproduced.png",
        "- accuracy_gap_by_dataset.csv",
        "- accuracy_gap_by_model.csv",
        "- accuracy_gap_by_dataset_model.csv",
        "- accuracy_gap_top20.csv",
    ]
    (output_dir / "analysis_report.md").write_text("\n".join(report_lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    results_dir = args.results_dir
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    exp_path = results_dir / "experiment_results.csv"
    paper_path = results_dir / "paper_figure3_values.csv"
    comp_path = results_dir / "paper_comparison.csv"

    exp = pd.read_csv(exp_path)
    paper = pd.read_csv(paper_path)
    comp = pd.read_csv(comp_path)

    exp["t"] = exp["t"].astype("Int64")
    paper["t"] = paper["t"].astype("Int64")
    comp["t"] = comp["t"].astype("Int64")

    datasets_present = [d for d in DATASET_ORDER if d in set(exp["dataset"].unique())]
    build_figures(exp, paper, output_dir, dataset_order=datasets_present or DATASET_ORDER)
    build_tables(comp, output_dir)

    print("Generated files in:", output_dir)
    print("-", output_dir / "figure3_style_reproduced.png")
    print("-", output_dir / "figure3_style_paper_vs_reproduced.png")
    print("-", output_dir / "analysis_report.md")
    print("-", output_dir / "accuracy_gap_by_dataset.csv")
    print("-", output_dir / "accuracy_gap_by_model.csv")
    print("-", output_dir / "accuracy_gap_by_dataset_model.csv")
    print("-", output_dir / "accuracy_gap_top20.csv")


if __name__ == "__main__":
    main()
