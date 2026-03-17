#!/usr/bin/env python3
"""Frozen multi-dataset entrypoint for SCI / REC / TALK / COMP."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional


DATASET_ALIASES: Dict[str, str] = {
    "sci": "SCI",
    "rec": "REC",
    "talk": "TALK",
    "comp": "COMP",
    "all": "ALL",
}

DATASET_SCRIPTS: Dict[str, str] = {
    "SCI": "main_sci.py",
    "REC": "main_rec.py",
    "TALK": "main_talk.py",
    "COMP": "main_comp.py",
}


def normalize_datasets(values: List[str]) -> List[str]:
    tokens: List[str] = []
    for value in values or ["all"]:
        parts = [part.strip() for part in value.split(",") if part.strip()]
        tokens.extend(parts or [value.strip()])

    resolved: List[str] = []
    for token in tokens:
        mapped = DATASET_ALIASES.get(token.lower(), token.upper())
        if mapped == "ALL":
            return list(DATASET_SCRIPTS.keys())
        if mapped not in DATASET_SCRIPTS:
            valid = ", ".join(["sci", "rec", "talk", "comp", "all"])
            raise ValueError(f"Unknown dataset '{token}'. Use one of: {valid}")
        if mapped not in resolved:
            resolved.append(mapped)
    return resolved


def resolve_python_executable(repo_root: Path) -> str:
    venv_python = repo_root / ".venv" / "bin" / "python"
    return str(venv_python) if venv_python.exists() else sys.executable


def default_output_dir(dataset: str) -> Path:
    return Path(f"results_{dataset.lower()}")


def resolve_output_dir(dataset: str, root: Optional[Path], multiple: bool) -> Path:
    if root is None:
        return default_output_dir(dataset)
    return root / dataset.lower() if multiple else root


def resolve_plots_dir(dataset: str, root: Optional[Path], multiple: bool) -> Optional[Path]:
    if root is None:
        return None
    return root / dataset.lower() if multiple else root


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the frozen per-dataset experiment runners for SCI, REC, TALK and COMP."
    )
    parser.add_argument(
        "datasets",
        nargs="*",
        default=["all"],
        help="Dataset names or shorthands: sci rec talk comp (or all).",
    )
    parser.add_argument("--paper-pdf", type=Path, default=Path("/Users/austin/Downloads/aaai04-labelWords.pdf"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="For one dataset write there directly; for multiple datasets use as the parent directory.",
    )
    parser.add_argument(
        "--plots-dir",
        type=Path,
        default=None,
        help="For one dataset write there directly; for multiple datasets use as the parent directory.",
    )
    parser.add_argument("--data-home", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--max-features", type=int, default=20000)
    parser.add_argument("--min-df", type=int, default=3)
    parser.add_argument("--kmeans-runs", type=int, default=10)
    parser.add_argument(
        "--keyword-source",
        choices=["dict", "csv"],
        default="dict",
        help="Representative-word source for the frozen runners.",
    )
    parser.add_argument(
        "--keywords-dict-file",
        type=Path,
        default=Path("keyword_tables.py"),
        help="Python file with KEYWORD_TABLES dict (used when --keyword-source=dict).",
    )
    parser.add_argument(
        "--keywords-csv",
        type=Path,
        default=Path("selected_representative_words.csv"),
        help="CSV with columns class,word and optional dataset,rank (used when --keyword-source=csv).",
    )
    return parser.parse_args()


def build_command(
    repo_root: Path,
    python_executable: str,
    dataset: str,
    args: argparse.Namespace,
    output_dir: Path,
    plots_dir: Optional[Path],
) -> List[str]:
    command = [
        python_executable,
        str(repo_root / DATASET_SCRIPTS[dataset]),
        "--paper-pdf",
        str(args.paper_pdf),
        "--output-dir",
        str(output_dir),
        "--data-home",
        str(args.data_home),
        "--seed",
        str(args.seed),
        "--max-features",
        str(args.max_features),
        "--min-df",
        str(args.min_df),
        "--kmeans-runs",
        str(args.kmeans_runs),
        "--keyword-source",
        args.keyword_source,
    ]

    if plots_dir is not None:
        command.extend(["--plots-dir", str(plots_dir)])

    if args.keyword_source == "dict":
        command.extend(["--keywords-dict-file", str(args.keywords_dict_file)])
    else:
        command.extend(["--keywords-csv", str(args.keywords_csv)])

    return command


def run_dataset(
    repo_root: Path,
    python_executable: str,
    dataset: str,
    args: argparse.Namespace,
    multiple: bool,
) -> None:
    output_dir = resolve_output_dir(dataset, args.output_dir, multiple)
    plots_dir = resolve_plots_dir(dataset, args.plots_dir, multiple)
    command = build_command(
        repo_root=repo_root,
        python_executable=python_executable,
        dataset=dataset,
        args=args,
        output_dir=output_dir,
        plots_dir=plots_dir,
    )
    print(f"=== Dispatching {dataset} to {DATASET_SCRIPTS[dataset]} ===", flush=True)
    subprocess.run(command, check=True, cwd=repo_root)


def main() -> None:
    args = parse_args()
    datasets = normalize_datasets(args.datasets)
    repo_root = Path(__file__).resolve().parent
    python_executable = resolve_python_executable(repo_root)
    multiple = len(datasets) > 1

    for dataset in datasets:
        run_dataset(
            repo_root=repo_root,
            python_executable=python_executable,
            dataset=dataset,
            args=args,
            multiple=multiple,
        )


if __name__ == "__main__":
    main()
