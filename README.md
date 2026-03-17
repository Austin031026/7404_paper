# 7404 Paper Reproduction

This repository contains a frozen reproduction pipeline for the experiments in the AAAI 2004 paper on learning from representative words.

The current codebase focuses on four datasets:

- `SCI`
- `REC`
- `TALK`
- `COMP`

The repository now uses per-dataset runners plus a single top-level dispatcher:

- [main.py](/Users/austin/Desktop/7404_paper/main.py)
- [main_sci.py](/Users/austin/Desktop/7404_paper/main_sci.py)
- [main_rec.py](/Users/austin/Desktop/7404_paper/main_rec.py)
- [main_talk.py](/Users/austin/Desktop/7404_paper/main_talk.py)
- [main_comp.py](/Users/austin/Desktop/7404_paper/main_comp.py)

## What The Pipeline Does

For each dataset, the pipeline runs the following experiment families:

- `Original`
- `R-words`
- `W.sim`
- `NB`
- `EM-hard`
- `EM-soft`
- `pure NB`

Each dataset runner:

- loads the dataset
- builds count and TF-IDF document representations
- loads representative words from either `keyword_tables.py` or a CSV file
- runs the frozen experiment settings
- compares reproduced results with values extracted from the paper PDF
- writes CSV summaries and plots to the dataset output directory

## Environment

Python 3.10+ is recommended.

Install dependencies with:

```bash
python -m pip install -r requirements.txt
```

If you use the local virtual environment in this repo:

```bash
.venv/bin/python -m pip install -r requirements.txt
```

Core packages are listed in [requirements.txt](/Users/austin/Desktop/7404_paper/requirements.txt).

## Main Entry Point

Run all four datasets:

```bash
.venv/bin/python main.py
```

This is equivalent to:

```bash
.venv/bin/python main.py all
```

Run a single dataset:

```bash
.venv/bin/python main.py sci
.venv/bin/python main.py rec
.venv/bin/python main.py talk
.venv/bin/python main.py comp
```

Run multiple datasets in one command:

```bash
.venv/bin/python main.py sci rec
.venv/bin/python main.py sci,talk,comp
```

## Common Options

The dispatcher in [main.py](/Users/austin/Desktop/7404_paper/main.py) supports these commonly used arguments:

- `--paper-pdf`
- `--output-dir`
- `--plots-dir`
- `--data-home`
- `--seed`
- `--max-features`
- `--min-df`
- `--kmeans-runs`
- `--keyword-source`
- `--keywords-dict-file`
- `--keywords-csv`

Example:

```bash
.venv/bin/python main.py sci \
  --paper-pdf /Users/austin/Downloads/aaai04-labelWords.pdf \
  --output-dir /tmp/sci_run \
  --keyword-source dict \
  --keywords-dict-file keyword_tables.py
```

## Representative Words Input

The current codebase supports two representative-word sources:

- `dict`
- `csv`

### 1. Dictionary Source

Default:

```bash
.venv/bin/python main.py sci --keyword-source dict --keywords-dict-file keyword_tables.py
```

The dictionary source expects a `KEYWORD_TABLES` object inside [keyword_tables.py](/Users/austin/Desktop/7404_paper/keyword_tables.py).

### 2. CSV Source

Example:

```bash
.venv/bin/python main.py sci --keyword-source csv --keywords-csv selected_representative_words.csv
```

The CSV should include:

- required: `class`, `word`
- optional: `dataset`, `rank`, `words`

If `words` is present, the code can use count-specific representative-word lists for `5 / 15 / 20 / 30`.

## Output Directories

By default, running `main.py` writes to:

- [results_sci](/Users/austin/Desktop/7404_paper/results_sci)
- [results_rec](/Users/austin/Desktop/7404_paper/results_rec)
- [results_talk](/Users/austin/Desktop/7404_paper/results_talk)
- [results_comp](/Users/austin/Desktop/7404_paper/results_comp)

Each dataset output directory contains the main experiment artifacts:

- `experiment_results.csv`
- `paper_comparison.csv`
- `paper_figure3_values.csv`
- `selected_representative_words.csv`
- `summary.json`
- `*_frozen_config.json`
- `plots/`

`plots/` contains the main figures:

- `figure3_style_reproduced.png`
- `figure3_style_paper_vs_reproduced.png`

Some datasets may also include extra analysis CSV files produced during the frozen run.

## Custom Output Layout

If you run a single dataset with `--output-dir`, files are written directly there:

```bash
.venv/bin/python main.py sci --output-dir /tmp/my_sci_results
```

If you run multiple datasets with `--output-dir`, that directory is treated as a parent folder:

```bash
.venv/bin/python main.py sci rec --output-dir /tmp/repro_runs
```

This creates:

- `/tmp/repro_runs/sci`
- `/tmp/repro_runs/rec`

The same rule applies to `--plots-dir`.

## Running Dataset Scripts Directly

You can also run the per-dataset scripts directly if you want dataset-specific outputs:

```bash
.venv/bin/python main_sci.py
.venv/bin/python main_rec.py
.venv/bin/python main_talk.py
.venv/bin/python main_comp.py
```

These scripts expose one additional runtime option that the top-level dispatcher does not surface:

- `--em-tol`

Example:

```bash
.venv/bin/python main_sci.py --output-dir /tmp/sci_only --em-tol 1e-4
```

## Current Experiment Logic

The current frozen pipeline follows these repo-level rules:

- representative words come only from `keyword_tables.py` or a CSV file
- `NB`, `EM-hard`, `EM-soft`, `R-words`, and `W.sim` share the same representative-word pool for a dataset
- `Original` does not use representative words
- all four datasets now use the same updated `W.sim` logic based on TF-IDF cosine similarity
- old automatic representative-word selection logic has been removed from the active pipeline

## Paper PDF

By default, the scripts expect the paper PDF at:

```text
/Users/austin/Downloads/aaai04-labelWords.pdf
```

If your PDF is elsewhere, pass it explicitly:

```bash
.venv/bin/python main.py all --paper-pdf /path/to/aaai04-labelWords.pdf
```

The PDF is used to extract Figure 3 bar values for comparison files.

## Repository Layout

Main code and assets:

- [main.py](/Users/austin/Desktop/7404_paper/main.py)
- [main_sci.py](/Users/austin/Desktop/7404_paper/main_sci.py)
- [main_rec.py](/Users/austin/Desktop/7404_paper/main_rec.py)
- [main_talk.py](/Users/austin/Desktop/7404_paper/main_talk.py)
- [main_comp.py](/Users/austin/Desktop/7404_paper/main_comp.py)
- [keyword_tables.py](/Users/austin/Desktop/7404_paper/keyword_tables.py)
- [plot_results.py](/Users/austin/Desktop/7404_paper/plot_results.py)
- [generate_paper_style_report.py](/Users/austin/Desktop/7404_paper/generate_paper_style_report.py)
- [selected_representative_words.csv](/Users/austin/Desktop/7404_paper/selected_representative_words.csv)
- [requirements.txt](/Users/austin/Desktop/7404_paper/requirements.txt)

Result folders:

- [results_sci](/Users/austin/Desktop/7404_paper/results_sci)
- [results_rec](/Users/austin/Desktop/7404_paper/results_rec)
- [results_talk](/Users/austin/Desktop/7404_paper/results_talk)
- [results_comp](/Users/austin/Desktop/7404_paper/results_comp)

## Quick Start

If you just want to reproduce the current frozen outputs, run:

```bash
.venv/bin/python main.py
```

Then open:

- [results_sci/plots/figure3_style_paper_vs_reproduced.png](/Users/austin/Desktop/7404_paper/results_sci/plots/figure3_style_paper_vs_reproduced.png)
- [results_rec/plots/figure3_style_paper_vs_reproduced.png](/Users/austin/Desktop/7404_paper/results_rec/plots/figure3_style_paper_vs_reproduced.png)
- [results_talk/plots/figure3_style_paper_vs_reproduced.png](/Users/austin/Desktop/7404_paper/results_talk/plots/figure3_style_paper_vs_reproduced.png)
- [results_comp/plots/figure3_style_paper_vs_reproduced.png](/Users/austin/Desktop/7404_paper/results_comp/plots/figure3_style_paper_vs_reproduced.png)
