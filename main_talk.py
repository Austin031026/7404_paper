#!/usr/bin/env python3
"""TALK-only frozen experiment pipeline.

This script intentionally embeds TALK experiment logic and tuning knobs so future
changes to generic multi-dataset pipelines do not change TALK behavior.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import pprint
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.special import logsumexp
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import normalize

from plot_results import generate_plots


DATASET_NAME = "TALK"
TALK_CATEGORIES = [
    "talk.politics.guns",
    "talk.politics.mideast",
    "talk.politics.misc",
    "talk.religion.misc",
]

WORD_COUNTS = [5, 15, 20, 30]
T_VALUES = [16, 50, 84, 100]

PAPER_KMEANS_MAX_ITER = 60
PAPER_NB_ALPHA = 1.0
PAPER_EM_MAX_ITER = 8

# TALK-only baseline knobs. These are implementation choices not fixed by the paper.
TALK_ORIGINAL_KMEANS_MAX_ITER = 2
TALK_RWORDS_MAX_ITER = {5: 4, 15: 4, 20: 2, 30: 1}

PAPER_MODELS = [
    ("NB", 16),
    ("EM-hard", 16),
    ("EM-soft", 16),
    ("NB", 50),
    ("EM-hard", 50),
    ("EM-soft", 50),
    ("NB", 84),
    ("EM-hard", 84),
    ("EM-soft", 84),
    ("NB", 100),
    ("EM-hard", 100),
    ("EM-soft", 100),
    ("Original", None),
    ("R-words", None),
    ("W.sim", None),
    ("pure NB", None),
]

TALK_PIPELINE_FIXED_CONFIG = {
    "dataset": DATASET_NAME,
    "categories": TALK_CATEGORIES,
    "word_counts": WORD_COUNTS,
    "t_values": T_VALUES,
    "vectorizer": {
        "stop_words": "english",
        "max_df": 0.9,
    },
    "representative_words": {
        "source": "external_dict_or_csv",
        "shared_across_nb_em_rwords_wsim": True,
    },
    "baselines": {
        "original_kmeans": {
            "n_init": 1,
            "max_iter": TALK_ORIGINAL_KMEANS_MAX_ITER,
        },
        "r_words_kmeans": {
            "max_iter_by_words": TALK_RWORDS_MAX_ITER,
            "representative_words_shared_with_nb_em": True,
        },
        "w_sim": {
            "fallback_for_zero_rows": "uniform_random_class",
        },
    },
    "nb_em": {
        "alpha": PAPER_NB_ALPHA,
        "em_hard_max_iter": PAPER_EM_MAX_ITER,
        "em_soft_max_iter": PAPER_EM_MAX_ITER,
        "fixed_iterations": PAPER_EM_MAX_ITER,
        "em_modes": ["hard", "soft"],
    },
}


@dataclass
class NBModel:
    log_word_probs: np.ndarray
    log_class_priors: np.ndarray


@dataclass
class DatasetArtifacts:
    name: str
    class_names: List[str]
    X_train_counts: csr_matrix
    X_test_counts: csr_matrix
    X_train_tfidf: csr_matrix
    X_test_tfidf: csr_matrix
    y_train: np.ndarray
    y_test: np.ndarray
    vectorizer: CountVectorizer
    tfidf_transformer: TfidfTransformer


RepresentativePool = Dict[int, Dict[int, List[int]]]


def load_talk_artifacts(
    data_home: Path,
    seed: int,
    max_features: int,
    min_df: int,
) -> DatasetArtifacts:
    bunch = fetch_20newsgroups(
        subset="all",
        categories=TALK_CATEGORIES,
        shuffle=True,
        random_state=seed,
        remove=(),
        data_home=str(data_home),
    )
    docs = np.array(bunch.data, dtype=object)
    labels = np.array(bunch.target, dtype=np.int64)
    class_names = [bunch.target_names[i] for i in range(len(bunch.target_names))]

    X_train_docs, X_test_docs, y_train, y_test = train_test_split(
        docs,
        labels,
        train_size=0.7,
        random_state=seed,
        stratify=labels,
    )

    vectorizer = CountVectorizer(
        stop_words="english",
        min_df=min_df,
        max_df=0.9,
        max_features=max_features,
    )
    X_train_counts = vectorizer.fit_transform(X_train_docs)
    X_test_counts = vectorizer.transform(X_test_docs)

    tfidf_transformer = TfidfTransformer(norm="l2", use_idf=True, smooth_idf=True)
    X_train_tfidf = tfidf_transformer.fit_transform(X_train_counts)
    X_test_tfidf = tfidf_transformer.transform(X_test_counts)

    return DatasetArtifacts(
        name=DATASET_NAME,
        class_names=class_names,
        X_train_counts=X_train_counts.tocsr(),
        X_test_counts=X_test_counts.tocsr(),
        X_train_tfidf=X_train_tfidf.tocsr(),
        X_test_tfidf=X_test_tfidf.tocsr(),
        y_train=y_train,
        y_test=y_test,
        vectorizer=vectorizer,
        tfidf_transformer=tfidf_transformer,
    )
def build_representative_matrix(
    representative_pool: RepresentativePool,
    n_classes: int,
    vocab_size: int,
    words_per_class: int,
) -> csr_matrix:
    rows: List[int] = []
    cols: List[int] = []
    data: List[float] = []

    for cls in range(n_classes):
        words = representative_pool[cls][words_per_class][:words_per_class]
        for wid in words:
            rows.append(cls)
            cols.append(wid)
            data.append(1.0)

    return csr_matrix((data, (rows, cols)), shape=(n_classes, vocab_size), dtype=np.float64)


def initialize_probabilistic_labels(similarities: np.ndarray, t_percent: int) -> Tuple[np.ndarray, np.ndarray]:
    n_docs, n_classes = similarities.shape
    max_cls = np.argmax(similarities, axis=1)
    max_sim = similarities[np.arange(n_docs), max_cls]

    probs = np.zeros((n_docs, n_classes), dtype=np.float64)
    labeled_mask = max_sim > 0.0

    for cls in range(n_classes):
        idx = np.where(labeled_mask & (max_cls == cls))[0]
        if idx.size == 0:
            continue

        sims = max_sim[idx]
        mean_sim = float(np.mean(sims))
        std_sim = float(np.std(sims))

        if t_percent == 16:
            threshold = mean_sim + std_sim
        elif t_percent == 50:
            threshold = mean_sim
        elif t_percent == 84:
            threshold = mean_sim - std_sim
        elif t_percent == 100:
            threshold = float(np.min(sims))
        else:
            raise ValueError(f"Unsupported t value for TALK paper setting: {t_percent}")

        top_mask = sims >= threshold
        if not np.any(top_mask):
            top_mask[np.argmax(sims)] = True

        top_idx = idx[top_mask]
        probs[top_idx, cls] = 1.0

        if top_idx.size < idx.size:
            remaining = idx[~top_mask]
            ms = float(np.min(sims[top_mask]))
            if ms > 0:
                scaled = np.clip(max_sim[remaining] / ms, 0.0, 1.0)
                probs[remaining, cls] = scaled
                if n_classes > 1:
                    remainder = (1.0 - scaled) / float(n_classes - 1)
                    probs[np.ix_(remaining, np.arange(n_classes) != cls)] = remainder[:, None]

    return probs, labeled_mask


def train_nb_from_prob_labels(X_counts: csr_matrix, probs: np.ndarray, alpha: float = 1.0) -> NBModel:
    _n_docs, vocab_size = X_counts.shape
    n_classes = probs.shape[1]

    class_masses = probs.sum(axis=0)
    total_mass = float(class_masses.sum())
    if total_mass <= 0:
        raise ValueError("No probabilistic labels available to train NB model.")

    class_masses = np.where(class_masses > 0, class_masses, 1e-12)
    class_priors = class_masses / class_masses.sum()

    word_counts = np.zeros((n_classes, vocab_size), dtype=np.float64)
    for cls in range(n_classes):
        weights = probs[:, cls]
        if np.all(weights == 0):
            continue
        weighted_sum = X_counts.multiply(weights[:, None]).sum(axis=0)
        word_counts[cls, :] = np.asarray(weighted_sum).ravel()

    denom = word_counts.sum(axis=1, keepdims=True) + alpha * vocab_size
    word_probs = (word_counts + alpha) / denom

    return NBModel(
        log_word_probs=np.log(word_probs),
        log_class_priors=np.log(class_priors),
    )


def predict_proba_nb(model: NBModel, X_counts: csr_matrix) -> np.ndarray:
    log_scores = X_counts @ model.log_word_probs.T
    log_scores = np.asarray(log_scores) + model.log_class_priors[None, :]
    log_norm = logsumexp(log_scores, axis=1, keepdims=True)
    return np.exp(log_scores - log_norm)


def evaluate_nb_accuracy(model: NBModel, X_test_counts: csr_matrix, y_test: np.ndarray) -> float:
    probs = predict_proba_nb(model, X_test_counts)
    pred = np.argmax(probs, axis=1)
    return float(accuracy_score(y_test, pred))


def run_em(
    X_counts: csr_matrix,
    probs_init: np.ndarray,
    mode: str,
    max_iter: int,
    tol: float,
    alpha: float,
    force_full_iterations: bool = False,
) -> Tuple[NBModel, int, np.ndarray]:
    _n_docs, n_classes = probs_init.shape
    probs = probs_init.copy()

    if mode not in {"hard", "soft"}:
        raise ValueError(f"Unknown EM mode: {mode}")

    if mode == "hard":
        # Paper EM-hard keeps L fixed and updates only RU probabilistically.
        fixed_mask = probs_init.sum(axis=1) > 0
        ru_mask = ~fixed_mask

        model = train_nb_from_prob_labels(X_counts, probs, alpha=alpha)
        if np.any(ru_mask):
            ru_probs = predict_proba_nb(model, X_counts[ru_mask])
            probs[ru_mask] = ru_probs

        n_iter = 0
        for it in range(1, max_iter + 1):
            model = train_nb_from_prob_labels(X_counts, probs, alpha=alpha)
            if not np.any(ru_mask):
                n_iter = it
                if not force_full_iterations:
                    break
                continue

            updated = predict_proba_nb(model, X_counts[ru_mask])
            delta = float(np.max(np.abs(updated - probs[ru_mask])))

            probs[ru_mask] = updated
            probs[fixed_mask] = probs_init[fixed_mask]
            n_iter = it
            if (not force_full_iterations) and delta < tol:
                break

        final_model = train_nb_from_prob_labels(X_counts, probs, alpha=alpha)
        return final_model, n_iter, probs

    # Paper EM-soft allows both L and RU probabilities to keep changing.
    n_iter = 0
    for it in range(1, max_iter + 1):
        model = train_nb_from_prob_labels(X_counts, probs, alpha=alpha)
        updated = predict_proba_nb(model, X_counts)
        delta = float(np.max(np.abs(updated - probs)))
        probs = updated
        n_iter = it
        if (not force_full_iterations) and delta < tol:
            break

    final_model = train_nb_from_prob_labels(X_counts, probs, alpha=alpha)
    return final_model, n_iter, probs


def best_cluster_accuracy(y_true: np.ndarray, cluster_ids: np.ndarray, n_classes: int) -> float:
    max_cluster = int(cluster_ids.max()) + 1
    conf = np.zeros((n_classes, max_cluster), dtype=np.int64)
    for yt, cid in zip(y_true, cluster_ids):
        conf[int(yt), int(cid)] += 1

    row_ind, col_ind = linear_sum_assignment(-conf)
    matched = conf[row_ind, col_ind].sum()
    return float(matched / y_true.size)


def cosine_kmeans(
    X_input: csr_matrix,
    n_clusters: int,
    random_state: int,
    n_init: int = 10,
    max_iter: int = 60,
    init_centers: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    X = normalize(X_input, norm="l2")
    n_docs, _n_features = X.shape
    rng = np.random.default_rng(random_state)

    def make_init() -> np.ndarray:
        if init_centers is not None:
            c = np.asarray(init_centers, dtype=np.float64).copy()
            return np.asarray(normalize(csr_matrix(c), norm="l2").toarray())
        seeds = rng.choice(n_docs, size=n_clusters, replace=False)
        c = X[seeds].toarray()
        return np.asarray(normalize(csr_matrix(c), norm="l2").toarray())

    best_labels: Optional[np.ndarray] = None
    best_centers: Optional[np.ndarray] = None
    best_obj = -np.inf

    effective_inits = 1 if init_centers is not None else n_init
    for _ in range(effective_inits):
        centers = make_init()
        prev_labels: Optional[np.ndarray] = None

        for _iter in range(max_iter):
            sims = X @ centers.T
            labels = np.asarray(np.argmax(sims, axis=1)).ravel()
            if prev_labels is not None and np.array_equal(labels, prev_labels):
                break
            prev_labels = labels

            new_centers = np.zeros_like(centers)
            for k in range(n_clusters):
                idx = np.where(labels == k)[0]
                if idx.size == 0:
                    fallback = int(rng.integers(0, n_docs))
                    new_centers[k] = X[fallback].toarray().ravel()
                else:
                    centroid = X[idx].mean(axis=0)
                    new_centers[k] = np.asarray(centroid).ravel()
            centers = np.asarray(normalize(csr_matrix(new_centers), norm="l2").toarray())

        final_sims = X @ centers.T
        final_labels = np.asarray(np.argmax(final_sims, axis=1)).ravel()
        obj = float(np.asarray(final_sims.max(axis=1)).ravel().sum())

        if obj > best_obj:
            best_obj = obj
            best_labels = final_labels
            best_centers = centers

    assert best_labels is not None
    assert best_centers is not None
    return best_labels, best_centers, best_obj


def assign_by_cosine_centers(X_input: csr_matrix, centers: np.ndarray) -> np.ndarray:
    X = normalize(X_input, norm="l2")
    c = np.asarray(normalize(csr_matrix(centers), norm="l2").toarray())
    sims = X @ c.T
    return np.asarray(np.argmax(sims, axis=1)).ravel()


def run_original_kmeans_baseline(
    X_train_tfidf: csr_matrix,
    X_test_tfidf: csr_matrix,
    y_test: np.ndarray,
    n_classes: int,
    runs: int,
    seed: int,
) -> float:
    accs: List[float] = []
    for i in range(runs):
        _labels, centers, _obj = cosine_kmeans(
            X_train_tfidf,
            n_clusters=n_classes,
            random_state=seed + i,
            n_init=1,
            max_iter=TALK_ORIGINAL_KMEANS_MAX_ITER,
        )
        pred_clusters = assign_by_cosine_centers(X_test_tfidf, centers)
        accs.append(best_cluster_accuracy(y_test, pred_clusters, n_classes))
    return float(np.mean(accs))


def run_rwords_kmeans_baseline_talk(
    X_train_tfidf: csr_matrix,
    X_test_tfidf: csr_matrix,
    y_test: np.ndarray,
    rep_tfidf: csr_matrix,
    words_per_class: int,
    n_classes: int,
) -> float:
    init_centers = normalize(rep_tfidf, norm="l2").toarray()
    max_iter = TALK_RWORDS_MAX_ITER.get(words_per_class, PAPER_KMEANS_MAX_ITER)

    if np.any(np.linalg.norm(init_centers, axis=1) == 0):
        _labels, centers, _obj = cosine_kmeans(
            X_train_tfidf,
            n_clusters=n_classes,
            random_state=0,
            n_init=10,
            max_iter=max_iter,
        )
    else:
        _labels, centers, _obj = cosine_kmeans(
            X_train_tfidf,
            n_clusters=n_classes,
            random_state=0,
            n_init=1,
            max_iter=max_iter,
            init_centers=init_centers,
        )

    pred_clusters = assign_by_cosine_centers(X_test_tfidf, centers)
    return best_cluster_accuracy(y_test, pred_clusters, n_classes)


def run_wsim_baseline(sim_test: np.ndarray, y_test: np.ndarray, n_classes: int, seed: int) -> float:
    rng = np.random.default_rng(seed)
    pred = np.argmax(sim_test, axis=1)
    zero_rows = np.max(sim_test, axis=1) <= 0
    if np.any(zero_rows):
        pred[zero_rows] = rng.integers(0, n_classes, size=np.sum(zero_rows))
    return float(accuracy_score(y_test, pred))


def build_representative_pool_from_csv(
    words_df: pd.DataFrame,
    class_names: List[str],
    feature_names: np.ndarray,
) -> RepresentativePool:
    columns = set(words_df.columns)
    required = {"class", "word"}
    missing = sorted(required - columns)
    if missing:
        raise ValueError("Representative words table is missing required column(s): " + ", ".join(missing))

    scoped = words_df.copy()
    if "dataset" in columns:
        scoped = scoped[scoped["dataset"] == DATASET_NAME]
    if scoped.empty:
        raise ValueError(f"No representative words found for dataset '{DATASET_NAME}'.")

    if "rank" in columns:
        scoped["rank"] = pd.to_numeric(scoped["rank"], errors="coerce")
        scoped = scoped.sort_values(["class", "rank"], kind="mergesort")
    else:
        scoped["_row_order"] = np.arange(len(scoped))
        scoped = scoped.sort_values(["class", "_row_order"], kind="mergesort")

    class_to_idx = {name: i for i, name in enumerate(class_names)}
    vocab_index = {str(word): i for i, word in enumerate(feature_names)}
    selected_by_words: RepresentativePool = {
        i: {words_per_class: [] for words_per_class in WORD_COUNTS} for i in range(len(class_names))
    }
    unknown_classes: Set[str] = set()
    dropped_oov = 0

    for _, row in scoped.iterrows():
        class_name = str(row["class"]).strip()
        token_raw = str(row["word"]).strip()
        if not class_name or not token_raw:
            continue

        requested_words = None
        if "words" in scoped.columns and not pd.isna(row.get("words")):
            requested_words = int(row["words"])
            if requested_words not in WORD_COUNTS:
                raise ValueError(
                    f"Representative table has unsupported words count {requested_words!r} for {DATASET_NAME}. "
                    f"Expected one of: {', '.join(str(v) for v in WORD_COUNTS)}"
                )

        cls_idx = class_to_idx.get(class_name)
        if cls_idx is None:
            unknown_classes.add(class_name)
            continue

        wid = vocab_index.get(token_raw)
        if wid is None:
            wid = vocab_index.get(token_raw.lower())
        if wid is None:
            dropped_oov += 1
            continue

        target_counts = [requested_words] if requested_words is not None else WORD_COUNTS
        for words_per_class in target_counts:
            if wid not in selected_by_words[cls_idx][words_per_class]:
                selected_by_words[cls_idx][words_per_class].append(wid)

    if unknown_classes:
        supported = ", ".join(class_names)
        bad = ", ".join(sorted(unknown_classes))
        raise ValueError(
            f"Representative table has unknown class name(s) for {DATASET_NAME}: {bad}. "
            f"Supported classes: {supported}"
        )

    normalized: RepresentativePool = {i: {words_per_class: [] for words_per_class in WORD_COUNTS} for i in range(len(class_names))}
    for cls_idx in range(len(class_names)):
        has_count_specific = any(selected_by_words[cls_idx][words_per_class] for words_per_class in WORD_COUNTS)
        for words_per_class in WORD_COUNTS:
            words = selected_by_words[cls_idx][words_per_class]
            if not words and has_count_specific:
                raise ValueError(
                    f"Representative table is missing {words_per_class}-word entries for class "
                    f"'{class_names[cls_idx]}' in dataset {DATASET_NAME}."
                )
            normalized[cls_idx][words_per_class] = words

    empty_classes = [class_names[i] for i, words in normalized.items() if not words[WORD_COUNTS[0]]]
    if empty_classes:
        raise ValueError(
            "Representative table has no usable in-vocabulary words for class(es): " + ", ".join(empty_classes)
        )

    if dropped_oov > 0:
        print(f"[WARN] Dropped {dropped_oov} out-of-vocabulary representative words for dataset {DATASET_NAME}.")

    if "words" not in scoped.columns:
        target_words = max(WORD_COUNTS)
        short_classes = [class_names[i] for i, words in normalized.items() if len(words[WORD_COUNTS[0]]) < target_words]
        if short_classes:
            print(
                f"[WARN] Dataset {DATASET_NAME} has fewer than {target_words} words for class(es): "
                f"{', '.join(short_classes)}. Runs with larger word counts will use available words only."
            )
        for cls_idx in range(len(class_names)):
            base_words = normalized[cls_idx][WORD_COUNTS[0]]
            normalized[cls_idx] = {
                words_per_class: base_words[:words_per_class] for words_per_class in WORD_COUNTS
            }
    else:
        short_classes = [
            class_names[i]
            for i, per_words in normalized.items()
            if any(len(per_words[words_per_class]) < words_per_class for words_per_class in WORD_COUNTS)
        ]
        if short_classes:
            print(
                f"[WARN] Dataset {DATASET_NAME} has fewer than requested words for class(es): "
                f"{', '.join(short_classes)}."
            )

    return normalized


def representative_words_to_table(
    representative_pool: RepresentativePool,
    feature_names: np.ndarray,
    class_names: List[str],
    max_words: int,
) -> pd.DataFrame:
    rows: List[dict] = []
    for cls_idx, words_by_count in representative_pool.items():
        cname = class_names[cls_idx]
        for words_per_class in WORD_COUNTS:
            words = words_by_count[words_per_class]
            for rank, wid in enumerate(words[: min(words_per_class, max_words)], start=1):
                rows.append(
                    {
                        "dataset": DATASET_NAME,
                        "class": cname,
                        "words": words_per_class,
                        "rank": rank,
                        "word": feature_names[wid],
                    }
                )
    return pd.DataFrame(rows)


def compare_with_paper(experiment_df: pd.DataFrame, paper_df: pd.DataFrame) -> pd.DataFrame:
    if paper_df.empty:
        return pd.DataFrame()

    exp = experiment_df.copy()
    exp["t"] = exp["t"].astype("Int64")

    paper = paper_df.copy()
    paper["t"] = paper["t"].astype("Int64")

    merged = exp.merge(
        paper,
        on=["dataset", "model", "t", "words"],
        how="inner",
    )
    if merged.empty:
        return merged

    merged["abs_error"] = (merged["accuracy"] - merged["paper_accuracy"]).abs()
    merged["error_pct_point"] = merged["abs_error"] * 100.0
    merged["within_10pct"] = merged["abs_error"] <= 0.10
    return merged.sort_values(["dataset", "model", "t", "words"]).reset_index(drop=True)


def build_summary(experiment_df: pd.DataFrame, comparison_df: pd.DataFrame) -> dict:
    summary = {
        "num_results": int(len(experiment_df)),
        "datasets": sorted(experiment_df["dataset"].unique().tolist()),
    }

    if not comparison_df.empty:
        summary.update(
            {
                "num_compared_points": int(len(comparison_df)),
                "mean_abs_error": float(comparison_df["abs_error"].mean()),
                "max_abs_error": float(comparison_df["abs_error"].max()),
                "within_10pct_ratio": float(comparison_df["within_10pct"].mean()),
                "all_within_10pct": bool(comparison_df["within_10pct"].all()),
            }
        )

    return summary


def extract_paper_figure3_values(pdf_path: Path) -> pd.DataFrame:
    """Extract Figure 3 bar values from the paper PDF.

    Kept local to avoid dependence on shared experiment pipeline code.
    """

    if not pdf_path.exists():
        return pd.DataFrame()

    try:
        import pdfplumber
    except Exception:
        return pd.DataFrame()

    plot_regions = [
        ("SCI", 65.846, 147.444, 0.50, 1.00),
        ("REC", 185.644, 269.524, 0.50, 1.00),
        ("TALK", 305.267, 393.229, 0.30, 1.00),
        ("COMP", 429.645, 518.629, 0.30, 1.00),
    ]

    records: List[dict] = []
    with pdfplumber.open(str(pdf_path)) as pdf:
        page = pdf.pages[4]
        bars_all = [
            r
            for r in page.rects
            if r.get("fill") and 4.0 < float(r.get("width", 0.0)) < 6.0
        ]

        for dataset, top, bottom, y_min, y_max in plot_regions:
            bars = [r for r in bars_all if abs(float(r["bottom"]) - bottom) < 0.03]
            bars = sorted(bars, key=lambda r: float(r["x0"]))

            groups: List[List[dict]] = []
            cur: List[dict] = []
            for b in bars:
                if not cur or float(b["x0"]) - float(cur[-1]["x0"]) <= 11.0:
                    cur.append(b)
                else:
                    groups.append(cur)
                    cur = [b]
            if cur:
                groups.append(cur)

            if len(groups) != 16:
                raise RuntimeError(f"Unexpected group count for {dataset}: {len(groups)}")

            for gidx, g in enumerate(groups):
                start = float(g[0]["x0"])
                expected = np.array([start + i * 4.92 for i in range(4)], dtype=np.float64)
                tops = np.full(4, bottom, dtype=np.float64)
                used_slots: set[int] = set()

                for bar in g:
                    x = float(bar["x0"])
                    slot_order = np.argsort(np.abs(expected - x))
                    slot = None
                    for cand in slot_order:
                        if int(cand) not in used_slots:
                            slot = int(cand)
                            break
                    if slot is None:
                        continue
                    used_slots.add(slot)
                    tops[slot] = float(bar["top"])

                model, t_value = PAPER_MODELS[gidx]
                for slot, words in enumerate(WORD_COUNTS):
                    bar_height = bottom - tops[slot]
                    value = y_min + (bar_height / (bottom - top)) * (y_max - y_min)
                    value = float(np.clip(value, y_min, y_max))
                    records.append(
                        {
                            "dataset": dataset,
                            "model": model,
                            "t": t_value,
                            "words": words,
                            "paper_accuracy": value,
                        }
                    )

    return pd.DataFrame.from_records(records)


def load_keyword_dict(py_path: Path) -> Dict[str, Dict[str, List[str]]]:
    if not py_path.exists():
        raise FileNotFoundError(f"Keyword dict file not found: {py_path}")

    spec = importlib.util.spec_from_file_location("keyword_tables_module_talk", py_path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load keyword dict file: {py_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    if not hasattr(module, "KEYWORD_TABLES"):
        raise ValueError(f"{py_path} must define KEYWORD_TABLES")

    keyword_tables = getattr(module, "KEYWORD_TABLES")
    if not isinstance(keyword_tables, dict):
        raise ValueError("KEYWORD_TABLES must be a dict")

    return keyword_tables


def keyword_dict_to_dataframe(keyword_tables: Dict[str, Dict[str, object]]) -> pd.DataFrame:
    rows: List[dict] = []
    if DATASET_NAME not in keyword_tables:
        available = ", ".join(sorted(str(k) for k in keyword_tables.keys()))
        raise ValueError(
            f"KEYWORD_TABLES missing dataset '{DATASET_NAME}'. "
            f"Available datasets in dict: [{available}]."
        )

    cls_map = keyword_tables[DATASET_NAME]
    if not isinstance(cls_map, dict):
        raise ValueError(f"KEYWORD_TABLES['{DATASET_NAME}'] must be a dict")

    for class_name, words in cls_map.items():
        if isinstance(words, list):
            for rank, word in enumerate(words, start=1):
                rows.append(
                    {
                        "dataset": DATASET_NAME,
                        "class": class_name,
                        "rank": rank,
                        "word": str(word),
                    }
                )
            continue

        if isinstance(words, dict):
            for words_per_class in sorted(words.keys(), key=int):
                word_list = words[words_per_class]
                if not isinstance(word_list, list):
                    raise ValueError(
                        f"KEYWORD_TABLES['{DATASET_NAME}']['{class_name}']['{words_per_class}'] must be a list"
                    )
                for rank, word in enumerate(word_list, start=1):
                    rows.append(
                        {
                            "dataset": DATASET_NAME,
                            "class": class_name,
                            "words": int(words_per_class),
                            "rank": rank,
                            "word": str(word),
                        }
                    )
            continue

        raise ValueError(f"KEYWORD_TABLES['{DATASET_NAME}']['{class_name}'] must be a list or dict")
    return pd.DataFrame.from_records(rows)


def load_keywords_dataframe(
    keyword_source: str,
    keywords_csv: Optional[Path],
    keywords_dict_file: Optional[Path],
) -> pd.DataFrame:
    if keyword_source == "csv":
        if keywords_csv is None:
            raise ValueError("--keywords-csv is required when --keyword-source=csv")
        if not keywords_csv.exists():
            raise FileNotFoundError(f"Keywords CSV not found: {keywords_csv}")
        return pd.read_csv(keywords_csv)

    if keyword_source == "dict":
        if keywords_dict_file is None:
            raise ValueError("--keywords-dict-file is required when --keyword-source=dict")
        keyword_tables = load_keyword_dict(keywords_dict_file)
        return keyword_dict_to_dataframe(keyword_tables)

    raise ValueError(f"Unsupported keyword source: {keyword_source}")


def keywords_df_to_dict(words_df: pd.DataFrame) -> Dict[str, Dict[str, object]]:
    if words_df.empty:
        return {}

    required = {"dataset", "class", "word"}
    missing = sorted(required - set(words_df.columns))
    if missing:
        raise ValueError("Keywords table missing required column(s): " + ", ".join(missing))

    scoped = words_df[words_df["dataset"] == DATASET_NAME].copy()
    if "rank" in scoped.columns:
        scoped["rank"] = pd.to_numeric(scoped["rank"], errors="coerce")
        scoped = scoped.sort_values(["dataset", "class", "rank"], kind="mergesort")
    else:
        scoped["_row_order"] = range(len(scoped))
        scoped = scoped.sort_values(["dataset", "class", "_row_order"], kind="mergesort")

    if "words" in scoped.columns:
        scoped["words"] = pd.to_numeric(scoped["words"], errors="coerce").astype("Int64")

    class_map: Dict[str, object] = {}
    for class_name, g in scoped.groupby("class", sort=False):
        if "words" in g.columns and g["words"].notna().any():
            per_count: Dict[int, List[str]] = {}
            for words_per_class, gg in g.groupby("words", sort=True):
                if pd.isna(words_per_class):
                    continue
                per_count[int(words_per_class)] = [str(w) for w in gg["word"].tolist()]
            if per_count:
                class_map[str(class_name)] = per_count
                continue

        class_map[str(class_name)] = [str(w) for w in g["word"].tolist()]
    return {DATASET_NAME: class_map}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run frozen TALK workflow: keyword selection + all TALK experiments + plots. "
            "This script is isolated from generic multi-dataset pipeline changes."
        )
    )
    parser.add_argument("--paper-pdf", type=Path, default=Path("/Users/austin/Downloads/aaai04-labelWords.pdf"))
    parser.add_argument("--output-dir", type=Path, default=Path("results_talk"))
    parser.add_argument("--plots-dir", type=Path, default=None)
    parser.add_argument("--data-home", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--max-features", type=int, default=20000)
    parser.add_argument("--min-df", type=int, default=3)
    parser.add_argument("--em-tol", type=float, default=1e-4)
    parser.add_argument("--kmeans-runs", type=int, default=10)
    parser.add_argument(
        "--keyword-source",
        choices=["dict", "csv"],
        default="dict",
        help="Where representative words come from for the frozen TALK pipeline.",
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


def build_frozen_config_snapshot(args: argparse.Namespace) -> dict:
    cfg = json.loads(json.dumps(TALK_PIPELINE_FIXED_CONFIG))
    cfg["runtime"] = {
        "seed": int(args.seed),
        "max_features": int(args.max_features),
        "min_df": int(args.min_df),
        "em_tol": float(args.em_tol),
        "kmeans_runs": int(args.kmeans_runs),
        "keyword_source": str(args.keyword_source),
        "keywords_dict_file": str(args.keywords_dict_file) if args.keywords_dict_file is not None else None,
        "keywords_csv": str(args.keywords_csv) if args.keywords_csv is not None else None,
    }
    cfg["output"] = {
        "output_dir": str(args.output_dir),
        "plots_dir": str(args.plots_dir) if args.plots_dir is not None else None,
    }
    return cfg


def run_talk_experiments(
    artifacts: DatasetArtifacts,
    seed: int,
    em_tol: float,
    kmeans_runs: int,
    representative_pool: RepresentativePool,
) -> Tuple[pd.DataFrame, RepresentativePool]:
    X_train_counts = artifacts.X_train_counts
    X_test_counts = artifacts.X_test_counts
    X_train_tfidf = artifacts.X_train_tfidf
    X_test_tfidf = artifacts.X_test_tfidf
    y_train = artifacts.y_train
    y_test = artifacts.y_test

    n_classes = len(artifacts.class_names)
    vocab_size = X_train_counts.shape[1]

    rows: List[dict] = []

    # pure NB baseline
    pure_nb = MultinomialNB(alpha=1.0)
    pure_nb.fit(X_train_counts, y_train)
    pure_nb_acc = float(accuracy_score(y_test, pure_nb.predict(X_test_counts)))

    # Original kmeans baseline
    original_kmeans_acc = run_original_kmeans_baseline(
        X_train_tfidf,
        X_test_tfidf,
        y_test,
        n_classes=n_classes,
        runs=kmeans_runs,
        seed=seed,
    )

    # Step 3: use the same externally supplied representative words for NB/EM, R-words and W.sim.

    for words_per_class in WORD_COUNTS:
        rep_counts = build_representative_matrix(
            representative_pool,
            n_classes=n_classes,
            vocab_size=vocab_size,
            words_per_class=words_per_class,
        )

        rep_tfidf = artifacts.tfidf_transformer.transform(rep_counts)
        rep_tfidf = normalize(rep_tfidf, norm="l2")

        # Paper W.sim uses the same tf-idf cosine similarities as the NB/EM initialization step.
        sim_train = (X_train_tfidf @ rep_tfidf.T).toarray()
        sim_test = (X_test_tfidf @ rep_tfidf.T).toarray()

        # Baselines independent of t
        rwords_acc = run_rwords_kmeans_baseline_talk(
            X_train_tfidf,
            X_test_tfidf,
            y_test,
            rep_tfidf,
            words_per_class=words_per_class,
            n_classes=n_classes,
        )
        wsim_acc = run_wsim_baseline(sim_test, y_test, n_classes=n_classes, seed=seed + words_per_class)

        rows.extend(
            [
                {
                    "dataset": DATASET_NAME,
                    "model": "Original",
                    "t": None,
                    "words": words_per_class,
                    "accuracy": original_kmeans_acc,
                },
                {
                    "dataset": DATASET_NAME,
                    "model": "R-words",
                    "t": None,
                    "words": words_per_class,
                    "accuracy": rwords_acc,
                },
                {
                    "dataset": DATASET_NAME,
                    "model": "W.sim",
                    "t": None,
                    "words": words_per_class,
                    "accuracy": wsim_acc,
                },
                {
                    "dataset": DATASET_NAME,
                    "model": "pure NB",
                    "t": None,
                    "words": words_per_class,
                    "accuracy": pure_nb_acc,
                },
            ]
        )

        for t_value in T_VALUES:
            probs_init, _labeled_mask = initialize_probabilistic_labels(sim_train, t_percent=t_value)
            nb_alpha = PAPER_NB_ALPHA
            em_iter_limit = PAPER_EM_MAX_ITER

            nb_model = train_nb_from_prob_labels(X_train_counts, probs_init, alpha=nb_alpha)
            nb_acc = evaluate_nb_accuracy(nb_model, X_test_counts, y_test)

            em_hard_model, _em_hard_iter, _ = run_em(
                X_train_counts,
                probs_init,
                mode="hard",
                max_iter=em_iter_limit,
                tol=em_tol,
                alpha=nb_alpha,
                force_full_iterations=True,
            )
            em_hard_acc = evaluate_nb_accuracy(em_hard_model, X_test_counts, y_test)

            em_soft_model, _em_soft_iter, _ = run_em(
                X_train_counts,
                probs_init,
                mode="soft",
                max_iter=em_iter_limit,
                tol=em_tol,
                alpha=nb_alpha,
                force_full_iterations=True,
            )
            em_soft_acc = evaluate_nb_accuracy(em_soft_model, X_test_counts, y_test)

            rows.extend(
                [
                    {
                        "dataset": DATASET_NAME,
                        "model": "NB",
                        "t": t_value,
                        "words": words_per_class,
                        "accuracy": nb_acc,
                    },
                    {
                        "dataset": DATASET_NAME,
                        "model": "EM-hard",
                        "t": t_value,
                        "words": words_per_class,
                        "accuracy": em_hard_acc,
                    },
                    {
                        "dataset": DATASET_NAME,
                        "model": "EM-soft",
                        "t": t_value,
                        "words": words_per_class,
                        "accuracy": em_soft_acc,
                    },
                ]
            )

    result_df = pd.DataFrame(rows)
    return result_df, representative_pool


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.data_home.mkdir(parents=True, exist_ok=True)
    plots_dir = args.plots_dir or (args.output_dir / "plots")

    keywords_df = load_keywords_dataframe(
        keyword_source=args.keyword_source,
        keywords_csv=args.keywords_csv,
        keywords_dict_file=args.keywords_dict_file,
    )

    frozen_cfg = build_frozen_config_snapshot(args)
    frozen_cfg_path = args.output_dir / "talk_frozen_config.json"
    with frozen_cfg_path.open("w", encoding="utf-8") as f:
        json.dump(frozen_cfg, f, indent=2, ensure_ascii=False)

    print(f"=== Running dataset: {DATASET_NAME} (frozen pipeline) ===")
    print(
        "TALK paper-faithful settings: "
        f"NB alpha={PAPER_NB_ALPHA}, "
        f"EM-hard max_iter={PAPER_EM_MAX_ITER}, "
        f"EM-soft max_iter={PAPER_EM_MAX_ITER}, "
        f"Original max_iter={TALK_ORIGINAL_KMEANS_MAX_ITER}, "
        f"R-words max_iter={TALK_RWORDS_MAX_ITER}"
    )

    keyword_tables = keywords_df_to_dict(keywords_df)
    print("=== Keyword tables (dict) ===")
    print(pprint.pformat(keyword_tables, width=120, sort_dicts=False))

    paper_df = extract_paper_figure3_values(args.paper_pdf)
    if not paper_df.empty:
        paper_df.to_csv(args.output_dir / "paper_figure3_values.csv", index=False)

    artifacts = load_talk_artifacts(
        data_home=args.data_home,
        seed=args.seed,
        max_features=args.max_features,
        min_df=args.min_df,
    )

    feature_names = np.array(artifacts.vectorizer.get_feature_names_out())
    representative_pool = build_representative_pool_from_csv(
        keywords_df,
        class_names=artifacts.class_names,
        feature_names=feature_names,
    )

    result_df, representative_pool = run_talk_experiments(
        artifacts=artifacts,
        seed=args.seed,
        em_tol=args.em_tol,
        kmeans_runs=args.kmeans_runs,
        representative_pool=representative_pool,
    )

    feature_names = np.array(artifacts.vectorizer.get_feature_names_out())
    words_df = representative_words_to_table(
        representative_pool,
        feature_names,
        artifacts.class_names,
        max_words=max(WORD_COUNTS),
    )

    result_df.to_csv(args.output_dir / "experiment_results.csv", index=False)
    words_df.to_csv(args.output_dir / "selected_representative_words.csv", index=False)

    comparison_df = compare_with_paper(result_df, paper_df)
    if not comparison_df.empty:
        comparison_df.to_csv(args.output_dir / "paper_comparison.csv", index=False)

    summary = build_summary(result_df, comparison_df)
    with (args.output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("=== Experiment complete ===")
    print("Datasets:", DATASET_NAME)
    print("Frozen config:", frozen_cfg_path)
    print("Results:", args.output_dir / "experiment_results.csv")
    print("Keywords used:", args.output_dir / "selected_representative_words.csv")
    if not paper_df.empty:
        print("Paper values:", args.output_dir / "paper_figure3_values.csv")
    if not comparison_df.empty:
        print("Comparison:", args.output_dir / "paper_comparison.csv")

    generate_plots(args.output_dir, plots_dir)
    print("=== Plot generation complete ===")
    print("Output:", plots_dir)


if __name__ == "__main__":
    main()
