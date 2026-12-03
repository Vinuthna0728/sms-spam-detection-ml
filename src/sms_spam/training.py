
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.feature_extraction.text import (
    CountVectorizer,
    TfidfVectorizer,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from .preprocessing import normalize_message


logger = logging.getLogger(__name__)

RANDOM_SPLIT_CANDIDATES = 100


# =========================================================
# 1. DUPLICATE-AWARE TRAIN-TEST SPLITTING
# =========================================================

def _create_group_split(
    messages: pd.Series,
    labels: pd.Series,
    test_size: float,
    random_state: int,
):
    """
    Create a train-test split without allowing identical
    normalized SMS messages to appear in both sets.

    GroupShuffleSplit keeps all records belonging to the
    same message group together.

    Among multiple candidate splits, select the one that
    most closely matches the requested test size and
    original class distribution.
    """

    if not 0.05 <= test_size <= 0.50:
        raise ValueError(
            "test_size must be between 0.05 and 0.50."
        )

    # Group identical normalized messages together.
    groups, unique_groups = pd.factorize(
        messages,
        sort=False,
    )

    if len(unique_groups) < 2:
        raise ValueError(
            "At least two unique normalized SMS messages "
            "are required for train-test splitting."
        )

    # Check that both classes are available.
    if set(labels.unique()) != {"ham", "spam"}:
        raise ValueError(
            "Training requires both ham and spam classes."
        )

    overall_distribution = (
        labels.value_counts(normalize=True)
        .reindex(["ham", "spam"], fill_value=0)
    )

    splitter = GroupShuffleSplit(
        n_splits=RANDOM_SPLIT_CANDIDATES,
        test_size=test_size,
        random_state=random_state,
    )

    best_split = None
    best_score = float("inf")

    for train_indices, test_indices in splitter.split(
        messages,
        labels,
        groups=groups,
    ):

        train_labels = labels.iloc[train_indices]
        test_labels = labels.iloc[test_indices]

        # Both classes must exist in both partitions.
        if (
            set(train_labels.unique()) != {"ham", "spam"}
            or set(test_labels.unique()) != {"ham", "spam"}
        ):
            continue

        actual_test_fraction = (
            len(test_indices) / len(messages)
        )

        test_distribution = (
            test_labels.value_counts(normalize=True)
            .reindex(["ham", "spam"], fill_value=0)
        )

        # Penalize deviations from the desired test size
        # and the original class distribution.
        size_error = abs(
            actual_test_fraction - test_size
        )

        distribution_error = float(
            np.abs(
                test_distribution - overall_distribution
            ).sum()
        )

        score = size_error + distribution_error

        if score < best_score:
            best_score = score
            best_split = (
                train_indices,
                test_indices,
            )

    if best_split is None:
        raise ValueError(
            "Unable to create a valid duplicate-aware "
            "train-test split containing both classes. "
            "Check the dataset's unique message groups."
        )

    train_indices, test_indices = best_split

    # Final leakage verification.
    train_groups = set(groups[train_indices])
    test_groups = set(groups[test_indices])

    overlap = train_groups.intersection(test_groups)

    if overlap:
        raise RuntimeError(
            "Data leakage detected: identical message groups "
            "occur in both training and testing partitions."
        )

    logger.info(
        "Duplicate-aware split completed. "
        "Training records: %d | Testing records: %d | "
        "Unique message groups: %d",
        len(train_indices),
        len(test_indices),
        len(unique_groups),
    )

    logger.info(
        "Training class distribution: %s",
        train_labels_distribution(
            labels.iloc[train_indices]
        ),
    )

    logger.info(
        "Testing class distribution: %s",
        train_labels_distribution(
            labels.iloc[test_indices]
        ),
    )

    return train_indices, test_indices


def train_labels_distribution(labels: pd.Series) -> dict:
    """Return class counts for logging."""

    return {
        label: int(count)
        for label, count in labels.value_counts().items()
    }


# =========================================================
# 2. MODEL TRAINING AND EVALUATION
# =========================================================

def train_and_evaluate(
    dataset: pd.DataFrame,
    test_size: float = 0.20,
    random_state: int = 42,
):
    """
    Train and evaluate six machine learning configurations.

    Algorithms:
        1. Multinomial Naive Bayes
        2. Logistic Regression
        3. Linear Support Vector Machine

    Feature extraction:
        1. TF-IDF
        2. Bag of Words

    Evaluation:
        Accuracy
        Spam Precision
        Spam Recall
        Spam F1-score
        Confusion Matrix

    Returns:
        results:
            DataFrame containing model performance.

        fitted_models:
            Dictionary of independently trained sklearn pipelines.

        evaluations:
            Dictionary containing confusion matrices.
    """

    # -----------------------------------------------------
    # INPUT VALIDATION
    # -----------------------------------------------------

    required_columns = {"label", "message"}

    if not required_columns.issubset(dataset.columns):
        raise ValueError(
            "Dataset must contain 'label' and 'message' columns."
        )

    if dataset.empty:
        raise ValueError(
            "Cannot train models using an empty dataset."
        )

    if not 0.05 <= test_size <= 0.50:
        raise ValueError(
            "test_size must be between 0.05 and 0.50."
        )

    # Create independent copies.
    data = dataset[
        ["label", "message"]
    ].copy().reset_index(drop=True)

    data["label"] = (
        data["label"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    if not data["label"].isin(["ham", "spam"]).all():
        raise ValueError(
            "Dataset labels must contain only ham and spam."
        )

    if data["message"].isna().any():
        raise ValueError(
            "Dataset contains missing SMS messages."
        )

    if not data["message"].map(
        lambda value: isinstance(value, str)
    ).all():
        raise ValueError(
            "Every SMS message must be a string."
        )

    # -----------------------------------------------------
    # TEXT PREPROCESSING
    # -----------------------------------------------------

    logger.info(
        "Starting SMS text preprocessing."
    )

    x = data["message"].map(
        normalize_message
    )

    y = data["label"]

    # Remove records that become empty after normalization.
    valid_mask = x.str.len() > 0

    x = x[valid_mask].reset_index(drop=True)
    y = y[valid_mask].reset_index(drop=True)

    if x.empty:
        raise ValueError(
            "No valid messages remain after preprocessing."
        )

    if set(y.unique()) != {"ham", "spam"}:
        raise ValueError(
            "Both ham and spam classes must remain after preprocessing."
        )

    logger.info(
        "Preprocessing completed for %d messages.",
        len(x),
    )

    # -----------------------------------------------------
    # DUPLICATE-AWARE TRAIN-TEST SPLIT
    # -----------------------------------------------------

    train_indices, test_indices = _create_group_split(
        messages=x,
        labels=y,
        test_size=test_size,
        random_state=random_state,
    )

    x_train = x.iloc[train_indices]
    x_test = x.iloc[test_indices]

    y_train = y.iloc[train_indices]
    y_test = y.iloc[test_indices]

    # -----------------------------------------------------
    # CLASSIFIERS
    # -----------------------------------------------------

    classifiers = {
        "Multinomial Naive Bayes": MultinomialNB(
            alpha=1.0,
        ),

        "Logistic Regression": LogisticRegression(
            C=1.0,
            max_iter=2000,
            class_weight=None,
            random_state=random_state,
        ),

        "Linear SVM": LinearSVC(
            C=1.0,
            max_iter=5000,
            random_state=random_state,
        ),
    }

    # -----------------------------------------------------
    # FEATURE EXTRACTION METHODS
    # -----------------------------------------------------

    vectorizers = {
        "TF-IDF": TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=1,
            sublinear_tf=True,
        ),

        "Bag of Words": CountVectorizer(
            ngram_range=(1, 2),
            min_df=1,
        ),
    }

    # -----------------------------------------------------
    # MODEL TRAINING
    # -----------------------------------------------------

    fitted_models = {}
    evaluations = {}
    rows = []

    logger.info(
        "Starting six model-feature experiments."
    )

    for feature_name, vectorizer in vectorizers.items():

        for model_name, classifier in classifiers.items():

            key = (
                f"{model_name} + {feature_name}"
            )

            logger.info(
                "Training experiment: %s",
                key,
            )

            # IMPORTANT:
            # Clone both objects so every experiment gets
            # an independent vectorizer and classifier.
            pipeline = Pipeline([
                (
                    "vectorizer",
                    clone(vectorizer),
                ),
                (
                    "classifier",
                    clone(classifier),
                ),
            ])

            # Fit on training records only.
            pipeline.fit(
                x_train,
                y_train,
            )

            # Predict unseen test records.
            predictions = pipeline.predict(
                x_test,
            )

            # -------------------------------------------------
            # EVALUATION METRICS
            # -------------------------------------------------

            accuracy = accuracy_score(
                y_test,
                predictions,
            )

            spam_precision = precision_score(
                y_test,
                predictions,
                pos_label="spam",
                zero_division=0,
            )

            spam_recall = recall_score(
                y_test,
                predictions,
                pos_label="spam",
                zero_division=0,
            )

            spam_f1 = f1_score(
                y_test,
                predictions,
                pos_label="spam",
                zero_division=0,
            )

            # Confusion matrix order:
            # [[True Ham, False Spam],
            #  [False Ham, True Spam]]
            cm = confusion_matrix(
                y_test,
                predictions,
                labels=["ham", "spam"],
            )

            # -------------------------------------------------
            # STORE INDEPENDENT TRAINED MODEL
            # -------------------------------------------------

            fitted_models[key] = pipeline

            evaluations[key] = {
                "confusion_matrix": cm.tolist(),
                "test_records": int(len(y_test)),
                "train_records": int(len(y_train)),
            }

            # -------------------------------------------------
            # STORE RESULTS
            # -------------------------------------------------

            rows.append({
                "model": model_name,
                "features": feature_name,
                "accuracy": accuracy,
                "spam_precision": spam_precision,
                "spam_recall": spam_recall,
                "spam_f1": spam_f1,
            })

            logger.info(
                "Completed %s | Accuracy: %.4f | "
                "Spam F1: %.4f",
                key,
                accuracy,
                spam_f1,
            )

    # -----------------------------------------------------
    # FINAL RESULTS
    # -----------------------------------------------------

    results = pd.DataFrame(rows)

    results = results.sort_values(
        [
            "spam_f1",
            "spam_recall",
            "spam_precision",
        ],
        ascending=False,
    ).reset_index(drop=True)

    logger.info(
        "All experiments completed successfully."
    )

    logger.info(
        "Training records: %d | Testing records: %d",
        len(x_train),
        len(x_test),
    )

    logger.info(
        "Best configuration: %s + %s",
        results.iloc[0]["model"],
        results.iloc[0]["features"],
    )

    return (
        results,
        fitted_models,
        evaluations,
    )
