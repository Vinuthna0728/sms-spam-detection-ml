from sms_spam.config import Settings
from __future__ import annotations

import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.feature_extraction.text import CountVectorizer

from sms_spam.config import Settings
from sms_spam.data import load_dataset, DatasetError
from sms_spam.training import train_and_evaluate
from sms_spam.inference import predict_message
from sms_spam.preprocessing import normalize_message


# =========================================================
# 1. APPLICATION CONFIGURATION
# =========================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="SMS Spam Detection",
    page_icon="📩",
    layout="wide",
    initial_sidebar_state="expanded",
)

settings = Settings.from_env()


# =========================================================
# 2. HELPER FUNCTIONS
# =========================================================

def calculate_word_frequency(
    messages: pd.Series,
    top_n: int = 15,
) -> pd.DataFrame:
    """
    Calculate the most frequently occurring words
    in a collection of SMS messages.

    Uses CountVectorizer with English stop-word removal.
    """

    cleaned_messages = (
        messages
        .dropna()
        .astype(str)
        .map(normalize_message)
    )

    cleaned_messages = cleaned_messages[
        cleaned_messages.str.strip().ne("")
    ]

    if cleaned_messages.empty:
        return pd.DataFrame(
            columns=["word", "frequency"]
        )

    vectorizer = CountVectorizer(
        stop_words="english",
        token_pattern=r"(?u)\b[a-zA-Z]{2,}\b",
        max_features=5000,
    )

    try:
        matrix = vectorizer.fit_transform(
            cleaned_messages
        )

    except ValueError:
        return pd.DataFrame(
            columns=["word", "frequency"]
        )

    frequencies = np.asarray(
        matrix.sum(axis=0)
    ).ravel()

    vocabulary = vectorizer.get_feature_names_out()

    result = pd.DataFrame({
        "word": vocabulary,
        "frequency": frequencies,
    })

    return (
        result
        .sort_values(
            "frequency",
            ascending=False,
        )
        .head(top_n)
        .reset_index(drop=True)
    )


def display_word_frequency_chart(
    data: pd.DataFrame,
    title: str,
):
    """Display a horizontal word-frequency chart."""

    if data.empty:
        st.info(
            "Not enough valid words to generate this chart."
        )
        return

    chart_data = data.sort_values(
        "frequency",
        ascending=True,
    )

    fig, ax = plt.subplots(
        figsize=(8, 5),
    )

    ax.barh(
        chart_data["word"],
        chart_data["frequency"],
    )

    ax.set_title(
        title,
        fontsize=13,
        fontweight="bold",
    )

    ax.set_xlabel("Word Frequency")
    ax.set_ylabel("Words")

    ax.grid(
        axis="x",
        alpha=0.25,
    )

    fig.tight_layout()

    st.pyplot(
        fig,
        clear_figure=True,
    )

    plt.close(fig)


# =========================================================
# 3. APPLICATION HEADER
# =========================================================

st.title("SMS Spam Detection")

st.caption(
    "Machine Learning Based SMS Classification | "
    "Natural Language Processing | "
    "Naive Bayes · Logistic Regression · Linear SVM"
)

st.markdown(
    """
    This application identifies whether an SMS message is
    **Spam** or **Ham (Legitimate Message)** using natural
    language processing and supervised machine learning.
    """
)


# =========================================================
# 4. SIDEBAR CONFIGURATION
# =========================================================

with st.sidebar:

    st.header("Dataset Configuration")

    source = st.radio(
        "Choose dataset source",
        [
            "UCI SMS Spam Collection",
            "Upload a dataset",
        ],
    )

    uploaded_file = st.file_uploader(
        "Upload CSV or TSV dataset",
        type=["csv", "tsv", "txt"],
        disabled=(source != "Upload a dataset"),
        help=(
            "Required columns: label and message. "
            "Labels must be ham or spam."
        ),
    )

    st.divider()

    st.header("Evaluation Settings")

    test_size = st.slider(
        "Test set fraction",
        min_value=0.10,
        max_value=0.40,
        value=settings.test_size,
        step=0.05,
    )

    random_state = st.number_input(
        "Random seed",
        min_value=0,
        max_value=100000,
        value=settings.random_state,
    )

    st.caption(
        "A duplicate-aware group train-test split is used. "
        "Identical normalized messages are kept in the "
        "same partition. Vectorizers are fitted only "
        "on training data."
    )


# =========================================================
# 5. DATASET LOADING
# =========================================================

try:

    with st.spinner(
        "Loading and validating dataset..."
    ):

        dataset = load_dataset(
            source=source,
            uploaded_file=uploaded_file,
            max_upload_mb=settings.max_upload_mb,
        )

except DatasetError as exc:

    st.error(
        f"Dataset Error: {exc}"
    )

    st.stop()

except Exception:

    logger.exception(
        "Unexpected dataset loading failure."
    )

    st.error(
        "An unexpected error occurred while loading "
        "the dataset. Check the application logs."
    )

    st.stop()


# =========================================================
# 6. DATASET SUMMARY
# =========================================================

class_counts = (
    dataset["label"]
    .value_counts()
    .reindex(
        ["ham", "spam"],
        fill_value=0,
    )
)

total_messages = len(dataset)

ham_count = int(class_counts["ham"])
spam_count = int(class_counts["spam"])

duplicate_count = int(
    dataset.duplicated(
        subset=["label", "message"]
    ).sum()
)

st.success(
    f"Dataset loaded successfully: "
    f"{total_messages:,} messages."
)

col1, col2, col3 = st.columns(3)

col1.metric(
    "Total Messages",
    f"{total_messages:,}",
)

col2.metric(
    "Ham Messages",
    f"{ham_count:,}",
)

col3.metric(
    "Spam Messages",
    f"{spam_count:,}",
)


# =========================================================
# 7. APPLICATION TABS
# =========================================================

overview_tab, training_tab, prediction_tab, preview_tab = (
    st.tabs([
        "Dataset Analysis",
        "Train & Evaluate",
        "Classify a Message",
        "Data Preview",
    ])
)


# =========================================================
# 8. EXPLORATORY DATA ANALYSIS
# =========================================================

with overview_tab:

    st.header("Exploratory Data Analysis")

    st.write(
        "Explore the class distribution, message lengths "
        "and frequently occurring words in spam and "
        "legitimate SMS messages."
    )

    # -----------------------------------------------------
    # 8.1 CLASS DISTRIBUTION
    # -----------------------------------------------------

    st.subheader("Class Distribution")

    left_col, right_col = st.columns(2)

    with left_col:

        st.bar_chart(
            class_counts,
            x_label="Message Category",
            y_label="Number of Messages",
        )

    with right_col:

        class_summary = pd.DataFrame({
            "Label": [
                "ham",
                "spam",
            ],
            "Count": [
                ham_count,
                spam_count,
            ],
            "Percentage": [
                round(
                    ham_count / total_messages * 100,
                    2,
                ),
                round(
                    spam_count / total_messages * 100,
                    2,
                ),
            ],
        })

        st.dataframe(
            class_summary,
            use_container_width=True,
            hide_index=True,
        )

    st.caption(
        "Figure 3.1: Distribution of Spam and Ham Messages."
    )

    st.divider()

    # -----------------------------------------------------
    # 8.2 MESSAGE LENGTH DISTRIBUTION
    # -----------------------------------------------------

    st.subheader("Message Length Distribution")

    message_lengths = (
        dataset["message"].str.len()
    )

    length_bins = pd.cut(
        message_lengths,
        bins=12,
        duplicates="drop",
    )

    length_counts = length_bins.value_counts(
        sort=False,
    )

    length_chart = pd.DataFrame({
        "Length Range": [
            str(interval)
            for interval in length_counts.index
        ],
        "Number of Messages": (
            length_counts.values
        ),
    })

    length_chart = length_chart.set_index(
        "Length Range"
    )

    st.bar_chart(
        length_chart,
        x_label="SMS Message Length Range",
        y_label="Number of Messages",
    )

    st.caption(
        "Figure 3.2: Distribution of SMS Message Lengths."
    )

    st.divider()

    # -----------------------------------------------------
    # 8.3 MESSAGE LENGTH STATISTICS
    # -----------------------------------------------------

    st.subheader("Message Length Statistics")

    length_statistics = dataset.assign(
        message_length=message_lengths
    ).groupby("label")["message_length"].agg(
        [
            "count",
            "mean",
            "median",
            "min",
            "max",
        ]
    ).round(2)

    st.dataframe(
        length_statistics,
        use_container_width=True,
    )

    st.divider()

    # -----------------------------------------------------
    # 8.4 SPAM WORD FREQUENCY
    # -----------------------------------------------------

    st.subheader(
        "Most Frequently Occurring Words in Spam Messages"
    )

    spam_messages = dataset.loc[
        dataset["label"] == "spam",
        "message",
    ]

    spam_word_frequency = calculate_word_frequency(
        spam_messages,
        top_n=15,
    )

    display_word_frequency_chart(
        spam_word_frequency,
        "Most Frequent Words in Spam Messages",
    )

    st.caption(
        "Figure 3.3: Most Frequently Occurring Words "
        "in Spam Messages."
    )

    if not spam_word_frequency.empty:

        with st.expander(
            "View Spam Word Frequency Table"
        ):

            st.dataframe(
                spam_word_frequency,
                use_container_width=True,
                hide_index=True,
            )

    st.divider()

    # -----------------------------------------------------
    # 8.5 HAM WORD FREQUENCY
    # -----------------------------------------------------

    st.subheader(
        "Most Frequently Occurring Words in Ham Messages"
    )

    ham_messages = dataset.loc[
        dataset["label"] == "ham",
        "message",
    ]

    ham_word_frequency = calculate_word_frequency(
        ham_messages,
        top_n=15,
    )

    display_word_frequency_chart(
        ham_word_frequency,
        "Most Frequent Words in Ham Messages",
    )

    st.caption(
        "Figure 3.4: Most Frequently Occurring Words "
        "in Ham Messages."
    )

    if not ham_word_frequency.empty:

        with st.expander(
            "View Ham Word Frequency Table"
        ):

            st.dataframe(
                ham_word_frequency,
                use_container_width=True,
                hide_index=True,
            )

    st.divider()

    # -----------------------------------------------------
    # 8.6 DATASET QUALITY
    # -----------------------------------------------------

    st.subheader("Dataset Quality Analysis")

    empty_message_count = int(
        dataset["message"]
        .str.strip()
        .eq("")
        .sum()
    )

    quality_col1, quality_col2 = st.columns(2)

    quality_col1.metric(
        "Exact Duplicate Records",
        duplicate_count,
    )

    quality_col2.metric(
        "Empty Messages",
        empty_message_count,
    )

    st.caption(
        "Exact duplicates are preserved in the original "
        "dataset for analysis. The model training stage "
        "uses duplicate-aware splitting."
    )


# =========================================================
# 9. MODEL TRAINING AND EVALUATION
# =========================================================

with training_tab:

    st.header(
        "Machine Learning Model Comparison"
    )

    st.write(
        """
        Three supervised machine learning algorithms are
        evaluated using two different text representations.
        """
    )

    st.markdown(
        """
        **Algorithms**

        - Multinomial Naive Bayes
        - Logistic Regression
        - Linear Support Vector Machine

        **Feature extraction methods**

        - Bag of Words
        - TF-IDF
        """
    )

    st.divider()

    # -----------------------------------------------------
    # 9.1 TRAIN ALL MODELS
    # -----------------------------------------------------

    if st.button(
        "Train All Models",
        type="primary",
    ):

        try:

            with st.spinner(
                "Training and evaluating all six experiments..."
            ):

                results, fitted_models, evaluations = (
                    train_and_evaluate(
                        dataset=dataset,
                        test_size=float(test_size),
                        random_state=int(random_state),
                    )
                )

                # Save trained objects in session state.
                st.session_state["model_results"] = results

                st.session_state["fitted_models"] = (
                    fitted_models
                )

                st.session_state["evaluations"] = (
                    evaluations
                )

                st.session_state["training_config"] = {
                    "test_size": float(test_size),
                    "random_state": int(random_state),
                }

                st.session_state["trained_dataset_source"] = (
                    source
                )

            st.success(
                "All six model-feature combinations "
                "have been trained successfully."
            )

        except Exception:

            logger.exception(
                "Model training and evaluation failed."
            )

            st.error(
                "Model training failed. Check the terminal "
                "logs for the complete error."
            )

    # -----------------------------------------------------
    # 9.2 DISPLAY MODEL RESULTS
    # -----------------------------------------------------

    if "model_results" in st.session_state:

        results = st.session_state[
            "model_results"
        ]

        st.subheader(
            "Model Performance Comparison"
        )

        st.dataframe(
            results.style.format({
                "accuracy": "{:.4f}",
                "spam_precision": "{:.4f}",
                "spam_recall": "{:.4f}",
                "spam_f1": "{:.4f}",
            }),
            use_container_width=True,
            hide_index=True,
        )

        # -------------------------------------------------
        # 9.3 BEST MODEL
        # -------------------------------------------------

        best_model = results.iloc[0]

        st.subheader(
            "Best Performing Configuration"
        )

        st.info(
            f"""
            **Algorithm:** {best_model['model']}

            **Feature Extraction:** {best_model['features']}

            **Accuracy:** {best_model['accuracy']:.4f}

            **Spam Precision:** {best_model['spam_precision']:.4f}

            **Spam Recall:** {best_model['spam_recall']:.4f}

            **Spam F1-score:** {best_model['spam_f1']:.4f}
            """
        )

        st.caption(
            "The best configuration is ranked by spam "
            "F1-score, followed by recall and precision."
        )

        # -------------------------------------------------
        # 9.4 DOWNLOAD RESULTS
        # -------------------------------------------------

        st.download_button(
            label="Download Model Comparison Results",
            data=results.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="sms_model_comparison.csv",
            mime="text/csv",
        )

        st.divider()

        # -------------------------------------------------
        # 9.5 GROUPED MODEL PERFORMANCE CHART
        # -------------------------------------------------

        st.subheader(
            "Performance Metrics Visualization"
        )

        metrics = [
            "accuracy",
            "spam_precision",
            "spam_recall",
            "spam_f1",
        ]

        metric_labels = [
            "Accuracy",
            "Precision",
            "Recall",
            "F1-score",
        ]

        chart_data = results[
            ["model", "features"] + metrics
        ].copy()

        chart_data["Configuration"] = (
            chart_data["model"]
            + " + "
            + chart_data["features"]
        )

        x = np.arange(
            len(chart_data)
        )

        width = 0.19

        fig, ax = plt.subplots(
            figsize=(13, 6),
        )

        for index, metric in enumerate(metrics):

            offset = (
                index - (len(metrics) - 1) / 2
            ) * width

            ax.bar(
                x + offset,
                chart_data[metric],
                width,
                label=metric_labels[index],
            )

        ax.set_title(
            "Comparison of Machine Learning Models",
            fontsize=15,
            fontweight="bold",
        )

        ax.set_xlabel(
            "Model Configuration"
        )

        ax.set_ylabel(
            "Evaluation Score"
        )

        ax.set_xticks(x)

        ax.set_xticklabels(
            chart_data["Configuration"],
            rotation=25,
            ha="right",
        )

        ax.set_ylim(
            0,
            1.05,
        )

        ax.legend()

        ax.grid(
            axis="y",
            alpha=0.25,
        )

        fig.tight_layout()

        st.pyplot(
            fig,
            clear_figure=True,
        )

        plt.close(fig)

        st.caption(
            "Each group compares accuracy, precision, "
            "recall and F1-score for one model configuration."
        )

        st.divider()

        # -------------------------------------------------
        # 9.6 CONFUSION MATRIX
        # -------------------------------------------------

        st.subheader(
            "Confusion Matrix"
        )

        evaluations = st.session_state[
            "evaluations"
        ]

        selected_model = st.selectbox(
            "Select model configuration",
            list(evaluations.keys()),
        )

        selected_evaluation = evaluations[
            selected_model
        ]

        cm = np.asarray(
            selected_evaluation["confusion_matrix"]
        )

        confusion_matrix_df = pd.DataFrame(
            cm,
            index=[
                "Actual Ham",
                "Actual Spam",
            ],
            columns=[
                "Predicted Ham",
                "Predicted Spam",
            ],
        )

        st.dataframe(
            confusion_matrix_df,
            use_container_width=True,
        )

        st.caption(
            "Rows represent actual labels. "
            "Columns represent predicted labels."
        )

        fig, ax = plt.subplots(
            figsize=(6, 5),
        )

        image = ax.imshow(
            cm,
            interpolation="nearest",
        )

        ax.set_title(
            f"Confusion Matrix - {selected_model}"
        )

        ax.set_xlabel(
            "Predicted Label"
        )

        ax.set_ylabel(
            "Actual Label"
        )

        ax.set_xticks(
            [0, 1],
            ["Ham", "Spam"],
        )

        ax.set_yticks(
            [0, 1],
            ["Ham", "Spam"],
        )

        for row in range(2):

            for column in range(2):

                ax.text(
                    column,
                    row,
                    str(cm[row, column]),
                    ha="center",
                    va="center",
                    fontsize=13,
                )

        fig.colorbar(
            image,
            ax=ax,
        )

        fig.tight_layout()

        st.pyplot(
            fig,
            clear_figure=True,
        )

        plt.close(fig)

        # -------------------------------------------------
        # 9.7 TRAINING SPLIT INFORMATION
        # -------------------------------------------------

        st.divider()

        st.subheader(
            "Training Configuration"
        )

        training_config = st.session_state[
            "training_config"
        ]

        config_col1, config_col2 = st.columns(2)

        config_col1.metric(
            "Requested Test Fraction",
            f"{training_config['test_size']:.0%}",
        )

        config_col2.metric(
            "Random Seed",
            training_config["random_state"],
        )

        st.caption(
            "The actual test fraction may differ slightly "
            "from the requested fraction because duplicate "
            "message groups are kept together."
        )

    else:

        st.info(
            "Click 'Train All Models' to train and evaluate "
            "the six model-feature combinations."
        )


# =========================================================
# 10. SMS MESSAGE CLASSIFICATION
# =========================================================

with prediction_tab:

    st.header(
        "SMS Message Classification"
    )

    st.write(
        "Enter an SMS message to predict whether it is "
        "spam or a legitimate message."
    )

    message = st.text_area(
        "Enter SMS Message",
        placeholder=(
            "Example: Congratulations! You have won "
            "a free prize. Claim now!"
        ),
        height=140,
        max_chars=5000,
    )

    if "fitted_models" in st.session_state:

        available_models = list(
            st.session_state["fitted_models"].keys()
        )

        selected_prediction_model = st.selectbox(
            "Choose trained model",
            available_models,
            key="prediction_model",
        )

    else:

        selected_prediction_model = None

        st.warning(
            "Train the models first before classifying "
            "new SMS messages."
        )

    if st.button(
        "Classify SMS",
        type="primary",
        disabled=(
            not message.strip()
            or selected_prediction_model is None
        ),
    ):

        try:

            model = st.session_state[
                "fitted_models"
            ][selected_prediction_model]

            result = predict_message(
                message=message,
                model=model,
            )

            predicted_label = result["label"]

            st.subheader(
                "Prediction Result"
            )

            if predicted_label == "spam":

                st.error(
                    "SPAM MESSAGE DETECTED"
                )

                st.write(
                    "The selected machine learning model "
                    "classifies this SMS as spam."
                )

            elif predicted_label == "ham":

                st.success(
                    "HAM - LEGITIMATE MESSAGE"
                )

                st.write(
                    "The selected machine learning model "
                    "classifies this SMS as legitimate."
                )

            else:

                st.warning(
                    "The model returned an unexpected label."
                )

            st.caption(
                f"Model used: {selected_prediction_model}"
            )

            st.warning(
                "Predictions are automated estimates and "
                "may occasionally be incorrect."
            )

        except ValueError as exc:

            st.warning(
                str(exc)
            )

        except Exception:

            logger.exception(
                "SMS prediction failed."
            )

            st.error(
                "Unable to classify this message. "
                "Check the application logs."
            )


# =========================================================
# 11. DATASET PREVIEW
# =========================================================

with preview_tab:

    st.header(
        "Dataset Preview"
    )

    st.write(
        "Explore the first 100 records from the "
        "validated SMS dataset."
    )

    st.dataframe(
        dataset.head(100),
        use_container_width=True,
        hide_index=True,
    )

    st.divider()

    st.subheader(
        "Dataset Summary"
    )

    st.write(
        f"Total records: {total_messages:,}"
    )

    st.write(
        f"Ham messages: {ham_count:,}"
    )

    st.write(
        f"Spam messages: {spam_count:,}"
    )

    st.write(
        f"Exact duplicate records: {duplicate_count:,}"
    )

    st.download_button(
        label="Download Validated Dataset",
        data=dataset.to_csv(
            index=False
        ).encode("utf-8"),
        file_name="sms_spam_dataset.csv",
        mime="text/csv",
    )


# =========================================================
# 12. APPLICATION FOOTER
# =========================================================

st.divider()

st.caption(
    "SMS Spam Detection System | "
    "UCI SMS Spam Collection | "
    "Python · Streamlit · Scikit-learn"
)

st.caption(
    "Academic Machine Learning Case Study | "
    "Natural Language Processing and Text Classification"
)
