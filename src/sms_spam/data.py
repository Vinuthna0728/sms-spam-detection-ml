
from __future__ import annotations

import io
import logging
import urllib.request
import zipfile

from pathlib import Path
from typing import BinaryIO

import pandas as pd


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

logger = logging.getLogger(__name__)

UCI_DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/"
    "228/sms+spam+collection.zip"
)

REQUIRED_LABELS = {"ham", "spam"}

VALID_CSV_LABEL_COLUMNS = (
    "label",
    "v1",
    "category",
    "class",
)

VALID_CSV_MESSAGE_COLUMNS = (
    "message",
    "v2",
    "text",
    "sms",
)


# ---------------------------------------------------------
# CUSTOM EXCEPTION
# ---------------------------------------------------------

class DatasetError(ValueError):
    """Raised when a dataset is invalid or cannot be loaded."""


# ---------------------------------------------------------
# DATA VALIDATION
# ---------------------------------------------------------

def _validate_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """
    Validate and normalize the SMS dataset.

    Expected columns:
        label   -> ham or spam
        message -> SMS message content

    Returns:
        A validated pandas DataFrame.
    """

    required_columns = {"label", "message"}

    if not required_columns.issubset(frame.columns):
        raise DatasetError(
            "Dataset must contain 'label' and 'message' columns."
        )

    result = frame[["label", "message"]].copy()

    # Remove missing records.
    result = result.dropna(subset=["label", "message"])

    # Normalize labels.
    result["label"] = (
        result["label"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    # Convert message values to strings.
    result["message"] = result["message"].astype(str)

    # Remove records with unsupported labels.
    result = result[
        result["label"].isin(REQUIRED_LABELS)
    ]

    # Remove empty messages.
    result = result[
        result["message"].str.strip().str.len() > 0
    ]

    if result.empty:
        raise DatasetError(
            "No valid SMS messages were found in the dataset."
        )

    # Both classes must be available.
    available_labels = set(result["label"].unique())

    if available_labels != REQUIRED_LABELS:
        raise DatasetError(
            "Dataset must contain examples of both "
            "'ham' and 'spam'."
        )

    # Preserve original records, including duplicates.
    # Report duplicates instead of silently removing them.
    duplicate_count = int(
        result.duplicated(
            subset=["label", "message"]
        ).sum()
    )

    if duplicate_count:
        logger.warning(
            "Dataset contains %d exact duplicate records. "
            "They have been preserved.",
            duplicate_count,
        )

    result = result.reset_index(drop=True)

    logger.info(
        "Dataset validation completed. "
        "Total records: %d | Ham: %d | Spam: %d",
        len(result),
        int((result["label"] == "ham").sum()),
        int((result["label"] == "spam").sum()),
    )

    return result


# ---------------------------------------------------------
# ORIGINAL UCI DATASET PARSER
# ---------------------------------------------------------

def _parse_uci_text(raw: str) -> pd.DataFrame:
    """
    Parse the original UCI SMS Spam Collection text file.

    Important:
        Each record begins with a label followed by a tab.
        The remaining content is treated as the SMS message.

    partition() splits only at the first tab, preserving
    any additional tab characters inside the message.
    """

    records = []

    for line_number, line in enumerate(
        raw.splitlines(),
        start=1,
    ):

        if not line.strip():
            continue

        label, separator, message = line.partition("\t")

        if not separator:
            logger.warning(
                "Skipping malformed record at line %d.",
                line_number,
            )
            continue

        label = label.strip().lower()

        if label not in REQUIRED_LABELS:
            logger.warning(
                "Skipping unsupported label at line %d.",
                line_number,
            )
            continue

        records.append({
            "label": label,
            "message": message,
        })

    if not records:
        raise DatasetError(
            "The UCI dataset contains no valid records."
        )

    frame = pd.DataFrame(
        records,
        columns=["label", "message"],
    )

    logger.info(
        "Parsed %d records from the original UCI file.",
        len(frame),
    )

    return frame


# ---------------------------------------------------------
# UPLOADED DATASET PARSER
# ---------------------------------------------------------

def _read_upload(
    uploaded_file: BinaryIO,
    filename: str,
    max_upload_mb: int,
) -> pd.DataFrame:
    """
    Read and validate an uploaded CSV, TSV or TXT dataset.

    Supported CSV column names:
        label / v1 / category / class
        message / v2 / text / sms

    TSV and TXT:
        First column = label
        Remaining text after first tab = message
    """

    content = uploaded_file.getvalue()

    # Validate upload size.
    max_size_bytes = max_upload_mb * 1024 * 1024

    if len(content) > max_size_bytes:
        raise DatasetError(
            f"Upload exceeds the maximum size of "
            f"{max_upload_mb} MB."
        )

    suffix = Path(filename).suffix.lower()

    try:

        # ---------------------------------------------
        # TSV / TXT FILES
        # ---------------------------------------------

        if suffix in {".tsv", ".txt"}:

            raw = content.decode(
                "utf-8-sig",
                errors="replace",
            )

            records = []

            for line_number, line in enumerate(
                raw.splitlines(),
                start=1,
            ):

                if not line.strip():
                    continue

                label, separator, message = line.partition("\t")

                if not separator:
                    logger.warning(
                        "Skipping malformed uploaded record "
                        "at line %d.",
                        line_number,
                    )
                    continue

                records.append({
                    "label": label.strip().lower(),
                    "message": message,
                })

            frame = pd.DataFrame(
                records,
                columns=["label", "message"],
            )

        # ---------------------------------------------
        # CSV FILES
        # ---------------------------------------------

        elif suffix == ".csv":

            buffer = io.BytesIO(content)

            frame = pd.read_csv(
                buffer,
                encoding="utf-8-sig",
                on_bad_lines="error",
            )

            # Normalize column names for matching.
            columns = {
                str(column).strip().lower(): column
                for column in frame.columns
            }

            label_column = next(
                (
                    columns[name]
                    for name in VALID_CSV_LABEL_COLUMNS
                    if name in columns
                ),
                None,
            )

            message_column = next(
                (
                    columns[name]
                    for name in VALID_CSV_MESSAGE_COLUMNS
                    if name in columns
                ),
                None,
            )

            if label_column is None:
                raise DatasetError(
                    "CSV must contain a label column "
                    "(label, v1, category or class)."
                )

            if message_column is None:
                raise DatasetError(
                    "CSV must contain a message column "
                    "(message, v2, text or sms)."
                )

            frame = frame.rename(
                columns={
                    label_column: "label",
                    message_column: "message",
                }
            )

        else:
            raise DatasetError(
                "Unsupported file format. "
                "Please upload CSV, TSV or TXT."
            )

        return _validate_frame(frame)

    except DatasetError:
        raise

    except Exception as exc:

        logger.exception(
            "Uploaded dataset parsing failed."
        )

        raise DatasetError(
            "Unable to parse the uploaded dataset. "
            "Please verify its format and column names."
        ) from exc


# ---------------------------------------------------------
# DOWNLOAD ORIGINAL UCI DATASET
# ---------------------------------------------------------

def _download_uci() -> pd.DataFrame:
    """
    Download and load the original UCI SMS Spam Collection.

    Expected original dataset:
        Total messages: 5574
        Ham messages:   4827
        Spam messages:   747
    """

    request = urllib.request.Request(
        UCI_DATASET_URL,
        headers={
            "User-Agent": "SMS-Spam-Detection/1.0"
        },
    )

    try:

        logger.info(
            "Downloading the UCI SMS Spam Collection."
        )

        with urllib.request.urlopen(
            request,
            timeout=30,
        ) as response:

            archive_bytes = response.read()

        # ---------------------------------------------
        # EXTRACT ZIP ARCHIVE
        # ---------------------------------------------

        with zipfile.ZipFile(
            io.BytesIO(archive_bytes)
        ) as archive:

            target = next(
                (
                    name
                    for name in archive.namelist()
                    if name.endswith("SMSSpamCollection")
                ),
                None,
            )

            if target is None:
                raise DatasetError(
                    "SMSSpamCollection was not found "
                    "inside the downloaded UCI archive."
                )

            raw = archive.read(target).decode(
                "utf-8",
                errors="replace",
            )

        # ---------------------------------------------
        # PARSE ORIGINAL DATA
        # ---------------------------------------------

        frame = _parse_uci_text(raw)

        # ---------------------------------------------
        # VALIDATE DATA
        # ---------------------------------------------

        validated_frame = _validate_frame(frame)

        logger.info(
            "UCI dataset loaded successfully. "
            "Total: %d | Ham: %d | Spam: %d",
            len(validated_frame),
            int(
                (validated_frame["label"] == "ham").sum()
            ),
            int(
                (validated_frame["label"] == "spam").sum()
            ),
        )

        return validated_frame

    except DatasetError:
        raise

    except zipfile.BadZipFile as exc:

        logger.exception(
            "Downloaded UCI archive is corrupted."
        )

        raise DatasetError(
            "The downloaded UCI ZIP archive is invalid."
        ) from exc

    except Exception as exc:

        logger.exception(
            "UCI dataset download failed."
        )

        raise DatasetError(
            "Could not download the UCI dataset. "
            "Check your internet connection or upload "
            "a local dataset copy."
        ) from exc


# ---------------------------------------------------------
# MAIN DATASET LOADER
# ---------------------------------------------------------

def load_dataset(
    source: str,
    uploaded_file=None,
    max_upload_mb: int = 10,
) -> pd.DataFrame:
    """
    Main dataset-loading function.

    Args:
        source:
            UCI SMS Spam Collection or uploaded dataset.

        uploaded_file:
            Streamlit uploaded file object.

        max_upload_mb:
            Maximum allowed uploaded file size.

    Returns:
        Validated pandas DataFrame.
    """

    if max_upload_mb <= 0:
        raise ValueError(
            "max_upload_mb must be greater than zero."
        )

    if source == "UCI SMS Spam Collection":
        return _download_uci()

    if source == "Upload a dataset":

        if uploaded_file is None:
            raise DatasetError(
                "Please select a dataset file to upload."
            )

        return _read_upload(
            uploaded_file=uploaded_file,
            filename=uploaded_file.name,
            max_upload_mb=max_upload_mb,
        )

    raise DatasetError(
        "Unsupported dataset source selected."
    )
