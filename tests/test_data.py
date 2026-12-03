
import pandas as pd
import pytest

from sms_spam.data import _validate_frame, DatasetError


def test_validates_and_preserves_exact_duplicates():

    frame = pd.DataFrame({
        "label": ["ham", "ham", "spam"],
        "message": ["hello", "hello", "claim prize"],
    })

    result = _validate_frame(frame)

    # Original records are preserved for dataset analysis.
    assert len(result) == 3

    # Verify duplicate detection.
    assert result.duplicated(
        subset=["label", "message"]
    ).sum() == 1


def test_requires_both_classes():

    frame = pd.DataFrame({
        "label": ["ham"],
        "message": ["hello"],
    })

    with pytest.raises(DatasetError):
        _validate_frame(frame)


def test_normalizes_labels():

    frame = pd.DataFrame({
        "label": ["HAM", "SPAM"],
        "message": ["hello", "claim prize"],
    })

    result = _validate_frame(frame)

    assert result["label"].tolist() == ["ham", "spam"]
