
from __future__ import annotations

import logging
from typing import Any

from sklearn.pipeline import Pipeline

from .preprocessing import normalize_message

logger = logging.getLogger(__name__)


def predict_message(message: str, model: Pipeline) -> dict[str, Any]:
    """
    Predict whether an SMS message is ham or spam.

    Args:
        message: User-provided SMS text.
        model: Trained sklearn Pipeline containing the vectorizer
               and classifier.

    Returns:
        Dictionary containing prediction and diagnostic details.
    """

    if not isinstance(message, str):
        raise ValueError("SMS message must be text.")

    message = message.strip()

    if not message:
        raise ValueError("Enter a non-empty SMS message.")

    if len(message) > 5000:
        raise ValueError(
            "Message is too long. Maximum length is 5,000 characters."
        )

    if not isinstance(model, Pipeline):
        raise TypeError("A trained sklearn Pipeline is required.")

    normalized_message = normalize_message(message)

    if not normalized_message:
        raise ValueError(
            "The message became empty after preprocessing."
        )

    prediction = model.predict([normalized_message])[0]

    result = {
        "label": str(prediction),
        "normalized_message": normalized_message,
        "model_classes": [str(value) for value in model.classes_],
    }

    # Diagnostic score for binary classifiers such as Linear SVM.
    if hasattr(model, "decision_function"):
        scores = model.decision_function([normalized_message])
        result["decision_score"] = float(scores[0])

    logger.info(
        "SMS prediction completed. Prediction=%s",
        prediction,
    )

    return result
