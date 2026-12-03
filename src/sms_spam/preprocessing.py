
from __future__ import annotations

import re


# ---------------------------------------------------------
# REGULAR EXPRESSIONS
# ---------------------------------------------------------

_URL_RE = re.compile(
    r"https?://\S+|www\.\S+",
    flags=re.IGNORECASE,
)

_EMAIL_RE = re.compile(
    r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b"
)

_NON_TEXT_RE = re.compile(
    r"[^a-z0-9£$€!?'\s]"
)

_SPACE_RE = re.compile(
    r"\s+"
)


# ---------------------------------------------------------
# TEXT NORMALIZATION
# ---------------------------------------------------------

def normalize_message(message: str) -> str:
    """
    Normalize an SMS message before feature extraction.

    Operations:
    1. Validate input.
    2. Convert text to lowercase.
    3. Replace URLs with the token 'url'.
    4. Replace email addresses with the token 'email'.
    5. Remove unwanted characters.
    6. Normalize whitespace.

    Negations, digits and useful punctuation are preserved.
    """

    if not isinstance(message, str):
        raise ValueError("Message must be text.")

    text = message.strip().lower()

    # Replace URLs with a meaningful token.
    text = _URL_RE.sub(" url ", text)

    # Replace email addresses.
    text = _EMAIL_RE.sub(" email ", text)

    # Remove unwanted characters.
    text = _NON_TEXT_RE.sub(" ", text)

    # Normalize multiple spaces.
    text = _SPACE_RE.sub(" ", text).strip()

    return text
