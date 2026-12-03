from __future__ import annotations
from dataclasses import dataclass
import os

@dataclass(frozen=True)
class Settings:
    test_size: float = 0.20
    random_state: int = 42
    max_upload_mb: int = 10
    min_message_chars: int = 1
    max_message_chars: int = 5000

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            test_size=float(os.getenv("SMS_TEST_SIZE", "0.20")),
            random_state=int(os.getenv("SMS_RANDOM_STATE", "42")),
            max_upload_mb=int(os.getenv("SMS_MAX_UPLOAD_MB", "10")),
        )
