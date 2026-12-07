# Generated with OpenAI Codex; see ATTRIBUTION.md.
from dataclasses import dataclass
import math
import os
from pathlib import Path
import re


@dataclass(frozen=True, slots=True)
class Settings:
    model_path: Path = Path("models/trained_policy.pt")
    model_sha256: str | None = None
    torch_threads: int = 1
    session_ttl_seconds: float = 1800
    max_sessions: int = 100

    def __post_init__(self) -> None:
        if self.model_sha256 is not None and re.fullmatch("[0-9a-f]{64}", self.model_sha256) is None:
            raise ValueError("model_sha256 must be a lowercase SHA-256 hex digest")
        for name in ("torch_threads", "max_sessions"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not math.isfinite(self.session_ttl_seconds) or self.session_ttl_seconds <= 0:
            raise ValueError("session_ttl_seconds must be finite and positive")

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            model_path=Path(os.environ.get("POKER_MODEL_PATH", "models/trained_policy.pt")),
            model_sha256=os.environ.get("POKER_MODEL_SHA256"),
            torch_threads=int(os.environ.get("POKER_TORCH_THREADS", "1")),
            session_ttl_seconds=float(os.environ.get("POKER_SESSION_TTL_SECONDS", "1800")),
            max_sessions=int(os.environ.get("POKER_MAX_SESSIONS", "100")),
        )
