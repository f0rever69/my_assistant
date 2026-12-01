"""Configuration for prompt admission and model response review."""

from pydantic import BaseModel, Field


class PromptSecurityConfig(BaseModel):
    enabled: bool = True
    max_input_chars: int = Field(default=24_000, ge=1, le=200_000)
    intent_model: str | None = None
    intent_timeout_seconds: float = Field(default=8.0, gt=0, le=60)
    intent_fail_closed: bool = True
    review_output: bool = True
