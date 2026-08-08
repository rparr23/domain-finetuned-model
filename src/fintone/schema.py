from datetime import date
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Label(StrEnum):
    NEGATIVE = "negative"
    NEUTRAL = "neutral"
    POSITIVE = "positive"


class DomainRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    id: str = Field(min_length=1)
    text: str = Field(min_length=12, max_length=3000)
    label: Label
    source_id: str = Field(min_length=1)
    issuer_id: str = Field(min_length=1)
    event_date: date | None = None
    license: str = Field(min_length=1)
    sector: str = "unknown"
    source_type: str = "unknown"

    @field_validator("text")
    @classmethod
    def normalize_space(cls, value: str) -> str:
        return " ".join(value.split())


class Prediction(BaseModel):
    label: Label
    probabilities: dict[Label, float]
    model_version: str
