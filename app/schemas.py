from enum import Enum

from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel


class ItemType(str, Enum):
    word = "word"
    long_pause = "long-pause"
    word_parasite = "word-parasite"


class WordLanguage(str, Enum):
    ru = "ru"
    en = "en"
    mixed = "mixed"
    other = "other"


class AnalyzeItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start: str = Field(pattern=r"^\d{2,}:\d{2}:\d{2}:\d{4}$")
    end: str = Field(pattern=r"^\d{2,}:\d{2}:\d{2}:\d{4}$")
    type: ItemType
    content: str | None = None
    lang: WordLanguage | None = None


class DebugWordScore(BaseModel):
    model_config = ConfigDict(extra="forbid")

    index: int = Field(ge=0)
    start: str = Field(pattern=r"^\d{2,}:\d{2}:\d{2}:\d{4}$")
    end: str = Field(pattern=r"^\d{2,}:\d{2}:\d{2}:\d{4}$")
    content: str
    lang: WordLanguage
    confidence: float = Field(ge=0, le=1)
    filler_score: float = Field(ge=0)
    is_word_parasite: bool
    reasons: list[str]


class AnalyzeDebug(BaseModel):
    model_config = ConfigDict(extra="forbid")

    filler_threshold: float = Field(ge=0)
    filler_quantile: float = Field(ge=0, le=1)
    words: list[DebugWordScore]


class AnalyzeResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    items: list[AnalyzeItem]
    debug: AnalyzeDebug | None = None


class AnalyzeByKeyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", alias_generator=to_camel, populate_by_name=True)
    file_key: str = Field(min_length=1)
