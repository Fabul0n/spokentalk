from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="APP_", case_sensitive=False)

    debug: bool = Field(default=False)
    model_size: str = Field(default="small")
    device: str = Field(default="cuda")
    compute_type: str = Field(default="float16")
    asr_language: str | None = Field(default=None)
    asr_initial_prompt: str = Field(
        default=(
            "Транскрибируй преимущественно на русском языке. "
            "Если в речи есть английские слова, оставляй их на английском."
        )
    )
    asr_beam_size: int = Field(default=1, ge=1, le=10)
    asr_best_of: int = Field(default=1, ge=1, le=10)
    asr_patience: float = Field(default=1.0, ge=0.1, le=5.0)
    asr_condition_on_previous_text: bool = Field(default=False)
    asr_vad_filter: bool = Field(default=True)
    pause_threshold_sec: float = Field(default=0.7, ge=0.1, le=5.0)
    filler_quantile: float = Field(default=0.8, ge=0.5, le=0.99)
    filler_min_score: float = Field(default=0.65, ge=0.0, le=3.0)
    filler_max_ratio: float = Field(default=0.3, ge=0.05, le=0.8)

    b2_region: str | None = Field(
        default=None,
        validation_alias=AliasChoices("APP_B2_REGION", "B2_REGION"),
    )
    b2_key_id: str | None = Field(
        default=None,
        validation_alias=AliasChoices("APP_B2_KEY_ID", "B2_KEY_ID"),
    )
    b2_application_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices("APP_B2_APPLICATION_KEY", "B2_APPLICATION_KEY"),
    )
    b2_bucket_name: str | None = Field(
        default=None,
        validation_alias=AliasChoices("APP_B2_BUCKET_NAME", "B2_BUCKET_NAME"),
    )
    b2_endpoint: str | None = Field(
        default=None,
        validation_alias=AliasChoices("APP_B2_ENDPOINT", "B2_ENDPOINT"),
    )


settings = Settings()
