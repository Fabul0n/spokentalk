from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="APP_", case_sensitive=False)

    debug: bool = Field(default=False)
    model_size: str = Field(default="small")
    device: str = Field(default="cuda")
    compute_type: str = Field(default="float16")
    asr_initial_prompt: str = Field(
        default=(
            "Транскрибируй преимущественно на русском языке. "
            "Если в речи есть английские слова, оставляй их на английском."
        )
    )
    pause_threshold_sec: float = Field(default=0.7, ge=0.1, le=5.0)
    filler_quantile: float = Field(default=0.8, ge=0.5, le=0.99)
    filler_min_score: float = Field(default=0.65, ge=0.0, le=3.0)
    filler_max_ratio: float = Field(default=0.3, ge=0.05, le=0.8)
    filler_model_path: str = Field(default="models/filler_classifier.joblib")
    filler_model_threshold: float | None = Field(default=None, ge=0.0, le=1.0)

    labeling_source_dir: str = Field(default="data/raw_analyze_responses")
    labeling_output_dir: str = Field(default="data/labeled_responses")


settings = Settings()
