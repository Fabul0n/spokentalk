from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="APP_", case_sensitive=False)

    debug: bool = Field(default=True)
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


settings = Settings()
