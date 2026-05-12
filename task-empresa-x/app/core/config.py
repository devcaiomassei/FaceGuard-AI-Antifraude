from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "Plataforma Antifraude Facial"
    environment: str = "local"
    api_prefix: str = "/api/v1"
    consent_required: bool = True
    biometric_retention_days: int = Field(default=30, ge=1, le=365)
    audit_retention_days: int = Field(default=180, ge=30, le=3650)
    face_match_threshold: float = Field(default=0.72, ge=0.0, le=1.0)
    fraud_rejection_threshold: float = Field(default=0.68, ge=0.0, le=1.0)
    embedding_dimension: int = Field(default=512, ge=16, le=4096)
    model_version: str = "local-baseline-0.1.0"
    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="ANTIFRAUDE_",
        protected_namespaces=("settings_",),
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
