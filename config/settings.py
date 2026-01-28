"""Global application settings."""
from pathlib import Path
from typing import Optional
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """Application configuration."""
    
    # API Configuration
    grok_api_key: str = Field(..., alias="GROK_API_KEY")
    grok_base_url: str = Field(
        default="https://api.groq.com/openai/v1",
        alias="GROK_BASE_URL"
    )
    grok_model: str = Field(default="llama-3.3-70b-versatile", alias="GROK_MODEL")
    
    # Database
    database_path: Path = Field(
        default=Path("./data/insights.db"),
        alias="DATABASE_PATH"
    )
    max_rows: int = Field(default=100000, alias="MAX_ROWS")
    
    # App
    app_title: str = Field(
        default="AI Data Insight System",
        alias="APP_TITLE"
    )
    debug: bool = Field(default=False, alias="DEBUG")
    cache_enabled: bool = Field(default=True, alias="CACHE_ENABLED")
    
    # Logging
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    log_file: Optional[Path] = Field(default=None, alias="LOG_FILE")
    
    class Config:
        env_file = ".env"
        case_sensitive = False


# Global settings instance
settings = Settings()