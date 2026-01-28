"""Tests for configuration."""
import pytest
from config.settings import Settings



class TestSettings:
    """Test settings configuration."""
    
    def test_settings_loads_from_env(self, monkeypatch):
        """Test settings load from environment."""
        monkeypatch.setenv("GROK_API_KEY", "test_key_123")
        monkeypatch.setenv("GROK_MODEL", "test-model")
        
        settings = Settings()
        assert settings.grok_api_key == "test_key_123"
        assert settings.grok_model == "test-model"
    
    def test_settings_has_defaults(self):
        """Test default values exist."""
        settings = Settings(_env_file=None, GROK_API_KEY="dummy")
        assert settings.grok_base_url == "https://api.x.ai/v1"
        assert settings.max_rows == 100000
        assert settings.cache_enabled is True


