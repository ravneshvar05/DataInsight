"""Grok API specific configuration."""
from typing import Dict, Any
from config.settings import settings


class GrokConfig:
    """Configuration for Grok API interactions."""
    
    # API Settings
    API_KEY = settings.grok_api_key
    BASE_URL = settings.grok_base_url
    MODEL = settings.grok_model
    
    # Model Parameters
    DEFAULT_PARAMS: Dict[str, Any] = {
        "temperature": 0.3,  # Low for factual analysis
        "max_tokens": 2000,
        "top_p": 0.9,
    }
    
    # Rate Limiting
    MAX_RETRIES = 3
    RETRY_DELAY = 2  # seconds
    TIMEOUT = 30  # seconds
    
    # Safety
    VALIDATE_OUTPUTS = True
    REJECT_NUMBERS_IN_OUTPUT = True  # Ensure no LLM-generated numbers
    
    @classmethod
    def get_headers(cls) -> Dict[str, str]:
        """Get API headers."""
        return {
            "Authorization": f"Bearer {cls.API_KEY}",
            "Content-Type": "application/json",
        }