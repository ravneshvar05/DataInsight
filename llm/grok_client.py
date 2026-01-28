"""Grok API client for LLM interactions."""
import time
from typing import Dict, Any, Optional, List
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from config.grok_config import GrokConfig
from utils.logger import setup_logger
from utils.exceptions import LLMError

logger = setup_logger(__name__)


class GrokClient:
    """Client for interacting with Grok API."""
    
    def __init__(self):
        """Initialize Grok client."""
        self.api_key = GrokConfig.API_KEY
        self.base_url = GrokConfig.BASE_URL
        self.model = GrokConfig.MODEL
        
        # Setup session with retries
        self.session = requests.Session()
        retries = Retry(
            total=GrokConfig.MAX_RETRIES,
            backoff_factor=GrokConfig.RETRY_DELAY,
            status_forcelist=[429, 500, 502, 503, 504]
        )
        self.session.mount('https://', HTTPAdapter(max_retries=retries))
    
    def generate_insight(
        self,
        prompt: str,
        context: Optional[Dict[str, Any]] = None,
        temperature: Optional[float] = None
    ) -> str:
        """
        Generate insight from Grok.
        
        Args:
            prompt: The prompt to send
            context: Additional context data
            temperature: Override default temperature
        
        Returns:
            Generated text response
        """
        try:
            # Build full prompt with context
            full_prompt = self._build_prompt(prompt, context)
            
            # Prepare request
            params = GrokConfig.DEFAULT_PARAMS.copy()
            if temperature is not None:
                params['temperature'] = temperature
            
            payload = {
                "model": self.model,
                "messages": [
                    {
                        "role": "system",
                        "content": self._get_system_prompt()
                    },
                    {
                        "role": "user",
                        "content": full_prompt
                    }
                ],
                **params
            }
            
            # Make request
            response = self.session.post(
                f"{self.base_url}/chat/completions",
                headers=GrokConfig.get_headers(),
                json=payload,
                timeout=GrokConfig.TIMEOUT
            )
            
            response.raise_for_status()
            
            # Extract response
            result = response.json()
            content = result['choices'][0]['message']['content']
            
            # Validate output (no LLM-generated numbers)
            if GrokConfig.VALIDATE_OUTPUTS:
                self._validate_output(content, context)
            
            logger.info("Successfully generated insight from Grok")
            return content
        
        except requests.exceptions.RequestException as e:
            logger.error(f"Grok API request failed: {e}")
            raise LLMError(f"Failed to communicate with Grok API: {e}")
        except Exception as e:
            logger.error(f"Unexpected error in Grok client: {e}")
            raise LLMError(f"Insight generation failed: {e}")
    
    def _build_prompt(
        self,
        prompt: str,
        context: Optional[Dict[str, Any]]
    ) -> str:
        """Build full prompt with context."""
        if not context:
            return prompt
        
        context_str = "COMPUTED RESULTS (DO NOT RECALCULATE):\n"
        context_str += self._format_context(context)
        context_str += f"\n\nTASK:\n{prompt}"
        
        return context_str
    
    def _format_context(self, context: Dict[str, Any], indent: int = 0) -> str:
        """Format context data for prompt."""
        lines = []
        prefix = "  " * indent
        
        MAX_ITEMS = 5
        MAX_DICT_KEYS = 10
        
        for key, value in context.items():
             # Truncate lists
            if isinstance(value, list) and len(value) > MAX_ITEMS:
                lines.append(f"{prefix}{key}: {len(value)} items (showing first {MAX_ITEMS})")
                truncated_list = value[:MAX_ITEMS]
                # Recursively format truncated list items if they are dicts
                if truncated_list and isinstance(truncated_list[0], dict):
                    for i, item in enumerate(truncated_list):
                        lines.append(f"{prefix}  - Item {i}:")
                        lines.append(self._format_context(item, indent + 2))
                else:
                    lines.append(f"{prefix}  {truncated_list} ...")
            
            # Truncate dictionaries
            elif isinstance(value, dict) and len(value) > MAX_DICT_KEYS:
                 lines.append(f"{prefix}{key}: {len(value)} keys (showing first {MAX_DICT_KEYS})")
                 truncated_dict = dict(list(value.items())[:MAX_DICT_KEYS])
                 lines.append(self._format_context(truncated_dict, indent + 1))
                 lines.append(f"{prefix}  ...")
                 
            # Standard formatting
            elif isinstance(value, dict):
                lines.append(f"{prefix}{key}:")
                lines.append(self._format_context(value, indent + 1))
            elif isinstance(value, list):
                if not value:
                    lines.append(f"{prefix}{key}: []")
                elif isinstance(value[0], dict):
                     lines.append(f"{prefix}{key}:")
                     for i, item in enumerate(value):
                        lines.append(f"{prefix}  - Item {i}:")
                        lines.append(self._format_context(item, indent + 2))
                else:
                    lines.append(f"{prefix}{key}: {value}")
            else:
                lines.append(f"{prefix}{key}: {value}")
        
        return "\n".join(lines)
    
    def _get_system_prompt(self) -> str:
        """Get system prompt for Grok."""
        return """You are a senior data analyst AI assistant. Your role is to:

1. EXPLAIN computed statistical results (never compute yourself)
2. INTERPRET relationships and correlations
3. PROVIDE business insights and recommendations
4. USE CLEAR, CONCISE language

CRITICAL RULES:
- NEVER compute or calculate numbers yourself
- NEVER infer causation from correlation
- ONLY explain results provided to you
- BE HONEST about limitations and uncertainties
- FOCUS ON ACTIONABLE INSIGHTS

Your explanations should be:
- Professional but accessible
- Focused on business value
- Backed by the provided data
- Honest about what cannot be concluded"""
    
    def _validate_output(self, output: str, context: Optional[Dict[str, Any]]):
        """Validate that output doesn't contain fabricated numbers."""
        if not context or not GrokConfig.REJECT_NUMBERS_IN_OUTPUT:
            return
        
        # Extract numbers from context (allowed numbers)
        import re
        allowed_numbers = set()
        
        def extract_numbers(obj):
            if isinstance(obj, bool):
                return
            if isinstance(obj, (int, float)):
                allowed_numbers.add(str(obj))
            elif isinstance(obj, dict):
                for v in obj.values():
                    extract_numbers(v)
            elif isinstance(obj, list):
                for item in obj:
                    extract_numbers(item)
        
        extract_numbers(context)
        
        # Find numbers in output
        output_numbers = re.findall(r'\b\d+\.?\d*\b', output)
        
        # Check for fabricated numbers (with some tolerance for rounding)
        for num_str in output_numbers:
            num = float(num_str)
            # Check if close to any allowed number (within 1% for rounding)
            is_allowed = any(
                abs(num - float(allowed)) / max(abs(float(allowed)), 1) < 0.01
                for allowed in allowed_numbers
            )
            
            if not is_allowed and num > 1:  # Ignore small integers (could be counts)
                logger.warning(f"Potentially fabricated number in output: {num}")