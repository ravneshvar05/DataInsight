"""Tests for LLM integration."""
import pytest
from unittest.mock import Mock, patch

from llm.grok_client import GrokClient
from llm.prompt_templates import PromptTemplates
from llm.insight_generator import InsightGenerator
from llm.response_parser import ResponseParser
from utils.exceptions import LLMError


class TestPromptTemplates:
    """Test prompt generation."""
    
    def test_feature_analysis_prompt(self):
        """Test feature analysis prompt generation."""
        stats = {'mean': 100.5, 'std': 15.2}
        relationships = {
            'Sales': {
                'type': 'numeric_numeric',
                'correlation': 0.75,
                'strength': 'strong',
                'is_significant': True
            }
        }
        
        prompt = PromptTemplates.feature_analysis('Price', stats, relationships)
        
        assert 'Price' in prompt
        assert '100.5' in prompt
        assert '0.75' in prompt
    
    def test_correlation_explanation_prompt(self):
        """Test correlation prompt."""
        prompt = PromptTemplates.correlation_explanation(
            'Price', 'Sales', -0.73, 0.0001, 'strong'
        )
        
        assert 'Price' in prompt
        assert 'Sales' in prompt
        assert '-0.73' in prompt


class TestResponseParser:
    """Test response parsing."""
    
    def test_parse_structured_response(self):
        """Test parsing structured response."""
        response = """
        Key Insights:
        - Strong negative correlation indicates price sensitivity
        - Statistically significant relationship
        
        Recommendations:
        - Consider dynamic pricing
        - Test price elasticity
        """
        
        parser = ResponseParser()
        result = parser.parse_insights(response)
        
        assert len(result['insights']) >= 2
        assert len(result['recommendations']) >= 2
    
    def test_parse_unstructured_response(self):
        """Test parsing unstructured response."""
        response = """
        The data shows strong correlation. This is significant.
        Consider adjusting pricing strategy.
        """
        
        parser = ResponseParser()
        result = parser.parse_insights(response)
        
        # Should extract something
        assert len(result['insights']) > 0 or len(result['recommendations']) > 0


@patch('llm.grok_client.requests.Session')
class TestGrokClient:
    """Test Grok client."""
    
    def test_successful_request(self, mock_session):
        """Test successful API request."""
        mock_response = Mock()
        mock_response.json.return_value = {
            'choices': [{
                'message': {
                    'content': 'Test insight generated'
                }
            }]
        }
        mock_session.return_value.post.return_value = mock_response
        
        client = GrokClient()
        result = client.generate_insight("Test prompt")
        
        assert result == 'Test insight generated'
    
    def test_api_error_handling(self, mock_session):
        """Test API error handling."""
        mock_session.return_value.post.side_effect = Exception("API Error")
        
        client = GrokClient()
        
        with pytest.raises(LLMError):
            client.generate_insight("Test prompt")


class TestInsightGenerator:
    """Test insight generator."""
    
    @patch('llm.insight_generator.GrokClient')
    def test_generate_feature_insights(self, mock_client_class):
        """Test feature insight generation."""
        mock_client = Mock()
        mock_client.generate_insight.return_value = """
        Insights:
        - Test insight 1
        - Test insight 2
        
        Recommendations:
        - Test recommendation
        """
        mock_client_class.return_value = mock_client
        
        generator = InsightGenerator()
        
        analysis_results = {
            'target_feature': 'Price',
            'relationships': {'Sales': {'type': 'numeric_numeric', 'is_significant': True}},
            'top_correlations': [],
            'significant_findings': [],
        }
        
        result = generator.generate_feature_insights('Price', analysis_results)
        
        assert 'summary' in result
        assert 'key_metrics' in result
        assert 'insights' in result
        assert 'recommendations' in result
        assert len(result['insights']) > 0