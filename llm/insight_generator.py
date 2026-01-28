"""High-level insight generation orchestration."""
from typing import Dict, Any, List

from llm.grok_client import GrokClient
from llm.prompt_templates import PromptTemplates
from llm.response_parser import ResponseParser
from utils.logger import setup_logger
from utils.exceptions import LLMError

logger = setup_logger(__name__)


class InsightGenerator:
    """Generates insights by combining analysis results with LLM."""
    
    def __init__(self):
        """Initialize insight generator."""
        self.client = GrokClient()
        self.parser = ResponseParser()
    
    def generate_feature_insights(
        self,
        feature_name: str,
        analysis_results: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Generate insights for a feature analysis.
        
        Args:
            feature_name: Name of analyzed feature
            analysis_results: Results from UniversalAnalyzer
        
        Returns:
            Structured insights
        """
        logger.info(f"Generating insights for '{feature_name}'")
        
        try:
            # Build prompt
            prompt = PromptTemplates.insights_generation(
                feature_name,
                analysis_results
            )
            
            # Generate insights
            response = self.client.generate_insight(
                prompt,
                context=analysis_results
            )
            
            # Parse response
            insights = self.parser.parse_insights(response)
            
            # Build structured output
            return {
                'summary': [
                    f"Analyzed '{feature_name}' against {len(analysis_results['relationships'])} other features"
                ],
                'key_metrics': {
                    'target_feature': feature_name,
                    'num_relationships': len(analysis_results['relationships']),
                    'significant_correlations': len(analysis_results.get('top_correlations', [])),
                    'significant_findings': len(analysis_results.get('significant_findings', [])),
                },
                'insights': insights.get('insights', []),
                'recommendations': insights.get('recommendations', []),
                'risks': insights.get('risks', []),
                'visualizations': self._recommend_visualizations(analysis_results),
            }
        
        except Exception as e:
            logger.error(f"Failed to generate insights: {e}")
            raise LLMError(f"Insight generation failed: {e}")
    
    def generate_correlation_insight(
        self,
        feature1: str,
        feature2: str,
        correlation_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Generate insight for a specific correlation."""
        
        prompt = PromptTemplates.correlation_explanation(
            feature1,
            feature2,
            correlation_data['correlation'],
            correlation_data['p_value'],
            correlation_data['strength']
        )
        
        response = self.client.generate_insight(
            prompt,
            context=correlation_data
        )
        
        insights = self.parser.parse_insights(response)
        
        return {
            'summary': [f"Correlation analysis: {feature1} vs {feature2}"],
            'key_metrics': {
                'correlation': correlation_data['correlation'],
                'p_value': correlation_data['p_value'],
                'strength': correlation_data['strength'],
            },
            'insights': insights.get('insights', []),
            'recommendations': insights.get('recommendations', []),
            'visualizations': [{
                'type': 'scatter',
                'feature_x': feature1,
                'feature_y': feature2,
                'title': f'{feature1} vs {feature2}',
            }],
        }
    
    def generate_new_feature_insight(
        self,
        feature_data: Dict[str, float],
        analysis_results: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Generate insights for user-provided new feature."""
        
        prompt = PromptTemplates.new_feature_analysis(
            feature_data,
            analysis_results.get('comparisons', {})
        )
        
        response = self.client.generate_insight(
            prompt,
            context=analysis_results
        )
        
        insights = self.parser.parse_insights(response)
        
        return {
            'summary': ["Analysis of new feature data"],
            'key_metrics': analysis_results.get('comparisons', {}),
            'insights': insights.get('insights', []),
            'recommendations': insights.get('recommendations', []),
            'visualizations': [],
        }
    
    def _recommend_visualizations(
        self,
        analysis_results: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """Recommend visualizations based on analysis."""
        visualizations = []
        
        # 1. Distribution of the target feature (Histogram)
        visualizations.append({
            'type': 'histogram',
            'feature': analysis_results['target_feature'],
            'title': f"Distribution of {analysis_results['target_feature']}",
        })
        
        # 2. Top correlations → scatter plots
        if 'top_correlations' in analysis_results:
            for corr in analysis_results['top_correlations'][:4]:  # Increased to 4
                visualizations.append({
                    'type': 'scatter',
                    'feature_x': analysis_results['target_feature'],
                    'feature_y': corr['feature'],
                    'title': f"{analysis_results['target_feature']} vs {corr['feature']}",
                    'correlation': corr['correlation'],
                    'show_trendline': True,
                })
        
        # 3. Group comparisons → Bar charts & Box plots
        for feature, rel in analysis_results.get('relationships', {}).items():
            if rel['type'] == 'numeric_categorical' and rel['is_significant']:
                # Bar Chart (Mean)
                visualizations.append({
                    'type': 'bar',
                    'feature_x': feature,
                    'feature_y': analysis_results['target_feature'],
                    'title': f"Average {analysis_results['target_feature']} by {feature}",
                })
                # Box Plot (Distribution)
                visualizations.append({
                    'type': 'box',
                    'feature_x': feature,
                    'feature_y': analysis_results['target_feature'],
                    'title': f"Distribution of {analysis_results['target_feature']} by {feature}",
                })
        
        return visualizations[:10]  # Increased limit to 10 charts