"""Intelligent chart recommendation based on data types and relationships."""
from typing import Dict, Any, List, Optional
from config.column_schema import ColumnType
from utils.logger import setup_logger

logger = setup_logger(__name__)


class ChartRecommender:
    """Recommends appropriate visualizations based on analysis type."""
    
    # Chart type mapping rules
    CHART_RULES = {
        ('numerical', 'numerical'): ['scatter', 'hexbin'],
        ('numerical', 'categorical'): ['box', 'bar', 'violin'],
        ('categorical', 'numerical'): ['bar', 'box'],
        ('categorical', 'categorical'): ['heatmap', 'grouped_bar'],
        ('time', 'numerical'): ['line', 'area'],
        ('time', 'categorical'): ['line'],
    }
    
    def __init__(self, feature_info: Dict[str, Dict]):
        """Initialize chart recommender."""
        self.feature_info = feature_info
    
    def recommend_for_relationship(
        self,
        feature1: str,
        feature2: str,
        relationship_data: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """
        Recommend charts for a relationship between two features.
        
        Returns:
            List of chart recommendations with configurations
        """
        type1 = self.feature_info[feature1]['base_type']
        type2 = self.feature_info[feature2]['base_type']
        
        # Get recommended chart types
        chart_types = self._get_chart_types(type1, type2)
        
        recommendations = []
        for chart_type in chart_types:
            config = self._build_chart_config(
                chart_type,
                feature1,
                feature2,
                relationship_data
            )
            if config:
                recommendations.append(config)
        
        logger.info(f"Recommended {len(recommendations)} charts for {feature1} vs {feature2}")
        return recommendations
    
    def recommend_for_feature(
        self,
        feature: str,
        analysis_results: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """Recommend charts for a single feature analysis."""
        recommendations = []
        
        feature_type = self.feature_info[feature]['base_type']
        
        # Distribution chart
        if feature_type == ColumnType.NUMERICAL.value:
            recommendations.append({
                'type': 'histogram',
                'feature': feature,
                'title': f'Distribution of {feature}',
                'purpose': 'Show value distribution',
            })
        elif feature_type == ColumnType.CATEGORICAL.value:
            recommendations.append({
                'type': 'bar',
                'feature': feature,
                'title': f'{feature} Frequency',
                'purpose': 'Show category frequencies',
            })
        
        # Top correlations
        if 'top_correlations' in analysis_results:
            for corr in analysis_results['top_correlations'][:3]:
                recommendations.append({
                    'type': 'scatter',
                    'feature_x': feature,
                    'feature_y': corr['feature'],
                    'title': f"{feature} vs {corr['feature']}",
                    'purpose': f"Correlation: {corr['correlation']:.2f}",
                    'correlation': corr['correlation'],
                })
        
        return recommendations
    
    def _get_chart_types(self, type1: str, type2: str) -> List[str]:
        """Get recommended chart types based on feature types."""
        key = (type1, type2)
        
        if key in self.CHART_RULES:
            return self.CHART_RULES[key]
        
        # Try reverse
        key_reverse = (type2, type1)
        if key_reverse in self.CHART_RULES:
            return self.CHART_RULES[key_reverse]
        
        # Default
        return ['scatter']
    
    def _build_chart_config(
        self,
        chart_type: str,
        feature1: str,
        feature2: str,
        relationship_data: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        """Build chart configuration."""
        
        config = {
            'type': chart_type,
            'feature_x': feature1,
            'feature_y': feature2,
            'title': f'{feature1} vs {feature2}',
            'relationship_data': relationship_data,
        }
        
        # Add chart-specific config
        if chart_type == 'scatter':
            if 'correlation' in relationship_data:
                config['show_trendline'] = True
                config['annotation'] = f"r = {relationship_data['correlation']:.3f}"
        
        elif chart_type == 'box':
            config['feature_x'] = feature2  # Categorical on x-axis
            config['feature_y'] = feature1  # Numerical on y-axis
        
        elif chart_type == 'bar':
            config['aggregation'] = 'mean'
        
        return config