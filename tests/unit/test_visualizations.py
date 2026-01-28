"""Tests for visualization components."""
import pytest
import pandas as pd
import numpy as np
import plotly.graph_objects as go

from visualizations.chart_recommender import ChartRecommender
from visualizations.chart_renderer import ChartRenderer
from visualizations.chart_configs import ChartConfigs
from core.feature_detector import FeatureDetector


@pytest.fixture
def sample_data():
    """Create sample data for testing."""
    np.random.seed(42)
    return pd.DataFrame({
        'Price': np.random.uniform(10, 100, 100),
        'Sales': np.random.uniform(100, 1000, 100),
        'Category': np.random.choice(['A', 'B', 'C'], 100),
        'Date': pd.date_range('2024-01-01', periods=100),
    })


@pytest.fixture
def feature_info(sample_data):
    """Get feature info."""
    detector = FeatureDetector(sample_data)
    return detector.detect_all_features()


class TestChartConfigs:
    """Test chart configurations."""
    
    def test_scatter_config(self):
        """Test scatter plot configuration."""
        config = ChartConfigs.scatter_config(
            'Test Scatter',
            'X Axis',
            'Y Axis'
        )
        
        assert config['type'] == 'scatter'
        assert config['title'] == 'Test Scatter'
        assert 'layout' in config
    
    def test_bar_config(self):
        """Test bar chart configuration."""
        config = ChartConfigs.bar_config(
            'Test Bar',
            'X Axis',
            'Y Axis'
        )
        
        assert config['type'] == 'bar'
        assert config['orientation'] == 'v'
    
    def test_default_layout(self):
        """Test default layout exists."""
        assert 'template' in ChartConfigs.DEFAULT_LAYOUT
        assert 'font' in ChartConfigs.DEFAULT_LAYOUT


class TestChartRecommender:
    """Test chart recommender."""
    
    def test_recommend_numeric_numeric(self, feature_info):
        """Test recommendation for numeric vs numeric."""
        recommender = ChartRecommender(feature_info)
        
        relationship_data = {
            'type': 'numeric_numeric',
            'correlation': 0.75,
        }
        
        recommendations = recommender.recommend_for_relationship(
            'Price',
            'Sales',
            relationship_data
        )
        
        assert len(recommendations) > 0
        assert any(r['type'] == 'scatter' for r in recommendations)
    
    def test_recommend_numeric_categorical(self, feature_info):
        """Test recommendation for numeric vs categorical."""
        recommender = ChartRecommender(feature_info)
        
        relationship_data = {
            'type': 'numeric_categorical',
        }
        
        recommendations = recommender.recommend_for_relationship(
            'Price',
            'Category',
            relationship_data
        )
        
        assert len(recommendations) > 0
        assert any(r['type'] in ['box', 'bar'] for r in recommendations)
    
    def test_recommend_for_feature(self, feature_info):
        """Test recommendations for single feature."""
        recommender = ChartRecommender(feature_info)
        
        analysis_results = {
            'top_correlations': [
                {'feature': 'Sales', 'correlation': 0.8}
            ]
        }
        
        recommendations = recommender.recommend_for_feature(
            'Price',
            analysis_results
        )
        
        assert len(recommendations) > 0


class TestChartRenderer:
    """Test chart renderer."""
    
    def test_render_scatter(self, sample_data):
        """Test scatter plot rendering."""
        renderer = ChartRenderer(sample_data)
        
        config = {
            'type': 'scatter',
            'feature_x': 'Price',
            'feature_y': 'Sales',
            'title': 'Test Scatter',
            'show_trendline': True,
        }
        
        fig = renderer.render(config)
        
        assert isinstance(fig, go.Figure)
        assert len(fig.data) >= 1  # At least scatter trace
    
    def test_render_bar(self, sample_data):
        """Test bar chart rendering."""
        renderer = ChartRenderer(sample_data)
        
        config = {
            'type': 'bar',
            'feature_x': 'Category',
            'feature_y': 'Sales',
            'title': 'Test Bar',
            'aggregation': 'mean',
        }
        
        fig = renderer.render(config)
        
        assert isinstance(fig, go.Figure)
        assert len(fig.data) > 0
    
    def test_render_box(self, sample_data):
        """Test box plot rendering."""
        renderer = ChartRenderer(sample_data)
        
        config = {
            'type': 'box',
            'feature_x': 'Category',
            'feature_y': 'Price',
            'title': 'Test Box',
        }
        
        fig = renderer.render(config)
        
        assert isinstance(fig, go.Figure)
    
    def test_render_histogram(self, sample_data):
        """Test histogram rendering."""
        renderer = ChartRenderer(sample_data)
        
        config = {
            'type': 'histogram',
            'feature': 'Price',
            'title': 'Test Histogram',
        }
        
        fig = renderer.render(config)
        
        assert isinstance(fig, go.Figure)
    
    def test_invalid_chart_type(self, sample_data):
        """Test handling of invalid chart type."""
        renderer = ChartRenderer(sample_data)
        
        config = {
            'type': 'invalid_type',
            'feature_x': 'Price',
            'feature_y': 'Sales',
        }
        
        # Should default to scatter
        fig = renderer.render(config)
        assert isinstance(fig, go.Figure)