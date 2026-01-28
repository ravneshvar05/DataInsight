"""Tests for universal analyzer."""
import pytest
import pandas as pd
import numpy as np

from core.universal_analyzer import UniversalAnalyzer
from core.feature_detector import FeatureDetector
from core.input_processor import InputProcessor, QueryIntent


@pytest.fixture
def sample_data():
    """Create sample dataset."""
    np.random.seed(42)
    return pd.DataFrame({
        'Price': np.random.uniform(10, 100, 100),
        'Sales': np.random.uniform(100, 1000, 100),
        'Category': np.random.choice(['A', 'B', 'C'], 100),
        'Brand': np.random.choice(['Brand1', 'Brand2'], 100),
        'Inventory': np.random.randint(0, 100, 100),
    })


@pytest.fixture
def analyzer(sample_data):
    """Create analyzer instance."""
    detector = FeatureDetector(sample_data)
    feature_info = detector.detect_all_features()
    return UniversalAnalyzer(sample_data, feature_info)


class TestInputProcessor:
    """Test input processing."""
    
    def test_detect_feature_analysis(self):
        """Test feature analysis intent detection."""
        processor = InputProcessor(['Price', 'Sales'])
        result = processor.parse_input("Analyze Price")
        
        assert result['intent'] == QueryIntent.FEATURE_ANALYSIS
        assert 'Price' in result['features']
    
    def test_detect_relationship(self):
        """Test relationship intent detection."""
        processor = InputProcessor(['Price', 'Sales'])
        result = processor.parse_input("Price vs Sales")
        
        assert result['intent'] == QueryIntent.RELATIONSHIP
        assert 'Price' in result['features']
        assert 'Sales' in result['features']
    
    def test_detect_new_feature(self):
        """Test new feature detection."""
        processor = InputProcessor(['Price', 'Sales'])
        result = processor.parse_input("Price=50 Sales=1000")
        
        assert result['intent'] == QueryIntent.NEW_FEATURE
        assert result['is_new_feature'] is True
        assert result['new_feature_data']['Price'] == 50.0
    
    def test_extract_features(self):
        """Test feature extraction."""
        processor = InputProcessor(['Price', 'Sales', 'Category'])
        result = processor.parse_input("How does Price affect Sales in each Category?")
        
        assert len(result['features']) == 3


class TestUniversalAnalyzer:
    """Test universal analyzer."""
    
    def test_analyze_numeric_numeric(self, analyzer, sample_data):
        """Test numeric vs numeric analysis."""
        # Create correlated data
        sample_data['Sales'] = sample_data['Price'] * 10 + np.random.normal(0, 10, 100)
        
        detector = FeatureDetector(sample_data)
        feature_info = detector.detect_all_features()
        analyzer = UniversalAnalyzer(sample_data, feature_info)
        
        result = analyzer._analyze_numeric_numeric('Price', 'Sales', sample_data)
        
        assert 'correlation' in result
        assert 'p_value' in result
        assert result['type'] == 'numeric_numeric'
        assert result['visualization'] == 'scatter'
    
    def test_analyze_numeric_categorical(self, analyzer, sample_data):
        """Test numeric vs categorical analysis."""
        result = analyzer._analyze_numeric_categorical('Price', 'Category', sample_data)
        
        assert 'group_stats' in result
        assert 'p_value' in result
        assert result['type'] == 'numeric_categorical'
    
    def test_analyze_feature_vs_all(self, analyzer):
        """Test analyzing feature against all columns."""
        results = analyzer.analyze_feature_vs_all('Price')
        
        assert 'target_feature' in results
        assert 'relationships' in results
        assert len(results['relationships']) > 0
        assert 'Price' not in results['relationships']  # Shouldn't include self
    
    def test_top_correlations(self, analyzer, sample_data):
        """Test getting top correlations."""
        # Create strong correlation
        sample_data['Sales'] = sample_data['Price'] * 10
        
        detector = FeatureDetector(sample_data)
        feature_info = detector.detect_all_features()
        analyzer = UniversalAnalyzer(sample_data, feature_info)
        
        results = analyzer.analyze_feature_vs_all('Price')
        
        assert len(results['top_correlations']) > 0
        assert results['top_correlations'][0]['feature'] == 'Sales'
    
    def test_analyze_new_feature(self, analyzer):
        """Test analyzing user-provided new feature."""
        new_data = {
            'Price': 50.0,
            'Sales': 500.0
        }
        
        result = analyzer.analyze_new_feature(new_data, "TestFeature")
        
        assert 'comparisons' in result
        assert 'Price' in result['comparisons']
        assert 'percentile' in result['comparisons']['Price']
        assert 'z_score' in result['comparisons']['Price']
    
    def test_significant_findings_extraction(self, analyzer, sample_data):
        """Test extracting significant findings."""
        # Create strong relationship
        sample_data['Sales'] = sample_data['Price'] * 10
        
        detector = FeatureDetector(sample_data)
        feature_info = detector.detect_all_features()
        analyzer = UniversalAnalyzer(sample_data, feature_info)
        
        results = analyzer.analyze_feature_vs_all('Price')
        
        assert len(results['significant_findings']) > 0