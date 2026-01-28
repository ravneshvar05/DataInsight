"""End-to-end integration tests."""
import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile

from database.db_manager import DatabaseManager
from core.data_loader import DataLoader
from core.feature_detector import FeatureDetector
from core.input_processor import InputProcessor
from core.universal_analyzer import UniversalAnalyzer
from visualizations.chart_recommender import ChartRecommender
from visualizations.chart_renderer import ChartRenderer


@pytest.fixture
def sample_ecommerce_data():
    """Create realistic e-commerce dataset."""
    np.random.seed(42)
    n = 1000
    
    return pd.DataFrame({
        'Date': pd.date_range('2024-01-01', periods=n),
        'ProductId': [f'P{i:04d}' for i in range(n)],
        'Category': np.random.choice(['Electronics', 'Clothing', 'Home'], n),
        'SubCategory': np.random.choice(['A', 'B', 'C'], n),
        'Brand': np.random.choice(['Nike', 'Adidas', 'Puma'], n),
        'CollectionType': np.random.choice(['Summer', 'Winter'], n),
        'MfrCost': np.random.uniform(10, 50, n),
        'Price': np.random.uniform(20, 100, n),
        'Sales': np.random.uniform(100, 1000, n),
        'Inventory': np.random.randint(0, 100, n),
        'AdCost': np.random.uniform(5, 50, n),
        'AvgCPC': np.random.uniform(0.1, 2.0, n),
        'Clicks': np.random.randint(10, 1000, n),
        'Impr': np.random.randint(100, 10000, n),
    })


class TestFullPipeline:
    """Test complete workflow from data loading to insights."""
    
    def test_complete_workflow(self, sample_ecommerce_data, tmp_path):
        """Test entire pipeline end-to-end."""
        
        # 1. Save data to CSV
        csv_path = tmp_path / "test_data.csv"
        sample_ecommerce_data.to_csv(csv_path, index=False)
        
        # 2. Initialize database
        db_path = tmp_path / "test.db"
        db = DatabaseManager(db_path)
        
        # 3. Load data
        loader = DataLoader(db)
        df, metadata = loader.load_csv(csv_path)
        
        assert len(df) == 1000
        assert metadata['row_count'] == 1000
        
        # 4. Detect features
        detector = FeatureDetector(df)
        feature_info = detector.detect_all_features()
        
        assert len(feature_info) == 14
        assert 'Price' in feature_info
        
        # 5. Parse user input
        processor = InputProcessor(list(df.columns))
        parsed = processor.parse_input("Analyze Price")
        
        assert 'Price' in parsed['features']
        
        # 6. Analyze feature
        analyzer = UniversalAnalyzer(df, feature_info, db)
        results = analyzer.analyze_feature_vs_all('Price')
        
        assert 'relationships' in results
        assert len(results['relationships']) > 0
        
        # 7. Recommend visualizations
        recommender = ChartRecommender(feature_info)
        viz_recommendations = recommender.recommend_for_feature('Price', results)
        
        assert len(viz_recommendations) > 0
        
        # 8. Render a chart
        renderer = ChartRenderer(df)
        if viz_recommendations:
            fig = renderer.render(viz_recommendations[0])
            assert fig is not None
    
    def test_new_feature_workflow(self, sample_ecommerce_data, tmp_path):
        """Test workflow with new feature input."""
        
        # Setup
        csv_path = tmp_path / "test_data.csv"
        sample_ecommerce_data.to_csv(csv_path, index=False)
        
        db = DatabaseManager(tmp_path / "test.db")
        loader = DataLoader(db)
        df, _ = loader.load_csv(csv_path)
        
        detector = FeatureDetector(df)
        feature_info = detector.detect_all_features()
        
        # Parse new feature input
        processor = InputProcessor(list(df.columns))
        parsed = processor.parse_input("Price=50 Sales=500")
        
        assert parsed['is_new_feature'] is True
        assert parsed['new_feature_data']['Price'] == 50.0
        
        # Analyze new feature
        analyzer = UniversalAnalyzer(df, feature_info)
        results = analyzer.analyze_new_feature(parsed['new_feature_data'])
        
        assert 'comparisons' in results
        assert 'Price' in results['comparisons']
        assert 'percentile' in results['comparisons']['Price']
    
    def test_correlation_analysis_workflow(self, sample_ecommerce_data, tmp_path):
        """Test correlation analysis workflow."""
        
        # Create strong correlation
        sample_ecommerce_data['Sales'] = sample_ecommerce_data['Price'] * 10
        
        csv_path = tmp_path / "test_data.csv"
        sample_ecommerce_data.to_csv(csv_path, index=False)
        
        db = DatabaseManager(tmp_path / "test.db")
        loader = DataLoader(db)
        df, _ = loader.load_csv(csv_path)
        
        detector = FeatureDetector(df)
        feature_info = detector.detect_all_features()
        
        # Parse relationship query
        processor = InputProcessor(list(df.columns))
        parsed = processor.parse_input("Price vs Sales")
        
        assert len(parsed['features']) == 2
        
        # Analyze
        analyzer = UniversalAnalyzer(df, feature_info)
        results = analyzer.analyze_feature_vs_all('Price')
        
        # Should find strong correlation
        assert len(results['top_correlations']) > 0
        top_corr = results['top_correlations'][0]
        assert abs(top_corr['correlation']) > 0.9