"""Test dynamic schema handling."""
import pytest
import pandas as pd
from pathlib import Path
import tempfile

from core.feature_detector import FeatureDetector, DetectedFeatureType
from database.db_manager import DatabaseManager


class TestDynamicSchema:
    """Test system works with any CSV structure."""
    
    def test_ecommerce_csv(self, tmp_path):
        """Test with e-commerce data."""
        df = pd.DataFrame({
            'product_name': ['Widget A', 'Widget B'],
            'price': [19.99, 29.99],
            'stock': [100, 50]
        })
        
        detector = FeatureDetector(df)
        features = detector.detect_all_features()
        
        assert 'product_name' in features
        assert features['price']['base_type'] == 'numerical'
        assert detector.detected_domain == 'ecommerce'
    
    def test_marketing_csv(self, tmp_path):
        """Test with marketing data."""
        df = pd.DataFrame({
            'campaign': ['Summer Sale', 'Winter Promo'],
            'impressions': [10000, 15000],
            'clicks': [500, 800],
            'ctr': [0.05, 0.053]
        })
        
        detector = FeatureDetector(df)
        features = detector.detect_all_features()
        
        assert detector.detected_domain == 'marketing'
        assert features['impressions']['base_type'] == 'numerical'
    
    def test_completely_custom_csv(self, tmp_path):
        """Test with completely custom columns."""
        df = pd.DataFrame({
            'weird_column_1': [1, 2, 3],
            'my_custom_field': ['a', 'b', 'c'],
            'random_numbers': [3.14, 2.71, 1.41]
        })
        
        detector = FeatureDetector(df)
        features = detector.detect_all_features()
        
        # Should detect ALL columns
        assert len(features) == 3
        assert all(col in features for col in df.columns)
    
    def test_database_stores_any_structure(self, tmp_path):
        """Test database can store any CSV."""
        db = DatabaseManager(tmp_path / "test.db")
        
        # Upload completely custom CSV
        df = pd.DataFrame({
            'foo': [1, 2],
            'bar': ['x', 'y'],
            'baz': [True, False]
        })
        
        upload_id = db.load_dataframe(df, "custom.csv")
        
        # Retrieve it back
        retrieved = db.get_dataframe(upload_id)
        
        assert list(retrieved.columns) == ['foo', 'bar', 'baz']
        assert len(retrieved) == 2