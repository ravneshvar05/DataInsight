"""Tests for data loading and feature detection."""
import pytest

import pandas as pd
from pathlib import Path
import tempfile

from core.data_loader import DataLoader
from core.feature_detector import FeatureDetector, DetectedFeatureType
from database.db_manager import DatabaseManager
from utils.exceptions import DataLoadError


@pytest.fixture
def sample_csv(tmp_path):
    """Create sample CSV file."""
    csv_path = tmp_path / "test_data.csv"
    df = pd.DataFrame({
        'Date': ['2024-01-01', '2024-01-02', '2024-01-03'],
        'ProductId': ['P001', 'P002', 'P003'],
        'Category': ['Electronics', 'Clothing', 'Electronics'],
        'Brand': ['BrandA', 'BrandB', 'BrandA'],
        'Price': [100.0, 50.0, 150.0],
        'Sales': [1000, 500, 1500],
        'Inventory': [50, 100, 30],
        'Clicks': [100, 200, 150]
    })
    df.to_csv(csv_path, index=False)
    return csv_path


@pytest.fixture
def temp_db(tmp_path):
    """Create temporary database."""
    db_path = tmp_path / "test.db"
    return DatabaseManager(db_path)


class TestDataLoader:
    """Test data loader."""
    
    def test_load_valid_csv(self, temp_db, sample_csv):
        """Test loading valid CSV."""
        loader = DataLoader(temp_db)
        df, metadata = loader.load_csv(sample_csv)
        
        assert len(df) == 3
        assert 'Price' in df.columns
        assert metadata['row_count'] == 3
    
    def test_empty_csv_raises_error(self, temp_db, tmp_path):
        """Test empty CSV raises error."""
        empty_csv = tmp_path / "empty.csv"
        pd.DataFrame().to_csv(empty_csv, index=False)
        
        loader = DataLoader(temp_db)
        with pytest.raises(DataLoadError):
            loader.load_csv(empty_csv)
    
    def test_metadata_generation(self, temp_db, sample_csv):
        """Test metadata is generated correctly."""
        loader = DataLoader(temp_db)
        _, metadata = loader.load_csv(sample_csv)
        
        assert 'filename' in metadata
        assert 'row_count' in metadata
        assert 'columns' in metadata
        assert metadata['column_count'] == 8


class TestFeatureDetector:
    """Test feature detector."""
    
    @pytest.fixture
    def sample_df(self):
        """Sample DataFrame for testing."""
        return pd.DataFrame({
            'numeric_continuous': [1.5, 2.7, 3.2, 4.1, 5.9],
            'numeric_discrete': [1, 2, 3, 1, 2],
            'categorical': ['A', 'B', 'A', 'A', 'B'],
            'binary': [0, 1, 0, 1, 0],
            'identifier': ['ID1', 'ID2', 'ID3', 'ID4', 'ID5'],
        })
    
    def test_detect_all_features(self, sample_df):
        """Test detection of all features."""
        detector = FeatureDetector(sample_df)
        features = detector.detect_all_features()
        
        assert len(features) == 5
        assert all(col in features for col in sample_df.columns)
    
    def test_numerical_detection(self, sample_df):
        """Test numerical column detection."""
        detector = FeatureDetector(sample_df)
        detector.detect_all_features()
        
        assert detector.feature_info['numeric_continuous']['detailed_type'] == \
            DetectedFeatureType.NUMERICAL_CONTINUOUS.value
    
    def test_categorical_detection(self, sample_df):
        """Test categorical detection."""
        detector = FeatureDetector(sample_df)
        detector.detect_all_features()
        
        assert detector.feature_info['categorical']['base_type'] == 'categorical'
    
    def test_binary_detection(self, sample_df):
        """Test binary column detection."""
        detector = FeatureDetector(sample_df)
        detector.detect_all_features()
        
        assert detector.feature_info['binary']['detailed_type'] == \
            'boolean'
    
    def test_statistics_computation(self, sample_df):
        """Test statistics are computed."""
        detector = FeatureDetector(sample_df)
        detector.detect_all_features()
        
        numeric_stats = detector.feature_info['numeric_continuous']['stats']
        assert 'mean' in numeric_stats
        assert 'std' in numeric_stats
        assert 'min' in numeric_stats
    
    def test_get_numerical_columns(self, sample_df):
        """Test getting numerical columns."""
        detector = FeatureDetector(sample_df)
        detector.detect_all_features()
        
        numerical = detector.get_numerical_columns()
        assert 'numeric_continuous' in numerical
        assert 'numeric_discrete' in numerical