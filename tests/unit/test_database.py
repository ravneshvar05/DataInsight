"""Tests for database operations."""
import pytest

import pandas as pd
from pathlib import Path
import tempfile

from database.db_manager import DatabaseManager
from database.query_builder import QueryBuilder
from utils.exceptions import DatabaseError


@pytest.fixture
def temp_db():
    """Create temporary database for testing."""
    with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
        db_path = Path(f.name)
    
    db = DatabaseManager(db_path)
    yield db
    
    # Cleanup
    db_path.unlink()


@pytest.fixture
def sample_dataframe():
    """Create sample DataFrame for testing."""
    return pd.DataFrame({
        'Date': ['2024-01-01', '2024-01-02', '2024-01-03'],
        'ProductId': ['P001', 'P002', 'P003'],
        'Category': ['Electronics', 'Clothing', 'Electronics'],
        'Brand': ['BrandA', 'BrandB', 'BrandA'],
        'Price': [100.0, 50.0, 150.0],
        'Sales': [1000, 500, 1500],
        'Inventory': [50, 100, 30]
    })


class TestDatabaseManager:
    """Test database manager."""
    
    def test_database_initialization(self, temp_db):
        """Test database is initialized."""
        assert temp_db.db_path.exists()
    
    def test_load_dataframe(self, temp_db, sample_dataframe):
        """Test loading DataFrame into database."""
        upload_id = temp_db.load_dataframe(sample_dataframe, "test.csv")
        assert isinstance(upload_id, str)
        
        # Verify load
        df_loaded = temp_db.get_dataframe(upload_id)
        assert len(df_loaded) == 3
    
    def test_duplicate_load_prevention(self, temp_db, sample_dataframe):
        """Test duplicate data returns existing upload_id."""
        upload_id1 = temp_db.load_dataframe(sample_dataframe, "test.csv")
        upload_id2 = temp_db.load_dataframe(sample_dataframe, "test.csv")
        assert upload_id1 == upload_id2
    



class TestQueryBuilder:
    """Test query builder."""
    
    def test_correlation_data_query(self):
        """Test correlation query generation."""
        query = QueryBuilder.correlation_data("Price", "Sales")
        assert "SELECT Price, Sales" in query
        assert "WHERE Price IS NOT NULL" in query
    
    def test_group_by_stats_query(self):
        """Test group by query generation."""
        query = QueryBuilder.group_by_stats("Brand", "Sales", "AVG")
        assert "GROUP BY Brand" in query
        assert "AVG(Sales)" in query
    
    def test_summary_stats_query(self):
        """Test summary statistics query."""
        query = QueryBuilder.summary_stats("Price")
        assert "AVG(Price)" in query
        assert "MIN(Price)" in query
        assert "MAX(Price)" in query