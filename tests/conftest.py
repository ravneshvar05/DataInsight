"""Pytest configuration and shared fixtures."""
import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
import sys

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))


@pytest.fixture
def sample_df():
    """Standard sample DataFrame for testing."""
    np.random.seed(42)
    return pd.DataFrame({
        'Price': np.random.uniform(10, 100, 100),
        'Sales': np.random.uniform(100, 1000, 100),
        'Category': np.random.choice(['A', 'B', 'C'], 100),
        'Brand': np.random.choice(['Brand1', 'Brand2'], 100),
        'Inventory': np.random.randint(0, 100, 100),
        'Date': pd.date_range('2024-01-01', periods=100),
    })


@pytest.fixture
def temp_dir():
    """Temporary directory for tests."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def mock_grok_response():
    """Mock Grok API response."""
    return {
        'choices': [{
            'message': {
                'content': """
                Key Insights:
                - Strong correlation indicates relationship
                - Statistically significant
                
                Recommendations:
                - Consider optimizing pricing
                - Monitor trends closely
                """
            }
        }]
    }