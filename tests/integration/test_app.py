"""Integration tests for Streamlit application."""
import pytest
from unittest.mock import Mock, patch, MagicMock
import sys
import pandas as pd
import os

# Mock streamlit before importing app
sys.modules["streamlit"] = MagicMock()

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

# Import app
import app

class TestAppStructure:
    """Test Streamlit app structure and flow."""
    
    @pytest.fixture
    def mock_streamlit(self):
        """Mock entire streamlit module."""
        with patch('app.st') as mock_st:
            # Custom Session State that supports both dict and attribute access
            class SessionState(dict):
                def __getattr__(self, item):
                    return self.get(item)
                def __setattr__(self, key, value):
                    self[key] = value
            
            mock_st.session_state = SessionState()
            
            # Mock columns to return unpacked values
            mock_st.columns.side_effect = lambda x: [MagicMock() for _ in range(x if isinstance(x, int) else len(x))]
            
            yield mock_st
            
    @pytest.fixture
    def sample_df(self):
        """Create sample dataframe."""
        return pd.DataFrame({
            'Price': [10, 20, 30],
            'Sales': [100, 200, 300],
            'Category': ['A', 'B', 'A']
        })

    def test_app_imports(self):
        """Verify app imports successfully."""
        assert app is not None
        assert hasattr(app, 'main')
        
    def test_main_page_layout(self, mock_streamlit):
        """Test main page layout elements."""
        # Setup session state for "not loaded"
        mock_streamlit.session_state.data_loaded = False
        
        app.main()
        
        # Verify title and basic elements
        # set_page_config is called on import, so we skip checking it here to avoid counting issues
        mock_streamlit.title.assert_called()
        mock_streamlit.sidebar.header.assert_called()
        
    def test_data_upload_flow(self, mock_streamlit):
        """Test data upload interaction."""
        mock_streamlit.session_state.data_loaded = False
        
        # Mock file uploader - note: st.file_uploader is used, not st.sidebar.file_uploader
        # even inside 'with st.sidebar' context
        mock_file = Mock()
        mock_streamlit.file_uploader.return_value = mock_file
        
        # Mock load button click
        mock_streamlit.sidebar.button.return_value = True
        
        with patch('app.load_data') as mock_load:
            app.main()
            mock_load.assert_called_once_with(mock_file)
            
    def test_analysis_execution(self, mock_streamlit, sample_df):
        """Test analysis execution flow."""
        # Setup session state with data
        mock_streamlit.session_state.data_loaded = True
        mock_streamlit.session_state.df = sample_df
        mock_streamlit.session_state.feature_info = {}
        mock_streamlit.session_state.analysis_history = []
        
        # Mock user input
        mock_streamlit.text_input.return_value = "Analyze Price"
        
        # Mock analyze button
        # First button is in sidebar (Load Data), second is "Analyze" in main area
        # We need to being careful with side_effect or specific mocking if multiple buttons exist
        # Simplified: Mock perform_analysis call
        
        with patch('app.perform_analysis') as mock_perform:
            # We need to simulate the button press for "Analyze"
            # Since st.button usage depends on order, we'll patch st.button 
            # We need to simulate the button press for "Analyze"
            # In show_analysis_tab, 'Analyze' is the first button called.
            mock_streamlit.button.side_effect = [True, False] # Analyze=True, Clear History=False
            
            app.show_analysis_tab()
            
            mock_perform.assert_called_once_with("Analyze Price")

    def test_display_results(self, mock_streamlit, sample_df):
        """Test result rendering."""
        mock_streamlit.session_state.df = sample_df
        
        results = {
            'summary': ['Test summary'],
            'key_metrics': {'avg': 100},
            'insights': ['Good trend'],
            'recommendations': ['Buy now'],
            'visualizations': [{'type': 'bar', 'feature_x': 'A', 'feature_y': 'B'}]
        }
        
        with patch('app.ChartRenderer') as mock_renderer:
            app.display_results(results)
            
            # Check if metrics are displayed
            mock_streamlit.write.assert_any_call("Test summary")
            
            # Check render call
            mock_renderer.return_value.render.assert_called()
            mock_streamlit.plotly_chart.assert_called()
