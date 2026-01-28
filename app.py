"""Main Streamlit application for Data Insight System."""
import streamlit as st
import pandas as pd
from pathlib import Path
import json
import traceback
from typing import Dict, List, Any

# Local imports
from config.settings import settings
from database.db_manager import DatabaseManager
from core.data_loader import DataLoader
from core.feature_detector import FeatureDetector
from core.input_processor import InputProcessor, QueryIntent
from core.universal_analyzer import UniversalAnalyzer
from llm.insight_generator import InsightGenerator
from visualizations.chart_recommender import ChartRecommender
from visualizations.chart_renderer import ChartRenderer
from utils.logger import setup_logger
from utils.exceptions import DataInsightError

# Setup
logger = setup_logger(__name__)
st.set_page_config(
    page_title=settings.app_title,
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# Initialize session state
if 'data_loaded' not in st.session_state:
    st.session_state.data_loaded = False
if 'df' not in st.session_state:
    st.session_state.df = None
if 'feature_info' not in st.session_state:
    st.session_state.feature_info = None
if 'analysis_history' not in st.session_state:
    st.session_state.analysis_history = []


def main():
    """Main application entry point."""
    
    # Header
    st.title("🤖 AI Data Insight System")
    st.markdown("*Powered by LLaMA-70B via Grok API*")
    
    # Sidebar
    with st.sidebar:
        st.header("📁 Data Upload")
        
        uploaded_file = st.file_uploader(
            "Upload CSV file",
            type=['csv'],
            help="Upload your dataset (up to 100k rows)"
        )
        
        if uploaded_file:
            if st.button("Load Data", type="primary"):
                load_data(uploaded_file)
        
        if st.session_state.data_loaded:
            st.success(f"✅ Data loaded: {len(st.session_state.df)} rows")
            
            st.markdown("---")
            st.header("📊 Dataset Info")
            
            feature_summary = FeatureDetector(st.session_state.df).get_feature_summary()
            type_dist = feature_summary.get('type_distribution', {})
            st.metric("Total Features", feature_summary['total_features'])
            st.metric("Numerical", type_dist.get('numerical', 0))
            st.metric("Categorical", type_dist.get('categorical', 0))
            
            if feature_summary.get('detected_domain'):
                st.info(f"🏢 Domain: {feature_summary['detected_domain']}")
    
    # Main content
    if not st.session_state.data_loaded:
        show_welcome_screen()
    else:
        show_analysis_interface()


def show_welcome_screen():
    """Show welcome screen when no data is loaded."""
    st.markdown("""
    ## Welcome! 👋
    
    This system automatically analyzes your data and provides AI-powered insights.
    
    ### What it does:
    - 🔍 **Analyzes any feature** against all other columns
    - 📈 **Discovers relationships** and correlations
    - 💡 **Generates insights** using LLaMA-70B
    - 📊 **Creates visualizations** automatically
    - 🎯 **Provides recommendations** for business decisions
    
    ### Supported queries:
    - *"Analyze Price"* - Deep dive into a feature
    - *"Price vs Sales"* - Relationship analysis
    - *"Nike vs Puma"* - Compare categories
    - *"Ad efficiency"* - Performance analysis
    - *"Give insights"* - General overview
    - *"Price=50 Sales=1000"* - What-if analysis
    
    ### Get started:
    1. Upload your CSV file using the sidebar
    2. Enter your query in natural language
    3. Get instant AI-powered insights!
    
    ---
    
    **📝 Example Dataset:** Your 90k row e-commerce/marketing dataset with columns:
    Date, ProductId, Category, SubCategory, Brand, CollectionType, MfrCost, Price, 
    Sales, Inventory, AdCost, AvgCPC, Clicks, Impr
    """)


def show_analysis_interface():
    """Show main analysis interface."""
    
    # Tabs
    tab1, tab2, tab3 = st.tabs(["🔍 Analysis", "📊 Data Preview", "📈 History"])
    
    with tab1:
        show_analysis_tab()
    
    with tab2:
        show_data_preview_tab()
    
    with tab3:
        show_history_tab()


def show_analysis_tab():
    """Show analysis interface."""
    st.header("Ask Questions About Your Data")
    
    # Query input
    user_query = st.text_input(
        "Enter your query:",
        placeholder="e.g., 'Analyze Price', 'Price vs Sales', 'Give insights'",
        help="Ask in natural language about your data"
    )
    
    col1, col2 = st.columns([1, 5])
    with col1:
        analyze_button = st.button("🚀 Analyze", type="primary")
    with col2:
        if st.button("🔄 Clear History"):
            st.session_state.analysis_history = []
            st.rerun()
    
    if analyze_button and user_query:
        perform_analysis(user_query)
    
    # Show example queries
    with st.expander("💡 Example Queries"):
        st.markdown("""
        - **Feature Analysis:** "Analyze Sales", "Tell me about Price"
        - **Relationships:** "Price vs Sales", "How does AdCost affect Sales?"
        - **Comparisons:** "Brand wise sales", "Nike vs Puma"
        - **Performance:** "Ad efficiency", "High impressions but low sales"
        - **Risk:** "Overstocked products", "Low conversion items"
        - **General:** "Give key insights", "Business recommendations"
        - **What-if:** "Price=100 Sales=500 AdCost=50"
        """)


def show_data_preview_tab():
    """Show data preview."""
    st.header("Data Preview")
    
    # Summary statistics
    st.subheader("Summary Statistics")
    st.dataframe(st.session_state.df.describe(), use_container_width=True)
    
    # Raw data
    st.subheader("Raw Data")
    
    # Filters
    col1, col2 = st.columns(2)
    with col1:
        num_rows = st.slider("Rows to display", 10, 1000, 100)
    with col2:
        columns = st.multiselect(
            "Select columns",
            options=list(st.session_state.df.columns),
            default=list(st.session_state.df.columns)[:5]
        )
    
    if columns:
        st.dataframe(
            st.session_state.df[columns].head(num_rows),
            use_container_width=True
        )


def show_history_tab():
    """Show analysis history."""
    st.header("Analysis History")
    
    if not st.session_state.analysis_history:
        st.info("No analyses yet. Start by asking a question!")
        return
    
    for idx, entry in enumerate(reversed(st.session_state.analysis_history)):
        with st.expander(f"📝 {entry['query']} ({entry['timestamp']})"):
            st.markdown(f"**Intent:** {entry['intent']}")
            
            if entry.get('results'):
                results = entry['results']
                
                # Summary
                if 'summary' in results:
                    st.markdown("**Summary:**")
                    for item in results['summary']:
                        st.write(f"- {item}")
                
                # Key metrics
                if 'key_metrics' in results:
                    st.markdown("**Key Metrics:**")
                    cols = st.columns(len(results['key_metrics']))
                    for col, (key, value) in zip(cols, results['key_metrics'].items()):
                        col.metric(key, value)
                
                # Insights
                if 'insights' in results and results['insights']:
                    st.markdown("**💡 Insights:**")
                    for insight in results['insights']:
                        st.write(f"- {insight}")
                
                # Recommendations
                if 'recommendations' in results and results['recommendations']:
                    st.markdown("**🎯 Recommendations:**")
                    for rec in results['recommendations']:
                        st.write(f"- {rec}")


@st.cache_data
def load_data(uploaded_file):
    """Load and process uploaded data."""
    try:
        with st.spinner("Loading and processing data..."):
            # Save uploaded file temporarily
            temp_path = Path("temp_upload.csv")
            with open(temp_path, 'wb') as f:
                f.write(uploaded_file.getvalue())
            
            # Initialize database
            db = DatabaseManager()
            
            # Load data
            loader = DataLoader(db)
            df, metadata = loader.load_csv(temp_path)
            
            # Detect features
            detector = FeatureDetector(df)
            feature_info = detector.detect_all_features()
            
            # Store in session state
            st.session_state.df = df
            st.session_state.feature_info = feature_info
            st.session_state.db = db
            st.session_state.data_loaded = True
            
            # Cleanup
            temp_path.unlink()
            
            st.success(f"✅ Loaded {len(df)} rows with {len(df.columns)} columns!")
            logger.info(f"Data loaded successfully: {metadata['filename']}")
    
    except Exception as e:
        st.error(f"❌ Failed to load data: {str(e)}")
        logger.error(f"Data loading failed: {e}\n{traceback.format_exc()}")


def perform_analysis(user_query: str):
    """Perform analysis based on user query."""
    try:
        with st.spinner("🤖 Analyzing your data..."):
            
            # Parse input
            processor = InputProcessor(list(st.session_state.df.columns))
            parsed_input = processor.parse_input(user_query)
            
            st.info(f"🎯 Detected intent: **{parsed_input['intent'].value}**")
            
            # Route to appropriate analyzer
            if parsed_input['intent'] == QueryIntent.NEW_FEATURE:
                results = analyze_new_feature(parsed_input)
            else:
                results = analyze_existing_feature(parsed_input)
            
            # Display results
            display_results(results)
            
            # Save to history
            from datetime import datetime
            st.session_state.analysis_history.append({
                'query': user_query,
                'intent': parsed_input['intent'].value,
                'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                'results': results,
            })
    
    except Exception as e:
        st.error(f"❌ Analysis failed: {str(e)}")
        logger.error(f"Analysis failed: {e}\n{traceback.format_exc()}")


def analyze_existing_feature(parsed_input: Dict) -> Dict:
    """Analyze existing features."""
    
    # Initialize analyzer
    analyzer = UniversalAnalyzer(
        st.session_state.df,
        st.session_state.feature_info
    )
    
    # Get target feature
    if parsed_input['features']:
        target_feature = parsed_input['features'][0]
    else:
        # Default to first numerical column
        numerical_cols = [
            col for col, info in st.session_state.feature_info.items()
            if info['base_type'] == 'numerical'
        ]
        target_feature = numerical_cols[0] if numerical_cols else list(st.session_state.df.columns)[0]
    
    # Analyze
    analysis_results = analyzer.analyze_feature_vs_all(target_feature)
    
    # Generate insights
    insight_gen = InsightGenerator()
    results = insight_gen.generate_feature_insights(
        target_feature,
        analysis_results
    )
    
    return results


def analyze_new_feature(parsed_input: Dict) -> Dict:
    """Analyze new user-provided feature."""
    
    analyzer = UniversalAnalyzer(
        st.session_state.df,
        st.session_state.feature_info
    )
    
    analysis_results = analyzer.analyze_new_feature(
        parsed_input['new_feature_data']
    )
    
    insight_gen = InsightGenerator()
    results = insight_gen.generate_new_feature_insight(
        parsed_input['new_feature_data'],
        analysis_results
    )
    
    return results


def display_results(results: Dict):
    """Display analysis results."""
    
    # Summary
    if 'summary' in results:
        st.markdown("### 📋 Summary")
        for item in results['summary']:
            st.write(item)
    
    # Key Metrics
    if 'key_metrics' in results and results['key_metrics']:
        st.markdown("### 📊 Key Metrics")
        
        # Display as columns
        metrics = results['key_metrics']
        cols = st.columns(min(len(metrics), 4))
        
        for col, (key, value) in zip(cols, metrics.items()):
            col.metric(
                key.replace('_', ' ').title(),
                f"{value:.3f}" if isinstance(value, float) else value
            )
    
    # Insights
    if 'insights' in results and results['insights']:
        st.markdown("### 💡 Key Insights")
        for insight in results['insights']:
            st.success(f"✓ {insight}")
    
    # Recommendations
    if 'recommendations' in results and results['recommendations']:
        st.markdown("### 🎯 Recommendations")
        for rec in results['recommendations']:
            st.info(f"→ {rec}")

    # Potential Risks
    if 'risks' in results and results['risks']:
        st.markdown("### ⚠️ Potential Risks")
        for risk in results['risks']:
            st.warning(f"→ {risk}")
    
    # Visualizations
    if 'visualizations' in results and results['visualizations']:
        st.markdown("### 📈 Visualizations")
        
        renderer = ChartRenderer(st.session_state.df)
        
        # Display in 2-column grid
        cols = st.columns(2)
        
        for i, viz_config in enumerate(results['visualizations']):  # Removed slice limit
            col_idx = i % 2
            with cols[col_idx]:
                try:
                    fig = renderer.render(viz_config)
                    st.plotly_chart(fig, use_container_width=True)
                except Exception as e:
                    st.warning(f"Could not render chart: {str(e)}")
    
    # Download results
    st.markdown("### 💾 Export Results")
    
    json_str = json.dumps(results, indent=2)
    st.download_button(
        label="📥 Download as JSON",
        data=json_str,
        file_name="analysis_results.json",
        mime="application/json"
    )


if __name__ == "__main__":
    main()