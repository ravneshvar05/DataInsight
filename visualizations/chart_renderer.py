"""Render charts using Plotly."""
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from typing import Dict, Any, Optional
import numpy as np
from scipy import stats as scipy_stats

from visualizations.chart_configs import ChartConfigs
from utils.logger import setup_logger
from utils.exceptions import AnalysisError

logger = setup_logger(__name__)


class ChartRenderer:
    """Renders charts using Plotly."""
    
    def __init__(self, df: pd.DataFrame):
        """Initialize chart renderer."""
        self.df = df
    
    def render(self, chart_config: Dict[str, Any]) -> go.Figure:
        """
        Render a chart based on configuration.
        
        Args:
            chart_config: Chart configuration dictionary
        
        Returns:
            Plotly Figure object
        """
        chart_type = chart_config['type']
        
        renderers = {
            'scatter': self._render_scatter,
            'bar': self._render_bar,
            'box': self._render_box,
            'heatmap': self._render_heatmap,
            'line': self._render_line,
            'histogram': self._render_histogram,
        }
        
        if chart_type not in renderers:
            logger.warning(f"Unknown chart type: {chart_type}, defaulting to scatter")
            chart_type = 'scatter'
        
        try:
            fig = renderers[chart_type](chart_config)
            logger.info(f"Rendered {chart_type} chart successfully")
            return fig
        except Exception as e:
            logger.error(f"Failed to render chart: {e}")
            raise AnalysisError(f"Chart rendering failed: {e}")
    
    def _render_scatter(self, config: Dict[str, Any]) -> go.Figure:
        """Render scatter plot."""
        x_col = config['feature_x']
        y_col = config['feature_y']
        
        # Clean data
        df_clean = self.df[[x_col, y_col]].dropna()
        
        # Create scatter plot
        fig = px.scatter(
            df_clean,
            x=x_col,
            y=y_col,
            title=config.get('title', f'{x_col} vs {y_col}'),
            opacity=0.6,
        )
        
        # Add trendline if requested
        if config.get('show_trendline', False):
            # Calculate trendline
            z = np.polyfit(df_clean[x_col], df_clean[y_col], 1)
            p = np.poly1d(z)
            
            x_trend = np.linspace(df_clean[x_col].min(), df_clean[x_col].max(), 100)
            y_trend = p(x_trend)
            
            fig.add_trace(go.Scatter(
                x=x_trend,
                y=y_trend,
                mode='lines',
                name='Trendline',
                line=dict(color='red', dash='dash'),
            ))
        
        # Add annotation if provided
        if 'annotation' in config:
            fig.add_annotation(
                text=config['annotation'],
                xref='paper', yref='paper',
                x=0.05, y=0.95,
                showarrow=False,
                bgcolor='white',
                bordercolor='black',
                borderwidth=1,
            )
        
        # Apply layout
        fig.update_layout(**ChartConfigs.DEFAULT_LAYOUT)
        
        return fig
    
    def _render_bar(self, config: Dict[str, Any]) -> go.Figure:
        """Render bar chart."""
        x_col = config['feature_x']
        y_col = config['feature_y']
        
        # Aggregate data
        agg_func = config.get('aggregation', 'mean')
        
        if agg_func == 'mean':
            data = self.df.groupby(x_col)[y_col].mean().reset_index()
        elif agg_func == 'sum':
            data = self.df.groupby(x_col)[y_col].sum().reset_index()
        elif agg_func == 'count':
            data = self.df[x_col].value_counts().reset_index()
            data.columns = [x_col, 'count']
            y_col = 'count'
        else:
            data = self.df.groupby(x_col)[y_col].mean().reset_index()
        
        # Sort by value
        data = data.sort_values(y_col, ascending=False)
        
        # Create bar chart
        fig = px.bar(
            data,
            x=x_col,
            y=y_col,
            title=config.get('title', f'{y_col} by {x_col}'),
            color=y_col,
            color_continuous_scale='Blues',
        )
        
        fig.update_layout(**ChartConfigs.DEFAULT_LAYOUT)
        
        return fig
    
    def _render_box(self, config: Dict[str, Any]) -> go.Figure:
        """Render box plot."""
        x_col = config['feature_x']  # Categorical
        y_col = config['feature_y']  # Numerical
        
        # Create box plot
        fig = px.box(
            self.df,
            x=x_col,
            y=y_col,
            title=config.get('title', f'{y_col} by {x_col}'),
            color=x_col,
        )
        
        fig.update_layout(**ChartConfigs.DEFAULT_LAYOUT)
        
        return fig
    
    def _render_heatmap(self, config: Dict[str, Any]) -> go.Figure:
        """Render heatmap."""
        feature1 = config['feature_x']
        feature2 = config['feature_y']
        
        # Create contingency table
        contingency = pd.crosstab(self.df[feature1], self.df[feature2])
        
        # Create heatmap
        fig = go.Figure(data=go.Heatmap(
            z=contingency.values,
            x=contingency.columns,
            y=contingency.index,
            colorscale='Blues',
            text=contingency.values,
            texttemplate='%{text}',
            textfont={'size': 10},
        ))
        
        fig.update_layout(
            title=config.get('title', f'{feature1} vs {feature2}'),
            xaxis_title=feature2,
            yaxis_title=feature1,
            **ChartConfigs.DEFAULT_LAYOUT
        )
        
        return fig
    
    def _render_line(self, config: Dict[str, Any]) -> go.Figure:
        """Render line chart."""
        x_col = config['feature_x']
        y_col = config['feature_y']
        
        # Sort by x
        data = self.df[[x_col, y_col]].sort_values(x_col)
        
        # Create line chart
        fig = px.line(
            data,
            x=x_col,
            y=y_col,
            title=config.get('title', f'{y_col} over {x_col}'),
        )
        
        fig.update_layout(**ChartConfigs.DEFAULT_LAYOUT)
        
        return fig
    
    def _render_histogram(self, config: Dict[str, Any]) -> go.Figure:
        """Render histogram."""
        feature = config['feature']
        
        # Create histogram
        fig = px.histogram(
            self.df,
            x=feature,
            title=config.get('title', f'Distribution of {feature}'),
            nbins=30,
            marginal='box',  # Add box plot on top
        )
        
        fig.update_layout(**ChartConfigs.DEFAULT_LAYOUT)
        
        return fig