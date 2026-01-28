"""Chart configuration templates for different analysis types."""
from typing import Dict, Any, List, Optional
import plotly.graph_objects as go
import plotly.express as px


class ChartConfigs:
    """Standard chart configurations for consistency."""
    
    # Color schemes
    COLORS = {
        'primary': '#1f77b4',
        'secondary': '#ff7f0e',
        'success': '#2ca02c',
        'danger': '#d62728',
        'warning': '#ff9800',
        'info': '#17becf',
        'sequential': px.colors.sequential.Blues,
        'diverging': px.colors.diverging.RdBu,
        'categorical': px.colors.qualitative.Set2,
    }
    
    # Default layout
    DEFAULT_LAYOUT = {
        'template': 'plotly_white',
        'font': {'family': 'Arial, sans-serif', 'size': 12},
        'title': {'font': {'size': 16, 'color': '#2c3e50'}},
        'margin': {'l': 60, 'r': 40, 't': 60, 'b': 60},
        'hovermode': 'closest',
    }
    
    @staticmethod
    def scatter_config(
        title: str,
        x_label: str,
        y_label: str,
        show_trendline: bool = True
    ) -> Dict[str, Any]:
        """Configuration for scatter plot."""
        return {
            'type': 'scatter',
            'title': title,
            'x_label': x_label,
            'y_label': y_label,
            'show_trendline': show_trendline,
            'marker_size': 8,
            'marker_opacity': 0.6,
            'trendline_color': ChartConfigs.COLORS['danger'],
            'layout': {
                **ChartConfigs.DEFAULT_LAYOUT,
                'title': {'text': title},
                'xaxis': {'title': x_label, 'showgrid': True},
                'yaxis': {'title': y_label, 'showgrid': True},
            }
        }
    
    @staticmethod
    def bar_config(
        title: str,
        x_label: str,
        y_label: str,
        orientation: str = 'v'  # 'v' or 'h'
    ) -> Dict[str, Any]:
        """Configuration for bar chart."""
        return {
            'type': 'bar',
            'title': title,
            'x_label': x_label,
            'y_label': y_label,
            'orientation': orientation,
            'color': ChartConfigs.COLORS['primary'],
            'layout': {
                **ChartConfigs.DEFAULT_LAYOUT,
                'title': {'text': title},
                'xaxis': {'title': x_label},
                'yaxis': {'title': y_label},
                'showlegend': False,
            }
        }
    
    @staticmethod
    def box_config(
        title: str,
        x_label: str,
        y_label: str
    ) -> Dict[str, Any]:
        """Configuration for box plot."""
        return {
            'type': 'box',
            'title': title,
            'x_label': x_label,
            'y_label': y_label,
            'box_color': ChartConfigs.COLORS['info'],
            'layout': {
                **ChartConfigs.DEFAULT_LAYOUT,
                'title': {'text': title},
                'xaxis': {'title': x_label},
                'yaxis': {'title': y_label},
            }
        }
    
    @staticmethod
    def heatmap_config(
        title: str,
        colorscale: str = 'RdBu'
    ) -> Dict[str, Any]:
        """Configuration for heatmap."""
        return {
            'type': 'heatmap',
            'title': title,
            'colorscale': colorscale,
            'layout': {
                **ChartConfigs.DEFAULT_LAYOUT,
                'title': {'text': title},
            }
        }
    
    @staticmethod
    def line_config(
        title: str,
        x_label: str,
        y_label: str
    ) -> Dict[str, Any]:
        """Configuration for line chart."""
        return {
            'type': 'line',
            'title': title,
            'x_label': x_label,
            'y_label': y_label,
            'line_color': ChartConfigs.COLORS['primary'],
            'layout': {
                **ChartConfigs.DEFAULT_LAYOUT,
                'title': {'text': title},
                'xaxis': {'title': x_label},
                'yaxis': {'title': y_label},
            }
        }