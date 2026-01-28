"""SQL query builder for common analytics queries."""
from typing import List, Optional, Dict, Any
from config.column_schema import ColumnType


class QueryBuilder:
    """Builds SQL queries for analytics."""
    
    @staticmethod
    def correlation_data(col1: str, col2: str) -> str:
        """Get data for correlation analysis."""
        return f"""
            SELECT {col1}, {col2}
            FROM product_data
            WHERE {col1} IS NOT NULL 
              AND {col2} IS NOT NULL
        """
    
    @staticmethod
    def group_by_stats(
        group_col: str,
        value_col: str,
        agg_func: str = "AVG"
    ) -> str:
        """Group by statistics query."""
        return f"""
            SELECT 
                {group_col},
                {agg_func}({value_col}) as value,
                COUNT(*) as count
            FROM product_data
            WHERE {group_col} IS NOT NULL 
              AND {value_col} IS NOT NULL
            GROUP BY {group_col}
            ORDER BY value DESC
        """
    
    @staticmethod
    def distribution(column: str, bins: int = 10) -> str:
        """Get value distribution."""
        return f"""
            SELECT 
                {column},
                COUNT(*) as frequency
            FROM product_data
            WHERE {column} IS NOT NULL
            GROUP BY {column}
            ORDER BY frequency DESC
        """
    
    @staticmethod
    def summary_stats(column: str) -> str:
        """Get summary statistics for a column."""
        return f"""
            SELECT 
                COUNT({column}) as count,
                AVG({column}) as mean,
                MIN({column}) as min,
                MAX({column}) as max,
                SUM({column}) as sum
            FROM product_data
            WHERE {column} IS NOT NULL
        """
    
    @staticmethod
    def filter_by_condition(
        condition_col: str,
        condition_val: Any,
        select_cols: List[str]
    ) -> str:
        """Filter data by condition."""
        cols = ", ".join(select_cols)
        return f"""
            SELECT {cols}
            FROM product_data
            WHERE {condition_col} = ?
        """
    
    @staticmethod
    def cross_tabulation(col1: str, col2: str) -> str:
        """Cross-tabulation query."""
        return f"""
            SELECT 
                {col1},
                {col2},
                COUNT(*) as frequency
            FROM product_data
            WHERE {col1} IS NOT NULL 
              AND {col2} IS NOT NULL
            GROUP BY {col1}, {col2}
        """
    
    @staticmethod
    def time_series_aggregation(
        date_col: str,
        value_col: str,
        period: str = "day"
    ) -> str:
        """Aggregate by time period."""
        # SQLite date functions
        date_funcs = {
            "day": "DATE(Date)",
            "month": "strftime('%Y-%m', Date)",
            "year": "strftime('%Y', Date)"
        }
        
        date_func = date_funcs.get(period, "DATE(Date)")
        
        return f"""
            SELECT 
                {date_func} as period,
                AVG({value_col}) as avg_value,
                SUM({value_col}) as sum_value,
                COUNT(*) as count
            FROM product_data
            WHERE {date_col} IS NOT NULL 
              AND {value_col} IS NOT NULL
            GROUP BY period
            ORDER BY period
        """