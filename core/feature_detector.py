"""Dynamic feature type detection - works with any CSV."""
import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from enum import Enum
from datetime import datetime

from config.column_schema import (
    ColumnType,
    suggest_column_type,
    AnalysisContext
)
from utils.logger import setup_logger

logger = setup_logger(__name__)


class DetectedFeatureType(str, Enum):
    """Detected feature types (granular)."""
    NUMERICAL_CONTINUOUS = "numerical_continuous"
    NUMERICAL_DISCRETE = "numerical_discrete"
    CATEGORICAL_NOMINAL = "categorical_nominal"
    CATEGORICAL_ORDINAL = "categorical_ordinal"
    DATETIME = "datetime"
    IDENTIFIER = "identifier"
    BINARY = "binary"
    TEXT = "text"
    BOOLEAN = "boolean"


class FeatureDetector:
    """Detects and classifies feature types from any DataFrame."""
    
    # Detection thresholds
    ID_UNIQUE_THRESHOLD = 0.95  # 95% unique = likely ID
    CATEGORICAL_UNIQUE_THRESHOLD = 0.5  # <50% unique = categorical
    DISCRETE_UNIQUE_THRESHOLD = 0.05  # <5% unique = discrete
    
    def __init__(self, df: pd.DataFrame):
        """Initialize feature detector."""
        self.df = df
        self.feature_info: Dict[str, Dict] = {}
        self.detected_domain: Optional[str] = None
    
    def detect_all_features(self) -> Dict[str, Dict]:
        """Detect types for all columns dynamically."""
        logger.info(f"Detecting feature types for {len(self.df.columns)} columns...")
        
        # Detect business domain
        self.detected_domain = AnalysisContext.detect_domain(list(self.df.columns))
        if self.detected_domain:
            logger.info(f"Detected business domain: {self.detected_domain}")
        
        for column in self.df.columns:
            self.feature_info[column] = self._detect_column_type(column)
        
        logger.info(f"Detection complete. Summary: {self.get_feature_summary()}")
        return self.feature_info
    
    def _detect_column_type(self, column: str) -> Dict:
        """Detect type for a single column."""
        series = self.df[column]
        
        # Try name-based suggestion first
        suggested_type = suggest_column_type(column)
        
        # Detect from data
        base_type = self._infer_base_type(series, suggested_type)
        detailed_type = self._get_detailed_type(series, base_type)
        
        # Compute statistics
        stats = self._compute_stats(series, detailed_type)
        
        return {
            'column_name': column,
            'base_type': base_type.value,
            'detailed_type': detailed_type.value,
            'stats': stats,
            'suggested_from_name': suggested_type.value if suggested_type else None,
            'data_type': str(series.dtype),
        }
    
    def _infer_base_type(
        self,
        series: pd.Series,
        suggested: Optional[ColumnType]
    ) -> ColumnType:
        """Infer base type from data characteristics."""
        
        # Remove nulls for analysis
        series_clean = series.dropna()
        if len(series_clean) == 0:
            return ColumnType.TEXT
        
        unique_ratio = series.nunique() / len(series)
        
        # 1. Check if datetime
        if pd.api.types.is_datetime64_any_dtype(series):
            return ColumnType.TIME
        
        # Try parsing as datetime
        if series.dtype == 'object':
            try:
                pd.to_datetime(series_clean.head(100))
                return ColumnType.TIME
            except:
                pass
        
        # 2. Check if boolean
        if series.dtype == 'bool' or set(series_clean.unique()) <= {0, 1, True, False, 'True', 'False', 'yes', 'no'}:
            return ColumnType.BOOLEAN
        
        # 3. Check if numerical
        if pd.api.types.is_numeric_dtype(series):
            return ColumnType.NUMERICAL
        
        # 4. Check if identifier (high uniqueness)
        if unique_ratio > self.ID_UNIQUE_THRESHOLD:
            return ColumnType.ID
        
        # 5. Check if categorical
        if unique_ratio < self.CATEGORICAL_UNIQUE_THRESHOLD:
            return ColumnType.CATEGORICAL
        
        # 6. Default to text
        return ColumnType.TEXT
    
    def _get_detailed_type(
        self,
        series: pd.Series,
        base_type: ColumnType
    ) -> DetectedFeatureType:
        """Get detailed feature type."""
        
        if base_type == ColumnType.NUMERICAL:
            unique_ratio = series.nunique() / len(series)
            
            # Check if all integers
            if series.dtype in ['int64', 'int32']:
                if unique_ratio < self.DISCRETE_UNIQUE_THRESHOLD:
                    return DetectedFeatureType.NUMERICAL_DISCRETE
            
            # Check if small set of values
            if unique_ratio < self.DISCRETE_UNIQUE_THRESHOLD:
                return DetectedFeatureType.NUMERICAL_DISCRETE
            
            return DetectedFeatureType.NUMERICAL_CONTINUOUS
        
        elif base_type == ColumnType.CATEGORICAL:
            if series.nunique() == 2:
                return DetectedFeatureType.BINARY
            return DetectedFeatureType.CATEGORICAL_NOMINAL
        
        elif base_type == ColumnType.TIME:
            return DetectedFeatureType.DATETIME
        
        elif base_type == ColumnType.ID:
            return DetectedFeatureType.IDENTIFIER
        
        elif base_type == ColumnType.BOOLEAN:
            return DetectedFeatureType.BOOLEAN
        
        elif base_type == ColumnType.TEXT:
            return DetectedFeatureType.TEXT
        
        return DetectedFeatureType.TEXT
    
    def _compute_stats(
        self,
        series: pd.Series,
        detailed_type: DetectedFeatureType
    ) -> Dict:
        """Compute statistics based on type."""
        stats = {
            'count': int(len(series)),
            'missing': int(series.isna().sum()),
            'missing_pct': float((series.isna().sum() / len(series)) * 100),
            'unique': int(series.nunique()),
            'unique_pct': float((series.nunique() / len(series)) * 100),
        }
        
        series_clean = series.dropna()
        
        if detailed_type in [
            DetectedFeatureType.NUMERICAL_CONTINUOUS,
            DetectedFeatureType.NUMERICAL_DISCRETE
        ]:
            stats.update({
                'mean': float(series_clean.mean()),
                'median': float(series_clean.median()),
                'std': float(series_clean.std()),
                'min': float(series_clean.min()),
                'max': float(series_clean.max()),
                'q25': float(series_clean.quantile(0.25)),
                'q75': float(series_clean.quantile(0.75)),
                'skewness': float(series_clean.skew()),
            })
        
        elif detailed_type in [
            DetectedFeatureType.CATEGORICAL_NOMINAL,
            DetectedFeatureType.BINARY,
            DetectedFeatureType.BOOLEAN
        ]:
            value_counts = series_clean.value_counts()
            stats.update({
                'mode': str(value_counts.index[0]) if len(value_counts) > 0 else None,
                'mode_frequency': int(value_counts.iloc[0]) if len(value_counts) > 0 else 0,
                'top_5_values': {str(k): int(v) for k, v in value_counts.head(5).items()},
            })
        
        elif detailed_type == DetectedFeatureType.TEXT:
            stats.update({
                'avg_length': float(series_clean.astype(str).str.len().mean()),
                'max_length': int(series_clean.astype(str).str.len().max()),
            })
        
        return stats
    
    def get_numerical_columns(self) -> List[str]:
        """Get list of numerical columns."""
        return [
            col for col, info in self.feature_info.items()
            if info['base_type'] == ColumnType.NUMERICAL.value
        ]
    
    def get_categorical_columns(self) -> List[str]:
        """Get list of categorical columns."""
        return [
            col for col, info in self.feature_info.items()
            if info['base_type'] in [ColumnType.CATEGORICAL.value, ColumnType.BOOLEAN.value]
        ]
    
    def get_feature_summary(self) -> Dict:
        """Get summary of all features."""
        type_counts = {}
        for info in self.feature_info.values():
            base_type = info['base_type']
            type_counts[base_type] = type_counts.get(base_type, 0) + 1
        
        return {
            'total_features': len(self.feature_info),
            'detected_domain': self.detected_domain,
            'type_distribution': type_counts,
        }