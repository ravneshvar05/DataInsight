"""Universal analyzer - analyzes any feature against ALL columns."""
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional
from scipy import stats

from core.feature_detector import FeatureDetector, DetectedFeatureType
from config.column_schema import ColumnType
from database.db_manager import DatabaseManager
from utils.logger import setup_logger
from utils.exceptions import AnalysisError

logger = setup_logger(__name__)


class UniversalAnalyzer:
    """Analyzes relationships between any feature and all other columns."""
    
    def __init__(
        self,
        df: pd.DataFrame,
        feature_info: Dict[str, Dict],
        db_manager: Optional[DatabaseManager] = None
    ):
        """Initialize universal analyzer."""
        self.df = df
        self.feature_info = feature_info
        self.db = db_manager
    
    def analyze_feature_vs_all(
        self,
        target_feature: str,
        include_target: bool = False
    ) -> Dict[str, Any]:
        """
        Analyze target feature against ALL other columns.
        
        Args:
            target_feature: The feature to analyze
            include_target: Whether to include self-analysis
        
        Returns:
            Comprehensive analysis results
        """
        if target_feature not in self.df.columns:
            raise AnalysisError(f"Feature '{target_feature}' not found in dataset")
        
        logger.info(f"Analyzing '{target_feature}' vs all columns...")
        
        target_info = self.feature_info[target_feature]
        target_type = target_info['base_type']
        
        results = {
            'target_feature': target_feature,
            'target_type': target_type,
            'target_stats': target_info['stats'],
            'relationships': {},
            'top_correlations': [],
            'significant_findings': [],
        }
        
        # Analyze against each column
        for column in self.df.columns:
            if column == target_feature and not include_target:
                continue
            
            relationship = self._analyze_pair(target_feature, column)
            if relationship:
                results['relationships'][column] = relationship
        
        # Identify top correlations (for numerical targets)
        if target_type == ColumnType.NUMERICAL.value:
            results['top_correlations'] = self._get_top_correlations(
                target_feature,
                results['relationships']
            )
        
        # Extract significant findings
        results['significant_findings'] = self._extract_significant_findings(
            results['relationships']
        )
        
        logger.info(f"Analysis complete. Found {len(results['relationships'])} relationships")
        return results
    
    def _analyze_pair(
        self,
        feature1: str,
        feature2: str
    ) -> Optional[Dict[str, Any]]:
        """Analyze relationship between two features."""
        
        type1 = self.feature_info[feature1]['base_type']
        type2 = self.feature_info[feature2]['base_type']
        
        # Skip if too many missing values
        valid_mask = self.df[[feature1, feature2]].notna().all(axis=1)
        if valid_mask.sum() < 10:  # Need at least 10 valid pairs
            return None
        
        df_valid = self.df[valid_mask]
        
        # Route to appropriate analyzer
        if type1 == ColumnType.NUMERICAL.value and type2 == ColumnType.NUMERICAL.value:
            return self._analyze_numeric_numeric(feature1, feature2, df_valid)
        
        elif type1 == ColumnType.NUMERICAL.value and type2 == ColumnType.CATEGORICAL.value:
            return self._analyze_numeric_categorical(feature1, feature2, df_valid)
        
        elif type1 == ColumnType.CATEGORICAL.value and type2 == ColumnType.NUMERICAL.value:
            return self._analyze_numeric_categorical(feature2, feature1, df_valid)
        
        elif type1 == ColumnType.CATEGORICAL.value and type2 == ColumnType.CATEGORICAL.value:
            return self._analyze_categorical_categorical(feature1, feature2, df_valid)
        
        return None
    
    def _analyze_numeric_numeric(
        self,
        feature1: str,
        feature2: str,
        df: pd.DataFrame
    ) -> Dict[str, Any]:
        """Analyze two numerical features."""
        
        x = df[feature1].values
        y = df[feature2].values
        
        # Pearson correlation
        corr, p_value = stats.pearsonr(x, y)
        
        # Spearman correlation (for non-linear relationships)
        spearman_corr, spearman_p = stats.spearmanr(x, y)
        
        # Interpret strength
        strength = self._interpret_correlation_strength(abs(corr))
        
        return {
            'type': 'numeric_numeric',
            'correlation': float(corr),
            'p_value': float(p_value),
            'spearman_correlation': float(spearman_corr),
            'spearman_p_value': float(spearman_p),
            'strength': strength,
            'is_significant': p_value < 0.05,
            'sample_size': len(x),
            'visualization': 'scatter',
        }
    
    def _analyze_numeric_categorical(
        self,
        numeric_feature: str,
        categorical_feature: str,
        df: pd.DataFrame
    ) -> Dict[str, Any]:
        """Analyze numerical vs categorical feature."""
        
        groups = df.groupby(categorical_feature)[numeric_feature]
        
        # Group statistics
        group_stats = groups.agg(['mean', 'median', 'std', 'count']).to_dict('index')
        
        # ANOVA test (if more than 2 groups)
        group_values = [group.values for name, group in groups]
        
        if len(group_values) > 2:
            f_stat, p_value = stats.f_oneway(*group_values)
        elif len(group_values) == 2:
            # T-test for 2 groups
            f_stat, p_value = stats.ttest_ind(*group_values)
        else:
            f_stat, p_value = None, None
        
        return {
            'type': 'numeric_categorical',
            'group_stats': {str(k): v for k, v in group_stats.items()},
            'f_statistic': float(f_stat) if f_stat else None,
            'p_value': float(p_value) if p_value else None,
            'is_significant': p_value < 0.05 if p_value else False,
            'num_groups': len(group_stats),
            'visualization': 'box' if len(group_stats) <= 10 else 'bar',
        }
    
    def _analyze_categorical_categorical(
        self,
        feature1: str,
        feature2: str,
        df: pd.DataFrame
    ) -> Dict[str, Any]:
        """Analyze two categorical features."""
        
        # Contingency table
        contingency = pd.crosstab(df[feature1], df[feature2])
        
        # Chi-square test
        chi2, p_value, dof, expected = stats.chi2_contingency(contingency)
        
        # Cramér's V (effect size)
        n = contingency.sum().sum()
        min_dim = min(contingency.shape) - 1
        cramers_v = np.sqrt(chi2 / (n * min_dim)) if min_dim > 0 else 0
        
        return {
            'type': 'categorical_categorical',
            'chi2': float(chi2),
            'p_value': float(p_value),
            'cramers_v': float(cramers_v),
            'is_significant': p_value < 0.05,
            'contingency_table': contingency.to_dict(),
            'visualization': 'heatmap',
        }
    
    def _interpret_correlation_strength(self, corr: float) -> str:
        """Interpret correlation strength."""
        abs_corr = abs(corr)
        if abs_corr >= 0.7:
            return "strong"
        elif abs_corr >= 0.4:
            return "moderate"
        elif abs_corr >= 0.2:
            return "weak"
        else:
            return "very_weak"
    
    def _get_top_correlations(
        self,
        target: str,
        relationships: Dict[str, Dict]
    ) -> List[Dict[str, Any]]:
        """Get top correlations for numerical target."""
        
        correlations = []
        for feature, rel in relationships.items():
            if rel['type'] == 'numeric_numeric' and rel['is_significant']:
                correlations.append({
                    'feature': feature,
                    'correlation': rel['correlation'],
                    'strength': rel['strength'],
                    'p_value': rel['p_value'],
                })
        
        # Sort by absolute correlation
        correlations.sort(key=lambda x: abs(x['correlation']), reverse=True)
        
        return correlations[:10]  # Top 10
    
    def _extract_significant_findings(
        self,
        relationships: Dict[str, Dict]
    ) -> List[Dict[str, Any]]:
        """Extract statistically significant findings."""
        
        findings = []
        
        for feature, rel in relationships.items():
            if not rel.get('is_significant', False):
                continue
            
            if rel['type'] == 'numeric_numeric':
                if abs(rel['correlation']) >= 0.4:  # Moderate or strong
                    findings.append({
                        'type': 'correlation',
                        'feature': feature,
                        'correlation': rel['correlation'],
                        'strength': rel['strength'],
                    })
            
            elif rel['type'] == 'numeric_categorical':
                # Check for large differences between groups
                stats_dict = rel['group_stats']
                if len(stats_dict) >= 2:
                    means = [v['mean'] for v in stats_dict.values()]
                    if max(means) / min(means) > 1.5:  # 50% difference
                        findings.append({
                            'type': 'group_difference',
                            'feature': feature,
                            'max_mean': max(means),
                            'min_mean': min(means),
                            'ratio': max(means) / min(means),
                        })
        
        return findings
    
    def analyze_new_feature(
        self,
        new_feature_data: Dict[str, float],
        feature_name: str = "NewFeature"
    ) -> Dict[str, Any]:
        """
        Analyze a new feature provided by user.
        
        Args:
            new_feature_data: Dict mapping column names to values
            feature_name: Name for the new feature
        
        Returns:
            Analysis of how new feature compares to dataset
        """
        logger.info(f"Analyzing new feature: {new_feature_data}")
        
        results = {
            'feature_name': feature_name,
            'provided_values': new_feature_data,
            'comparisons': {},
            'predictions': {},
        }
        
        # Compare each provided value against its column distribution
        for column, value in new_feature_data.items():
            if column not in self.df.columns:
                continue
            
            col_data = self.df[column].dropna()
            
            # Percentile rank
            percentile = stats.percentileofscore(col_data, value)
            
            # Z-score
            z_score = (value - col_data.mean()) / col_data.std()
            
            results['comparisons'][column] = {
                'provided_value': value,
                'dataset_mean': float(col_data.mean()),
                'dataset_median': float(col_data.median()),
                'dataset_std': float(col_data.std()),
                'percentile': float(percentile),
                'z_score': float(z_score),
                'interpretation': self._interpret_z_score(z_score),
            }
        
        return results
    
    def _interpret_z_score(self, z_score: float) -> str:
        """Interpret z-score."""
        abs_z = abs(z_score)
        if abs_z > 3:
            return "extreme_outlier"
        elif abs_z > 2:
            return "outlier"
        elif abs_z > 1:
            return "above_average" if z_score > 0 else "below_average"
        else:
            return "typical"