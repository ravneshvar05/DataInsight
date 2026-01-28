"""Prompt templates for different analysis types."""
from typing import Dict, Any


class PromptTemplates:
    """Templates for generating LLM prompts."""
    
    @staticmethod
    def feature_analysis(
        feature_name: str,
        stats: Dict[str, Any],
        relationships: Dict[str, Any]
    ) -> str:
        """Template for analyzing a single feature."""
        return f"""Analyze the feature '{feature_name}' based on these COMPUTED results:

FEATURE STATISTICS:
{PromptTemplates._format_stats(stats)}

RELATIONSHIPS WITH OTHER FEATURES:
{PromptTemplates._format_relationships(relationships)}

Provide:
1. A brief summary of what this feature represents
2. Key insights from the statistics
3. Important relationships discovered
4. Business implications

Keep your response concise and actionable."""
    
    @staticmethod
    def correlation_explanation(
        feature1: str,
        feature2: str,
        correlation: float,
        p_value: float,
        strength: str
    ) -> str:
        """Template for explaining correlations."""
        return f"""Explain this COMPUTED correlation:

FEATURES: {feature1} and {feature2}
CORRELATION: {correlation:.3f}
P-VALUE: {p_value:.4f}
STRENGTH: {strength}

Provide:
1. What this correlation means in simple terms
2. Whether it's statistically significant (p < 0.05)
3. Practical business implications
4. What this does NOT tell us (no causation claims)

Keep explanation brief and business-focused."""
    
    @staticmethod
    def comparison_analysis(
        feature: str,
        group_stats: Dict[str, Dict[str, float]]
    ) -> str:
        """Template for group comparisons."""
        return f"""Analyze these COMPUTED group comparisons for {feature}:

{PromptTemplates._format_group_stats(group_stats)}

Provide:
1. Which groups perform best/worst
2. How significant are the differences
3. Business recommendations based on these differences

Be concise and actionable."""
    
    @staticmethod
    def insights_generation(
        feature_name: str,
        analysis_results: Dict[str, Any]
    ) -> str:
        """Template for generating insights."""
        return f"""Generate actionable insights for '{feature_name}' from these COMPUTED results:

{PromptTemplates._format_analysis_results(analysis_results)}

Provide:
1. 3-5 key insights (bullet points)
2. 2-3 specific recommendations
3. Potential risks or concerns

Focus on what's actionable and valuable for business decisions."""
    
    @staticmethod
    def new_feature_analysis(
        feature_data: Dict[str, Any],
        comparisons: Dict[str, Any]
    ) -> str:
        """Template for analyzing new user-provided features."""
        return f"""Analyze this new feature data against the existing dataset:

PROVIDED VALUES:
{PromptTemplates._format_dict(feature_data)}

COMPARISONS TO DATASET:
{PromptTemplates._format_comparisons(comparisons)}

Provide:
1. How this new data point compares to the dataset
2. Whether it's typical, unusual, or an outlier
3. What implications this might have
4. Any recommendations

Be specific and data-driven."""
    
    @staticmethod
    def _format_stats(stats: Dict[str, Any]) -> str:
        """Format statistics dictionary."""
        lines = []
        for key, value in stats.items():
            if isinstance(value, float):
                lines.append(f"  {key}: {value:.2f}")
            else:
                lines.append(f"  {key}: {value}")
        return "\n".join(lines)
    
    @staticmethod
    def _format_relationships(relationships: Dict[str, Any]) -> str:
        """Format relationships dictionary."""
        lines = []
        for feature, rel in relationships.items():
            if rel['type'] == 'numeric_numeric':
                lines.append(f"\n  {feature}:")
                lines.append(f"    Correlation: {rel['correlation']:.3f}")
                lines.append(f"    Strength: {rel['strength']}")
                lines.append(f"    Significant: {rel['is_significant']}")
        return "\n".join(lines) if lines else "  No significant relationships found"
    
    @staticmethod
    def _format_group_stats(group_stats: Dict[str, Dict[str, float]]) -> str:
        """Format group statistics."""
        lines = []
        for group, stats in group_stats.items():
            lines.append(f"\n  {group}:")
            lines.append(f"    Mean: {stats['mean']:.2f}")
            lines.append(f"    Count: {stats['count']}")
        return "\n".join(lines)
    
    @staticmethod
    def _format_analysis_results(results: Dict[str, Any]) -> str:
        """Format full analysis results."""
        lines = []
        
        if 'target_stats' in results:
            lines.append("TARGET STATISTICS:")
            lines.append(PromptTemplates._format_stats(results['target_stats']))
        
        if 'top_correlations' in results and results['top_correlations']:
            lines.append("\nTOP CORRELATIONS:")
            for corr in results['top_correlations'][:5]:
                lines.append(f"  {corr['feature']}: {corr['correlation']:.3f} ({corr['strength']})")
        
        if 'significant_findings' in results and results['significant_findings']:
            lines.append(f"\nSIGNIFICANT FINDINGS: {len(results['significant_findings'])} found")
        
        return "\n".join(lines)
    
    @staticmethod
    def _format_comparisons(comparisons: Dict[str, Any]) -> str:
        """Format comparison data."""
        lines = []
        for feature, comp in comparisons.items():
            lines.append(f"\n  {feature}:")
            lines.append(f"    Provided: {comp['provided_value']:.2f}")
            lines.append(f"    Dataset Mean: {comp['dataset_mean']:.2f}")
            lines.append(f"    Percentile: {comp['percentile']:.1f}th")
            lines.append(f"    Z-score: {comp['z_score']:.2f}")
            lines.append(f"    Interpretation: {comp['interpretation']}")
        return "\n".join(lines)
    
    @staticmethod
    def _format_dict(data: Dict[str, Any]) -> str:
        """Format simple dictionary."""
        return "\n".join(f"  {k}: {v}" for k, v in data.items())