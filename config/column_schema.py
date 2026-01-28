"""Dynamic column schema - guidance only, not enforced."""
from enum import Enum
from typing import Dict, List, Optional, Set
from pydantic import BaseModel


class ColumnType(str, Enum):
    """Column type classifications."""
    TIME = "time"
    ID = "id"
    CATEGORICAL = "categorical"
    NUMERICAL = "numerical"
    TEXT = "text"  # NEW: for free-text columns
    BOOLEAN = "boolean"  # NEW: for true/false columns


class ColumnHint(BaseModel):
    """Optional hints about what columns represent (not enforced)."""
    
    name: str
    suggested_type: ColumnType
    description: str = ""
    common_names: List[str] = []  # Alternative names this could be


# GUIDANCE ONLY - Not enforced, used for better analysis
COMMON_COLUMN_PATTERNS: Dict[str, ColumnHint] = {
    # Time patterns
    'date': ColumnHint(
        name='date',
        suggested_type=ColumnType.TIME,
        description='Date/datetime column',
        common_names=['date', 'datetime', 'timestamp', 'time', 'created_at', 'updated_at']
    ),
    
    # ID patterns
    'id': ColumnHint(
        name='id',
        suggested_type=ColumnType.ID,
        description='Identifier column',
        common_names=['id', 'product_id', 'customer_id', 'order_id', 'user_id', 'sku']
    ),
    
    # Categorical patterns
    'category': ColumnHint(
        name='category',
        suggested_type=ColumnType.CATEGORICAL,
        description='Category/classification',
        common_names=['category', 'type', 'class', 'group', 'segment', 'brand', 'region']
    ),
    
    # Numerical patterns
    'price': ColumnHint(
        name='price',
        suggested_type=ColumnType.NUMERICAL,
        description='Price/cost field',
        common_names=['price', 'cost', 'amount', 'value', 'revenue', 'sales']
    ),
    'quantity': ColumnHint(
        name='quantity',
        suggested_type=ColumnType.NUMERICAL,
        description='Quantity/count field',
        common_names=['quantity', 'qty', 'count', 'units', 'inventory', 'stock']
    ),
}


class AnalysisContext:
    """Business context patterns for better insights."""
    
    BUSINESS_DOMAINS = {
        'ecommerce': {
            'indicators': ['product', 'price', 'sales', 'inventory', 'order'],
            'typical_analyses': ['price_elasticity', 'inventory_optimization', 'sales_trends']
        },
        'marketing': {
            'indicators': ['clicks', 'impressions', 'cpc', 'ctr', 'conversions'],
            'typical_analyses': ['campaign_performance', 'roi_analysis', 'channel_comparison']
        },
        'finance': {
            'indicators': ['revenue', 'cost', 'profit', 'margin', 'budget'],
            'typical_analyses': ['profitability', 'cost_analysis', 'variance']
        },
        'operations': {
            'indicators': ['quantity', 'time', 'efficiency', 'utilization'],
            'typical_analyses': ['process_optimization', 'bottleneck_detection']
        }
    }
    
    @classmethod
    def detect_domain(cls, columns: List[str]) -> Optional[str]:
        """Detect likely business domain from column names."""
        columns_lower = [c.lower() for c in columns]
        
        domain_scores = {}
        for domain, config in cls.BUSINESS_DOMAINS.items():
            score = sum(
                1 for indicator in config['indicators']
                if any(indicator in col for col in columns_lower)
            )
            domain_scores[domain] = score
        
        if domain_scores:
            best_domain = max(domain_scores, key=domain_scores.get)
            if domain_scores[best_domain] > 0:
                return best_domain
        
        return None


def suggest_column_type(column_name: str) -> Optional[ColumnType]:
    """Suggest type based on column name patterns."""
    col_lower = column_name.lower()
    
    for pattern, hint in COMMON_COLUMN_PATTERNS.items():
        if any(name in col_lower for name in hint.common_names):
            return hint.suggested_type
    
    return None