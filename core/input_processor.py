"""Process user inputs - queries and new features."""
import re
from typing import Dict, List, Optional, Tuple, Any
from enum import Enum

from config.column_schema import ColumnType
from utils.logger import setup_logger
from utils.exceptions import ValidationError

logger = setup_logger(__name__)


class QueryIntent(str, Enum):
    """User query intent types."""
    FEATURE_ANALYSIS = "feature_analysis"  # "Analyze Price"
    RELATIONSHIP = "relationship"  # "Price vs Sales"
    COMPARISON = "comparison"  # "Nike vs Puma"
    PERFORMANCE = "performance"  # "Ad efficiency"
    RISK = "risk"  # "Overstocked products"
    INSIGHTS = "insights"  # "Give insights"
    NEW_FEATURE = "new_feature"  # User provides new feature values


class InputProcessor:
    """Process and classify user inputs."""
    
    # Query patterns
    PATTERNS = {
        QueryIntent.FEATURE_ANALYSIS: [
            r'analyze\s+(\w+)',
            r'(\w+)\s+analysis',
            r'(\w+)\s+correlation',
            r'tell me about\s+(\w+)',
            r'explain\s+(\w+)',
        ],
        QueryIntent.RELATIONSHIP: [
            r'(\w+)\s+vs\s+(\w+)',
            r'(\w+)\s+versus\s+(\w+)',
            r'(\w+)\s+and\s+(\w+)',
            r'how does\s+(\w+)\s+affect\s+(\w+)',
            r'relationship between\s+(\w+)\s+and\s+(\w+)',
            r'(\w+)\s+impact on\s+(\w+)',
        ],
        QueryIntent.COMPARISON: [
            r'(\w+)\s+vs\s+(\w+)',  # Can overlap with relationship
            r'compare\s+(\w+)',
            r'(\w+)\s+wise\s+(\w+)',
            r'(\w+)\s+by\s+(\w+)',
            r'(\w+)\s+across\s+(\w+)',
        ],
        QueryIntent.PERFORMANCE: [
            r'efficiency',
            r'performance',
            r'roi',
            r'conversion',
            r'high\s+(\w+)\s+but\s+low\s+(\w+)',
            r'low\s+(\w+)\s+high\s+(\w+)',
        ],
        QueryIntent.RISK: [
            r'overstock',
            r'understock',
            r'risk',
            r'problem',
            r'low\s+conversion',
            r'high\s+cost',
        ],
        QueryIntent.INSIGHTS: [
            r'insights?',
            r'recommendations?',
            r'suggestions?',
            r'key findings?',
            r'summary',
            r'overview',
        ],
    }
    
    def __init__(self, available_columns: List[str]):
        """Initialize input processor."""
        self.available_columns = [col.lower() for col in available_columns]
        self.column_map = {col.lower(): col for col in available_columns}
        
        # Add spaced versions for CamelCase (e.g. "AdCost" -> "ad cost")
        for col in available_columns:
            # Insert space before caps
            spaced = re.sub(r'(?<!^)(?=[A-Z])', ' ', col).lower()
            if spaced != col.lower():
                self.column_map[spaced] = col
    
    def parse_input(self, user_input: str) -> Dict[str, Any]:
        """
        Parse user input and extract intent + entities.
        
        Returns:
            {
                'intent': QueryIntent,
                'features': List[str],  # Column names
                'raw_input': str,
                'is_new_feature': bool,
                'new_feature_data': Optional[Dict]
            }
        """
        user_input = user_input.strip()
        logger.info(f"Processing input: {user_input}")
        
        # Check if new feature input
        if self._is_new_feature_input(user_input):
            return self._parse_new_feature(user_input)
        
        # Detect intent
        intent = self._detect_intent(user_input)
        
        # Extract feature names
        features = self._extract_features(user_input)
        
        result = {
            'intent': intent,
            'features': features,
            'raw_input': user_input,
            'is_new_feature': False,
            'new_feature_data': None,
        }
        
        logger.info(f"Parsed intent: {intent}, features: {features}")
        return result
    
    def _detect_intent(self, user_input: str) -> QueryIntent:
        """Detect user intent from input."""
        user_input_lower = user_input.lower()
        
        # Check patterns in priority order
        for intent, patterns in self.PATTERNS.items():
            for pattern in patterns:
                if re.search(pattern, user_input_lower):
                    return intent
        
        # Default: if mentions a column, analyze it
        if any(col in user_input_lower for col in self.available_columns):
            return QueryIntent.FEATURE_ANALYSIS
        
        # Otherwise, general insights
        return QueryIntent.INSIGHTS
    
    def _extract_features(self, user_input: str) -> List[str]:
        """Extract feature names from input."""
        user_input_lower = user_input.lower()
        features = []
        
        # Direct column name matches
        for col_lower, col_original in self.column_map.items():
            if col_lower in user_input_lower:
                features.append(col_original)
        
        # Remove duplicates while preserving order
        seen = set()
        unique_features = []
        for f in features:
            if f not in seen:
                seen.add(f)
                unique_features.append(f)
        
        return unique_features
    
    def _is_new_feature_input(self, user_input: str) -> bool:
        """Check if input contains new feature data."""
        # Look for patterns like "Price=100" or "Price: 100"
        return bool(re.search(r'\w+\s*[:=]\s*[\d.]+', user_input))
    
    def _parse_new_feature(self, user_input: str) -> Dict[str, Any]:
        """Parse new feature input."""
        # Extract feature=value pairs
        pattern = r'(\w+)\s*[:=]\s*([\d.]+)'
        matches = re.findall(pattern, user_input)
        
        new_feature_data = {}
        for feature, value in matches:
            # Try to match to existing column
            feature_lower = feature.lower()
            if feature_lower in self.column_map:
                column_name = self.column_map[feature_lower]
            else:
                column_name = feature
            
            try:
                new_feature_data[column_name] = float(value)
            except ValueError:
                new_feature_data[column_name] = value
        
        return {
            'intent': QueryIntent.NEW_FEATURE,
            'features': list(new_feature_data.keys()),
            'raw_input': user_input,
            'is_new_feature': True,
            'new_feature_data': new_feature_data,
        }
    
    def validate_features(self, features: List[str]) -> Tuple[List[str], List[str]]:
        """
        Validate that features exist in dataset.
        
        Returns:
            Tuple of (valid_features, invalid_features)
        """
        valid = []
        invalid = []
        
        for feature in features:
            if feature in self.column_map.values():
                valid.append(feature)
            else:
                invalid.append(feature)
        
        return valid, invalid