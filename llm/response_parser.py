"""Parse and validate LLM responses."""
import re
from typing import Dict, List, Any

from utils.logger import setup_logger

logger = setup_logger(__name__)


class ResponseParser:
    """Parse LLM responses into structured format."""
    
    def parse_insights(self, response: str) -> Dict[str, List[str]]:
        """
        Parse insights from LLM response.
        
        Expected format:
        - Insights section with bullet points
        - Recommendations section with bullet points
        """
        
        insights = []
        recommendations = []
        
        # Split into sections
        sections = self._split_sections(response)
        
        # Extract insights
        if 'insight' in sections:
            insights = self._extract_bullet_points(sections['insight'])
        
        # Extract recommendations
        if 'recommendation' in sections:
            recommendations = self._extract_bullet_points(sections['recommendation'])
            
        # Extract risks (new)
        risks = []
        if 'risks' in sections:
            risks = self._extract_bullet_points(sections['risks'])
        
        # If no clear sections, treat whole response as insights
        if not insights and not recommendations and not risks:
            insights = self._extract_bullet_points(response)
        
        return {
            'insights': insights,
            'recommendations': recommendations,
            'risks': risks,
        }
    
    def _split_sections(self, text: str) -> Dict[str, str]:
        """Split text into sections by headers."""
        sections = {}
        current_section = 'general'
        current_content = []
        
        for line in text.split('\n'):
            line = line.strip()
            if not line:
                continue
            
            # Check if it's a header
            lower = line.lower()
            if any(keyword in lower for keyword in ['insight', 'key insight', 'findings']):
                if current_content:
                    sections[current_section] = '\n'.join(current_content)
                current_section = 'insight'
                current_content = []
            elif any(keyword in lower for keyword in ['recommendation', 'suggest', 'action']):
                if current_content:
                    sections[current_section] = '\n'.join(current_content)
                current_section = 'recommendation'
                current_content = []
            elif any(keyword in lower for keyword in ['risk', 'concern', 'caveat', 'limit']):
                if current_content:
                    sections[current_section] = '\n'.join(current_content)
                current_section = 'risks'
                current_content = []
            else:
                current_content.append(line)
        
        if current_content:
            sections[current_section] = '\n'.join(current_content)
        
        return sections
    
    def _extract_bullet_points(self, text: str) -> List[str]:
        """Extract bullet points from text."""
        bullets = []
        
        # Pattern: lines starting with -, *, • (standard bullets) or 1., 1) (numbered)
        pattern = r'^\s*(?:[-\*•]|\d+[\.\)])\s*(.+)$'
        
        for line in text.split('\n'):
            match = re.match(pattern, line)
            if match:
                bullets.append(match.group(1).strip())
            elif line.strip() and not bullets:
                # If no bullets found, treat each line as a point
                bullets.append(line.strip())
        
        return bullets[:10]  # Limit to 10 points