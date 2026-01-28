"""Custom exceptions for the application."""


class DataInsightError(Exception):
    """Base exception for all application errors."""
    pass


class DataLoadError(DataInsightError):
    """Raised when data loading fails."""
    pass


class ValidationError(DataInsightError):
    """Raised when validation fails."""
    pass


class AnalysisError(DataInsightError):
    """Raised when analysis fails."""
    pass


class LLMError(DataInsightError):
    """Raised when LLM interaction fails."""
    pass


class DatabaseError(DataInsightError):
    """Raised when database operations fail."""
    pass