"""Data loading and validation."""
import pandas as pd
import pandera as pa
from pathlib import Path
from typing import Tuple, Dict, Any
import hashlib

from config.column_schema import ColumnType
from config.settings import settings
from database.db_manager import DatabaseManager
from utils.logger import setup_logger
from utils.exceptions import DataLoadError, ValidationError

logger = setup_logger(__name__)


class DataLoader:
    """Handles CSV loading and initial validation."""
    
    def __init__(self, db_manager: DatabaseManager):
        """Initialize data loader."""
        self.db = db_manager
    
    def load_csv(self, file_path: Path) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Load CSV file and perform validation.
        
        Returns:
            Tuple of (DataFrame, metadata)
        """
        try:
            logger.info(f"Loading CSV from {file_path}")
            
            # Read CSV
            df = pd.read_csv(file_path)
            
            # Basic validation
            if df.empty:
                raise DataLoadError("CSV file is empty")
            
            if len(df) > settings.max_rows:
                raise DataLoadError(
                    f"File has {len(df)} rows, max allowed is {settings.max_rows}"
                )
            
            # Validate columns
            missing_cols = self._check_required_columns(df)
            if missing_cols:
                logger.warning(f"Missing columns: {missing_cols}")
            
            # Clean data
            df = self._clean_dataframe(df)
            
            # Load to database
            self.db.load_dataframe(df, file_path.name)
            
            # Generate metadata
            metadata = self._generate_metadata(df, file_path)
            
            logger.info(f"Successfully loaded {len(df)} rows")
            return df, metadata
        
        except pd.errors.EmptyDataError:
            raise DataLoadError("CSV file is empty or invalid")
        except pd.errors.ParserError as e:
            raise DataLoadError(f"Failed to parse CSV: {e}")
        except Exception as e:
            raise DataLoadError(f"Failed to load CSV: {e}")
    
    def _check_required_columns(self, df: pd.DataFrame) -> list:
        """Check for required columns. (No longer enforced)"""
        return []
    
    def _clean_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean and prepare DataFrame."""
        # Remove duplicates
        original_len = len(df)
        df = df.drop_duplicates()
        if len(df) < original_len:
            logger.info(f"Removed {original_len - len(df)} duplicate rows")
        
        # Handle missing values for numerical columns
        numerical_cols = df.select_dtypes(include=['number']).columns
        
        for col in numerical_cols:
            if df[col].isna().any():
                # Fill with 0 for now (can be configurable)
                df[col].fillna(0, inplace=True)
                logger.info(f"Filled NaN values in {col} with 0")
        
        # Convert date column
        if 'Date' in df.columns:
            try:
                df['Date'] = pd.to_datetime(df['Date'])
            except Exception as e:
                logger.warning(f"Could not convert Date column: {e}")
        
        return df
    
    def _generate_metadata(
        self,
        df: pd.DataFrame,
        file_path: Path
    ) -> Dict[str, Any]:
        """Generate metadata about loaded data."""
        return {
            'filename': file_path.name,
            'row_count': len(df),
            'column_count': len(df.columns),
            'columns': list(df.columns),
            'memory_usage_mb': df.memory_usage(deep=True).sum() / 1024**2,
            'dtypes': df.dtypes.astype(str).to_dict(),
            'missing_values': df.isna().sum().to_dict(),
        }