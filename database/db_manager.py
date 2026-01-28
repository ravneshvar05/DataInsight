"""Dynamic SQLite database manager - adapts to any CSV structure."""
import sqlite3
import hashlib
import json
import uuid
from pathlib import Path
from typing import Optional, List, Dict, Any
from contextlib import contextmanager
import pandas as pd

from config.settings import settings
from utils.logger import setup_logger
from utils.exceptions import DatabaseError

logger = setup_logger(__name__)


class DatabaseManager:
    """Manages SQLite database with dynamic schema support."""
    
    def __init__(self, db_path: Optional[Path] = None):
        """Initialize database manager."""
        self.db_path = db_path or settings.database_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.current_upload_id: Optional[str] = None
        self._init_database()
    
    def _init_database(self):
        """Initialize database schema."""
        try:
            schema_path = Path(__file__).parent / "schema.sql"
            with open(schema_path) as f:
                schema_sql = f.read()
            
            with self.get_connection() as conn:
                conn.executescript(schema_sql)
            
            logger.info(f"Database initialized at {self.db_path}")
        except Exception as e:
            raise DatabaseError(f"Failed to initialize database: {e}")
    
    @contextmanager
    def get_connection(self):
        """Context manager for database connections."""
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception as e:
            conn.rollback()
            logger.error(f"Database error: {e}")
            raise DatabaseError(f"Database operation failed: {e}")
        finally:
            conn.close()
    
    def load_dataframe(
        self,
        df: pd.DataFrame,
        filename: str,
        detected_domain: Optional[str] = None
    ) -> str:
        """
        Load pandas DataFrame into SQLite with dynamic schema.
        Returns upload_id for this dataset.
        """
        try:
            # Generate unique upload ID
            upload_id = str(uuid.uuid4())
            
            # Generate file hash
            file_hash = hashlib.md5(
                df.to_json().encode()
            ).hexdigest()
            
            with self.get_connection() as conn:
                # Check if already loaded
                cursor = conn.execute(
                    "SELECT upload_id FROM upload_metadata WHERE file_hash = ?",
                    (file_hash,)
                )
                existing = cursor.fetchone()
                if existing:
                    logger.warning("Data already loaded (duplicate)")
                    return existing['upload_id']
                
                # Store each row as JSON
                for idx, row in df.iterrows():
                    row_json = row.to_json()
                    conn.execute(
                        """INSERT INTO uploaded_data (_upload_id, _data_json)
                           VALUES (?, ?)""",
                        (upload_id, row_json)
                    )
                
                # Store metadata
                columns_info = {
                    col: str(df[col].dtype) for col in df.columns
                }
                
                conn.execute(
                    """INSERT INTO upload_metadata 
                       (upload_id, filename, row_count, column_count, columns_json, detected_domain, file_hash)
                       VALUES (?, ?, ?, ?, ?, ?, ?)""",
                    (
                        upload_id,
                        filename,
                        len(df),
                        len(df.columns),
                        json.dumps(columns_info),
                        detected_domain,
                        file_hash
                    )
                )
                
                self.current_upload_id = upload_id
                logger.info(f"Loaded {len(df)} rows with upload_id: {upload_id}")
                return upload_id
        
        except Exception as e:
            raise DatabaseError(f"Failed to load data: {e}")
    
    def get_dataframe(self, upload_id: Optional[str] = None) -> pd.DataFrame:
        """Retrieve uploaded data as DataFrame."""
        upload_id = upload_id or self.current_upload_id
        if not upload_id:
            raise DatabaseError("No upload_id specified")
        
        try:
            with self.get_connection() as conn:
                cursor = conn.execute(
                    "SELECT _data_json FROM uploaded_data WHERE _upload_id = ?",
                    (upload_id,)
                )
                
                rows = []
                for row in cursor.fetchall():
                    rows.append(json.loads(row['_data_json']))
                
                if not rows:
                    raise DatabaseError(f"No data found for upload_id: {upload_id}")
                
                return pd.DataFrame(rows)
        
        except Exception as e:
            raise DatabaseError(f"Failed to retrieve data: {e}")
    
    def get_metadata(self, upload_id: Optional[str] = None) -> Dict[str, Any]:
        """Get metadata for an upload."""
        upload_id = upload_id or self.current_upload_id
        if not upload_id:
            raise DatabaseError("No upload_id specified")
        
        try:
            with self.get_connection() as conn:
                cursor = conn.execute(
                    "SELECT * FROM upload_metadata WHERE upload_id = ?",
                    (upload_id,)
                )
                row = cursor.fetchone()
                
                if not row:
                    raise DatabaseError(f"No metadata found for upload_id: {upload_id}")
                
                return {
                    'upload_id': row['upload_id'],
                    'filename': row['filename'],
                    'row_count': row['row_count'],
                    'column_count': row['column_count'],
                    'columns': json.loads(row['columns_json']),
                    'detected_domain': row['detected_domain'],
                    'upload_time': row['upload_time'],
                }
        
        except Exception as e:
            raise DatabaseError(f"Failed to retrieve metadata: {e}")
    
    def list_uploads(self) -> List[Dict[str, Any]]:
        """List all uploads."""
        try:
            with self.get_connection() as conn:
                cursor = conn.execute(
                    """SELECT upload_id, filename, row_count, upload_time 
                       FROM upload_metadata 
                       ORDER BY upload_time DESC"""
                )
                
                return [
                    {
                        'upload_id': row['upload_id'],
                        'filename': row['filename'],
                        'row_count': row['row_count'],
                        'upload_time': row['upload_time'],
                    }
                    for row in cursor.fetchall()
                ]
        except Exception as e:
            raise DatabaseError(f"Failed to list uploads: {e}")
    
    def cache_column_stats(
        self,
        upload_id: str,
        column_name: str,
        stats: Dict[str, Any]
    ):
        """Cache computed statistics for a column."""
        try:
            with self.get_connection() as conn:
                conn.execute(
                    """INSERT OR REPLACE INTO column_stats_cache 
                       (upload_id, column_name, stats_json)
                       VALUES (?, ?, ?)""",
                    (upload_id, column_name, json.dumps(stats))
                )
        except Exception as e:
            logger.warning(f"Failed to cache stats: {e}")
    
    def get_cached_stats(
        self,
        upload_id: str,
        column_name: str
    ) -> Optional[Dict[str, Any]]:
        """Retrieve cached statistics."""
        try:
            with self.get_connection() as conn:
                cursor = conn.execute(
                    """SELECT stats_json FROM column_stats_cache 
                       WHERE upload_id = ? AND column_name = ?""",
                    (upload_id, column_name)
                )
                row = cursor.fetchone()
                
                if row:
                    return json.loads(row['stats_json'])
                return None
        except Exception as e:
            logger.warning(f"Failed to retrieve cached stats: {e}")
            return None