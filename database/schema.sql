-- Dynamic table that adapts to any CSV structure
CREATE TABLE IF NOT EXISTS uploaded_data (
    _row_id INTEGER PRIMARY KEY AUTOINCREMENT,
    _upload_id TEXT NOT NULL,
    _data_json TEXT NOT NULL,  -- Store all columns as JSON
    _created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Index for fast retrieval
CREATE INDEX IF NOT EXISTS idx_upload_id ON uploaded_data(_upload_id);

-- Metadata about uploaded files
CREATE TABLE IF NOT EXISTS upload_metadata (
    upload_id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    row_count INTEGER,
    column_count INTEGER,
    columns_json TEXT NOT NULL,  -- Store column names and types
    detected_domain TEXT,
    upload_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    file_hash TEXT UNIQUE
);

-- Column statistics cache (for performance)
CREATE TABLE IF NOT EXISTS column_stats_cache (
    upload_id TEXT,
    column_name TEXT,
    stats_json TEXT NOT NULL,
    computed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (upload_id, column_name)
);