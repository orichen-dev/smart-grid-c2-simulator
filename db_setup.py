import os
import sqlite3

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "data", "GC2.db")


def _ensure_column(cursor: sqlite3.Cursor, table_name: str, column_name: str, column_def: str):
    """הוספת עמודה בבטחה במידה וקיים קובץ GC2.db מגרסה מוקדמת."""
    cursor.execute(f"PRAGMA table_info({table_name});")
    existing_cols = [row[1] for row in cursor.fetchall()]
    if column_name not in existing_cols:
        cursor.execute(f"ALTER TABLE {table_name} ADD COLUMN {column_name} {column_def};")


def init_database(db_path: str = DB_PATH):
    """
    אתחול ועדכון סכמת מסד הנתונים GC2.db עבור סימולטור מערכת שו"ב (C2) לניהול רשת חשמל.
    הסכמה ממודלת כגרף רשת (צמתים וקשתות לא-מכוונות עם קיבולים u_ij ועלויות העברה c_ij),
    טלמטריה מנוקה ומתויגת ל-4 מצבי עומס, לוג השוואת מודלי ML1, ולוג החלטות אופטימיזציה (חק"ב).
    """
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    cursor.execute("PRAGMA foreign_keys = ON;")

    cursor.executescript("""
    -- 1. טבלת צמתי רשת החשמל (V): תחנות ייצור, תחנות משנה ומרכזי צריכה
    CREATE TABLE IF NOT EXISTS grid_assets (
        asset_id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        region TEXT DEFAULT 'PJME',            -- PJME / AEP
        node_type TEXT DEFAULT 'SUBSTATION',   -- GENERATION, SUBSTATION, LOAD_HUB
        latitude REAL NOT NULL,
        longitude REAL NOT NULL,
        max_capacity_mva REAL NOT NULL CHECK(max_capacity_mva > 0),
        gen_capacity_mw REAL DEFAULT 0.0 CHECK(gen_capacity_mw >= 0),
        gen_cost_per_mwh REAL DEFAULT 35.0 CHECK(gen_cost_per_mwh >= 0),
        low_threshold_pct REAL DEFAULT 0.55,
        medium_threshold_pct REAL DEFAULT 0.70,
        warning_threshold_pct REAL DEFAULT 0.70,
        critical_threshold_pct REAL DEFAULT 0.82,
        status TEXT DEFAULT 'OPERATIONAL',     -- OPERATIONAL, OFFLINE, MAINTENANCE
        load_share REAL DEFAULT 0.25
    );

    -- 2. טבלת קשתות רשת החשמל (E): קווי הולכה לא-מכוונים כברירת מחדל + קיבול ועלות העברה c_ij
    CREATE TABLE IF NOT EXISTS grid_edges (
        edge_id TEXT PRIMARY KEY,
        node_u TEXT NOT NULL,
        node_v TEXT NOT NULL,
        capacity_mw REAL NOT NULL CHECK(capacity_mw > 0),
        transfer_cost REAL NOT NULL CHECK(transfer_cost >= 0), -- c_ij ($/MWh)
        direction_mode TEXT DEFAULT 'UNDIRECTED',              -- UNDIRECTED, FORCED_U_TO_V, FORCED_V_TO_U
        status TEXT DEFAULT 'OPERATIONAL',                     -- OPERATIONAL, OFFLINE
        current_flow_mw REAL DEFAULT 0.0,                      -- חיובי: u->v, שלילי: v->u
        FOREIGN KEY (node_u) REFERENCES grid_assets(asset_id) ON DELETE CASCADE,
        FOREIGN KEY (node_v) REFERENCES grid_assets(asset_id) ON DELETE CASCADE
    );

    -- 3. טבלת רכיבי תגבור ואגירה (BESS / יחידות רזרבה חמה)
    CREATE TABLE IF NOT EXISTS grid_components (
        component_id TEXT PRIMARY KEY,
        asset_id TEXT NOT NULL,
        component_type TEXT NOT NULL,          -- BESS, SPINNING_RESERVE, BACKUP_GEN
        name TEXT NOT NULL,
        capacity_mw REAL NOT NULL CHECK(capacity_mw > 0),
        available_mw REAL NOT NULL CHECK(available_mw >= 0),
        max_energy_mwh REAL DEFAULT 0.0,
        energy_mwh REAL DEFAULT 0.0,
        dispatch_cost REAL DEFAULT 20.0,       -- עלות הפעלה שולית ($/MWh)
        startup_cost REAL DEFAULT 1500.0,      -- עלות הפעלה קבועה (למידול MILP)
        status TEXT DEFAULT 'STANDBY',         -- STANDBY, ACTIVE_DISCHARGE, DEPLETED, OFFLINE
        FOREIGN KEY (asset_id) REFERENCES grid_assets(asset_id) ON DELETE CASCADE
    );

    -- 4. טבלת טלמטריה שעתית מנוקה ומתויגת ל-4 מצבי עומס (LOW, MEDIUM, HIGH, CRITICAL)
    CREATE TABLE IF NOT EXISTS asset_telemetry (
        telemetry_id INTEGER PRIMARY KEY AUTOINCREMENT,
        asset_id TEXT NOT NULL,
        timestamp DATETIME NOT NULL,
        raw_load_mw REAL,
        load_mw REAL NOT NULL CHECK(load_mw >= 0),
        load_pct REAL NOT NULL CHECK(load_pct >= 0),
        load_state TEXT DEFAULT 'MEDIUM',      -- LOW, MEDIUM, HIGH, CRITICAL
        temperature_c REAL,
        humidity_pct REAL CHECK(humidity_pct BETWEEN 0.0 AND 100.0),
        data_quality TEXT DEFAULT 'VALID',     -- VALID, IMPUTED, OUTLIER_CLIPPED
        ingested_at DATETIME DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (asset_id) REFERENCES grid_assets(asset_id) ON DELETE CASCADE,
        UNIQUE(asset_id, timestamp)
    );

    CREATE INDEX IF NOT EXISTS idx_asset_time
    ON asset_telemetry (asset_id, timestamp);

    -- 5. טבלת דוח ניקוי ואיכות נתונים (ETL Data Quality Audit)
    CREATE TABLE IF NOT EXISTS etl_audit_log (
        audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
        run_timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
        dataset_name TEXT NOT NULL,
        raw_rows INTEGER,
        duplicates_removed INTEGER,
        missing_hours_imputed INTEGER,
        outliers_clipped INTEGER,
        final_rows INTEGER,
        date_start DATETIME,
        date_end DATETIME
    );

    -- 6. טבלת פקודות שליטה ובקרה (השבתת צומת/קו, כפיית כיוון, הסטת עומס, הפעלת רזרבה)
    CREATE TABLE IF NOT EXISTS control_actions (
        action_id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
        action_type TEXT NOT NULL,             -- TRIP_ASSET, RESTORE_ASSET, TRIP_EDGE, RESTORE_EDGE, FORCE_DIRECTION, LOAD_SHIFT, DISPATCH_BESS, AUTO_OPTIMIZE
        source_asset_id TEXT NOT NULL,
        target_asset_id TEXT,
        mw_amount REAL DEFAULT 0.0,
        operator_note TEXT,
        is_active INTEGER DEFAULT 1
    );

    -- 7. טבלת התראות שו"ב (זמן אמת + חיזוי 4 מצבי עומס)
    CREATE TABLE IF NOT EXISTS alerts (
        alert_id INTEGER PRIMARY KEY AUTOINCREMENT,
        asset_id TEXT NOT NULL,
        timestamp DATETIME NOT NULL,
        alert_type TEXT NOT NULL,
        severity TEXT NOT NULL,                -- INFO, WARNING, CRITICAL
        load_state TEXT DEFAULT 'HIGH',        -- LOW, MEDIUM, HIGH, CRITICAL
        message TEXT NOT NULL,
        recommended_action TEXT,
        is_acknowledged INTEGER DEFAULT 0,
        resolved_timestamp DATETIME,
        FOREIGN KEY (asset_id) REFERENCES grid_assets(asset_id) ON DELETE CASCADE
    );

    CREATE INDEX IF NOT EXISTS idx_alerts_status
    ON alerts (is_acknowledged, timestamp DESC);

    -- 8. טבלת השוואת מודלי ML1 (Model Selection & Validation)
    CREATE TABLE IF NOT EXISTS ml_model_evaluations (
        eval_id INTEGER PRIMARY KEY AUTOINCREMENT,
        trained_at DATETIME DEFAULT CURRENT_TIMESTAMP,
        task_type TEXT NOT NULL,               -- CLASSIFICATION_4CLASS, FORECASTING_REGRESSION, FORECASTING_4CLASS
        model_name TEXT NOT NULL,
        cv_score REAL,
        test_primary_metric REAL,
        metric_name TEXT NOT NULL,
        secondary_metrics_json TEXT,
        is_selected INTEGER DEFAULT 0
    );

    -- 9. טבלת לוג הרצות אופטימיזציה וחק"ב (החלטות שו"ב וזרימה ברשת)
    CREATE TABLE IF NOT EXISTS optimization_runs (
        run_id INTEGER PRIMARY KEY AUTOINCREMENT,
        run_timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
        grid_timestamp DATETIME,
        trigger_regime TEXT NOT NULL,          -- LOW, MEDIUM, HIGH, CRITICAL, CONTINGENCY
        model_used TEXT NOT NULL,              -- MIN_COST_FLOW_LP, MAX_FLOW_MIN_CUT, DIJKSTRA_REROUTE, BELLMAN_FORD, MST_RESTORATION, MILP_UNIT_COMMITMENT
        status TEXT NOT NULL,
        total_demand_mw REAL,
        total_served_mw REAL,
        load_shed_mw REAL,
        total_cost REAL,
        bottleneck_edges TEXT,
        summary TEXT
    );

    -- 10. טבלת מצב מערכת כללי
    CREATE TABLE IF NOT EXISTS system_state (
        id INTEGER PRIMARY KEY CHECK (id = 1),
        operation_mode TEXT DEFAULT 'SIMULATOR',
        active_dataset TEXT DEFAULT 'COMBINED_PJME_AEP',
        active_or_model TEXT DEFAULT 'AUTO',
        last_update DATETIME DEFAULT CURRENT_TIMESTAMP
    );

    INSERT OR IGNORE INTO system_state (id, operation_mode, active_dataset, active_or_model)
    VALUES (1, 'SIMULATOR', 'COMBINED_PJME_AEP', 'AUTO');
    """)

    # מיגרציה בטוחה למסדי נתונים מגרסה מוקדמת
    _ensure_column(cursor, "grid_assets", "region", "TEXT DEFAULT 'PJME'")
    _ensure_column(cursor, "grid_assets", "node_type", "TEXT DEFAULT 'SUBSTATION'")
    _ensure_column(cursor, "grid_assets", "gen_capacity_mw", "REAL DEFAULT 0.0")
    _ensure_column(cursor, "grid_assets", "gen_cost_per_mwh", "REAL DEFAULT 35.0")
    _ensure_column(cursor, "grid_assets", "low_threshold_pct", "REAL DEFAULT 0.55")
    _ensure_column(cursor, "grid_assets", "medium_threshold_pct", "REAL DEFAULT 0.70")
    _ensure_column(cursor, "grid_assets", "load_share", "REAL DEFAULT 0.25")

    _ensure_column(cursor, "grid_components", "max_energy_mwh", "REAL DEFAULT 0.0")
    _ensure_column(cursor, "grid_components", "energy_mwh", "REAL DEFAULT 0.0")
    _ensure_column(cursor, "grid_components", "dispatch_cost", "REAL DEFAULT 20.0")
    _ensure_column(cursor, "grid_components", "startup_cost", "REAL DEFAULT 1500.0")

    _ensure_column(cursor, "asset_telemetry", "raw_load_mw", "REAL")
    _ensure_column(cursor, "asset_telemetry", "load_state", "TEXT DEFAULT 'MEDIUM'")
    _ensure_column(cursor, "asset_telemetry", "data_quality", "TEXT DEFAULT 'VALID'")
    _ensure_column(cursor, "asset_telemetry", "ingested_at", "DATETIME")

    _ensure_column(cursor, "alerts", "alert_type", "TEXT DEFAULT 'CAPACITY_BREACH'")
    _ensure_column(cursor, "alerts", "load_state", "TEXT DEFAULT 'HIGH'")
    _ensure_column(cursor, "alerts", "recommended_action", "TEXT")
    _ensure_column(cursor, "alerts", "resolved_timestamp", "DATETIME")

    _ensure_column(cursor, "system_state", "active_or_model", "TEXT DEFAULT 'AUTO'")
    _ensure_column(cursor, "system_state", "last_update", "DATETIME")

    cursor.execute("UPDATE asset_telemetry SET raw_load_mw = load_mw WHERE raw_load_mw IS NULL;")

    conn.commit()
    conn.close()
    print(f"-> סכמת מסד הנתונים GC2.db אותחלה ועודכנה בהצלחה בנתיב: {db_path}")


if __name__ == "__main__":
    init_database()
