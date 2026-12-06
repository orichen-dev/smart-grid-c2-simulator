import os
import sqlite3
from datetime import datetime
import numpy as np
import pandas as pd

from db_setup import BASE_DIR, DB_PATH, init_database

RAW_DIR = os.path.join(BASE_DIR, "data", "raw")

# הגדרת 4 מצבי העומס הרשמיים של המערכת (Classification & Forecasting)
LOAD_STATES = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
LOAD_STATE_HEB = {
    "LOW": "נמוך",
    "MEDIUM": "בינוני",
    "HIGH": "גבוה",
    "CRITICAL": "קריטי",
}
LOAD_STATE_COLORS = {
    "LOW": "#22c55e",      # ירוק
    "MEDIUM": "#38bdf8",   # תכלת
    "HIGH": "#f59e0b",     # כתום
    "CRITICAL": "#ef4444", # אדום
}

# ספי ברירת מחדל ל-4 מצבי העומס (על בסיס יחס עומס לקיבולת load_pct)
DEFAULT_THRESHOLDS = {
    "low_max": 0.55,      # < 55%  -> LOW (נמוך)
    "medium_max": 0.70,   # 55-70% -> MEDIUM (בינוני)
    "high_max": 0.82,     # 70-82% -> HIGH (גבוה)
                          # >= 82% -> CRITICAL (קריטי)
}


def classify_load_state(load_pct: float, low_th: float = 0.55, med_th: float = 0.70, crit_th: float = 0.82) -> str:
    """מיפוי יחס ניצולת עומס (load_pct) לאחת מ-4 רמות העומס: LOW, MEDIUM, HIGH, CRITICAL."""
    if load_pct < low_th:
        return "LOW"
    if load_pct < med_th:
        return "MEDIUM"
    if load_pct < crit_th:
        return "HIGH"
    return "CRITICAL"


def classify_load_series(load_pct_series: pd.Series, low_th: float = 0.55, med_th: float = 0.70, crit_th: float = 0.82) -> pd.Series:
    """מיפוי וקטורי מהיר של סדרת load_pct ל-4 מצבי עומס."""
    conditions = [
        load_pct_series < low_th,
        (load_pct_series >= low_th) & (load_pct_series < med_th),
        (load_pct_series >= med_th) & (load_pct_series < crit_th),
        load_pct_series >= crit_th,
    ]
    return pd.Series(np.select(conditions, LOAD_STATES, default="MEDIUM"), index=load_pct_series.index)


# טופולוגיית צמתי הרשת (V) — 6 תחנות מרכזיות המוזנות מ-AEP (מערב) ומ-PJME (מזרח)
GRID_ASSETS = [
    {
        "asset_id": "TX-COLUMBUS-01",
        "name": "Columbus North Substation",
        "region": "AEP",
        "node_type": "SUBSTATION",
        "latitude": 40.0150,
        "longitude": -83.0119,
        "max_capacity_mva": 9200.0,
        "gen_capacity_mw": 7600.0,
        "gen_cost_per_mwh": 30.0,
        "low_threshold_pct": 0.55,
        "medium_threshold_pct": 0.70,
        "warning_threshold_pct": 0.70,
        "critical_threshold_pct": 0.82,
        "status": "OPERATIONAL",
        "load_share": 0.40,
    },
    {
        "asset_id": "TX-CANTON-02",
        "name": "Canton Industrial Substation",
        "region": "AEP",
        "node_type": "SUBSTATION",
        "latitude": 40.7989,
        "longitude": -81.3784,
        "max_capacity_mva": 6900.0,
        "gen_capacity_mw": 6800.0,
        "gen_cost_per_mwh": 33.0,
        "low_threshold_pct": 0.55,
        "medium_threshold_pct": 0.70,
        "warning_threshold_pct": 0.70,
        "critical_threshold_pct": 0.82,
        "status": "OPERATIONAL",
        "load_share": 0.30,
    },
    {
        "asset_id": "TX-CHARLESTON-03",
        "name": "Charleston Valley Substation",
        "region": "AEP",
        "node_type": "SUBSTATION",
        "latitude": 38.3498,
        "longitude": -81.6326,
        "max_capacity_mva": 6700.0,
        "gen_capacity_mw": 6200.0,
        "gen_cost_per_mwh": 34.0,
        "low_threshold_pct": 0.55,
        "medium_threshold_pct": 0.70,
        "warning_threshold_pct": 0.70,
        "critical_threshold_pct": 0.82,
        "status": "OPERATIONAL",
        "load_share": 0.30,
    },
    {
        "asset_id": "TX-ROANOKE-04",
        "name": "Roanoke Metro Substation",
        "region": "PJME",
        "node_type": "LOAD_HUB",
        "latitude": 37.2707,
        "longitude": -79.9414,
        "max_capacity_mva": 15600.0,
        "gen_capacity_mw": 10500.0,
        "gen_cost_per_mwh": 38.0,
        "low_threshold_pct": 0.55,
        "medium_threshold_pct": 0.70,
        "warning_threshold_pct": 0.70,
        "critical_threshold_pct": 0.82,
        "status": "OPERATIONAL",
        "load_share": 0.32,
    },
    {
        "asset_id": "TX-BALTIMORE-05",
        "name": "Baltimore-DC Corridor Hub",
        "region": "PJME",
        "node_type": "LOAD_HUB",
        "latitude": 39.2904,
        "longitude": -76.6122,
        "max_capacity_mva": 21500.0,
        "gen_capacity_mw": 13500.0,
        "gen_cost_per_mwh": 41.0,
        "low_threshold_pct": 0.55,
        "medium_threshold_pct": 0.70,
        "warning_threshold_pct": 0.70,
        "critical_threshold_pct": 0.82,
        "status": "OPERATIONAL",
        "load_share": 0.44,
    },
    {
        "asset_id": "GEN-EAST-01",
        "name": "PJM-East Main Generation Hub",
        "region": "PJME",
        "node_type": "GENERATION",
        "latitude": 39.9526,
        "longitude": -75.1652,
        "max_capacity_mva": 12000.0,
        "gen_capacity_mw": 24000.0,
        "gen_cost_per_mwh": 27.0,
        "low_threshold_pct": 0.55,
        "medium_threshold_pct": 0.70,
        "warning_threshold_pct": 0.70,
        "critical_threshold_pct": 0.82,
        "status": "OPERATIONAL",
        "load_share": 0.24,
    },
]

# קשתות ההולכה של הרשת (E) — לא-מכוונות כברירת מחדל (זרימה דו-כיוונית), כולל קיבול u_ij ועלות העברה c_ij
GRID_EDGES = [
    {"edge_id": "E-COL-CAN", "node_u": "TX-COLUMBUS-01",   "node_v": "TX-CANTON-02",     "capacity_mw": 4500.0, "transfer_cost": 4.5, "direction_mode": "UNDIRECTED", "status": "OPERATIONAL"},
    {"edge_id": "E-COL-CHA", "node_u": "TX-COLUMBUS-01",   "node_v": "TX-CHARLESTON-03", "capacity_mw": 4000.0, "transfer_cost": 5.2, "direction_mode": "UNDIRECTED", "status": "OPERATIONAL"},
    {"edge_id": "E-CAN-CHA", "node_u": "TX-CANTON-02",     "node_v": "TX-CHARLESTON-03", "capacity_mw": 3500.0, "transfer_cost": 6.0, "direction_mode": "UNDIRECTED", "status": "OPERATIONAL"},
    {"edge_id": "E-CAN-BAL", "node_u": "TX-CANTON-02",     "node_v": "TX-BALTIMORE-05",  "capacity_mw": 5500.0, "transfer_cost": 7.5, "direction_mode": "UNDIRECTED", "status": "OPERATIONAL"},
    {"edge_id": "E-CAN-GEN", "node_u": "TX-CANTON-02",     "node_v": "GEN-EAST-01",      "capacity_mw": 5000.0, "transfer_cost": 8.2, "direction_mode": "UNDIRECTED", "status": "OPERATIONAL"},
    {"edge_id": "E-CHA-ROA", "node_u": "TX-CHARLESTON-03", "node_v": "TX-ROANOKE-04",    "capacity_mw": 4200.0, "transfer_cost": 5.8, "direction_mode": "UNDIRECTED", "status": "OPERATIONAL"},
    {"edge_id": "E-ROA-BAL", "node_u": "TX-ROANOKE-04",    "node_v": "TX-BALTIMORE-05",  "capacity_mw": 5200.0, "transfer_cost": 4.8, "direction_mode": "UNDIRECTED", "status": "OPERATIONAL"},
    {"edge_id": "E-BAL-GEN", "node_u": "TX-BALTIMORE-05",  "node_v": "GEN-EAST-01",      "capacity_mw": 8500.0, "transfer_cost": 3.2, "direction_mode": "UNDIRECTED", "status": "OPERATIONAL"},
    {"edge_id": "E-ROA-GEN", "node_u": "TX-ROANOKE-04",    "node_v": "GEN-EAST-01",      "capacity_mw": 5000.0, "transfer_cost": 6.8, "direction_mode": "UNDIRECTED", "status": "OPERATIONAL"},
]

# רכיבי תגבור ואגירה (BESS ורזרבה חמה)
INITIAL_COMPONENTS = [
    {
        "component_id": "BESS-COL-01",
        "asset_id": "TX-COLUMBUS-01",
        "component_type": "BESS",
        "name": "Columbus Grid Battery 800MW",
        "capacity_mw": 800.0,
        "available_mw": 800.0,
        "max_energy_mwh": 3200.0,
        "energy_mwh": 3200.0,
        "dispatch_cost": 18.0,
        "startup_cost": 900.0,
        "status": "STANDBY",
    },
    {
        "component_id": "RES-CAN-01",
        "asset_id": "TX-CANTON-02",
        "component_type": "SPINNING_RESERVE",
        "name": "Canton Gas Peaker Reserve 700MW",
        "capacity_mw": 700.0,
        "available_mw": 700.0,
        "max_energy_mwh": 16800.0,
        "energy_mwh": 16800.0,
        "dispatch_cost": 28.0,
        "startup_cost": 2400.0,
        "status": "STANDBY",
    },
    {
        "component_id": "BESS-BAL-01",
        "asset_id": "TX-BALTIMORE-05",
        "component_type": "BESS",
        "name": "Baltimore Corridor Battery 1200MW",
        "capacity_mw": 1200.0,
        "available_mw": 1200.0,
        "max_energy_mwh": 4800.0,
        "energy_mwh": 4800.0,
        "dispatch_cost": 16.0,
        "startup_cost": 1100.0,
        "status": "STANDBY",
    },
    {
        "component_id": "RES-ROA-01",
        "asset_id": "TX-ROANOKE-04",
        "component_type": "SPINNING_RESERVE",
        "name": "Roanoke Fast Reserve 900MW",
        "capacity_mw": 900.0,
        "available_mw": 900.0,
        "max_energy_mwh": 21600.0,
        "energy_mwh": 21600.0,
        "dispatch_cost": 26.0,
        "startup_cost": 2200.0,
        "status": "STANDBY",
    },
]


def resolve_csv_path(dataset_filename: str) -> str:
    """איתור קובץ ה-CSV בתיקיית הפרויקט הראשית או ב-data/raw."""
    for candidate in [
        os.path.join(BASE_DIR, dataset_filename),
        os.path.join(RAW_DIR, dataset_filename),
    ]:
        if os.path.exists(candidate):
            return candidate
    raise FileNotFoundError(f"קובץ הדאטה הגולמי {dataset_filename} לא נמצא בתיקיית הפרויקט ({BASE_DIR}).")


def clean_raw_load_csv(csv_path: str, years_window: int = 3) -> tuple[pd.DataFrame, dict]:
    """
    ניקוי ואפיון מלא של דאטה סט שעתי גולמי (PJME_hourly.csv או AEP_hourly.csv):
    1. המרת תאריכים ומיון כרונולוגי.
    2. הסרת חותמות זמן כפולות (ממוצע במידת הצורך).
    3. יצירת ציר זמן שעתי רציף מלא והשלמת שעות חסרות באינטרפולציה לינארית (כולל סימון data_quality).
    4. זיהוי וקיטום חריגים (IQR + חסמים פיזיקליים) כדי להכין דאטה נקי ללמידת מכונה.
    """
    raw_df = pd.read_csv(csv_path)
    raw_rows = len(raw_df)
    load_col = [c for c in raw_df.columns if c != "Datetime"][0]

    df = raw_df.copy()
    df["timestamp"] = pd.to_datetime(df["Datetime"], errors="coerce")
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp")

    # 1. טיפול בכפילויות בחותמת זמן
    dup_count = int(df["timestamp"].duplicated().sum())
    df = df.groupby("timestamp", as_index=False)[load_col].mean()

    # 2. חיתוך חלון זמן אחרון (ברירת מחדל: 3 שנים אחרונות)
    max_ts = df["timestamp"].max()
    cutoff_ts = max_ts - pd.DateOffset(years=years_window)
    df = df[df["timestamp"] >= cutoff_ts].copy()

    # 3. השלמת רצף שעתי מלא וזיהוי פערים (למשל מעברי שעון קיץ/חורף או קריאות חסרות)
    full_range = pd.date_range(start=df["timestamp"].min(), end=df["timestamp"].max(), freq="h")
    df = df.set_index("timestamp").reindex(full_range)
    df.index.name = "timestamp"

    is_missing = df[load_col].isna() | (df[load_col] <= 0)
    missing_imputed = int(is_missing.sum())

    df.loc[df[load_col] <= 0, load_col] = np.nan
    df[load_col] = df[load_col].interpolate(method="linear").bfill().ffill()

    # 4. זיהוי חריגים סטטיסטיים (3 * IQR) וקיטום עדין
    q1 = df[load_col].quantile(0.25)
    q3 = df[load_col].quantile(0.75)
    iqr = q3 - q1
    lower_bound = max(100.0, q1 - 3.0 * iqr)
    upper_bound = q3 + 3.0 * iqr
    is_outlier = (df[load_col] < lower_bound) | (df[load_col] > upper_bound)
    outliers_clipped = int(is_outlier.sum())
    df[load_col] = df[load_col].clip(lower=lower_bound, upper=upper_bound)

    quality = np.where(is_missing, "IMPUTED", np.where(is_outlier, "OUTLIER_CLIPPED", "VALID"))
    df["data_quality"] = quality
    df = df.reset_index().rename(columns={load_col: "load_mw"})

    audit = {
        "dataset_name": os.path.basename(csv_path),
        "raw_rows": raw_rows,
        "duplicates_removed": dup_count,
        "missing_hours_imputed": missing_imputed,
        "outliers_clipped": outliers_clipped,
        "final_rows": len(df),
        "date_start": df["timestamp"].min().strftime("%Y-%m-%d %H:%M:%S"),
        "date_end": df["timestamp"].max().strftime("%Y-%m-%d %H:%M:%S"),
    }
    return df, audit


def seed_grid_topology(conn: sqlite3.Connection):
    """הזנת צמתי הרשת (V), קשתות ההולכה (E) עם c_ij ו-u_ij, ורכיבי האגירה/רזרבה."""
    cursor = conn.cursor()

    # מחיקת קשתות ורכיבים ישנים לפני זריעה מחודשת כדי לשמור על שלמות הטופולוגיה
    cursor.execute("DELETE FROM grid_edges;")
    cursor.execute("DELETE FROM grid_components;")
    cursor.execute("DELETE FROM grid_assets;")

    for asset in GRID_ASSETS:
        cursor.execute(
            """
            INSERT INTO grid_assets (
                asset_id, name, region, node_type, latitude, longitude,
                max_capacity_mva, gen_capacity_mw, gen_cost_per_mwh,
                low_threshold_pct, medium_threshold_pct, warning_threshold_pct,
                critical_threshold_pct, status, load_share
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                asset["asset_id"], asset["name"], asset["region"], asset["node_type"],
                asset["latitude"], asset["longitude"], asset["max_capacity_mva"],
                asset["gen_capacity_mw"], asset["gen_cost_per_mwh"],
                asset["low_threshold_pct"], asset["medium_threshold_pct"],
                asset["warning_threshold_pct"], asset["critical_threshold_pct"],
                asset["status"], asset["load_share"],
            ),
        )

    for edge in GRID_EDGES:
        cursor.execute(
            """
            INSERT INTO grid_edges (
                edge_id, node_u, node_v, capacity_mw, transfer_cost,
                direction_mode, status, current_flow_mw
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 0.0)
            """,
            (
                edge["edge_id"], edge["node_u"], edge["node_v"],
                edge["capacity_mw"], edge["transfer_cost"],
                edge["direction_mode"], edge["status"],
            ),
        )

    for comp in INITIAL_COMPONENTS:
        cursor.execute(
            """
            INSERT INTO grid_components (
                component_id, asset_id, component_type, name,
                capacity_mw, available_mw, max_energy_mwh, energy_mwh,
                dispatch_cost, startup_cost, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                comp["component_id"], comp["asset_id"], comp["component_type"],
                comp["name"], comp["capacity_mw"], comp["available_mw"],
                comp["max_energy_mwh"], comp["energy_mwh"],
                comp["dispatch_cost"], comp["startup_cost"], comp["status"],
            ),
        )

    conn.commit()
    print(f"-> נטענו {len(GRID_ASSETS)} צמתי רשת, {len(GRID_EDGES)} קשתות לא-מכוונות ו-{len(INITIAL_COMPONENTS)} רכיבי תגבור.")


def _record_audit(conn: sqlite3.Connection, audit: dict):
    conn.execute(
        """
        INSERT INTO etl_audit_log (
            dataset_name, raw_rows, duplicates_removed, missing_hours_imputed,
            outliers_clipped, final_rows, date_start, date_end
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            audit["dataset_name"], audit["raw_rows"], audit["duplicates_removed"],
            audit["missing_hours_imputed"], audit["outliers_clipped"],
            audit["final_rows"], audit["date_start"], audit["date_end"],
        ),
    )


def process_and_load_telemetry(conn: sqlite3.Connection, dataset_mode: str = "COMBINED_PJME_AEP", years_window: int = 3) -> str:
    """
    טעינה וניקוי של נתוני PJME_hourly.csv ו-AEP_hourly.csv לתוך טבלת asset_telemetry.
    תומך בשילוב שני הקבצים יחד (ברירת מחדל: AEP לצמתים המערביים ו-PJME למזרחיים)
    או בטעינת קובץ יחיד (PJME_hourly.csv / AEP_hourly.csv).
    """
    conn.execute("DELETE FROM etl_audit_log;")
    audits = []

    if dataset_mode == "COMBINED_PJME_AEP":
        pjme_df, audit_pjme = clean_raw_load_csv(resolve_csv_path("PJME_hourly.csv"), years_window=years_window)
        aep_df, audit_aep = clean_raw_load_csv(resolve_csv_path("AEP_hourly.csv"), years_window=years_window)
        audits.extend([audit_pjme, audit_aep])

        merged = pd.merge(
            pjme_df.rename(columns={"load_mw": "PJME_MW", "data_quality": "q_pjme"}),
            aep_df.rename(columns={"load_mw": "AEP_MW", "data_quality": "q_aep"}),
            on="timestamp",
            how="inner",
        ).sort_values("timestamp").reset_index(drop=True)
        dataset_label = "COMBINED_PJME_AEP"
    elif dataset_mode == "PJME_hourly.csv":
        df_single, audit_s = clean_raw_load_csv(resolve_csv_path("PJME_hourly.csv"), years_window=years_window)
        audits.append(audit_s)
        merged = df_single.rename(columns={"load_mw": "PJME_MW", "data_quality": "q_pjme"})
        # התאמת קנה מידה פרופורציונלית לאזור AEP מהדאטה היחיד
        merged["AEP_MW"] = (merged["PJME_MW"] * 0.475).round(2)
        merged["q_aep"] = merged["q_pjme"]
        dataset_label = "PJME_hourly.csv"
    else:
        df_single, audit_s = clean_raw_load_csv(resolve_csv_path("AEP_hourly.csv"), years_window=years_window)
        audits.append(audit_s)
        merged = df_single.rename(columns={"load_mw": "AEP_MW", "data_quality": "q_aep"})
        merged["PJME_MW"] = (merged["AEP_MW"] * 2.10).round(2)
        merged["q_pjme"] = merged["q_aep"]
        dataset_label = "AEP_hourly.csv"

    for aud in audits:
        _record_audit(conn, aud)
        print(
            f"   [ETL Audit] {aud['dataset_name']}: גולמי={aud['raw_rows']:,} | כפילויות שהוסרו={aud['duplicates_removed']} | "
            f"שעות חסרות שהושלמו={aud['missing_hours_imputed']} | חריגים={aud['outliers_clipped']} | סופי (3 שנים)={aud['final_rows']:,}"
        )

    np.random.seed(42)
    hour = merged["timestamp"].dt.hour
    day_of_year = merged["timestamp"].dt.dayofyear
    simulated_temp = (
        15.5
        + 10.5 * np.sin(2 * np.pi * (day_of_year - 105) / 365.0)
        + 3.5 * np.sin(2 * np.pi * (hour - 9) / 24.0)
    ).round(1)

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    telemetry_frames = []

    for asset in GRID_ASSETS:
        aid = asset["asset_id"]
        region = asset["region"]
        share = asset["load_share"]
        cap = asset["max_capacity_mva"]

        src_series = merged["PJME_MW"] if region == "PJME" else merged["AEP_MW"]
        qual_series = merged["q_pjme"] if region == "PJME" else merged["q_aep"]

        noise = np.random.normal(1.0, 0.018, len(merged))
        asset_load = (src_series * share * noise).clip(lower=100.0).round(2)
        load_pct = (asset_load / cap).round(4)
        load_state = classify_load_series(
            load_pct,
            low_th=asset["low_threshold_pct"],
            med_th=asset["medium_threshold_pct"],
            crit_th=asset["critical_threshold_pct"],
        )
        simulated_hum = np.random.uniform(40.0, 82.0, size=len(merged)).round(1)

        telemetry_frames.append(
            pd.DataFrame({
                "asset_id": aid,
                "timestamp": merged["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S"),
                "raw_load_mw": asset_load,
                "load_mw": asset_load,
                "load_pct": load_pct,
                "load_state": load_state,
                "temperature_c": simulated_temp,
                "humidity_pct": simulated_hum,
                "data_quality": qual_series.values,
                "ingested_at": now_str,
            })
        )

    full_telemetry = pd.concat(telemetry_frames, ignore_index=True)

    cursor = conn.cursor()
    cursor.execute("DELETE FROM asset_telemetry;")
    cursor.execute("DELETE FROM control_actions;")
    cursor.execute("DELETE FROM alerts;")
    cursor.execute("DELETE FROM optimization_runs;")
    conn.commit()

    print(f"-> כותב {len(full_telemetry):,} רשומות טלמטריה מנוקות ומתויגות ל-4 מצבי עומס לטבלת asset_telemetry...")
    full_telemetry.to_sql("asset_telemetry", conn, if_exists="append", index=False, chunksize=15000)

    state_dist = full_telemetry["load_state"].value_counts(normalize=True).mul(100).round(1).to_dict()
    print(f"   התפלגות 4 מצבי העומס בדאטה: {state_dist}")
    return dataset_label


class GridTelemetryController:
    """
    מנהל עדכון מצב רשת והזרמת צעדי סימולציה ל-GC2.db.
    שומר על עקביות בין פקודות שליטה (הסטת עומסים, BESS, השבתת צומת) לבין 4 רמות העומס.
    """

    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path

    @staticmethod
    def _apply_controls(
        raw_loads_map: dict,
        assets: pd.DataFrame,
        active_actions: pd.DataFrame,
        active_bess: pd.DataFrame,
    ) -> dict:
        """החלת הסטות עומס ופריקת BESS/רזרבה על עומסי הבסיס."""
        effective_loads = dict(raw_loads_map)
        offline_assets = set(assets[assets["status"] != "OPERATIONAL"]["asset_id"].tolist())

        # הסטות עומס יזומות בין צמתים פעילים
        for _, act in active_actions.iterrows():
            if act["action_type"] == "LOAD_SHIFT" and act["target_asset_id"]:
                src = act["source_asset_id"]
                tgt = act["target_asset_id"]
                shift_mw = float(act["mw_amount"])
                if src in effective_loads and tgt in effective_loads and tgt not in offline_assets:
                    actual_shift = min(shift_mw, effective_loads[src])
                    effective_loads[src] -= actual_shift
                    effective_loads[tgt] += actual_shift

        # קיזוז פריקת BESS / רזרבה חמה
        for _, comp in active_bess.iterrows():
            aid = comp["asset_id"]
            if aid in effective_loads and aid not in offline_assets:
                avail_mw = float(comp["available_mw"])
                energy_mwh = float(comp["energy_mwh"]) if pd.notna(comp.get("energy_mwh")) else avail_mw
                discharged_mw = min(avail_mw, energy_mwh)
                effective_loads[aid] = max(0.0, effective_loads[aid] - discharged_mw)

        return effective_loads

    def recalculate_latest_tick(self) -> dict:
        """עדכון מצב הרשת בנקודת הזמן הנוכחית (t) לאחר פעולת מפעיל או אופטימיזציה."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        try:
            cursor.execute("SELECT MAX(timestamp) FROM asset_telemetry;")
            latest_ts = cursor.fetchone()[0]
            if not latest_ts:
                return {}

            assets = pd.read_sql_query("SELECT * FROM grid_assets", conn)
            active_actions = pd.read_sql_query("SELECT * FROM control_actions WHERE is_active = 1", conn)
            active_bess = pd.read_sql_query("SELECT * FROM grid_components WHERE status = 'ACTIVE_DISCHARGE'", conn)

            raw_loads_map = {}
            for _, asset in assets.iterrows():
                aid = asset["asset_id"]
                row = cursor.execute(
                    "SELECT COALESCE(raw_load_mw, load_mw) AS base_mw FROM asset_telemetry WHERE asset_id = ? AND timestamp = ?",
                    (aid, latest_ts),
                ).fetchone()
                raw_loads_map[aid] = float(row["base_mw"]) if row else 0.0

            effective_loads = self._apply_controls(raw_loads_map, assets, active_actions, active_bess)

            for _, asset in assets.iterrows():
                aid = asset["asset_id"]
                cap = float(asset["max_capacity_mva"])
                final_mw = round(effective_loads.get(aid, 0.0), 2)
                final_pct = round(final_mw / cap, 4)
                state = classify_load_state(
                    final_pct,
                    float(asset["low_threshold_pct"]),
                    float(asset["medium_threshold_pct"]),
                    float(asset["critical_threshold_pct"]),
                )
                cursor.execute(
                    """
                    UPDATE asset_telemetry
                    SET load_mw = ?, load_pct = ?, load_state = ?
                    WHERE asset_id = ? AND timestamp = ?
                    """,
                    (final_mw, final_pct, state, aid, latest_ts),
                )

            conn.commit()
            return {"timestamp": latest_ts, "loads": effective_loads}
        finally:
            conn.close()

    def step_simulation_hour(self, load_multiplier: float = 1.0, temp_delta: float = 0.0) -> dict:
        """קידום הסימולטור בשעה אחת קדימה עם מחזוריות יומית ורעש מבוקר."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        try:
            assets = pd.read_sql_query("SELECT * FROM grid_assets", conn)
            active_actions = pd.read_sql_query("SELECT * FROM control_actions WHERE is_active = 1", conn)
            active_bess = pd.read_sql_query("SELECT * FROM grid_components WHERE status = 'ACTIVE_DISCHARGE'", conn)

            cursor.execute("SELECT MAX(timestamp) FROM asset_telemetry;")
            max_ts = cursor.fetchone()[0]
            next_ts = pd.to_datetime(max_ts) + pd.Timedelta(hours=1) if max_ts else pd.Timestamp.now().floor("h")
            ts_str = next_ts.strftime("%Y-%m-%d %H:%M:%S")

            raw_loads_map = {}
            env_data = {}
            for _, asset in assets.iterrows():
                aid = asset["asset_id"]
                row = cursor.execute(
                    """
                    SELECT COALESCE(raw_load_mw, load_mw) AS base_mw, temperature_c, humidity_pct
                    FROM asset_telemetry WHERE asset_id = ?
                    ORDER BY timestamp DESC LIMIT 1
                    """,
                    (aid,),
                ).fetchone()
                base_mw = float(row["base_mw"]) if row else float(asset["max_capacity_mva"]) * 0.60
                base_t = float(row["temperature_c"]) if row and row["temperature_c"] is not None else 22.0
                base_h = float(row["humidity_pct"]) if row and row["humidity_pct"] is not None else 55.0

                hour_factor = 1.0 + 0.06 * np.sin(2 * np.pi * (next_ts.hour - 14) / 24.0)
                noise = np.random.normal(1.0, 0.015)
                raw_loads_map[aid] = max(100.0, base_mw * hour_factor * noise * load_multiplier)
                env_data[aid] = (
                    round(base_t + temp_delta + np.random.uniform(-0.3, 0.3), 1),
                    round(float(np.clip(base_h + np.random.uniform(-1.5, 1.5), 30.0, 95.0)), 1),
                )

            effective_loads = self._apply_controls(raw_loads_map, assets, active_actions, active_bess)

            # עדכון שחיקת אנרגיה (MWh) עבור סוללות BESS פעילות
            for _, comp in active_bess.iterrows():
                cid = comp["component_id"]
                avail_mw = float(comp["available_mw"])
                curr_energy = float(comp["energy_mwh"]) if pd.notna(comp.get("energy_mwh")) else avail_mw * 4.0
                new_energy = round(max(0.0, curr_energy - min(avail_mw, curr_energy)), 1)
                if new_energy <= 0.0:
                    cursor.execute(
                        "UPDATE grid_components SET energy_mwh = 0.0, available_mw = 0.0, status = 'DEPLETED' WHERE component_id = ?",
                        (cid,),
                    )
                else:
                    cursor.execute(
                        "UPDATE grid_components SET energy_mwh = ?, available_mw = ? WHERE component_id = ?",
                        (new_energy, min(avail_mw, new_energy), cid),
                    )

            now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            for _, asset in assets.iterrows():
                aid = asset["asset_id"]
                cap = float(asset["max_capacity_mva"])
                raw_mw = round(raw_loads_map[aid], 2)
                final_mw = round(effective_loads[aid], 2)
                final_pct = round(final_mw / cap, 4)
                state = classify_load_state(
                    final_pct,
                    float(asset["low_threshold_pct"]),
                    float(asset["medium_threshold_pct"]),
                    float(asset["critical_threshold_pct"]),
                )
                t_c, h_pct = env_data[aid]
                cursor.execute(
                    """
                    INSERT OR REPLACE INTO asset_telemetry (
                        asset_id, timestamp, raw_load_mw, load_mw, load_pct, load_state,
                        temperature_c, humidity_pct, data_quality, ingested_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'VALID', ?)
                    """,
                    (aid, ts_str, raw_mw, final_mw, final_pct, state, t_c, h_pct, now_str),
                )

            cursor.execute("UPDATE system_state SET last_update = ? WHERE id = 1;", (now_str,))
            conn.commit()
            return {"timestamp": ts_str, "loads": effective_loads}
        finally:
            conn.close()


# תאימות לאחור לשם המחלקה הקודם במידה וקיים קוד שמייבא אותה
RealTimeTelemetryIngestor = GridTelemetryController


def run_etl(dataset_mode: str = "COMBINED_PJME_AEP", years_window: int = 3):
    if not os.path.exists(DB_PATH):
        init_database(DB_PATH)

    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        seed_grid_topology(conn)
        loaded_dataset = process_and_load_telemetry(conn, dataset_mode=dataset_mode, years_window=years_window)
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        conn.execute(
            "UPDATE system_state SET active_dataset = ?, last_update = ? WHERE id = 1;",
            (loaded_dataset, now_str),
        )
        conn.commit()
        print("\n[צינור ה-ETL הושלם בהצלחה — מסד הנתונים מוכן לאימון ML1 ולהרצת אופטימיזציית רשת]")
    finally:
        conn.close()


if __name__ == "__main__":
    init_database(DB_PATH)
    run_etl("COMBINED_PJME_AEP")
