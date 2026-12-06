import json
import os
import sqlite3
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.svm import LinearSVC, SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "data", "GC2.db")
MODELS_DIR = os.path.join(BASE_DIR, "models")
SUITE_OUTPUT_PATH = os.path.join(MODELS_DIR, "ml_suite.pkl")
LEGACY_MODEL_PATH = os.path.join(MODELS_DIR, "load_forecaster.pkl")

LOAD_STATES = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
STATE_TO_IDX = {s: i for i, s in enumerate(LOAD_STATES)}
IDX_TO_STATE = {i: s for i, s in enumerate(LOAD_STATES)}


def classify_load_pct_array(
    load_pct: np.ndarray,
    medium_t: float = 0.55,
    high_t: float = 0.70,
    critical_t: float = 0.82,
) -> np.ndarray:
    """ממפה וקטור אחוזי עומס ל-4 משטרי עומס: LOW / MEDIUM / HIGH / CRITICAL."""
    pct = np.asarray(load_pct, dtype=float)
    labels = np.full(pct.shape, "LOW", dtype=object)
    labels[(pct >= medium_t) & (pct < high_t)] = "MEDIUM"
    labels[(pct >= high_t) & (pct < critical_t)] = "HIGH"
    labels[pct >= critical_t] = "CRITICAL"
    return labels


def load_telemetry_data(db_path: str = DB_PATH) -> pd.DataFrame:
    """שליפת נתוני טלמטריה מנוקים ונכסים תפעוליים מ-GC2.db."""
    if not os.path.exists(db_path):
        raise FileNotFoundError(
            f"מסד הנתונים לא נמצא בנתיב: {db_path}. יש להריץ תחילה את etl_pipeline.py."
        )

    conn = sqlite3.connect(db_path)
    query = """
        SELECT
            t.asset_id,
            t.timestamp,
            t.load_mw,
            t.load_pct,
            t.load_state,
            t.temperature_c,
            t.humidity_pct,
            a.max_capacity_mva,
            a.low_threshold_pct,
            a.medium_threshold_pct,
            a.critical_threshold_pct
        FROM asset_telemetry t
        JOIN grid_assets a ON t.asset_id = a.asset_id
        WHERE t.load_mw > 0
        ORDER BY t.asset_id, t.timestamp ASC;
    """
    df = pd.read_sql_query(query, conn)
    conn.close()

    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def build_feature_pipeline(df: pd.DataFrame) -> pd.DataFrame:
    """
    הנדסת פיצ'רים רב-סקאלית למשימות סיווג וחיזוי (ML1):
    - פיצ'רים מחזוריים רציפים (sin/cos לשעה ולחודש)
    - פיגורים שעתיים, יומיים ושבועיים (lag_1h, lag_2h, lag_24h, lag_168h)
    - קצב שינוי עומס (ramp_rate_1h) וסטטיסטיקות נעות (rolling_mean_24h, rolling_std_24h, rolling_mean_168h)
    - יחס עומס לקיבולת (lag_1h_pct)
    - משתני מטרה לצעד t+1: target_load_mw (רגרסיה) ו-target_state (סיווג ל-4 מחלקות)
    """
    df = df.copy()

    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["month"] = df["timestamp"].dt.month
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)

    df["sin_hour"] = np.sin(2 * np.pi * df["hour"] / 24.0)
    df["cos_hour"] = np.cos(2 * np.pi * df["hour"] / 24.0)
    df["sin_month"] = np.sin(2 * np.pi * df["month"] / 12.0)
    df["cos_month"] = np.cos(2 * np.pi * df["month"] / 12.0)

    grouped = df.groupby("asset_id")
    df["lag_1h"] = grouped["load_mw"].shift(1)
    df["lag_2h"] = grouped["load_mw"].shift(2)
    df["lag_24h"] = grouped["load_mw"].shift(24)
    df["lag_168h"] = grouped["load_mw"].shift(168)
    df["ramp_rate_1h"] = df["lag_1h"] - df["lag_2h"]

    df["rolling_mean_24h"] = grouped["load_mw"].transform(
        lambda s: s.shift(1).rolling(window=24, min_periods=24).mean()
    )
    df["rolling_std_24h"] = grouped["load_mw"].transform(
        lambda s: s.shift(1).rolling(window=24, min_periods=24).std()
    )
    df["rolling_mean_168h"] = grouped["load_mw"].transform(
        lambda s: s.shift(1).rolling(window=168, min_periods=168).mean()
    )

    df["lag_1h_pct"] = df["lag_1h"] / df["max_capacity_mva"]

    # מטרות חיזוי לשעה הבאה (t+1)
    df["target_load_mw"] = grouped["load_mw"].shift(-1)
    df["target_state"] = grouped["load_state"].shift(-1)

    return df.dropna().reset_index(drop=True)


BASE_FEATURE_COLS = [
    "hour",
    "day_of_week",
    "month",
    "is_weekend",
    "sin_hour",
    "cos_hour",
    "sin_month",
    "cos_month",
    "temperature_c",
    "humidity_pct",
    "lag_1h",
    "lag_2h",
    "lag_24h",
    "lag_168h",
    "ramp_rate_1h",
    "rolling_mean_24h",
    "rolling_std_24h",
    "rolling_mean_168h",
    "lag_1h_pct",
    "max_capacity_mva",
]


def _downsample_roc(fpr: np.ndarray, tpr: np.ndarray, max_points: int = 45) -> tuple[list, list]:
    if len(fpr) <= max_points:
        return [round(float(x), 4) for x in fpr], [round(float(y), 4) for y in tpr]
    idx = np.linspace(0, len(fpr) - 1, max_points, dtype=int)
    return [round(float(fpr[i]), 4) for i in idx], [round(float(tpr[i]), 4) for i in idx]


def _chronological_subsample(
    X: pd.DataFrame, y: np.ndarray, max_rows: int
) -> tuple[pd.DataFrame, np.ndarray]:
    """דגימה אחידה לאורך ציר הזמן כדי לשמור על עונתיות מלאה ולמנוע דליפת מידע."""
    n = len(X)
    if n <= max_rows:
        return X, y
    idx = np.linspace(0, n - 1, max_rows, dtype=int)
    return X.iloc[idx].reset_index(drop=True), y[idx]


def run_classification_benchmark(
    X_train: pd.DataFrame,
    y_train_idx: np.ndarray,
    X_test: pd.DataFrame,
    y_test_idx: np.ndarray,
) -> dict:
    """
    השוואת ביצועים ובחירת מודל אוטומטית (Model Selection & Validation — ML1)
    עבור סיווג מצב העומס ל-4 מחלקות: LOW / MEDIUM / HIGH / CRITICAL.
    """
    candidates = [
        (
            "Logistic Regression (Multinomial L2)",
            lambda: Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=1.0, max_iter=250, random_state=42)),
            ]),
            30000,
        ),
        (
            "Soft-SVM (Linear, Calibrated)",
            lambda: Pipeline([
                ("scaler", StandardScaler()),
                ("clf", CalibratedClassifierCV(
                    LinearSVC(C=1.0, dual=False, max_iter=1500, random_state=42), cv=2
                )),
            ]),
            25000,
        ),
        (
            "Soft-SVM (RBF Kernel)",
            lambda: Pipeline([
                ("scaler", StandardScaler()),
                ("clf", SVC(kernel="rbf", C=2.0, gamma="scale", probability=True, random_state=42)),
            ]),
            3000,
        ),
        (
            "k-NN Classifier (k=11, Weighted)",
            lambda: Pipeline([
                ("scaler", StandardScaler()),
                ("clf", KNeighborsClassifier(n_neighbors=11, weights="distance", n_jobs=-1)),
            ]),
            12000,
        ),
        (
            "Decision Tree (Gini, depth=8)",
            lambda: DecisionTreeClassifier(
                criterion="gini", max_depth=8, min_samples_leaf=20, random_state=42
            ),
            30000,
        ),
        (
            "Random Forest (Bagging + Trees)",
            lambda: RandomForestClassifier(
                n_estimators=60, max_depth=12, min_samples_leaf=10, n_jobs=-1, random_state=42
            ),
            24000,
        ),
        (
            "AdaBoost Classifier",
            lambda: AdaBoostClassifier(
                estimator=DecisionTreeClassifier(max_depth=3, random_state=42),
                n_estimators=35,
                learning_rate=0.5,
                random_state=42,
            ),
            16000,
        ),
        (
            "Gradient Boosting Classifier",
            lambda: GradientBoostingClassifier(
                n_estimators=55, learning_rate=0.09, max_depth=4, subsample=0.75, random_state=42
            ),
            15000,
        ),
    ]

    results = []
    trained_models = {}
    y_test_bin = label_binarize(y_test_idx, classes=[0, 1, 2, 3])

    for name, factory, max_rows in candidates:
        t0 = time.perf_counter()
        X_sub, y_sub = _chronological_subsample(X_train, y_train_idx, max_rows)

        # 3-Fold Chronological Cross-Validation (TimeSeriesSplit)
        tscv = TimeSeriesSplit(n_splits=3)
        cv_scores = []
        for tr_i, va_i in tscv.split(X_sub):
            if len(np.unique(y_sub[tr_i])) < 4:
                continue
            m_cv = factory()
            m_cv.fit(X_sub.iloc[tr_i], y_sub[tr_i])
            preds_va = m_cv.predict(X_sub.iloc[va_i])
            cv_scores.append(float(f1_score(y_sub[va_i], preds_va, average="macro", zero_division=0)))

        cv_f1 = float(np.mean(cv_scores)) if cv_scores else 0.0

        # אימון סופי על סט האימון והערכה אחידה על אותו Test Set מלא
        model = factory()
        model.fit(X_sub, y_sub)
        train_sec = round(time.perf_counter() - t0, 2)

        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)

        acc = float(accuracy_score(y_test_idx, y_pred))
        f1_mac = float(f1_score(y_test_idx, y_pred, average="macro", zero_division=0))
        f1_w = float(f1_score(y_test_idx, y_pred, average="weighted", zero_division=0))
        prec_mac = float(precision_score(y_test_idx, y_pred, average="macro", zero_division=0))
        rec_mac = float(recall_score(y_test_idx, y_pred, average="macro", zero_division=0))

        cm = confusion_matrix(y_test_idx, y_pred, labels=[0, 1, 2, 3])
        crit_total = int(cm[3].sum())
        crit_recall = float(cm[3, 3] / crit_total) if crit_total > 0 else 0.0

        try:
            roc_auc = float(roc_auc_score(y_test_bin, y_proba, average="macro", multi_class="ovr"))
        except Exception:
            roc_auc = 0.0

        roc_curves = {}
        for cls_i, cls_name in enumerate(LOAD_STATES):
            if y_test_bin[:, cls_i].sum() > 0:
                fpr, tpr, _ = roc_curve(y_test_bin[:, cls_i], y_proba[:, cls_i])
                fpr_s, tpr_s = _downsample_roc(fpr, tpr)
                cls_auc = float(roc_auc_score(y_test_bin[:, cls_i], y_proba[:, cls_i]))
                roc_curves[cls_name] = {"fpr": fpr_s, "tpr": tpr_s, "auc": round(cls_auc, 4)}

        rec = {
            "model_name": name,
            "task_type": "CLASSIFICATION_4CLASS",
            "cv_metric_name": "CV_Macro_F1",
            "cv_score": round(cv_f1, 4),
            "test_accuracy": round(acc, 4),
            "test_f1_macro": round(f1_mac, 4),
            "test_f1_weighted": round(f1_w, 4),
            "test_precision_macro": round(prec_mac, 4),
            "test_recall_macro": round(rec_mac, 4),
            "test_roc_auc": round(roc_auc, 4),
            "critical_recall": round(crit_recall, 4),
            "train_time_sec": train_sec,
            "confusion_matrix": cm.tolist(),
            "roc_curves": roc_curves,
        }
        results.append(rec)
        trained_models[name] = model
        print(
            f"   [CLF] {name:38s} | CV F1={cv_f1:.4f} | Test Acc={acc:.4f} | "
            f"Macro-F1={f1_mac:.4f} | Crit-Rec={crit_recall:.4f} | AUC={roc_auc:.4f} ({train_sec}s)",
            flush=True,
        )

    # בחירה אוטומטית של המסווג הטוב ביותר לפי CV Macro-F1 (שובר שוויון: Test Macro-F1 ו-CRITICAL Recall)
    best_rec = max(results, key=lambda r: (r["cv_score"], r["test_f1_macro"], r["critical_recall"]))
    best_name = best_rec["model_name"]
    for r in results:
        r["is_selected"] = 1 if r["model_name"] == best_name else 0

    return {
        "best_model_name": best_name,
        "best_model": trained_models[best_name],
        "best_metrics": best_rec,
        "leaderboard": sorted(results, key=lambda r: r["cv_score"], reverse=True),
    }


def run_regression_benchmark(
    X_train: pd.DataFrame,
    y_train_mw: np.ndarray,
    X_test: pd.DataFrame,
    y_test_mw: np.ndarray,
    test_caps: np.ndarray,
    y_test_state: np.ndarray,
) -> dict:
    """
    השוואת ביצועים ובחירת מודל אוטומטית (Model Selection & Validation — ML1)
    עבור חיזוי עומס רציף (MW) + דיוק מיפוי התחזית לאותם 4 מצבי עומס.
    """
    candidates = [
        (
            "Ridge Regression (Linear + L2 RLM)",
            lambda: Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=10.0))]),
            35000,
        ),
        (
            "k-NN Regressor (k=11, Weighted)",
            lambda: Pipeline([
                ("scaler", StandardScaler()),
                ("reg", KNeighborsRegressor(n_neighbors=11, weights="distance", n_jobs=-1)),
            ]),
            12000,
        ),
        (
            "Decision Tree Regressor (MSE, depth=10)",
            lambda: DecisionTreeRegressor(max_depth=10, min_samples_leaf=15, random_state=42),
            35000,
        ),
        (
            "Random Forest Regressor",
            lambda: RandomForestRegressor(
                n_estimators=55, max_depth=14, min_samples_leaf=10, n_jobs=-1, random_state=42
            ),
            24000,
        ),
        (
            "Gradient Boosting Regressor",
            lambda: GradientBoostingRegressor(
                n_estimators=90, learning_rate=0.075, max_depth=5, subsample=0.80, random_state=42
            ),
            22000,
        ),
    ]

    results = []
    trained_models = {}

    for name, factory, max_rows in candidates:
        t0 = time.perf_counter()
        X_sub, y_sub = _chronological_subsample(X_train, y_train_mw, max_rows)

        tscv = TimeSeriesSplit(n_splits=3)
        cv_rmses = []
        for tr_i, va_i in tscv.split(X_sub):
            m_cv = factory()
            m_cv.fit(X_sub.iloc[tr_i], y_sub[tr_i])
            pred_va = m_cv.predict(X_sub.iloc[va_i])
            cv_rmses.append(float(np.sqrt(mean_squared_error(y_sub[va_i], pred_va))))
        cv_rmse = float(np.mean(cv_rmses))

        model = factory()
        model.fit(X_sub, y_sub)
        train_sec = round(time.perf_counter() - t0, 2)

        y_pred = np.maximum(0.0, model.predict(X_test))
        rmse_val = float(np.sqrt(mean_squared_error(y_test_mw, y_pred)))
        mae_val = float(mean_absolute_error(y_test_mw, y_pred))
        r2_val = float(r2_score(y_test_mw, y_pred))
        mape_val = float(np.mean(np.abs((y_test_mw - y_pred) / np.maximum(y_test_mw, 1.0))) * 100.0)

        # המרת תחזית MW ל-4 מצבי העומס לבדיקת התאמה למשימת החיזוי הקטגוריאלית
        pred_states = classify_load_pct_array(y_pred / test_caps)
        mapped_acc = float(accuracy_score(y_test_state, pred_states))
        mapped_f1 = float(f1_score(y_test_state, pred_states, labels=LOAD_STATES, average="macro", zero_division=0))

        rec = {
            "model_name": name,
            "task_type": "FORECAST_REGRESSION",
            "cv_metric_name": "CV_RMSE",
            "cv_score": round(cv_rmse, 2),
            "test_rmse": round(rmse_val, 2),
            "test_mae": round(mae_val, 2),
            "test_r2": round(r2_val, 4),
            "test_mape": round(mape_val, 2),
            "test_4class_accuracy": round(mapped_acc, 4),
            "test_4class_f1_macro": round(mapped_f1, 4),
            "train_time_sec": train_sec,
        }
        results.append(rec)
        trained_models[name] = model
        print(
            f"   [REG] {name:38s} | CV RMSE={cv_rmse:7.1f} | Test RMSE={rmse_val:7.1f} | "
            f"R²={r2_val:.4f} | MAPE={mape_val:.2f}% | 4-Class Acc={mapped_acc:.4f} ({train_sec}s)",
            flush=True,
        )

    # בחירה אוטומטית של מודל החיזוי הטוב ביותר (CV RMSE מינימלי)
    best_rec = min(results, key=lambda r: (r["cv_score"], r["test_rmse"]))
    best_name = best_rec["model_name"]
    for r in results:
        r["is_selected"] = 1 if r["model_name"] == best_name else 0

    return {
        "best_model_name": best_name,
        "best_model": trained_models[best_name],
        "best_metrics": best_rec,
        "leaderboard": sorted(results, key=lambda r: r["cv_score"]),
    }


def run_unsupervised_profiling(dataset: pd.DataFrame) -> dict:
    """
    למידה בלתי מונחית (Unsupervised Learning):
    הורדת ממד באמצעות PCA (2 רכיבים ראשיים) ואשכול פרופיל עומס באמצעות K-Means (k=4).
    """
    unsup_cols = [
        "load_pct",
        "temperature_c",
        "sin_hour",
        "cos_hour",
        "sin_month",
        "cos_month",
        "ramp_rate_1h",
        "rolling_std_24h",
    ]
    sample_df = dataset.sample(n=min(3000, len(dataset)), random_state=42).copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(sample_df[unsup_cols])

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_scaled)

    kmeans = KMeans(n_clusters=4, n_init=10, random_state=42)
    clusters = kmeans.fit_predict(X_scaled)

    sample_df["pc1"] = np.round(coords[:, 0], 4)
    sample_df["pc2"] = np.round(coords[:, 1], 4)
    sample_df["cluster"] = [f"Cluster {c}" for c in clusters]

    # טבלת שכיחות צולבת: אשכולות K-Means מול 4 מצבי העומס האמיתיים
    crosstab = pd.crosstab(sample_df["cluster"], sample_df["load_state"])
    for st in LOAD_STATES:
        if st not in crosstab.columns:
            crosstab[st] = 0
    crosstab = crosstab[LOAD_STATES]

    viz_cols = ["pc1", "pc2", "cluster", "load_state", "load_pct", "hour", "temperature_c"]
    return {
        "explained_variance_ratio": [round(float(v), 4) for v in pca.explained_variance_ratio_],
        "total_variance_explained": round(float(pca.explained_variance_ratio_.sum()), 4),
        "kmeans_inertia": round(float(kmeans.inertia_), 2),
        "crosstab": crosstab.to_dict(),
        "sample_points": sample_df[viz_cols].head(1800).to_dict(orient="records"),
    }


def persist_evaluations_to_db(db_path: str, clf_board: list, reg_board: list):
    """שמירת טבלת ההשוואה המלאה של מודלי ML1 במסד הנתונים GC2.db."""
    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        cur.execute("DELETE FROM ml_model_evaluations;")

        for r in clf_board:
            secondary = {
                "test_accuracy": r["test_accuracy"],
                "test_f1_weighted": r["test_f1_weighted"],
                "test_precision_macro": r["test_precision_macro"],
                "test_recall_macro": r["test_recall_macro"],
                "critical_recall": r["critical_recall"],
                "test_roc_auc": r["test_roc_auc"],
                "train_time_sec": r["train_time_sec"],
            }
            cur.execute(
                """
                INSERT INTO ml_model_evaluations (
                    task_type, model_name, cv_score, test_primary_metric,
                    metric_name, secondary_metrics_json, is_selected
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    r["task_type"],
                    r["model_name"],
                    r["cv_score"],
                    r["test_f1_macro"],
                    "Macro-F1",
                    json.dumps(secondary),
                    r["is_selected"],
                ),
            )

        for r in reg_board:
            secondary = {
                "test_mae": r["test_mae"],
                "test_r2": r["test_r2"],
                "test_mape": r["test_mape"],
                "test_4class_accuracy": r["test_4class_accuracy"],
                "test_4class_f1_macro": r["test_4class_f1_macro"],
                "train_time_sec": r["train_time_sec"],
            }
            cur.execute(
                """
                INSERT INTO ml_model_evaluations (
                    task_type, model_name, cv_score, test_primary_metric,
                    metric_name, secondary_metrics_json, is_selected
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    r["task_type"],
                    r["model_name"],
                    r["cv_score"],
                    r["test_rmse"],
                    "RMSE_MW",
                    json.dumps(secondary),
                    r["is_selected"],
                ),
            )

        conn.commit()
    finally:
        conn.close()


def train_and_export_model(db_path: str = DB_PATH) -> dict:
    print("-> 1/5. טוען נתונים מנוקים ממסד הנתונים GC2.db...")
    raw_df = load_telemetry_data(db_path)
    print(f"   רשומות טלמטריה גולמיות: {len(raw_df):,}")

    print("-> 2/5. בונה Feature Pipeline רב-סקאלי (פיגורים, Ramp Rate, פיצ'רים מחזוריים)...")
    dataset = build_feature_pipeline(raw_df)
    print(f"   רשומות מוכנות ללמידה: {len(dataset):,}")

    # שומרים את asset_id לשימוש בפרופיל הלא-מונחה לפני One-Hot
    dataset_encoded = pd.get_dummies(dataset, columns=["asset_id"], drop_first=False)
    encoded_asset_cols = sorted([c for c in dataset_encoded.columns if c.startswith("asset_id_")])
    final_features = BASE_FEATURE_COLS + encoded_asset_cols

    dataset_encoded = dataset_encoded.sort_values("timestamp").reset_index(drop=True)
    split_idx = int(len(dataset_encoded) * 0.80)

    train_df = dataset_encoded.iloc[:split_idx].reset_index(drop=True)
    test_df = dataset_encoded.iloc[split_idx:].reset_index(drop=True)

    X_train = train_df[final_features]
    X_test = test_df[final_features]

    y_train_mw = train_df["target_load_mw"].to_numpy(dtype=float)
    y_test_mw = test_df["target_load_mw"].to_numpy(dtype=float)
    test_caps = test_df["max_capacity_mva"].to_numpy(dtype=float)

    y_train_state = train_df["target_state"].to_numpy()
    y_test_state = test_df["target_state"].to_numpy()
    y_train_idx = np.array([STATE_TO_IDX[s] for s in y_train_state], dtype=int)
    y_test_idx = np.array([STATE_TO_IDX[s] for s in y_test_state], dtype=int)

    print(f"   פיצול כרונולוגי -> Train: {len(train_df):,} | Test: {len(test_df):,}")

    print("\n-> 3/5. מריץ Model Selection & Validation לסיווג 4 מצבי עומס (ML1 Classifiers)...")
    clf_res = run_classification_benchmark(X_train, y_train_idx, X_test, y_test_idx)
    print(
        f"   ★ מסווג נבחר אוטומטית: {clf_res['best_model_name']} "
        f"(CV Macro-F1={clf_res['best_metrics']['cv_score']:.4f}, "
        f"Test Acc={clf_res['best_metrics']['test_accuracy']:.4f}, "
        f"AUC={clf_res['best_metrics']['test_roc_auc']:.4f})"
    )

    print("\n-> 4/5. מריץ Model Selection & Validation לחיזוי עומס MW + מיפוי ל-4 מחלקות (ML1 Regressors)...")
    reg_res = run_regression_benchmark(
        X_train, y_train_mw, X_test, y_test_mw, test_caps, y_test_state
    )
    print(
        f"   ★ מודל חיזוי נבחר אוטומטית: {reg_res['best_model_name']} "
        f"(CV RMSE={reg_res['best_metrics']['cv_score']:.1f} MW, "
        f"R²={reg_res['best_metrics']['test_r2']:.4f}, "
        f"4-Class Forecast Acc={reg_res['best_metrics']['test_4class_accuracy']:.4f})"
    )

    print("\n-> 5/5. מבצע ניתוח בלתי מונחה (PCA + K-Means) ושומר תוצרים...")
    unsup_res = run_unsupervised_profiling(dataset)

    os.makedirs(MODELS_DIR, exist_ok=True)
    suite_artifact = {
        "feature_names": final_features,
        "load_states": LOAD_STATES,
        "best_classifier_name": clf_res["best_model_name"],
        "best_classifier": clf_res["best_model"],
        "classifier_metrics": clf_res["best_metrics"],
        "classifier_leaderboard": clf_res["leaderboard"],
        "best_regressor_name": reg_res["best_model_name"],
        "best_regressor": reg_res["best_model"],
        "regressor_metrics": reg_res["best_metrics"],
        "regressor_leaderboard": reg_res["leaderboard"],
        "unsupervised_profiling": unsup_res,
        "train_size": len(train_df),
        "test_size": len(test_df),
    }
    joblib.dump(suite_artifact, SUITE_OUTPUT_PATH)

    # שמירה תואמת גם בשם הישן לנוחות מודולים קיימים
    legacy_artifact = {
        "model": reg_res["best_model"],
        "classifier": clf_res["best_model"],
        "feature_names": final_features,
        "metrics": {
            "r2": reg_res["best_metrics"]["test_r2"],
            "mae": reg_res["best_metrics"]["test_mae"],
            "rmse": reg_res["best_metrics"]["test_rmse"],
            "mape": reg_res["best_metrics"]["test_mape"],
            "clf_accuracy": clf_res["best_metrics"]["test_accuracy"],
            "clf_f1_macro": clf_res["best_metrics"]["test_f1_macro"],
        },
    }
    joblib.dump(legacy_artifact, LEGACY_MODEL_PATH)

    persist_evaluations_to_db(db_path, clf_res["leaderboard"], reg_res["leaderboard"])
    print(f"\n[OK] חבילת ML1 המלאה נשמרה בהצלחה בנתיב: {SUITE_OUTPUT_PATH}")
    print(f"[OK] טבלת ההשוואה נשמרה ב-SQLite בטבלה ml_model_evaluations.")
    return suite_artifact


if __name__ == "__main__":
    train_and_export_model()
