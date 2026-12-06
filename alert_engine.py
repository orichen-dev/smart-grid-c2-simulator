import os
import sqlite3
import joblib
import numpy as np
import pandas as pd

from grid_optimizer import run_dynamic_c2_optimization

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "data", "GC2.db")
SUITE_PATH = os.path.join(BASE_DIR, "models", "ml_suite.pkl")

LOAD_STATES = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
STATE_RANK = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}
STATE_LABELS = {
    "LOW": "LOW",
    "MEDIUM": "MEDIUM",
    "HIGH": "HIGH",
    "CRITICAL": "CRITICAL",
}
STATE_HEB = STATE_LABELS  # Backward-compatible alias


def classify_load_pct(
    load_pct: float,
    medium_t: float = 0.55,
    high_t: float = 0.70,
    critical_t: float = 0.82,
) -> str:
    if load_pct >= critical_t:
        return "CRITICAL"
    if load_pct >= high_t:
        return "HIGH"
    if load_pct >= medium_t:
        return "MEDIUM"
    return "LOW"


def forecast_load_horizon(
    asset_id: str,
    asset_df: pd.DataFrame,
    max_capacity_mva: float,
    model,
    feature_names: list,
    classifier=None,
    horizon_hours: int = 168,
    temp_offset: float = 0.0,
    outage_extra_load_mw: float = 0.0,
    medium_t: float = 0.55,
    high_t: float = 0.70,
    critical_t: float = 0.82,
) -> pd.DataFrame:
    """
    פונקציית חיזוי וסיווג אוטו-רגרסיבית אחודה (Single Source of Truth) עבור מנוע ההתראות ודשבורד השו"ב.
    מפיקה לכל שעה באופק:
    - תחזית עומס רציפה (predicted_load_mw, predicted_load_pct) ממודל הרגרסיה הנבחר מ-ML1.
    - סיווג חזוי ל-4 מצבי עומס (LOW / MEDIUM / HIGH / CRITICAL) + הסתברויות מחלקה ממודל הסיווג הנבחר מ-ML1.
    """
    if model is None or not feature_names or asset_df is None or len(asset_df) < 169:
        return pd.DataFrame()

    df_sorted = asset_df.sort_values("timestamp").copy()
    df_sorted["timestamp"] = pd.to_datetime(df_sorted["timestamp"])

    load_vals = list(df_sorted["load_mw"].astype(float).values)
    last_ts = df_sorted["timestamp"].iloc[-1]
    base_hum = float(df_sorted["humidity_pct"].iloc[-1])

    future_timestamps = pd.date_range(last_ts + pd.Timedelta(hours=1), periods=horizon_hours, freq="h")
    asset_one_hot = {
        col: (1 if col.replace("asset_id_", "") == asset_id else 0)
        for col in feature_names
        if col.startswith("asset_id_")
    }

    results = []
    for ts in future_timestamps:
        hour = ts.hour
        dow = ts.dayofweek
        month = ts.month
        doy = ts.dayofyear
        is_wknd = int(dow in [5, 6])

        sin_hour = np.sin(2 * np.pi * hour / 24.0)
        cos_hour = np.cos(2 * np.pi * hour / 24.0)
        sin_month = np.sin(2 * np.pi * month / 12.0)
        cos_month = np.cos(2 * np.pi * month / 12.0)

        sim_temp = (
            15.0
            + 10.0 * np.sin(2 * np.pi * (doy - 105) / 365.0)
            + 3.5 * np.sin(2 * np.pi * (hour - 9) / 24.0)
            + temp_offset
        )

        lag_1h = load_vals[-1]
        lag_2h = load_vals[-2]
        lag_24h = load_vals[-24]
        lag_168h = load_vals[-168]
        ramp_1h = lag_1h - lag_2h

        win24 = load_vals[-24:]
        rolling_24h = float(np.mean(win24))
        rolling_std_24h = float(np.std(win24, ddof=1)) if len(win24) > 1 else 0.0
        rolling_168h = float(np.mean(load_vals[-168:]))

        features = {
            "hour": hour,
            "day_of_week": dow,
            "month": month,
            "is_weekend": is_wknd,
            "sin_hour": sin_hour,
            "cos_hour": cos_hour,
            "sin_month": sin_month,
            "cos_month": cos_month,
            "temperature_c": sim_temp,
            "humidity_pct": base_hum,
            "lag_1h": lag_1h,
            "lag_2h": lag_2h,
            "lag_24h": lag_24h,
            "lag_168h": lag_168h,
            "ramp_rate_1h": ramp_1h,
            "rolling_mean_24h": rolling_24h,
            "rolling_std_24h": rolling_std_24h,
            "rolling_mean_168h": rolling_168h,
            "lag_1h_pct": lag_1h / max_capacity_mva,
            "max_capacity_mva": max_capacity_mva,
            **asset_one_hot,
        }

        vec = pd.DataFrame([features])[feature_names]
        pred_mw = max(0.0, float(model.predict(vec)[0])) + outage_extra_load_mw
        pred_pct = pred_mw / max_capacity_mva
        reg_state = classify_load_pct(pred_pct, medium_t, high_t, critical_t)

        prob_map = {"LOW": 0.0, "MEDIUM": 0.0, "HIGH": 0.0, "CRITICAL": 0.0}
        if classifier is not None:
            proba = classifier.predict_proba(vec)[0]
            clf_idx = int(np.argmax(proba))
            clf_state = LOAD_STATES[clf_idx]
            for i, st in enumerate(LOAD_STATES):
                prob_map[st] = round(float(proba[i]), 4)
        else:
            clf_state = reg_state
            prob_map[reg_state] = 1.0

        # בתרחיש חירום עם תוספת עומס מלאכותית לוקחים את המצב המחמיר יותר
        final_state = reg_state if (outage_extra_load_mw > 0 and STATE_RANK[reg_state] > STATE_RANK[clf_state]) else clf_state

        load_vals.append(pred_mw)
        results.append({
            "timestamp": ts,
            "predicted_load_mw": round(pred_mw, 2),
            "predicted_load_pct": round(pred_pct, 4),
            "predicted_state": final_state,
            "clf_state": clf_state,
            "reg_state": reg_state,
            "prob_LOW": prob_map["LOW"],
            "prob_MEDIUM": prob_map["MEDIUM"],
            "prob_HIGH": prob_map["HIGH"],
            "prob_CRITICAL": prob_map["CRITICAL"],
            "temperature_c": round(sim_temp, 2),
        })

    return pd.DataFrame(results)


class ThermalMitigationOptimizer:
    """
    מנגנון עזר תרמי לחישוב Derating בעקות חום גבוהות ומתן המלצת הקלת עומס משלימה
    לצד החלטות האופטימיזציה הגרפית (grid_optimizer.py).
    """

    @staticmethod
    def calculate_thermal_derating_pct(temp_c: float) -> float:
        if temp_c <= 25.0:
            return 0.0
        if temp_c <= 35.0:
            return round((temp_c - 25.0) * 1.0, 2)
        return round(10.0 + (temp_c - 35.0) * 1.5, 2)

    @classmethod
    def get_effective_capacity(cls, nominal_mva: float, temp_c: float) -> float:
        derating_pct = cls.calculate_thermal_derating_pct(temp_c)
        return nominal_mva * max(0.50, 1.0 - (derating_pct / 100.0))

    @classmethod
    def recommend_mitigation_plan(
        cls,
        target_asset: dict,
        target_forecast_df: pd.DataFrame,
        all_assets_df: pd.DataFrame,
        all_forecasts_map: dict,
        components_df: pd.DataFrame,
        current_temp_c: float,
        current_load_mw: float,
    ) -> dict:
        aid = target_asset["asset_id"]
        nominal_cap = float(target_asset["max_capacity_mva"])
        crit_pct = float(target_asset["critical_threshold_pct"])
        warn_pct = float(target_asset.get("medium_threshold_pct", target_asset["warning_threshold_pct"]))

        curr_eff_cap = cls.get_effective_capacity(nominal_cap, current_temp_c)
        curr_safe_limit = curr_eff_cap * crit_pct
        ood_factor = 1.15 if current_temp_c > 40.0 else 1.0
        curr_adjusted_load = current_load_mw * ood_factor
        curr_deficit_mw = max(0.0, curr_adjusted_load - curr_safe_limit)

        duration_hours = 0
        peak_deficit_mw = curr_deficit_mw
        end_timestamp = None

        if target_forecast_df is not None and not target_forecast_df.empty:
            breach_hours = []
            for _, f_row in target_forecast_df.iterrows():
                f_temp = float(f_row["temperature_c"])
                f_eff_cap = cls.get_effective_capacity(nominal_cap, f_temp)
                f_safe_limit = f_eff_cap * crit_pct
                f_ood = 1.15 if f_temp > 40.0 else 1.0
                f_load = float(f_row["predicted_load_mw"]) * f_ood
                deficit = f_load - f_safe_limit

                if deficit > 0:
                    breach_hours.append(f_row["timestamp"])
                    peak_deficit_mw = max(peak_deficit_mw, deficit)
                elif breach_hours:
                    break

            if breach_hours:
                duration_hours = len(breach_hours) + (1 if curr_deficit_mw > 0 else 0)
                end_timestamp = breach_hours[-1]
            elif curr_deficit_mw > 0:
                duration_hours = 1

        is_heat_stressed = (
            current_temp_c >= 25.0
            and (peak_deficit_mw > 0 or (curr_adjusted_load / curr_eff_cap) >= warn_pct)
        )

        if not is_heat_stressed:
            return {
                "is_stressed": False,
                "asset_id": aid,
                "effective_capacity_mva": round(curr_eff_cap, 1),
                "derating_pct": cls.calculate_thermal_derating_pct(current_temp_c),
                "peak_deficit_mw": 0.0,
                "duration_hours": 0,
                "until_timestamp": None,
                "actions": [],
            }

        required_relief_mw = round(
            peak_deficit_mw if peak_deficit_mw > 0 else max(150.0, curr_adjusted_load - (curr_eff_cap * (crit_pct - 0.03))),
            1,
        )
        duration_hours = max(1, duration_hours)
        remaining_mw = required_relief_mw
        actions = []

        local_comps = components_df[
            (components_df["asset_id"] == aid) & (~components_df["status"].isin(["OFFLINE", "DEPLETED"]))
        ] if not components_df.empty else pd.DataFrame()

        for _, comp in local_comps.iterrows():
            if remaining_mw <= 0:
                break
            avail_mw = float(comp["available_mw"])
            if avail_mw <= 0:
                continue
            raw_energy = comp.get("energy_mwh") if "energy_mwh" in comp else None
            avail_energy_mwh = float(raw_energy) if pd.notna(raw_energy) and float(raw_energy) > 0 else avail_mw * 4.0
            dispatch_mw = round(min(remaining_mw, avail_mw, avail_energy_mwh), 1)
            max_bess_hours = int(avail_energy_mwh // dispatch_mw) if comp["component_type"] == "BESS" else duration_hours
            action_duration = min(duration_hours, max(1, max_bess_hours))

            if action_duration >= duration_hours:
                remaining_mw = round(remaining_mw - dispatch_mw, 1)

            actions.append({
                "step": len(actions) + 1,
                "action_code": "DISPATCH_BESS" if comp["component_type"] == "BESS" else "ACTIVATE_RESERVE",
                "action_label": "Discharge BESS Storage" if comp["component_type"] == "BESS" else "Activate Spinning Reserve",
                "component_id": comp["component_id"],
                "target_location": f"{aid} ({comp['name']})",
                "mw_amount": dispatch_mw,
                "duration_hours": action_duration,
                "until_timestamp": end_timestamp.strftime("%d/%m %H:%M") if end_timestamp else f"+{action_duration}h",
                "rationale": f"Local relief of {dispatch_mw:,.0f} MW for {action_duration} hours.",
            })

        neighbor_candidates = []
        for _, other in all_assets_df.iterrows():
            oid = other["asset_id"]
            if oid == aid or other["status"] != "OPERATIONAL":
                continue
            o_cap = float(other["max_capacity_mva"])
            o_warn = float(other.get("medium_threshold_pct", other["warning_threshold_pct"]))
            o_fc = all_forecasts_map.get(oid)
            if o_fc is not None and not o_fc.empty:
                window_fc = o_fc.iloc[:duration_hours]
                min_headroom = min(
                    cls.get_effective_capacity(o_cap, float(r["temperature_c"])) * o_warn - float(r["predicted_load_mw"])
                    for _, r in window_fc.iterrows()
                )
            else:
                min_headroom = cls.get_effective_capacity(o_cap, current_temp_c) * 0.20
            if min_headroom > 100.0:
                neighbor_candidates.append((oid, other["name"], round(min_headroom, 1)))

        neighbor_candidates.sort(key=lambda x: x[2], reverse=True)
        for oid, o_name, headroom_mw in neighbor_candidates:
            if remaining_mw <= 0:
                break
            shift_mw = round(min(remaining_mw, headroom_mw), 1)
            actions.append({
                "step": len(actions) + 1,
                "action_code": "LOAD_SHIFT",
                "action_label": "Shift Load to Neighboring Substation",
                "target_asset_id": oid,
                "target_location": f"{oid} — {o_name}",
                "mw_amount": shift_mw,
                "duration_hours": duration_hours,
                "until_timestamp": end_timestamp.strftime("%d/%m %H:%M") if end_timestamp else f"+{duration_hours}h",
                "rationale": f"Safe thermal headroom of {headroom_mw:,.0f} MW available across the load window.",
            })
            remaining_mw = round(remaining_mw - shift_mw, 1)

        if remaining_mw > 0:
            actions.append({
                "step": len(actions) + 1,
                "action_code": "ADD_COMPONENT",
                "action_label": "Add Reserve Unit / Controlled Load Shedding",
                "target_asset_id": aid,
                "target_location": f"Substation {aid} ({target_asset['name']})",
                "mw_amount": remaining_mw,
                "duration_hours": duration_hours,
                "until_timestamp": end_timestamp.strftime("%d/%m %H:%M") if end_timestamp else f"+{duration_hours}h",
                "rationale": f"Residual deficit of {remaining_mw:,.0f} MW beyond available capacity.",
            })

        return {
            "is_stressed": True,
            "asset_id": aid,
            "asset_name": target_asset["name"],
            "effective_capacity_mva": round(curr_eff_cap, 1),
            "derating_pct": cls.calculate_thermal_derating_pct(current_temp_c),
            "ood_safety_applied": current_temp_c > 40.0,
            "peak_deficit_mw": required_relief_mw,
            "duration_hours": duration_hours,
            "until_timestamp": end_timestamp.strftime("%d/%m/%Y %H:%M") if end_timestamp else f"+{duration_hours}h",
            "actions": actions,
        }


class AlertEngine:
    """
    מנוע התראות וקבלת החלטות C2 המשלב:
    1. תחזית וסיווג ל-4 משטרי עומס (מודלי ML1 הנבחרים אוטומטית).
    2. המלצות ניתוב ואופטימיזציית זרימה מבוססות חקר ביצועים (grid_optimizer.py).
    """

    def __init__(self, db_path: str = DB_PATH, suite_path: str = SUITE_PATH):
        self.db_path = db_path
        self.suite_path = suite_path
        self.suite = None
        self.regressor = None
        self.classifier = None
        self.feature_names = None
        self._load_ml_suite()

    def _load_ml_suite(self):
        needs_retrain = not os.path.exists(self.suite_path)
        if not needs_retrain:
            try:
                self.suite = joblib.load(self.suite_path)
                self.regressor = self.suite["best_regressor"]
                self.classifier = self.suite["best_classifier"]
                self.feature_names = self.suite["feature_names"]
                return
            except Exception as exc:
                print(f"! אזהרה: כשל בטעינת חבילת ML1 ({exc}). מאמן מחדש...")
                needs_retrain = True

        if needs_retrain:
            from train_model import train_and_export_model
            self.suite = train_and_export_model(self.db_path)
            self.regressor = self.suite["best_regressor"]
            self.classifier = self.suite["best_classifier"]
            self.feature_names = self.suite["feature_names"]

    def _get_db_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def fetch_recent_telemetry(self, conn: sqlite3.Connection, hours_window: int = 180) -> pd.DataFrame:
        cur = conn.cursor()
        cur.execute("SELECT MAX(timestamp) FROM asset_telemetry;")
        row = cur.fetchone()
        if not row or row[0] is None:
            return pd.DataFrame()

        max_ts = pd.to_datetime(row[0])
        start_ts = max_ts - pd.Timedelta(hours=hours_window)
        df = pd.read_sql_query(
            """
            SELECT telemetry_id, asset_id, timestamp, load_mw, load_pct, load_state,
                   temperature_c, humidity_pct, data_quality
            FROM asset_telemetry
            WHERE timestamp >= ?
            ORDER BY asset_id, timestamp ASC;
            """,
            conn,
            params=[start_ts.strftime("%Y-%m-%d %H:%M:%S")],
        )
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        return df

    def evaluate_rules(self, conn: sqlite3.Connection, forecast_days: int = 7) -> list:
        assets_df = pd.read_sql_query("SELECT * FROM grid_assets;", conn)
        components_df = pd.read_sql_query("SELECT * FROM grid_components;", conn)
        telemetry_df = self.fetch_recent_telemetry(conn)
        if telemetry_df.empty:
            return []

        or_out = run_dynamic_c2_optimization(self.db_path, requested_model="AUTO", persist_to_db=False)
        dijkstra_path = " ➔ ".join(or_out["dijkstra_reroute"].get("path", []))
        dijkstra_cost = or_out["dijkstra_reroute"].get("cost", 0.0)
        bottlenecks = or_out["primary"].get("bottleneck_edges", [])

        horizon_hours = forecast_days * 24
        forecasts_map = {}
        for _, asset in assets_df.iterrows():
            aid = asset["asset_id"]
            if asset["status"] == "OPERATIONAL":
                hist = telemetry_df[telemetry_df["asset_id"] == aid].sort_values("timestamp")
                if len(hist) >= 169:
                    forecasts_map[aid] = forecast_load_horizon(
                        asset_id=aid,
                        asset_df=hist,
                        max_capacity_mva=float(asset["max_capacity_mva"]),
                        model=self.regressor,
                        classifier=self.classifier,
                        feature_names=self.feature_names,
                        horizon_hours=horizon_hours,
                        medium_t=float(asset["low_threshold_pct"]),
                        high_t=float(asset["medium_threshold_pct"]),
                        critical_t=float(asset["critical_threshold_pct"]),
                    )

        alerts_to_insert = []
        for _, asset in assets_df.iterrows():
            aid = asset["asset_id"]
            if asset["status"] != "OPERATIONAL":
                continue

            hist = telemetry_df[telemetry_df["asset_id"] == aid].sort_values("timestamp")
            if hist.empty:
                continue

            latest = hist.iloc[-1]
            t_stamp = latest["timestamp"].strftime("%Y-%m-%d %H:%M:%S")
            curr_mw = float(latest["load_mw"])
            curr_pct = float(latest["load_pct"])
            curr_state = str(latest["load_state"])
            curr_temp = float(latest["temperature_c"])

            if curr_state in ("HIGH", "CRITICAL"):
                alerts_to_insert.append({
                    "asset_id": aid,
                    "timestamp": t_stamp,
                    "alert_type": "REALTIME_LOAD_REGIME",
                    "severity": "CRITICAL" if curr_state == "CRITICAL" else "WARNING",
                    "load_state": curr_state,
                    "message": (
                        f"Real-time {curr_state} load at {asset['name']}: "
                        f"{curr_pct * 100:.1f}% ({curr_mw:,.0f} MW). "
                        f"Active OR model: {or_out['chosen_model']}."
                    ),
                    "recommended_action": (
                        f"Cheapest reroute (Dijkstra): {dijkstra_path} (cost {dijkstra_cost:.2f} $/MWh). "
                        f"Saturated lines: {', '.join(bottlenecks) or 'None'}."
                    ),
                })

            fc_df = forecasts_map.get(aid)
            if fc_df is not None and not fc_df.empty:
                crit_rows = fc_df[fc_df["predicted_state"] == "CRITICAL"]
                high_rows = fc_df[fc_df["predicted_state"] == "HIGH"]
                if not crit_rows.empty:
                    first_c = crit_rows.iloc[0]
                    peak_c = crit_rows.loc[crit_rows["predicted_load_mw"].idxmax()]
                    hrs_until = int((first_c["timestamp"] - latest["timestamp"]).total_seconds() // 3600)
                    alerts_to_insert.append({
                        "asset_id": aid,
                        "timestamp": t_stamp,
                        "alert_type": "ML1_FORECAST_CRITICAL",
                        "severity": "CRITICAL" if hrs_until <= 48 else "WARNING",
                        "load_state": "CRITICAL",
                        "message": (
                            f"ML1 Forecast ({asset['name']}): CRITICAL load expected in {hrs_until}h "
                            f"({first_c['timestamp'].strftime('%d/%m %H:%M')}) | peak {peak_c['predicted_load_mw']:,.0f} MW "
                            f"(P(CRITICAL)={peak_c['prob_CRITICAL']*100:.0f}%)."
                        ),
                        "recommended_action": (
                            f"Pre-arm MILP / Max-Flow dispatch for {len(crit_rows)} critical hours and prepare BESS / load shifting."
                        ),
                    })
                elif not high_rows.empty:
                    first_h = high_rows.iloc[0]
                    hrs_until = int((first_h["timestamp"] - latest["timestamp"]).total_seconds() // 3600)
                    alerts_to_insert.append({
                        "asset_id": aid,
                        "timestamp": t_stamp,
                        "alert_type": "ML1_FORECAST_HIGH",
                        "severity": "WARNING",
                        "load_state": "HIGH",
                        "message": (
                            f"ML1 Forecast ({asset['name']}): HIGH load expected in {hrs_until}h "
                            f"({first_h['timestamp'].strftime('%d/%m %H:%M')}, {len(high_rows)}h total in horizon)."
                        ),
                        "recommended_action": "Continue monitoring via Min-Cost Flow LP and pre-stage MILP reserves for peak hours.",
                    })

            plan = ThermalMitigationOptimizer.recommend_mitigation_plan(
                target_asset=asset.to_dict(),
                target_forecast_df=fc_df,
                all_assets_df=assets_df,
                all_forecasts_map=forecasts_map,
                components_df=components_df,
                current_temp_c=curr_temp,
                current_load_mw=curr_mw,
            )
            if plan["is_stressed"]:
                steps_txt = " | ".join(
                    f"{a['step']}) {a['action_label']} -> {a['target_location']} ({a['mw_amount']:,.0f} MW)"
                    for a in plan["actions"]
                )
                alerts_to_insert.append({
                    "asset_id": aid,
                    "timestamp": t_stamp,
                    "alert_type": "THERMAL_STRESS",
                    "severity": "CRITICAL" if curr_temp >= 35.0 or curr_state == "CRITICAL" else "WARNING",
                    "load_state": curr_state,
                    "message": (
                        f"Thermal stress at {asset['name']} ({curr_temp:.1f}C, Derating {plan['derating_pct']}%): "
                        f"requires {plan['peak_deficit_mw']:,.0f} MW relief for {plan['duration_hours']} hours."
                    ),
                    "recommended_action": steps_txt,
                })

        return alerts_to_insert

    def persist_alerts(self, conn: sqlite3.Connection, alerts: list) -> int:
        if not alerts:
            return 0
        cur = conn.cursor()
        inserted = 0
        for a in alerts:
            cur.execute(
                "SELECT 1 FROM alerts WHERE asset_id = ? AND timestamp = ? AND alert_type = ? LIMIT 1;",
                (a["asset_id"], a["timestamp"], a["alert_type"]),
            )
            if cur.fetchone() is None:
                cur.execute(
                    """
                    INSERT INTO alerts (
                        asset_id, timestamp, alert_type, severity, load_state,
                        message, recommended_action, is_acknowledged
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 0);
                    """,
                    (
                        a["asset_id"],
                        a["timestamp"],
                        a["alert_type"],
                        a["severity"],
                        a["load_state"],
                        a["message"],
                        a["recommended_action"],
                    ),
                )
                inserted += 1
        conn.commit()
        return inserted

    def run(self, forecast_days: int = 7) -> int:
        conn = self._get_db_connection()
        try:
            alerts = self.evaluate_rules(conn, forecast_days=forecast_days)
            count = self.persist_alerts(conn, alerts)
            print(f"-> מנוע ההתראות C2: נרשמו {count} התראות חדשות (סה\"כ הוערכו {len(alerts)} אירועים).")
            return count
        finally:
            conn.close()


if __name__ == "__main__":
    engine = AlertEngine()
    engine.run(forecast_days=7)
