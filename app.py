import inspect
import os
import sqlite3
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Cross-version Streamlit width compatibility (supports both Streamlit <=1.48 and >=1.50)
_STRETCH = (
    {"width": "stretch"}
    if "width" in inspect.signature(st.button).parameters
    else {"use_container_width": True}
)

from alert_engine import (
    AlertEngine,
    LOAD_STATES,
    ThermalMitigationOptimizer,
    forecast_load_horizon,
)
from db_setup import init_database
from etl_pipeline import RealTimeTelemetryIngestor, run_etl
from grid_optimizer import (
    bellman_ford_shortest_paths,
    dijkstra_shortest_cost_path,
    run_dynamic_c2_optimization,
    run_sensitivity_analysis,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "data", "GC2.db")
SUITE_PATH = os.path.join(BASE_DIR, "models", "ml_suite.pkl")

STATE_COLORS = {
    "LOW": "#22c55e",
    "MEDIUM": "#38bdf8",
    "HIGH": "#f59e0b",
    "CRITICAL": "#ef4444",
    "OFFLINE": "#64748b",
}

st.set_page_config(
    page_title="Grid C2 — Power Grid Optimization & ML1 Simulator",
    layout="wide",
    initial_sidebar_state="expanded",
)


def bootstrap_system():
    """Initialize schema and seed cleaned data on first run."""
    init_database(DB_PATH)
    with sqlite3.connect(DB_PATH) as conn:
        asset_count = conn.execute("SELECT COUNT(*) FROM grid_assets").fetchone()[0]
        tel_count = conn.execute("SELECT COUNT(*) FROM asset_telemetry").fetchone()[0]
        edge_count = conn.execute("SELECT COUNT(*) FROM grid_edges").fetchone()[0]
    if asset_count == 0 or tel_count == 0 or edge_count == 0:
        run_etl("COMBINED_PJME_AEP")
        AlertEngine(DB_PATH, SUITE_PATH).run(forecast_days=7)


bootstrap_system()


# =========================================================================
# Database Access & Control Helpers
# =========================================================================

@st.cache_data(ttl=15)
def load_system_state() -> dict:
    with sqlite3.connect(DB_PATH) as conn:
        row = conn.execute(
            "SELECT operation_mode, active_dataset, active_or_model, last_update FROM system_state WHERE id = 1"
        ).fetchone()
        if row:
            return {
                "operation_mode": row[0],
                "active_dataset": row[1],
                "active_or_model": row[2],
                "last_update": row[3],
            }
    return {
        "operation_mode": "SIMULATOR",
        "active_dataset": "COMBINED_PJME_AEP",
        "active_or_model": "AUTO",
        "last_update": None,
    }


@st.cache_data(ttl=10)
def load_table(table_name: str, order_by: str = "") -> pd.DataFrame:
    sql = f"SELECT * FROM {table_name}" + (f" ORDER BY {order_by}" if order_by else "")
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query(sql, conn)


@st.cache_data(ttl=10)
def load_latest_telemetry_all() -> pd.DataFrame:
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query(
            """
            SELECT t1.asset_id, t1.timestamp, t1.load_mw, t1.load_pct, t1.load_state,
                   t1.temperature_c, t1.humidity_pct
            FROM asset_telemetry t1
            INNER JOIN (
                SELECT asset_id, MAX(timestamp) AS max_ts
                FROM asset_telemetry
                GROUP BY asset_id
            ) t2 ON t1.asset_id = t2.asset_id AND t1.timestamp = t2.max_ts
            """,
            conn,
        )


@st.cache_data(ttl=10)
def load_recent_telemetry(asset_id: str, limit: int = 240) -> pd.DataFrame:
    query = """
        SELECT t.timestamp, t.load_mw, t.load_pct, t.load_state,
               t.temperature_c, t.humidity_pct,
               COALESCE(t.data_quality, 'VALID') AS data_quality,
               a.max_capacity_mva
        FROM asset_telemetry t
        JOIN grid_assets a ON t.asset_id = a.asset_id
        WHERE t.asset_id = ?
        ORDER BY t.timestamp DESC
        LIMIT ?
    """
    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql_query(query, conn, params=[asset_id, limit])
    if not df.empty:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.sort_values("timestamp").reset_index(drop=True)
    return df


@st.cache_data(ttl=10)
def load_active_shifts() -> pd.DataFrame:
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query(
            """
            SELECT action_id, timestamp, source_asset_id, target_asset_id, mw_amount
            FROM control_actions
            WHERE is_active = 1 AND action_type = 'LOAD_SHIFT'
            """,
            conn,
        )


@st.cache_resource
def load_ml_suite():
    """Load the ML1 model suite (4-class classifier, forecaster, leaderboards, PCA/K-Means)."""
    try:
        if os.path.exists(SUITE_PATH):
            return joblib.load(SUITE_PATH)
    except Exception:
        pass

    try:
        from train_model import train_and_export_model
        return train_and_export_model(DB_PATH)
    except Exception as exc:
        st.sidebar.error(f"Error loading/training ML1 suite: {exc}")
        return None


def clear_caches():
    st.cache_data.clear()


def apply_control_recalculation():
    ingestor = RealTimeTelemetryIngestor(DB_PATH)
    ingestor.recalculate_latest_tick()
    run_dynamic_c2_optimization(DB_PATH, requested_model="AUTO", persist_to_db=True)
    AlertEngine(DB_PATH, SUITE_PATH).run(forecast_days=7)


def step_simulation_tick(load_multiplier: float = 1.0, temp_delta: float = 0.0):
    ingestor = RealTimeTelemetryIngestor(DB_PATH)
    ingestor.step_simulation_hour(load_multiplier=load_multiplier, temp_delta=temp_delta)
    run_dynamic_c2_optimization(DB_PATH, requested_model="AUTO", persist_to_db=True)
    AlertEngine(DB_PATH, SUITE_PATH).run(forecast_days=7)


def update_node_status(asset_id: str, new_status: str, note: str):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("UPDATE grid_assets SET status = ? WHERE asset_id = ?", (new_status, asset_id))
        act_type = "RESTORE_ASSET" if new_status == "OPERATIONAL" else "TRIP_ASSET"
        conn.execute(
            "INSERT INTO control_actions (action_type, source_asset_id, operator_note, is_active) VALUES (?, ?, ?, 1)",
            (act_type, asset_id, note),
        )
        conn.commit()


def update_edge_config(edge_id: str, status: str, direction_mode: str, capacity_mw: float, transfer_cost: float):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            UPDATE grid_edges
            SET status = ?, direction_mode = ?, capacity_mw = ?, transfer_cost = ?
            WHERE edge_id = ?
            """,
            (status, direction_mode, float(capacity_mw), float(transfer_cost), edge_id),
        )
        conn.execute(
            """
            INSERT INTO control_actions (action_type, source_asset_id, operator_note, is_active)
            VALUES ('EDGE_CONTROL', ?, ?, 1)
            """,
            (edge_id, f"status={status}, dir={direction_mode}, u={capacity_mw}, c_ij={transfer_cost}"),
        )
        conn.commit()


def execute_load_shift(source_id: str, target_id: str, mw_amount: float):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO control_actions (action_type, source_asset_id, target_asset_id, mw_amount, operator_note, is_active)
            VALUES ('LOAD_SHIFT', ?, ?, ?, 'Operator-initiated load shift', 1)
            """,
            (source_id, target_id, float(mw_amount)),
        )
        conn.commit()


def cancel_load_shift(action_id: int):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("UPDATE control_actions SET is_active = 0 WHERE action_id = ?", (action_id,))
        conn.commit()


def toggle_component_status(comp_id: str, new_status: str):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("UPDATE grid_components SET status = ? WHERE component_id = ?", (new_status, comp_id))
        conn.commit()


def recharge_component(comp_id: str):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "UPDATE grid_components SET available_mw = capacity_mw, energy_mwh = max_energy_mwh, status = 'STANDBY' WHERE component_id = ?",
            (comp_id,),
        )
        conn.commit()


def acknowledge_alert(alert_id: int):
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "UPDATE alerts SET is_acknowledged = 1, resolved_timestamp = ? WHERE alert_id = ?",
            (now_str, alert_id),
        )
        conn.commit()


def add_new_grid_edge(edge_id: str, u: str, v: str, cap: float, cost: float, dmode: str):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO grid_edges
            (edge_id, node_u, node_v, capacity_mw, transfer_cost, direction_mode, status, current_flow_mw)
            VALUES (?, ?, ?, ?, ?, ?, 'OPERATIONAL', 0.0)
            """,
            (edge_id, u, v, float(cap), float(cost), dmode),
        )
        conn.commit()


# =========================================================================
# Load Grid State & Sidebar Controls
# =========================================================================

sys_state = load_system_state()
assets_df = load_table("grid_assets", "asset_id")
edges_df = load_table("grid_edges", "edge_id")
components_df = load_table("grid_components", "component_id")
latest_tel_df = load_latest_telemetry_all()
alerts_df = load_table("alerts", "is_acknowledged ASC, timestamp DESC LIMIT 60")
ml_suite = load_ml_suite()

st.sidebar.header("C2 Simulator Controls")

selected_asset_id = st.sidebar.selectbox(
    "Select Monitored Node / Substation:",
    options=assets_df["asset_id"].tolist(),
    format_func=lambda x: f"{x} ({assets_df.loc[assets_df['asset_id'] == x, 'region'].values[0]} | {assets_df.loc[assets_df['asset_id'] == x, 'status'].values[0]})",
)
selected_asset = assets_df[assets_df["asset_id"] == selected_asset_id].iloc[0]

st.sidebar.subheader("Optimization & What-If Scenario")
or_mode_choice = st.sidebar.selectbox(
    "Operations Research Model Mode:",
    options=["AUTO", "MIN_COST_FLOW_LP", "MILP_UNIT_COMMITMENT", "MAX_FLOW_MIN_CUT", "MST_RESTORATION"],
    format_func=lambda m: {
        "AUTO": "AUTO — Dynamic Model Switching",
        "MIN_COST_FLOW_LP": "Min-Cost Flow (LP + Duality)",
        "MILP_UNIT_COMMITMENT": "MILP Unit Commitment (Branch & Bound)",
        "MAX_FLOW_MIN_CUT": "Max-Flow / Min-Cut (Edmonds-Karp)",
        "MST_RESTORATION": "MST Restoration (Kruskal & Prim)",
    }[m],
)
demand_scale = st.sidebar.slider("Grid Demand Multiplier (Stress Test):", 0.85, 1.50, 1.00, 0.05)
temp_stress = st.sidebar.slider("Ambient Heat Stress (ΔT °C):", 0.0, 10.0, 0.0, 0.5)
forecast_days = st.sidebar.slider("ML1 Forecast Horizon (Days):", 2, 14, 7, 1)
horizon_hours = forecast_days * 24

st.sidebar.divider()
st.sidebar.subheader("Simulation Step & Raw Dataset")
if st.sidebar.button("Advance Simulation (+1h)", **_STRETCH):
    step_simulation_tick(load_multiplier=demand_scale, temp_delta=temp_stress)
    clear_caches()
    st.rerun()

dataset_options = ["COMBINED_PJME_AEP", "PJME_hourly.csv", "AEP_hourly.csv"]
curr_ds = sys_state.get("active_dataset", "COMBINED_PJME_AEP")
ds_choice = st.sidebar.selectbox(
    "Raw Dataset for ETL Cleaning:",
    options=dataset_options,
    index=dataset_options.index(curr_ds) if curr_ds in dataset_options else 0,
)
if st.sidebar.button("Clean & Reload Dataset (ETL)", **_STRETCH):
    with st.spinner("Running ETL cleaning, graph seeding, and optimization..."):
        run_etl(ds_choice)
        run_dynamic_c2_optimization(DB_PATH, requested_model="AUTO", persist_to_db=True)
        AlertEngine(DB_PATH, SUITE_PATH).run(forecast_days=7)
    clear_caches()
    st.rerun()

if st.sidebar.button("Retrain & Benchmark ML1 Models", **_STRETCH):
    with st.spinner("Running ML1 Model Selection & Validation benchmark..."):
        from train_model import train_and_export_model
        train_and_export_model(DB_PATH)
    st.cache_resource.clear()
    clear_caches()
    st.rerun()

# Run dynamic OR optimization for the current grid state
or_out = run_dynamic_c2_optimization(
    DB_PATH,
    requested_model=or_mode_choice,
    demand_scale=demand_scale,
    persist_to_db=False,
)
primary_or = or_out["primary"]
topo_diag = or_out["topology"]

# =========================================================================
# Header & Top KPI Row
# =========================================================================

st.title("Power Grid C2 Simulator — Operations Research & ML1")
st.caption(
    f"Active Dataset: `{sys_state.get('active_dataset')}` | "
    f"Grid Timestamp: `{or_out['grid_timestamp']}` | "
    f"Graph: {len(assets_df)} nodes, {len(edges_df)} edges (undirected default with transfer cost c_ij)"
)

k1, k2, k3, k4, k5 = st.columns(5)
op_nodes_cnt = len(topo_diag["operational_nodes"])
op_edges_cnt = len(edges_df[edges_df["status"] == "OPERATIONAL"])
forced_cnt = len(edges_df[edges_df["direction_mode"] != "UNDIRECTED"])
k1.metric(
    "Grid Topology G=(V,E)",
    f"{op_nodes_cnt}/{len(assets_df)} Nodes",
    f"{op_edges_cnt}/{len(edges_df)} Lines ({forced_cnt} forced dir)",
)

worst_st = or_out["worst_load_state"]
k2.metric(
    "Peak Load Regime",
    worst_st,
    f"Served {primary_or.get('total_served_mw', 0):,.0f} / {primary_or.get('total_demand_mw', 0):,.0f} MW",
)

k3.metric(
    "Active OR Model",
    or_out["chosen_model"],
    f"Cost: ${primary_or.get('total_cost', 0):,.0f}",
)

if ml_suite:
    clf_f1 = ml_suite["classifier_metrics"]["test_f1_macro"]
    reg_r2 = ml_suite["regressor_metrics"]["test_r2"]
    k4.metric("Selected ML1 Models", f"F1={clf_f1:.3f} | R²={reg_r2:.3f}", "Auto-Selected")
else:
    k4.metric("ML1 Models", "Not Loaded")

pending_alerts = int(len(alerts_df[alerts_df["is_acknowledged"] == 0])) if not alerts_df.empty else 0
avail_res = float(components_df[~components_df["status"].isin(["OFFLINE", "DEPLETED"])]["available_mw"].sum()) if not components_df.empty else 0.0
k5.metric("Open Alerts / Reserves", f"{pending_alerts} Open", f"{avail_res:,.0f} MW Available")

st.divider()

# =========================================================================
# 4 Main Workspace Tabs
# =========================================================================

tab_map, tab_ml, tab_or, tab_ctrl = st.tabs([
    "C2 Grid Map & Optimal Flow",
    "Machine Learning (ML1 — 4-Class & Forecasting)",
    "Operations Research, Duality & Dynamic Switching",
    "Graph Control, ETL Audit & SQL Logs",
])


# -------------------------------------------------------------------------
# Tab 1: C2 Grid Map & Optimal Flow
# -------------------------------------------------------------------------
with tab_map:
    if primary_or.get("load_shed_mw", 0.0) > 0:
        st.error(f"**C2 Decision ({or_out['chosen_model']}):** {or_out['switch_reason']}\n\n-> {primary_or.get('summary', '')}")
    elif worst_st in ("HIGH", "CRITICAL") or not topo_diag["is_connected"]:
        st.warning(f"**C2 Decision ({or_out['chosen_model']}):** {or_out['switch_reason']}\n\n-> {primary_or.get('summary', '')}")
    else:
        st.success(f"**C2 Decision ({or_out['chosen_model']}):** {or_out['switch_reason']}\n\n-> {primary_or.get('summary', '')}")

    col_geo, col_node = st.columns([2.2, 1.0])

    with col_geo:
        st.subheader("Power Grid Topology — Optimal Flows, Bottlenecks & 4 Load States")
        asset_coords = {
            r["asset_id"]: (float(r["latitude"]), float(r["longitude"]), r["name"])
            for _, r in assets_df.iterrows()
        }
        edge_flows = primary_or.get("edge_flows", {})
        bottlenecks_set = set(primary_or.get("bottleneck_edges", []))

        fig_map = go.Figure()

        # Draw transmission edges (E)
        mid_lats, mid_lons, mid_texts, mid_hovers, mid_colors = [], [], [], [], []
        for _, erow in edges_df.iterrows():
            eid = erow["edge_id"]
            u, v = erow["node_u"], erow["node_v"]
            if u not in asset_coords or v not in asset_coords:
                continue
            lat_u, lon_u, _ = asset_coords[u]
            lat_v, lon_v, _ = asset_coords[v]

            ef = edge_flows.get(eid)
            is_off = erow["status"] != "OPERATIONAL"
            is_bn = eid in bottlenecks_set
            is_forced = erow["direction_mode"] != "UNDIRECTED"

            if is_off:
                l_color, l_width, l_dash = "#64748b", 2, "dot"
                flow_str = "OFFLINE"
            elif is_bn:
                l_color, l_width, l_dash = "#ef4444", 5, "solid"
                flow_str = f"{ef['abs_flow_mw']:,.0f}/{ef['capacity_mw']:,.0f} MW ({ef['utilization_pct']:.0f}%)" if ef else "SATURATED"
            elif is_forced:
                l_color, l_width, l_dash = "#c084fc", 3.5, "dash"
                flow_str = f"{ef['abs_flow_mw']:,.0f}/{ef['capacity_mw']:,.0f} MW" if ef else "FORCED"
            else:
                l_color, l_width, l_dash = "#38bdf8", 3, "solid"
                flow_str = f"{ef['abs_flow_mw']:,.0f}/{ef['capacity_mw']:,.0f} MW" if ef else "0 MW"

            fig_map.add_trace(go.Scattergeo(
                lat=[lat_u, lat_v],
                lon=[lon_u, lon_v],
                mode="lines",
                line=dict(width=l_width, color=l_color, dash=l_dash),
                hoverinfo="skip",
                showlegend=False,
            ))

            mid_lats.append((lat_u + lat_v) / 2.0)
            mid_lons.append((lon_u + lon_v) / 2.0)
            mid_colors.append(l_color)
            mid_texts.append(f"{eid}" if is_bn or is_forced or is_off else "")
            dir_txt = ef["direction"] if ef else f"{u} <-> {v}"
            sp_txt = f"${ef.get('shadow_price', 0):.2f}/MW" if ef else "$0.00"
            mid_hovers.append(
                f"<b>Line {eid}</b> ({erow['direction_mode']})<br>"
                f"Flow Direction: {dir_txt}<br>"
                f"Flow / Capacity: {flow_str}<br>"
                f"Transfer Cost c_ij: ${float(erow['transfer_cost']):.2f}/MWh<br>"
                f"Capacity Shadow Price: {sp_txt}"
            )

        fig_map.add_trace(go.Scattergeo(
            lat=mid_lats,
            lon=mid_lons,
            mode="markers+text",
            marker=dict(size=7, color=mid_colors, symbol="diamond"),
            text=mid_texts,
            textposition="bottom center",
            textfont=dict(size=9, color="#fca5a5"),
            hovertext=mid_hovers,
            hoverinfo="text",
            showlegend=False,
        ))

        # Draw grid nodes (V) colored by 4 load regimes
        latest_map = latest_tel_df.set_index("asset_id").to_dict(orient="index") if not latest_tel_df.empty else {}
        node_disp = primary_or.get("node_dispatch", {})
        shadow_nodes = primary_or.get("shadow_prices_nodes", {})

        n_lats, n_lons, n_colors, n_texts, n_hovers, n_sizes = [], [], [], [], [], []
        for _, row in assets_df.iterrows():
            aid = row["asset_id"]
            tel = latest_map.get(aid, {})
            load_mw = float(tel.get("load_mw", 0.0)) * demand_scale
            cap = float(row["max_capacity_mva"])
            load_pct = load_mw / cap if cap > 0 else 0.0

            if row["status"] != "OPERATIONAL":
                st_code = "OFFLINE"
            elif load_pct >= float(row["critical_threshold_pct"]):
                st_code = "CRITICAL"
            elif load_pct >= float(row["medium_threshold_pct"]):
                st_code = "HIGH"
            elif load_pct >= float(row["low_threshold_pct"]):
                st_code = "MEDIUM"
            else:
                st_code = "LOW"

            n_lats.append(float(row["latitude"]))
            n_lons.append(float(row["longitude"]))
            n_colors.append(STATE_COLORS[st_code])
            n_sizes.append(22 if aid == selected_asset_id else 17)
            n_texts.append(f"{aid}<br>{st_code} ({load_pct*100:.0f}%)")

            nd = node_disp.get(aid, {})
            lmp = shadow_nodes.get(aid, 0.0)
            n_hovers.append(
                f"<b>{row['name']}</b> ({aid}) [{row['region']}]<br>"
                f"Node Type: {row['node_type']}<br>"
                f"Load State: <b>{st_code}</b> ({load_pct*100:.1f}%)<br>"
                f"Demand: {load_mw:,.0f} MW | Local Gen: {nd.get('generation_mw', 0):,.0f} MW<br>"
                f"Nodal Shadow Price (LMP): ${lmp:.2f}/MWh"
            )

        fig_map.add_trace(go.Scattergeo(
            lat=n_lats,
            lon=n_lons,
            mode="markers+text",
            marker=dict(size=n_sizes, color=n_colors, line=dict(width=2, color="#ffffff"), opacity=0.96),
            text=n_texts,
            textposition="top center",
            textfont=dict(color="#f8fafc", size=11),
            hovertext=n_hovers,
            hoverinfo="text",
            showlegend=False,
        ))

        fig_map.update_geos(
            scope="usa",
            resolution=50,
            showcoastlines=True,
            coastlinecolor="#475569",
            showland=True,
            landcolor="#1e293b",
            showlakes=True,
            lakecolor="#0f172a",
            showsubunits=True,
            subunitcolor="#64748b",
            bgcolor="#0f172a",
            center=dict(lat=float(assets_df["latitude"].mean()), lon=float(assets_df["longitude"].mean())),
            projection_scale=4.7,
        )
        fig_map.update_layout(
            margin=dict(l=0, r=0, t=0, b=0),
            height=380,
            paper_bgcolor="#0f172a",
            template="plotly_dark",
        )
        st.plotly_chart(fig_map, **_STRETCH)
        st.caption(
            "Node Legend: Green=LOW (<55%) | Blue=MEDIUM (55-70%) | Amber=HIGH (70-82%) | Red=CRITICAL (>=82%) | Gray=OFFLINE  •  "
            "Edge Legend: Blue=Bidirectional | Purple Dashed=Forced Direction | Thick Red=Saturated Bottleneck"
        )

    with col_node:
        st.markdown(f"### {selected_asset['name']}")
        sel_tel_df = load_recent_telemetry(selected_asset_id, limit=240)
        sel_lat_t = float(sel_tel_df["temperature_c"].iloc[-1]) if not sel_tel_df.empty else 22.0
        eff_temp = sel_lat_t + temp_stress
        derating_pct = ThermalMitigationOptimizer.calculate_thermal_derating_pct(eff_temp)
        eff_cap = ThermalMitigationOptimizer.get_effective_capacity(float(selected_asset["max_capacity_mva"]), eff_temp)
        sel_lmp = primary_or.get("shadow_prices_nodes", {}).get(selected_asset_id, 0.0)
        sel_nd = primary_or.get("node_dispatch", {}).get(selected_asset_id, {})

        st.caption(
            f"`{selected_asset_id}` | Region: `{selected_asset['region']}` | Type: `{selected_asset['node_type']}` | "
            f"Effective Temp: `{eff_temp:.1f}°C`"
        )
        c1, c2 = st.columns(2)
        c1.metric("Nominal Capacity", f"{float(selected_asset['max_capacity_mva']):,.0f} MVA")
        c2.metric(
            "Effective Capacity",
            f"{eff_cap:,.0f} MVA",
            delta=f"-{derating_pct:.1f}% thermal" if derating_pct > 0 else None,
            delta_color="inverse",
        )

        c3, c4 = st.columns(2)
        c3.metric("Local Gen / Cap", f"{sel_nd.get('generation_mw', 0):,.0f} / {float(selected_asset['gen_capacity_mw']):,.0f} MW")
        c4.metric("Nodal LMP", f"${sel_lmp:.2f}/MWh")

        st.markdown(
            f"**4-Class Thresholds:** LOW `<{int(selected_asset['low_threshold_pct']*100)}%` | "
            f"MED `<{int(selected_asset['medium_threshold_pct']*100)}%` | "
            f"HIGH `<{int(selected_asset['critical_threshold_pct']*100)}%` | "
            f"CRIT `>={int(selected_asset['critical_threshold_pct']*100)}%`"
        )

        dj = or_out["dijkstra_reroute"]
        if dj.get("reachable") and len(dj.get("path", [])) >= 2:
            st.info(
                f"**Cheapest Reroute Path (Dijkstra):**\n"
                f"`{' -> '.join(dj['path'])}`\n"
                f"Cumulative Cost: **${dj['cost']:.2f}/MWh** | Path Bottleneck: **{dj['bottleneck_mw']:,.0f} MW**"
            )

        node_comps = components_df[components_df["asset_id"] == selected_asset_id]
        if not node_comps.empty:
            st.markdown("**Connected BESS / Reserve Units:**")
            for _, comp in node_comps.iterrows():
                st.caption(
                    f"• `{comp['component_id']}` ({comp['component_type']}): "
                    f"{comp['available_mw']:,.0f} MW | Startup ${comp['startup_cost']:,.0f} [{comp['status']}]"
                )

    st.divider()
    st.subheader("Transmission Line Optimal Flows (Flow f_ij, Transfer Cost c_ij & Shadow Price)")
    if edge_flows:
        ef_df = pd.DataFrame(list(edge_flows.values()))
        cols_show = [
            c for c in ["edge_id", "direction", "direction_mode", "abs_flow_mw", "capacity_mw", "utilization_pct", "transfer_cost", "shadow_price"]
            if c in ef_df.columns
        ]
        st.dataframe(ef_df[cols_show].sort_values("utilization_pct", ascending=False), **_STRETCH, hide_index=True)

    st.divider()
    st.subheader("C2 Alerts Console (ML1 + Operations Research)")
    if alerts_df.empty:
        st.info("No active alerts.")
    else:
        a_tbl, a_ctrl = st.columns([3.2, 1.0])
        with a_tbl:
            show_a_cols = [
                c for c in ["alert_id", "asset_id", "timestamp", "alert_type", "load_state", "severity", "message", "recommended_action", "is_acknowledged"]
                if c in alerts_df.columns
            ]
            st.dataframe(
                alerts_df[show_a_cols],
                **_STRETCH,
                hide_index=True,
                column_config={
                    "is_acknowledged": st.column_config.CheckboxColumn("Ack", disabled=True),
                    "recommended_action": st.column_config.TextColumn("Recommended C2 Action", width="large"),
                },
            )
        with a_ctrl:
            unack = alerts_df[alerts_df["is_acknowledged"] == 0]
            if not unack.empty:
                aid_sel = st.selectbox(
                    "Select Alert to Acknowledge:",
                    options=unack["alert_id"].tolist(),
                    format_func=lambda x: f"#{x} ({unack.loc[unack['alert_id'] == x, 'asset_id'].values[0]})",
                )
                if st.button("Acknowledge Alert", **_STRETCH):
                    acknowledge_alert(int(aid_sel))
                    clear_caches()
                    st.rerun()
            else:
                st.success("All alerts acknowledged.")


# -------------------------------------------------------------------------
# Tab 2: Machine Learning (ML1 — Model Selection, 4-Class & Unsupervised)
# -------------------------------------------------------------------------
with tab_ml:
    if not ml_suite:
        st.warning("ML1 suite is not trained yet. Click 'Retrain & Benchmark ML1 Models' in the sidebar.")
    else:
        st.success(
            f"**Auto-Selected Best ML1 Models (Model Selection & Validation):**\n"
            f"• **Best 4-Class Load State Classifier:** `{ml_suite['best_classifier_name']}` "
            f"(CV Macro-F1 = `{ml_suite['classifier_metrics']['cv_score']:.4f}`, "
            f"Test Accuracy = `{ml_suite['classifier_metrics']['test_accuracy']:.4f}`, "
            f"CRITICAL Recall = `{ml_suite['classifier_metrics']['critical_recall']:.4f}`, "
            f"OvR ROC-AUC = `{ml_suite['classifier_metrics']['test_roc_auc']:.4f}`)\n"
            f"• **Best Load Forecaster (MW + 4-Class Mapping):** `{ml_suite['best_regressor_name']}` "
            f"(CV RMSE = `{ml_suite['regressor_metrics']['cv_score']:.1f} MW`, "
            f"R² = `{ml_suite['regressor_metrics']['test_r2']:.4f}`, "
            f"MAPE = `{ml_suite['regressor_metrics']['test_mape']:.2f}%`, "
            f"4-Class Forecast Acc = `{ml_suite['regressor_metrics']['test_4class_accuracy']:.4f}`)"
        )

        st.subheader("1. Built-in Model Selection & Validation (TimeSeriesSplit CV + Chronological Test)")
        m_col1, m_col2 = st.columns(2)
        with m_col1:
            st.markdown("**Task A: 4-Class Load State Classification (LOW / MEDIUM / HIGH / CRITICAL)**")
            clf_df = pd.DataFrame(ml_suite["classifier_leaderboard"])[
                ["is_selected", "model_name", "cv_score", "test_accuracy", "test_f1_macro", "critical_recall", "test_roc_auc", "train_time_sec"]
            ].rename(columns={
                "is_selected": "Best",
                "model_name": "ML1 Model",
                "cv_score": "CV Macro-F1",
                "test_accuracy": "Test Acc",
                "test_f1_macro": "Test F1",
                "critical_recall": "Crit Recall",
                "test_roc_auc": "ROC-AUC",
                "train_time_sec": "Time (s)",
            })
            clf_df["Best"] = clf_df["Best"].map({1: "★", 0: ""})
            st.dataframe(clf_df, **_STRETCH, hide_index=True)

        with m_col2:
            st.markdown("**Task B: Load Forecasting (MW) + 4-Class State Forecast Accuracy**")
            reg_df = pd.DataFrame(ml_suite["regressor_leaderboard"])[
                ["is_selected", "model_name", "cv_score", "test_rmse", "test_mae", "test_r2", "test_mape", "test_4class_accuracy"]
            ].rename(columns={
                "is_selected": "Best",
                "model_name": "ML1 Model",
                "cv_score": "CV RMSE",
                "test_rmse": "Test RMSE",
                "test_mae": "MAE",
                "test_r2": "R²",
                "test_mape": "MAPE%",
                "test_4class_accuracy": "4-Class Acc",
            })
            reg_df["Best"] = reg_df["Best"].map({1: "★", 0: ""})
            st.dataframe(reg_df, **_STRETCH, hide_index=True)

        d_col1, d_col2 = st.columns(2)
        with d_col1:
            st.markdown(f"**Confusion Matrix — `{ml_suite['best_classifier_name']}`**")
            cm = np.array(ml_suite["classifier_metrics"]["confusion_matrix"])
            fig_cm = go.Figure(data=go.Heatmap(
                z=cm,
                x=LOAD_STATES,
                y=LOAD_STATES,
                text=cm,
                texttemplate="%{text:,}",
                colorscale="Blues",
            ))
            fig_cm.update_layout(
                xaxis_title="Predicted State",
                yaxis_title="Actual State",
                template="plotly_dark",
                height=340,
                margin=dict(l=20, r=20, t=20, b=20),
            )
            st.plotly_chart(fig_cm, **_STRETCH)

        with d_col2:
            st.markdown(f"**Multi-Class OvR ROC Curves — `{ml_suite['best_classifier_name']}`**")
            fig_roc = go.Figure()
            for cls_name, rdata in ml_suite["classifier_metrics"].get("roc_curves", {}).items():
                fig_roc.add_trace(go.Scatter(
                    x=rdata["fpr"],
                    y=rdata["tpr"],
                    mode="lines",
                    name=f"{cls_name} (AUC={rdata['auc']:.3f})",
                    line=dict(color=STATE_COLORS[cls_name], width=2.5),
                ))
            fig_roc.add_trace(go.Scatter(
                x=[0, 1], y=[0, 1], mode="lines",
                line=dict(color="#64748b", dash="dash"),
                name="Random (AUC=0.500)",
            ))
            fig_roc.update_layout(
                xaxis_title="False Positive Rate",
                yaxis_title="True Positive Rate",
                template="plotly_dark",
                height=340,
                margin=dict(l=20, r=20, t=20, b=20),
            )
            st.plotly_chart(fig_roc, **_STRETCH)

        st.divider()
        st.subheader(f"2. Multi-Day Load & 4-Class State Forecast — `{selected_asset_id}` ({forecast_days} Days Ahead)")
        sel_tel_ml = load_recent_telemetry(selected_asset_id, limit=240)
        if not sel_tel_ml.empty and selected_asset["status"] == "OPERATIONAL":
            fc_df = forecast_load_horizon(
                asset_id=selected_asset_id,
                asset_df=sel_tel_ml,
                max_capacity_mva=float(selected_asset["max_capacity_mva"]),
                model=ml_suite["best_regressor"],
                classifier=ml_suite["best_classifier"],
                feature_names=ml_suite["feature_names"],
                horizon_hours=horizon_hours,
                temp_offset=temp_stress,
                medium_t=float(selected_asset["low_threshold_pct"]),
                high_t=float(selected_asset["medium_threshold_pct"]),
                critical_t=float(selected_asset["critical_threshold_pct"]),
            )

            cap_mva = float(selected_asset["max_capacity_mva"])
            low_mw = cap_mva * float(selected_asset["low_threshold_pct"])
            med_mw = cap_mva * float(selected_asset["medium_threshold_pct"])
            crit_mw = cap_mva * float(selected_asset["critical_threshold_pct"])

            counts = fc_df["predicted_state"].value_counts().to_dict() if not fc_df.empty else {}
            sc1, sc2, sc3, sc4 = st.columns(4)
            sc1.metric("LOW Hours", f"{counts.get('LOW', 0)}h")
            sc2.metric("MEDIUM Hours", f"{counts.get('MEDIUM', 0)}h")
            sc3.metric("HIGH Hours", f"{counts.get('HIGH', 0)}h")
            sc4.metric("CRITICAL Hours", f"{counts.get('CRITICAL', 0)}h")

            fig_fc = go.Figure()
            fig_fc.add_trace(go.Scatter(
                x=sel_tel_ml["timestamp"].iloc[-120:],
                y=sel_tel_ml["load_mw"].iloc[-120:],
                mode="lines",
                name="Historical Load (Last 5 Days)",
                line=dict(color="#94a3b8", width=2),
            ))
            if not fc_df.empty:
                fig_fc.add_trace(go.Scatter(
                    x=fc_df["timestamp"],
                    y=fc_df["predicted_load_mw"],
                    mode="lines+markers",
                    name=f"Forecast ({ml_suite['best_regressor_name']})",
                    line=dict(color="#e2e8f0", width=2),
                    marker=dict(
                        size=5,
                        color=[STATE_COLORS[s] for s in fc_df["predicted_state"]],
                    ),
                    hovertext=[
                        f"{r['timestamp']}<br>Forecast: {r['predicted_load_mw']:,.0f} MW ({r['predicted_load_pct']*100:.1f}%)<br>"
                        f"Predicted State: <b>{r['predicted_state']}</b> | P(CRITICAL)={r['prob_CRITICAL']*100:.0f}%"
                        for _, r in fc_df.iterrows()
                    ],
                    hoverinfo="text",
                ))

            fig_fc.add_hline(y=low_mw, line_dash="dot", line_color="#22c55e", annotation_text=f"LOW/MED ({low_mw:,.0f} MW)")
            fig_fc.add_hline(y=med_mw, line_dash="dot", line_color="#f59e0b", annotation_text=f"MED/HIGH ({med_mw:,.0f} MW)")
            fig_fc.add_hline(y=crit_mw, line_dash="dash", line_color="#ef4444", annotation_text=f"CRITICAL ({crit_mw:,.0f} MW)")

            fig_fc.update_layout(
                xaxis_title="Timestamp",
                yaxis_title="Load (MW)",
                template="plotly_dark",
                height=360,
                hovermode="x unified",
                margin=dict(l=20, r=20, t=30, b=20),
            )
            st.plotly_chart(fig_fc, **_STRETCH)

            if not fc_df.empty:
                fig_prob = go.Figure()
                for st_name in LOAD_STATES:
                    fig_prob.add_trace(go.Scatter(
                        x=fc_df["timestamp"],
                        y=fc_df[f"prob_{st_name}"] * 100.0,
                        mode="lines",
                        stackgroup="one",
                        name=st_name,
                        line=dict(color=STATE_COLORS[st_name], width=1),
                    ))
                fig_prob.update_layout(
                    title=f"Forecasted 4-Class Probabilities ({ml_suite['best_classifier_name']})",
                    xaxis_title="Timestamp",
                    yaxis_title="Probability (%)",
                    yaxis=dict(range=[0, 100]),
                    template="plotly_dark",
                    height=260,
                    margin=dict(l=20, r=20, t=40, b=20),
                )
                st.plotly_chart(fig_prob, **_STRETCH)

        st.divider()
        st.subheader("3. Unsupervised Load Profiling (PCA Dimensionality Reduction + K-Means k=4)")
        unsup = ml_suite.get("unsupervised_profiling", {})
        if unsup and unsup.get("sample_points"):
            u_df = pd.DataFrame(unsup["sample_points"])
            u_col1, u_col2 = st.columns([2, 1])
            with u_col1:
                color_by = st.radio(
                    "Color PCA Projection By:",
                    options=["load_state", "cluster"],
                    format_func=lambda x: "True 4 Load States" if x == "load_state" else "K-Means Clusters (k=4)",
                    horizontal=True,
                )
                fig_pca = go.Figure()
                for grp_val, grp_df in u_df.groupby(color_by):
                    fig_pca.add_trace(go.Scatter(
                        x=grp_df["pc1"],
                        y=grp_df["pc2"],
                        mode="markers",
                        name=str(grp_val),
                        marker=dict(
                            size=5,
                            opacity=0.75,
                            color=STATE_COLORS.get(grp_val) if color_by == "load_state" else None,
                        ),
                    ))
                evr = unsup.get("explained_variance_ratio", [0.0, 0.0])
                fig_pca.update_layout(
                    xaxis_title=f"PC1 ({evr[0]*100:.1f}% explained variance)",
                    yaxis_title=f"PC2 ({evr[1]*100:.1f}% explained variance)",
                    template="plotly_dark",
                    height=350,
                    margin=dict(l=20, r=20, t=20, b=20),
                )
                st.plotly_chart(fig_pca, **_STRETCH)
            with u_col2:
                st.metric("Explained Variance (PC1+PC2)", f"{unsup.get('total_variance_explained', 0)*100:.1f}%")
                st.metric("K-Means Inertia", f"{unsup.get('kmeans_inertia', 0):,.0f}")
                st.markdown("**K-Means Clusters vs. True 4 Load States:**")
                ct_df = pd.DataFrame(unsup["crosstab"])
                st.dataframe(ct_df, **_STRETCH)


# -------------------------------------------------------------------------
# Tab 3: Operations Research, Duality, Sensitivity & Graph Algorithms
# -------------------------------------------------------------------------
with tab_or:
    st.subheader("Operations Research Model Comparison & Dynamic Switching")
    all_m = or_out["all_models"]
    comp_rows = []
    for m_key, m_res in all_m.items():
        served_val = m_res.get("total_served_mw", np.nan)
        cost_val = m_res.get("total_cost", m_res.get("kruskal_cost", np.nan))
        comp_rows.append({
            "Active": "★" if m_key == or_out["chosen_model"] else "",
            "Model": m_key,
            "Status": m_res.get("status", "OK"),
            "Demand (MW)": float(m_res.get("total_demand_mw", primary_or.get("total_demand_mw", 0.0))),
            "Served (MW)": float(served_val) if pd.notna(served_val) else np.nan,
            "Load Shed (MW)": float(m_res.get("load_shed_mw", 0.0)),
            "Cost ($)": float(cost_val) if pd.notna(cost_val) else np.nan,
            "Decision Summary": m_res.get("summary", ""),
        })
    st.dataframe(pd.DataFrame(comp_rows), **_STRETCH, hide_index=True)

    st.divider()
    st.subheader("Duality & Shadow Prices (Nodal LMP & Line Capacity Marginal Value)")
    lp_res = all_m["MIN_COST_FLOW_LP"]
    sh_c1, sh_c2 = st.columns(2)
    with sh_c1:
        sp_nodes = lp_res.get("shadow_prices_nodes", {})
        if sp_nodes:
            sp_n_df = pd.DataFrame([
                {"Node": k, "Nodal Shadow Price LMP ($/MWh)": v}
                for k, v in sp_nodes.items()
            ]).sort_values("Nodal Shadow Price LMP ($/MWh)", ascending=False)
            fig_lmp = go.Figure(go.Bar(
                x=sp_n_df["Node"],
                y=sp_n_df["Nodal Shadow Price LMP ($/MWh)"],
                marker_color="#38bdf8",
                text=[f"${v:.1f}" for v in sp_n_df["Nodal Shadow Price LMP ($/MWh)"]],
                textposition="outside",
            ))
            fig_lmp.update_layout(
                title="Marginal Cost per +1 MW Nodal Demand (π_v)",
                template="plotly_dark",
                height=310,
                margin=dict(l=20, r=20, t=40, b=20),
            )
            st.plotly_chart(fig_lmp, **_STRETCH)
    with sh_c2:
        sp_edges = lp_res.get("shadow_prices_edges", {})
        sp_e_df = pd.DataFrame([
            {
                "Transmission Line": eid,
                "Marginal Savings per +1 MW Cap ($/MW)": sp,
                "Saturated Bottleneck": "Yes" if eid in lp_res.get("bottleneck_edges", []) else "No",
            }
            for eid, sp in sp_edges.items()
        ]).sort_values("Marginal Savings per +1 MW Cap ($/MW)", ascending=False)
        st.markdown("**Edge Capacity Shadow Prices (μ_ij — economic value of +1 MW expansion):**")
        st.dataframe(sp_e_df, **_STRETCH, hide_index=True)

    st.divider()
    st.subheader("Sensitivity Analysis (RHS Demand Scaling: 85% to 160%)")
    sens_df = run_sensitivity_analysis(or_out["grid_obj"])
    fig_sens = go.Figure()
    fig_sens.add_trace(go.Scatter(
        x=sens_df["demand_scale_pct"],
        y=sens_df["operating_cost_usd"],
        mode="lines+markers",
        name="Total Operating Cost ($)",
        line=dict(color="#38bdf8", width=3),
    ))
    fig_sens.add_trace(go.Bar(
        x=sens_df["demand_scale_pct"],
        y=sens_df["load_shed_mw"],
        name="Load Shedding (MW)",
        marker_color="rgba(239, 68, 68, 0.7)",
        yaxis="y2",
    ))
    fig_sens.update_layout(
        xaxis_title="Grid Demand Level (% of Current Load)",
        yaxis=dict(title="Operating Cost ($)"),
        yaxis2=dict(title="Load Shedding (MW)", overlaying="y", side="right"),
        template="plotly_dark",
        height=330,
        margin=dict(l=20, r=20, t=20, b=20),
        legend=dict(orientation="h", y=1.08),
    )
    st.plotly_chart(fig_sens, **_STRETCH)
    st.dataframe(sens_df, **_STRETCH, hide_index=True)

    st.divider()
    st.subheader("Graph Algorithms (BFS/DFS, Dijkstra, Bellman-Ford, Kruskal/Prim MST, Edmonds-Karp)")
    g_col1, g_col2 = st.columns(2)
    with g_col1:
        st.markdown("**1. Connectivity & Topological Redundancy (BFS & DFS):**")
        st.write(
            f"• Connectivity: **{'Connected Grid' if topo_diag['is_connected'] else 'ISLANDING DETECTED!'}** "
            f"({topo_diag['num_components']} connected component(s))"
        )
        st.write(
            f"• Cycle Redundancy (DFS): **{'Backup cycles present (N-1 loop)' if topo_diag['has_redundant_cycles'] else 'Radial tree — no backup cycles!'}**"
        )
        st.write(f"• Connected Components: `{topo_diag['connected_components']}`")

        mst_res = all_m["MST_RESTORATION"]
        st.markdown("**2. Minimum Spanning Tree Grid Restoration (Kruskal & Prim):**")
        st.info(mst_res["summary"])
        if mst_res.get("mst_edges"):
            st.dataframe(pd.DataFrame(mst_res["mst_edges"]), **_STRETCH, hide_index=True)

    with g_col2:
        st.markdown("**3. Minimum-Cost Reroute Path Inspector (Dijkstra vs. Bellman-Ford):**")
        op_list = topo_diag["operational_nodes"]
        if len(op_list) >= 2:
            p_c1, p_c2 = st.columns(2)
            src_n = p_c1.selectbox("Source Node:", op_list, index=0, key="path_src")
            tgt_n = p_c2.selectbox("Target Node:", op_list, index=min(1, len(op_list) - 1), key="path_tgt")
            use_rebate = st.checkbox("Apply negative congestion rebate on GEN-EAST-01 -> TX-ROANOKE-04 (Bellman-Ford test)")

            dj_custom = dijkstra_shortest_cost_path(or_out["grid_obj"], src_n, tgt_n)
            rebates = {("GEN-EAST-01", "TX-ROANOKE-04"): 8.0} if use_rebate else None
            bf_custom = bellman_ford_shortest_paths(or_out["grid_obj"], src_n, congestion_rebate=rebates)

            st.write(
                f"• **Dijkstra** (c_ij >= 0): `{' -> '.join(dj_custom['path'])}` | "
                f"Cost: **${dj_custom['cost']:.2f}/MWh** | Bottleneck: `{dj_custom['bottleneck_mw']:,.0f} MW`"
            )
            if bf_custom["has_negative_cycle"]:
                st.error("Bellman-Ford detected a negative-weight cycle in the directed graph!")
            else:
                bf_p = bf_custom["paths"].get(tgt_n, [])
                bf_d = bf_custom["distances"].get(tgt_n, float("inf"))
                st.write(
                    f"• **Bellman-Ford** {'(with congestion rebate)' if use_rebate else ''}: `{' -> '.join(bf_p)}` | "
                    f"Cost: **${bf_d:.2f}/MWh**"
                )

        mf_res = all_m["MAX_FLOW_MIN_CUT"]
        st.markdown("**4. Max-Flow / Min-Cut Bottleneck Analysis (Edmonds-Karp):**")
        st.caption(mf_res["summary"])
        if mf_res.get("min_cut_arcs"):
            st.dataframe(pd.DataFrame(mf_res["min_cut_arcs"]), **_STRETCH, hide_index=True)


# -------------------------------------------------------------------------
# Tab 4: Graph Control, Forced Edge Direction, ETL Audit & SQL Logs
# -------------------------------------------------------------------------
with tab_ctrl:
    st.subheader("1. Node (V) & Transmission Edge (E) Controls — Forced Direction & c_ij Tuning")
    ctrl1, ctrl2 = st.columns(2)

    with ctrl1:
        st.markdown("**Node Breaker Control (Trip / Restore):**")
        brk_aid = st.selectbox("Select Node:", assets_df["asset_id"].tolist(), key="ctrl_node")
        curr_n_st = assets_df.loc[assets_df["asset_id"] == brk_aid, "status"].values[0]
        st.write(f"Current status of `{brk_aid}`: **{curr_n_st}**")
        nb1, nb2 = st.columns(2)
        if nb1.button("Trip Node (OFFLINE)", disabled=(curr_n_st != "OPERATIONAL"), **_STRETCH):
            update_node_status(brk_aid, "OFFLINE", "Operator-initiated N-1 contingency trip")
            apply_control_recalculation()
            clear_caches()
            st.rerun()
        if nb2.button("Restore Node (OPERATIONAL)", disabled=(curr_n_st == "OPERATIONAL"), **_STRETCH):
            update_node_status(brk_aid, "OPERATIONAL", "Operator restored node to service")
            apply_control_recalculation()
            clear_caches()
            st.rerun()

        st.divider()
        st.markdown("**Manual Load Shifting:**")
        op_ids = assets_df[assets_df["status"] == "OPERATIONAL"]["asset_id"].tolist()
        if len(op_ids) >= 2:
            sh_src = st.selectbox("Source Node:", op_ids, key="sh_src")
            sh_tgt = st.selectbox("Target Node:", [a for a in op_ids if a != sh_src], key="sh_tgt")
            sh_mw = st.number_input("Power to Shift (MW):", 100.0, 6000.0, 500.0, 100.0)
            if st.button("Execute Load Shift", **_STRETCH):
                execute_load_shift(sh_src, sh_tgt, sh_mw)
                apply_control_recalculation()
                clear_caches()
                st.rerun()

        active_shifts = load_active_shifts()
        if not active_shifts.empty:
            st.markdown("**Active Load Shifts:**")
            for _, sh in active_shifts.iterrows():
                sc_a, sc_b = st.columns([3, 1])
                sc_a.caption(f"• `{sh['source_asset_id']}` -> `{sh['target_asset_id']}`: **{sh['mw_amount']:,.0f} MW**")
                if sc_b.button("Cancel", key=f"can_{sh['action_id']}"):
                    cancel_load_shift(int(sh["action_id"]))
                    apply_control_recalculation()
                    clear_caches()
                    st.rerun()

    with ctrl2:
        st.markdown("**Transmission Edge Control (Trip Line, Force Direction, Edit c_ij / u_ij):**")
        sel_eid = st.selectbox(
            "Select Transmission Line (Edge):",
            edges_df["edge_id"].tolist(),
            format_func=lambda x: (
                f"{x}: {edges_df.loc[edges_df['edge_id'] == x, 'node_u'].values[0]} <-> "
                f"{edges_df.loc[edges_df['edge_id'] == x, 'node_v'].values[0]} "
                f"[{edges_df.loc[edges_df['edge_id'] == x, 'direction_mode'].values[0]}]"
            ),
        )
        erow = edges_df[edges_df["edge_id"] == sel_eid].iloc[0]
        e_status = st.selectbox("Line Status:", ["OPERATIONAL", "OFFLINE"], index=0 if erow["status"] == "OPERATIONAL" else 1)
        dir_opts = ["UNDIRECTED", "FORCED_U_TO_V", "FORCED_V_TO_U"]
        e_dir = st.selectbox(
            "Edge Direction Constraint (Default: Undirected):",
            dir_opts,
            index=dir_opts.index(erow["direction_mode"]) if erow["direction_mode"] in dir_opts else 0,
            format_func=lambda d: {
                "UNDIRECTED": f"Bidirectional ({erow['node_u']} <-> {erow['node_v']})",
                "FORCED_U_TO_V": f"Forced {erow['node_u']} -> {erow['node_v']}",
                "FORCED_V_TO_U": f"Forced {erow['node_v']} -> {erow['node_u']}",
            }[d],
        )
        ec1, ec2 = st.columns(2)
        e_cap = ec1.number_input("Capacity u_ij (MW):", 500.0, 20000.0, float(erow["capacity_mw"]), 500.0)
        e_cost = ec2.number_input("Transfer Cost c_ij ($/MWh):", 0.5, 50.0, float(erow["transfer_cost"]), 0.5)
        if st.button("Apply Edge Update & Re-Optimize", **_STRETCH):
            update_edge_config(sel_eid, e_status, e_dir, e_cap, e_cost)
            run_dynamic_c2_optimization(DB_PATH, requested_model="AUTO", persist_to_db=True)
            clear_caches()
            st.rerun()

        with st.expander("Add New Transmission Edge to Graph"):
            with st.form("add_edge_form"):
                ne_id = st.text_input("Edge ID:", value="E-CUSTOM-01")
                nu = st.selectbox("Node u:", assets_df["asset_id"].tolist(), index=0)
                nv = st.selectbox("Node v:", assets_df["asset_id"].tolist(), index=min(1, len(assets_df) - 1))
                ncap = st.number_input("Capacity u_ij (MW):", 500.0, 15000.0, 4500.0, 500.0)
                ncost = st.number_input("Transfer Cost c_ij ($/MWh):", 0.5, 30.0, 5.0, 0.5)
                if st.form_submit_button("Add Edge"):
                    if nu != nv and ne_id.strip():
                        add_new_grid_edge(ne_id.strip(), nu, nv, ncap, ncost, "UNDIRECTED")
                        clear_caches()
                        st.rerun()

    st.divider()
    st.subheader("2. BESS Storage & Spinning Reserve Dispatch")
    if not components_df.empty:
        for _, comp in components_df.iterrows():
            rc1, rc2, rc3, rc4 = st.columns([2.2, 2.5, 1.1, 1.2])
            rc1.markdown(f"**{comp['name']}** (`{comp['component_id']}`)")
            rc2.markdown(
                f"Node: `{comp['asset_id']}` | Available: **{comp['available_mw']:,.0f} MW** | "
                f"Startup: `${comp['startup_cost']:,.0f}` | Marginal: `${comp['dispatch_cost']:.0f}/MWh`"
            )
            rc3.markdown(f"Status: `{comp['status']}`")
            if comp["status"] == "STANDBY":
                if rc4.button("Dispatch", key=f"c_on_{comp['component_id']}"):
                    toggle_component_status(comp["component_id"], "ACTIVE_DISCHARGE")
                    apply_control_recalculation()
                    clear_caches()
                    st.rerun()
            elif comp["status"] == "DEPLETED":
                if rc4.button("Recharge", key=f"c_re_{comp['component_id']}"):
                    recharge_component(comp["component_id"])
                    apply_control_recalculation()
                    clear_caches()
                    st.rerun()
            else:
                if rc4.button("Standby", key=f"c_off_{comp['component_id']}"):
                    toggle_component_status(comp["component_id"], "STANDBY")
                    apply_control_recalculation()
                    clear_caches()
                    st.rerun()

    st.divider()
    st.subheader("3. Data Quality Audit (ETL) & Optimization History (SQLite GC2.db)")
    db_c1, db_c2 = st.columns(2)
    with db_c1:
        st.markdown("**Raw Dataset Cleaning Audit (`etl_audit_log`):**")
        audit_df = load_table("etl_audit_log", "audit_id DESC LIMIT 10")
        st.dataframe(audit_df, **_STRETCH, hide_index=True)
    with db_c2:
        st.markdown("**Operations Research Decision Log (`optimization_runs`):**")
        opt_runs_df = load_table("optimization_runs", "run_id DESC LIMIT 15")
        st.dataframe(opt_runs_df, **_STRETCH, hide_index=True)
