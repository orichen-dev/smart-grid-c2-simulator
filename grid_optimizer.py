"""
grid_optimizer.py
-----------------
מנוע מידול גרף ואופטימיזציית זרימה לרשת חשמל (C2 Decision Engine).
מבוסס על עקרונות חקר ביצועים, אופטימיזציה ומבני נתונים ואלגוריתמים:
- מידול הרשת כגרף לא-מכוון G=(V,E) עם קיבולי קשתות u_ij ועלויות העברה c_ij, ותמיכה בכפיית כיוון (Forced Direction).
- מודל 1: Min-Cost Flow LP (תכנון לינארי + Big-M + מחירי צל דואליים LMP וניתוח רגישות).
- מודל 2: Max-Flow / Min-Cut (אלגוריתם Edmonds-Karp + אלגוריתם התיוג לזיהוי צווארי בקבוק).
- מודל 3: Connectivity & Shortest-Path Rerouting (BFS לזיהוי איים, DFS לזיהוי מעגלים, Dijkstra + Bellman-Ford).
- מודל 4: MST Grid Restoration (Prim & Kruskal לשחזור שלד רשת מינימלי בעלות c_ij).
- מודל 5: MILP Unit Commitment (החלטות בינאריות 0/1 להפעלת רזרבות/סוללות עם עלויות הקמה, Branch & Bound).
- בחירה והחלפה דינמית של המידול בהתאם למצב העומס (LOW/MEDIUM/HIGH/CRITICAL) ולתקלות טופולוגיות.
"""

from collections import deque
import heapq
import sqlite3
from datetime import datetime
import numpy as np
import pandas as pd
from scipy.optimize import linprog, milp, LinearConstraint, Bounds

from db_setup import DB_PATH


BIG_M_SHED_COST = 10000.0  # קנס Big-M להשלת עומס (MW לא מסופק)


class PowerGridGraph:
    """ייצוג גרף רשת החשמל מתוך SQLite, כולל רשימות שכנויות וגרסה מכוונת לקשתות לא-מכוונות."""

    def __init__(self, assets_df: pd.DataFrame, edges_df: pd.DataFrame, components_df: pd.DataFrame, demands_map: dict):
        self.assets_df = assets_df.copy()
        self.edges_df = edges_df.copy()
        self.components_df = components_df.copy() if components_df is not None else pd.DataFrame()
        self.demands_map = {k: float(v) for k, v in demands_map.items()}

        self.nodes = self.assets_df["asset_id"].tolist()
        self.node_info = {row["asset_id"]: row.to_dict() for _, row in self.assets_df.iterrows()}
        self.operational_nodes = [
            nid for nid in self.nodes if self.node_info[nid].get("status", "OPERATIONAL") == "OPERATIONAL"
        ]

        # בניית קשתות פעילות (רק בין צמתים פעילים וקווים פעילים)
        self.active_edges = []
        for _, row in self.edges_df.iterrows():
            u, v = row["node_u"], row["node_v"]
            if (
                row.get("status", "OPERATIONAL") == "OPERATIONAL"
                and u in self.operational_nodes
                and v in self.operational_nodes
            ):
                self.active_edges.append(row.to_dict())

    def get_directed_arcs(self) -> list[dict]:
        """
        המרת קשתות לא-מכוונות לגרסה מכוונת (Directed version of an undirected graph):
        - UNDIRECTED: שתי קשתות מכוונות (u->v) ו-(v->u) עם אותו קיבול u_ij ועלות c_ij.
        - FORCED_U_TO_V: קשת אחת בלבד u->v.
        - FORCED_V_TO_U: קשת אחת בלבד v->u.
        """
        arcs = []
        for e in self.active_edges:
            u, v = e["node_u"], e["node_v"]
            cap = float(e["capacity_mw"])
            cost = float(e["transfer_cost"])
            mode = e.get("direction_mode", "UNDIRECTED")
            eid = e["edge_id"]

            if mode in ("UNDIRECTED", "FORCED_U_TO_V"):
                arcs.append({"edge_id": eid, "u": u, "v": v, "capacity": cap, "cost": cost, "sign": +1})
            if mode in ("UNDIRECTED", "FORCED_V_TO_U"):
                arcs.append({"edge_id": eid, "u": v, "v": u, "capacity": cap, "cost": cost, "sign": -1})
        return arcs

    def get_active_components_by_node(self) -> dict[str, list[dict]]:
        """רשימת רכיבי תגבור (BESS/רזרבה) זמינים בכל צומת."""
        comp_map = {nid: [] for nid in self.nodes}
        if self.components_df is None or self.components_df.empty:
            return comp_map
        for _, row in self.components_df.iterrows():
            aid = row["asset_id"]
            if aid in comp_map and row.get("status") not in ("OFFLINE", "DEPLETED"):
                avail_mw = float(row.get("available_mw", 0.0))
                energy_mwh = float(row.get("energy_mwh", avail_mw * 4.0)) if pd.notna(row.get("energy_mwh")) else avail_mw * 4.0
                usable_mw = min(avail_mw, energy_mwh)
                if usable_mw > 0:
                    d = row.to_dict()
                    d["usable_mw"] = usable_mw
                    comp_map[aid].append(d)
        return comp_map


# =========================================================================
# 1. אלגוריתמי גרפים ממבני נתונים ואלגוריתמים (BFS, DFS, Dijkstra, Bellman-Ford, MST)
# =========================================================================

def analyze_connectivity_bfs_dfs(grid: PowerGridGraph) -> dict:
    """
    ניתוח קשירות וטופולוגיה באמצעות BFS ו-DFS:
    - זיהוי רכיבי קשירות (Islanding Detection) במקרה של נפילת קו/תחנה.
    - זיהוי מעגלים (יתירות / Redundancy) באמצעות DFS.
    """
    adj = {nid: [] for nid in grid.operational_nodes}
    for e in grid.active_edges:
        u, v = e["node_u"], e["node_v"]
        adj[u].append(v)
        adj[v].append(u)

    visited = set()
    components = []
    for start in grid.operational_nodes:
        if start not in visited:
            comp = []
            q = deque([start])
            visited.add(start)
            while q:
                curr = q.popleft()
                comp.append(curr)
                for nxt in adj[curr]:
                    if nxt not in visited:
                        visited.add(nxt)
                        q.append(nxt)
            components.append(comp)

    # בדיקת מעגלים (יתירות נתיבים) ע"י DFS
    dfs_visited = set()
    has_cycle = False

    def dfs(node, parent):
        nonlocal has_cycle
        dfs_visited.add(node)
        for nbr in adj[node]:
            if nbr not in dfs_visited:
                dfs(nbr, node)
            elif nbr != parent:
                has_cycle = True

    for nid in grid.operational_nodes:
        if nid not in dfs_visited:
            dfs(nid, None)

    is_connected = len(components) <= 1 and len(grid.operational_nodes) > 0
    offline_nodes = [n for n in grid.nodes if n not in grid.operational_nodes]
    offline_edges = grid.edges_df[grid.edges_df["status"] != "OPERATIONAL"]["edge_id"].tolist()

    return {
        "is_connected": is_connected,
        "num_components": len(components),
        "components": components,
        "connected_components": components,
        "has_redundancy_cycle": has_cycle,
        "has_redundant_cycles": has_cycle,
        "operational_nodes": list(grid.operational_nodes),
        "offline_nodes": offline_nodes,
        "offline_edges": offline_edges,
    }


def dijkstra_shortest_cost_path(grid: PowerGridGraph, source: str, target: str, min_capacity: float = 1.0) -> dict:
    """
    אלגוריתם Dijkstra (עם ערמה בינארית heapq) למציאת מסלול ההולכה בעלות c_ij המינימלית
    מצומת מקור לצומת יעד על גבי קשתות בעלות קיבולת פנויה.
    """
    if source not in grid.operational_nodes or target not in grid.operational_nodes:
        return {"reachable": False, "cost": float("inf"), "path": [], "bottleneck_mw": 0.0}

    adj = {nid: [] for nid in grid.operational_nodes}
    for arc in grid.get_directed_arcs():
        if arc["capacity"] >= min_capacity:
            adj[arc["u"]].append((arc["v"], arc["cost"], arc["capacity"], arc["edge_id"]))

    dist = {nid: float("inf") for nid in grid.operational_nodes}
    parent = {nid: None for nid in grid.operational_nodes}
    edge_used = {nid: None for nid in grid.operational_nodes}
    dist[source] = 0.0

    pq = [(0.0, source)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        if u == target:
            break
        for v, cost, cap, eid in adj[u]:
            nd = d + cost
            if nd < dist[v]:
                dist[v] = nd
                parent[v] = u
                edge_used[v] = (eid, cap, cost)
                heapq.heappush(pq, (nd, v))

    if dist[target] == float("inf"):
        return {"reachable": False, "cost": float("inf"), "path": [], "edges": [], "bottleneck_mw": 0.0}

    path = []
    edges_path = []
    bottleneck = float("inf")
    curr = target
    while curr is not None:
        path.append(curr)
        if edge_used[curr] is not None:
            eid, cap, cost = edge_used[curr]
            edges_path.append({"edge_id": eid, "capacity_mw": cap, "cost": cost})
            bottleneck = min(bottleneck, cap)
        curr = parent[curr]
    path.reverse()
    edges_path.reverse()

    return {
        "reachable": True,
        "cost": round(dist[target], 3),
        "path": path,
        "edges": edges_path,
        "bottleneck_mw": round(bottleneck if bottleneck != float("inf") else 0.0, 1),
    }


def bellman_ford_shortest_paths(grid: PowerGridGraph, source: str, congestion_rebate: dict = None) -> dict:
    """
    אלגוריתם Bellman-Ford התומך במשקלים שליליים (למשל זיכוי/תמריץ לפריקת עומס בכיוון הפוך על קו רווי)
    וזיהוי מעגלים שליליים (Negative-Weight Cycles).
    """
    if source not in grid.operational_nodes:
        return {"has_negative_cycle": False, "distances": {}, "paths": {}}

    rebates = congestion_rebate or {}
    arcs = []
    for arc in grid.get_directed_arcs():
        # התאמת משקל ע"י תמריץ פריקה (יכול לייצר משקל שלילי מבוקר לבדיקת Bellman-Ford)
        w = arc["cost"] - float(rebates.get((arc["u"], arc["v"]), 0.0))
        arcs.append((arc["u"], arc["v"], w, arc["edge_id"]))

    dist = {nid: float("inf") for nid in grid.operational_nodes}
    parent = {nid: None for nid in grid.operational_nodes}
    dist[source] = 0.0

    n = len(grid.operational_nodes)
    for _ in range(n - 1):
        updated = False
        for u, v, w, _ in arcs:
            if dist[u] != float("inf") and dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
                parent[v] = u
                updated = True
        if not updated:
            break

    has_neg_cycle = False
    for u, v, w, _ in arcs:
        if dist[u] != float("inf") and dist[u] + w < dist[v] - 1e-9:
            has_neg_cycle = True
            break

    paths = {}
    for target in grid.operational_nodes:
        if dist[target] == float("inf") or has_neg_cycle:
            paths[target] = []
            continue
        p = []
        curr = target
        seen = set()
        while curr is not None and curr not in seen:
            seen.add(curr)
            p.append(curr)
            curr = parent[curr]
        p.reverse()
        paths[target] = p

    return {
        "source": source,
        "has_negative_cycle": has_neg_cycle,
        "distances": {k: (round(v, 3) if v != float("inf") else None) for k, v in dist.items()},
        "paths": paths,
    }


def solve_mst_restoration(grid: PowerGridGraph) -> dict:
    """
    שחזור שלד רשת מינימלי (Radial Backbone Restoration) בעלות העברה c_ij מינימלית:
    מריץ גם Kruskal (עם Union-Find) וגם Prim (עם ערמה בינארית) ומוודא שוויון עלות אופטימלית.
    """
    # --- Kruskal ---
    parent = {nid: nid for nid in grid.operational_nodes}
    rank = {nid: 0 for nid in grid.operational_nodes}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra == rb:
            return False
        if rank[ra] < rank[rb]:
            ra, rb = rb, ra
        parent[rb] = ra
        if rank[ra] == rank[rb]:
            rank[ra] += 1
        return True

    sorted_edges = sorted(grid.active_edges, key=lambda e: (float(e["transfer_cost"]), -float(e["capacity_mw"])))
    kruskal_edges = []
    kruskal_cost = 0.0
    for e in sorted_edges:
        if union(e["node_u"], e["node_v"]):
            kruskal_edges.append(e)
            kruskal_cost += float(e["transfer_cost"])

    # --- Prim (על כל רכיב קשירות ליצירת יער פורש מינימלי) ---
    adj = {nid: [] for nid in grid.operational_nodes}
    for e in grid.active_edges:
        u, v = e["node_u"], e["node_v"]
        adj[u].append((float(e["transfer_cost"]), v, e))
        adj[v].append((float(e["transfer_cost"]), u, e))

    visited = set()
    prim_edges = []
    prim_cost = 0.0
    for start in grid.operational_nodes:
        if start in visited:
            continue
        visited.add(start)
        heap = []
        for cost, nbr, e in adj[start]:
            heapq.heappush(heap, (cost, nbr, e["edge_id"], e))
        while heap:
            cost, nxt, _, e = heapq.heappop(heap)
            if nxt in visited:
                continue
            visited.add(nxt)
            prim_edges.append(e)
            prim_cost += cost
            for nc, nnbr, ne in adj[nxt]:
                if nnbr not in visited:
                    heapq.heappush(heap, (nc, nnbr, ne["edge_id"], ne))

    return {
        "model_used": "MST_RESTORATION",
        "status": "OPTIMAL",
        "kruskal_cost": round(kruskal_cost, 3),
        "prim_cost": round(prim_cost, 3),
        "mst_edges": [
            {
                "edge_id": e["edge_id"],
                "node_u": e["node_u"],
                "node_v": e["node_v"],
                "transfer_cost": float(e["transfer_cost"]),
                "capacity_mw": float(e["capacity_mw"]),
            }
            for e in kruskal_edges
        ],
        "num_edges_selected": len(kruskal_edges),
        "summary": (
            f"MST Backbone Restoration (Kruskal & Prim): selected {len(kruskal_edges)} lines with total edge cost "
            f"{kruskal_cost:.2f} $/MWh (Prim verification={prim_cost:.2f})."
        ),
    }


# =========================================================================
# 2. אלגוריתם זרימה מקסימלית וחתך מינימלי (Edmonds-Karp)
# =========================================================================

def solve_max_flow_min_cut(grid: PowerGridGraph, demand_scale: float = 1.0) -> dict:
    """
    מידול רשת החשמל כרשת זרימה עם מקור-על S (כושר ייצור + BESS/רזרבה) ויעד-על T (ביקושי הצמתים).
    פתרון באמצעות אלגוריתם Edmonds-Karp (Ford-Fulkerson עם BFS למסלול מוסיף קצר ביותר)
    וחילוץ החתך המינימלי (Min-Cut) לזיהוי צווארי הבקבוק ברשת.
    """
    S = "__SUPER_SOURCE__"
    T = "__SUPER_SINK__"
    all_v = [S, T] + grid.operational_nodes

    # גרף קיבולים שיוריים residual[u][v]
    residual = {u: {} for u in all_v}
    original_caps = {}

    def add_arc(u, v, cap):
        if cap <= 0:
            return
        residual[u][v] = residual[u].get(v, 0.0) + cap
        residual[v].setdefault(u, 0.0)
        original_caps[(u, v)] = original_caps.get((u, v), 0.0) + cap

    comp_map = grid.get_active_components_by_node()

    # קשתות מ-S לצמתים (כושר ייצור + תגבור זמין) ומהצמתים ל-T (ביקוש)
    total_demand = 0.0
    total_supply_cap = 0.0
    for nid in grid.operational_nodes:
        gen_cap = float(grid.node_info[nid].get("gen_capacity_mw", 0.0))
        comp_cap = sum(c["usable_mw"] for c in comp_map.get(nid, []))
        supply = gen_cap + comp_cap
        demand = max(0.0, grid.demands_map.get(nid, 0.0) * demand_scale)
        add_arc(S, nid, supply)
        add_arc(nid, T, demand)
        total_supply_cap += supply
        total_demand += demand

    # קשתות ההולכה הפנימיות (מכבד UNDIRECTED מול FORCED)
    arc_lookup = {}
    for arc in grid.get_directed_arcs():
        add_arc(arc["u"], arc["v"], arc["capacity"])
        arc_lookup[(arc["u"], arc["v"])] = arc["edge_id"]

    # Edmonds-Karp: חיפוש מסלול מוסיף קצר ביותר ב-BFS
    max_flow = 0.0
    augmentations = 0
    while True:
        parent = {S: None}
        q = deque([S])
        while q and T not in parent:
            u = q.popleft()
            for v, cap in residual[u].items():
                if v not in parent and cap > 1e-6:
                    parent[v] = u
                    q.append(v)
        if T not in parent:
            break

        # מציאת צוואר הבקבוק לאורך המסלול
        bottleneck = float("inf")
        curr = T
        while curr != S:
            prev = parent[curr]
            bottleneck = min(bottleneck, residual[prev][curr])
            curr = prev

        # עדכון הגרף השיורי
        curr = T
        while curr != S:
            prev = parent[curr]
            residual[prev][curr] -= bottleneck
            residual[curr][prev] = residual[curr].get(prev, 0.0) + bottleneck
            curr = prev

        max_flow += bottleneck
        augmentations += 1

    # אלגוריתם התיוג (Labeling): מציאת קבוצת הצמתים הנגישים מ-S בגרף השיורי -> Min-Cut (S_set, T_set)
    reachable = {S}
    q = deque([S])
    while q:
        u = q.popleft()
        for v, cap in residual[u].items():
            if v not in reachable and cap > 1e-6:
                reachable.add(v)
                q.append(v)

    min_cut_arcs = []
    bottleneck_grid_edges = []
    for (u, v), orig_cap in original_caps.items():
        if u in reachable and v not in reachable:
            arc_type = "GRID_LINE"
            label = arc_lookup.get((u, v), f"{u}->{v}")
            if u == S:
                arc_type = "GENERATION_CAP"
                label = f"Generation {v}"
            elif v == T:
                arc_type = "DEMAND_SATISFIED"
                label = f"Demand {u}"
            else:
                bottleneck_grid_edges.append(label)
            min_cut_arcs.append({
                "from": u, "to": v, "label": label,
                "arc_type": arc_type, "capacity_mw": round(orig_cap, 1),
            })

    # חישוב זרימה נטו על כל קו הולכה
    edge_flows = {}
    for e in grid.active_edges:
        u, v = e["node_u"], e["node_v"]
        f_uv = max(0.0, original_caps.get((u, v), 0.0) - residual[u].get(v, 0.0)) if (u, v) in original_caps else 0.0
        f_vu = max(0.0, original_caps.get((v, u), 0.0) - residual[v].get(u, 0.0)) if (v, u) in original_caps else 0.0
        net = round(f_uv - f_vu, 2)
        edge_flows[e["edge_id"]] = {
            "edge_id": e["edge_id"],
            "node_u": u,
            "node_v": v,
            "net_flow_mw": net,
            "abs_flow_mw": abs(net),
            "capacity_mw": float(e["capacity_mw"]),
            "utilization_pct": round(abs(net) / float(e["capacity_mw"]) * 100.0, 1),
            "transfer_cost": float(e["transfer_cost"]),
            "direction": f"{u} ➔ {v}" if net >= 0 else f"{v} ➔ {u}",
        }

    unserved = max(0.0, total_demand - max_flow)
    # תוספת ביקוש בצמתים כבויים (אם קיימים)
    offline_demand = sum(grid.demands_map.get(n, 0.0) for n in grid.nodes if n not in grid.operational_nodes)
    total_all_demand = total_demand + offline_demand

    return {
        "model_used": "MAX_FLOW_MIN_CUT",
        "status": "OPTIMAL" if unserved <= 1e-3 and offline_demand <= 1e-3 else "CONGESTED_DEFICIT",
        "total_demand_mw": round(total_all_demand, 2),
        "total_served_mw": round(max_flow, 2),
        "load_shed_mw": round(unserved + offline_demand, 2),
        "total_supply_cap_mw": round(total_supply_cap, 2),
        "augmentations": augmentations,
        "min_cut_value_mw": round(sum(a["capacity_mw"] for a in min_cut_arcs), 2),
        "min_cut_arcs": min_cut_arcs,
        "bottleneck_edges": sorted(set(bottleneck_grid_edges)),
        "reachable_nodes_S": sorted([n for n in reachable if n not in (S, T)]),
        "edge_flows": edge_flows,
        "summary": (
            f"Edmonds-Karp Max-Flow: max flow {max_flow:,.1f} MW out of {total_all_demand:,.1f} MW demand "
            f"(deficit {unserved + offline_demand:,.1f} MW, {augmentations} augmenting paths). "
            f"Min-Cut bottleneck lines: {', '.join(sorted(set(bottleneck_grid_edges))) or 'None (generation/demand limited)'}."
        ),
    }


# =========================================================================
# 3. תכנון לינארי לזרימה אופטימלית בעלות מינימלית + דואליות וניתוח רגישות
# =========================================================================

def solve_min_cost_flow_lp(grid: PowerGridGraph, demand_scale: float = 1.0, cost_overrides: dict = None) -> dict:
    """
    ניסוח ופתרון בעיית תכנון לינארי (LP) לזרימה אופטימלית בעלות מינימלית (Optimal Power Flow):
        min  sum(c_ij * f_ij) + sum(c_g * p_g) + sum(c_b * d_b) + M * sum(s_v)
        s.t. p_v + sum(d_b in v) + sum(f_in) - sum(f_out) + s_v = D_v   (שימור זרימה בכל צומת)
             0 <= f_ij <= u_ij                                           (קיבול קשתות)
             0 <= p_v <= P_v_max                                         (כושר ייצור מקומי)
             0 <= d_b <= usable_b                                        (אגירה/רזרבה)
             s_v >= 0                                                    (השלת עומס Big-M)

    מחלץ גם מחירי צל דואליים (Shadow Prices / LMP) על הצמתים ועל קשתות רוויות!
    """
    cost_overrides = cost_overrides or {}
    op_nodes = grid.operational_nodes
    node_idx = {nid: i for i, nid in enumerate(op_nodes)}
    arcs = grid.get_directed_arcs()
    comp_map = grid.get_active_components_by_node()

    active_comps = []
    for nid in op_nodes:
        for comp in comp_map.get(nid, []):
            active_comps.append(comp)

    n_nodes = len(op_nodes)
    n_arcs = len(arcs)
    n_comps = len(active_comps)

    # סידור המשתנים: [f_0..f_{A-1}, p_0..p_{N-1}, d_0..d_{C-1}, s_0..s_{N-1}]
    idx_f = 0
    idx_p = idx_f + n_arcs
    idx_d = idx_p + n_nodes
    idx_s = idx_d + n_comps
    total_vars = idx_s + n_nodes

    if n_nodes == 0:
        return {
            "model_used": "MIN_COST_FLOW_LP",
            "status": "NO_OPERATIONAL_NODES",
            "total_demand_mw": 0.0,
            "total_served_mw": 0.0,
            "load_shed_mw": 0.0,
            "total_cost": 0.0,
            "edge_flows": {},
            "node_dispatch": {},
            "component_dispatch": {},
            "shadow_prices_nodes": {},
            "shadow_prices_edges": {},
            "bottleneck_edges": [],
            "summary": "אין צמתים פעילים ברשת.",
        }

    c = np.zeros(total_vars)
    bounds = []

    # 1. משתני זרימה בקשתות f_ij (עלות העברה c_ij)
    for k, arc in enumerate(arcs):
        c[idx_f + k] = float(cost_overrides.get(arc["edge_id"], arc["cost"]))
        bounds.append((0.0, float(arc["capacity"])))

    # 2. משתני ייצור מקומי p_v
    for i, nid in enumerate(op_nodes):
        c[idx_p + i] = float(grid.node_info[nid].get("gen_cost_per_mwh", 35.0))
        bounds.append((0.0, float(grid.node_info[nid].get("gen_capacity_mw", 0.0))))

    # 3. משתני פריקת BESS / רזרבה d_b
    for j, comp in enumerate(active_comps):
        c[idx_d + j] = float(comp.get("dispatch_cost", 20.0))
        bounds.append((0.0, float(comp["usable_mw"])))

    # 4. משתני השלת עומס (Big-M) s_v
    for i in range(n_nodes):
        c[idx_s + i] = BIG_M_SHED_COST
        bounds.append((0.0, None))

    # אילוצי שימור זרימה (A_eq x = b_eq)
    A_eq = np.zeros((n_nodes, total_vars))
    b_eq = np.zeros(n_nodes)

    for k, arc in enumerate(arcs):
        u_i = node_idx[arc["u"]]
        v_i = node_idx[arc["v"]]
        A_eq[u_i, idx_f + k] = -1.0  # יוצא מ-u
        A_eq[v_i, idx_f + k] = +1.0  # נכנס ל-v

    for i, nid in enumerate(op_nodes):
        A_eq[i, idx_p + i] = +1.0
        A_eq[i, idx_s + i] = +1.0
        b_eq[i] = max(0.0, grid.demands_map.get(nid, 0.0) * demand_scale)

    for j, comp in enumerate(active_comps):
        i = node_idx[comp["asset_id"]]
        A_eq[i, idx_d + j] = +1.0

    # הוספת אילוצי קיבולת מפורשים כ-A_ub כדי לחלץ מהם מחירי צל (Shadow Prices) ישירות!
    A_ub = np.zeros((n_arcs, total_vars))
    b_ub = np.zeros(n_arcs)
    for k, arc in enumerate(arcs):
        A_ub[k, idx_f + k] = 1.0
        b_ub[k] = float(arc["capacity"])

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=[(0.0, ub) for (_, ub) in bounds], method="highs")

    if not res.success:
        return {
            "model_used": "MIN_COST_FLOW_LP",
            "status": f"FAILED: {res.message}",
            "total_demand_mw": round(float(b_eq.sum()), 2),
            "total_served_mw": 0.0,
            "load_shed_mw": round(float(b_eq.sum()), 2),
            "total_cost": 0.0,
            "edge_flows": {},
            "node_dispatch": {},
            "component_dispatch": {},
            "shadow_prices_nodes": {},
            "shadow_prices_edges": {},
            "bottleneck_edges": [],
            "summary": f"LP solver failed: {res.message}",
        }

    x = res.x
    # פירוש זרימות על הקשתות הלא-מכוונות
    edge_flow_accum = {e["edge_id"]: 0.0 for e in grid.active_edges}
    edge_shadow_accum = {e["edge_id"]: 0.0 for e in grid.active_edges}

    ub_marginals = res.ineqlin.marginals if res.ineqlin is not None and res.ineqlin.marginals is not None else np.zeros(n_arcs)
    eq_marginals = res.eqlin.marginals if res.eqlin is not None and res.eqlin.marginals is not None else np.zeros(n_nodes)

    for k, arc in enumerate(arcs):
        flow_val = float(x[idx_f + k])
        edge_flow_accum[arc["edge_id"]] += arc["sign"] * flow_val
        # מחיר צל להגדלת קיבולת הקו ב-1 MW (ב-HiGHS למזעור, marginal שלילי משמעותו חיסכון בעלות)
        sp = abs(float(ub_marginals[k]))
        if sp > edge_shadow_accum[arc["edge_id"]]:
            edge_shadow_accum[arc["edge_id"]] = sp

    edge_flows = {}
    bottleneck_edges = []
    transmission_cost_total = 0.0
    for e in grid.active_edges:
        eid = e["edge_id"]
        net = round(edge_flow_accum[eid], 2)
        cap = float(e["capacity_mw"])
        util = round(abs(net) / cap * 100.0, 1) if cap > 0 else 0.0
        sp = round(edge_shadow_accum[eid], 3)
        c_ij = float(cost_overrides.get(eid, e["transfer_cost"]))
        transmission_cost_total += abs(net) * c_ij
        if util >= 98.5 or sp > 1e-4:
            bottleneck_edges.append(eid)
        edge_flows[eid] = {
            "edge_id": eid,
            "node_u": e["node_u"],
            "node_v": e["node_v"],
            "net_flow_mw": net,
            "abs_flow_mw": abs(net),
            "capacity_mw": cap,
            "utilization_pct": util,
            "transfer_cost": c_ij,
            "shadow_price": sp,
            "direction_mode": e.get("direction_mode", "UNDIRECTED"),
            "direction": f"{e['node_u']} ➔ {e['node_v']}" if net >= 0 else f"{e['node_v']} ➔ {e['node_u']}",
        }

    node_dispatch = {}
    shadow_prices_nodes = {}
    total_shed = 0.0
    for i, nid in enumerate(op_nodes):
        gen_mw = round(float(x[idx_p + i]), 2)
        shed_mw = round(float(x[idx_s + i]), 2)
        dem_mw = round(float(b_eq[i]), 2)
        lmp = round(abs(float(eq_marginals[i])), 2)
        total_shed += shed_mw
        shadow_prices_nodes[nid] = lmp
        node_dispatch[nid] = {
            "asset_id": nid,
            "demand_mw": dem_mw,
            "generation_mw": gen_mw,
            "gen_capacity_mw": float(grid.node_info[nid].get("gen_capacity_mw", 0.0)),
            "load_shed_mw": shed_mw,
            "net_import_mw": round(dem_mw - gen_mw - shed_mw, 2),
            "lmp_shadow_price": lmp,
        }

    component_dispatch = {}
    for j, comp in enumerate(active_comps):
        disp = round(float(x[idx_d + j]), 2)
        component_dispatch[comp["component_id"]] = {
            "component_id": comp["component_id"],
            "asset_id": comp["asset_id"],
            "name": comp["name"],
            "dispatch_mw": disp,
            "usable_mw": round(float(comp["usable_mw"]), 1),
            "dispatch_cost": float(comp.get("dispatch_cost", 20.0)),
        }

    offline_demand = sum(grid.demands_map.get(n, 0.0) * demand_scale for n in grid.nodes if n not in op_nodes)
    total_demand = float(b_eq.sum()) + offline_demand
    total_shed_all = total_shed + offline_demand
    served = max(0.0, total_demand - total_shed_all)

    # עלות תפעולית אמיתית ללא קנס Big-M המלאכותי
    operating_cost = float(res.fun) - BIG_M_SHED_COST * total_shed

    return {
        "model_used": "MIN_COST_FLOW_LP",
        "status": "OPTIMAL" if total_shed_all <= 1e-3 else "OPTIMAL_WITH_LOAD_SHEDDING",
        "total_demand_mw": round(total_demand, 2),
        "total_served_mw": round(served, 2),
        "load_shed_mw": round(total_shed_all, 2),
        "total_cost": round(operating_cost, 2),
        "transmission_cost": round(transmission_cost_total, 2),
        "edge_flows": edge_flows,
        "node_dispatch": node_dispatch,
        "component_dispatch": component_dispatch,
        "shadow_prices_nodes": shadow_prices_nodes,
        "shadow_prices_edges": {eid: round(edge_shadow_accum[eid], 3) for eid in edge_shadow_accum},
        "bottleneck_edges": sorted(set(bottleneck_edges)),
        "summary": (
            f"Min-Cost Flow LP: served {served:,.1f}/{total_demand:,.1f} MW "
            f"(load shed: {total_shed_all:,.1f} MW) | operating cost: ${operating_cost:,.0f} "
            f"(transmission c_ij: ${transmission_cost_total:,.0f}) | "
            f"saturated lines: {', '.join(sorted(set(bottleneck_edges))) or 'None'}."
        ),
    }


def run_sensitivity_analysis(grid: PowerGridGraph, scale_points: list[float] = None) -> pd.DataFrame:
    """
    ניתוח רגישות (Sensitivity Analysis):
    בוחן את השפעת שינויים באגף ימין b (ביקוש הרשת) על העלות הכוללת, השלת העומס,
    עלות ההולכה ומספר קווי צוואר הבקבוק.
    """
    if scale_points is None:
        scale_points = [0.85, 0.95, 1.00, 1.15, 1.30, 1.45, 1.60]

    rows = []
    for s in scale_points:
        res = solve_min_cost_flow_lp(grid, demand_scale=s)
        rows.append({
            "demand_scale_pct": int(round(s * 100)),
            "total_demand_mw": res["total_demand_mw"],
            "total_served_mw": res["total_served_mw"],
            "load_shed_mw": res["load_shed_mw"],
            "operating_cost_usd": res["total_cost"],
            "transmission_cost_usd": res.get("transmission_cost", 0.0),
            "num_bottlenecks": len(res["bottleneck_edges"]),
            "bottleneck_edges": ", ".join(res["bottleneck_edges"]) or "None",
        })
    return pd.DataFrame(rows)


# =========================================================================
# 4. תכנון בשלמים מעורב (MILP Unit Commitment — Branch & Bound)
# =========================================================================

def solve_milp_unit_commitment(grid: PowerGridGraph, demand_scale: float = 1.0) -> dict:
    """
    מודל תכנון בשלמים מעורב (MILP — Branch & Bound):
    מוסיף משתני החלטה בינאריים y_k in {0, 1} עבור הפעלת יחידות אגירה ורזרבה (BESS/Peaker)
    בעלות הפעלה קבועה (Startup Cost) + עלות שולית, במקביל לניתוב זרימה בעלות c_ij על גרף הרשת.
    """
    op_nodes = grid.operational_nodes
    node_idx = {nid: i for i, nid in enumerate(op_nodes)}
    arcs = grid.get_directed_arcs()
    comp_map = grid.get_active_components_by_node()

    active_comps = []
    for nid in op_nodes:
        for comp in comp_map.get(nid, []):
            active_comps.append(comp)

    n_nodes = len(op_nodes)
    n_arcs = len(arcs)
    n_comps = len(active_comps)

    if n_nodes == 0:
        return solve_min_cost_flow_lp(grid, demand_scale=demand_scale)

    # סידור משתנים: [f (n_arcs), p (n_nodes), d (n_comps), s (n_nodes), y (n_comps בינארי)]
    idx_f = 0
    idx_p = idx_f + n_arcs
    idx_d = idx_p + n_nodes
    idx_s = idx_d + n_comps
    idx_y = idx_s + n_nodes
    total_vars = idx_y + n_comps

    c = np.zeros(total_vars)
    lb = np.zeros(total_vars)
    ub = np.full(total_vars, np.inf)
    integrality = np.zeros(total_vars, dtype=int)

    for k, arc in enumerate(arcs):
        c[idx_f + k] = float(arc["cost"])
        ub[idx_f + k] = float(arc["capacity"])

    for i, nid in enumerate(op_nodes):
        c[idx_p + i] = float(grid.node_info[nid].get("gen_cost_per_mwh", 35.0))
        ub[idx_p + i] = float(grid.node_info[nid].get("gen_capacity_mw", 0.0))

    for j, comp in enumerate(active_comps):
        c[idx_d + j] = float(comp.get("dispatch_cost", 20.0))
        ub[idx_d + j] = float(comp["usable_mw"])

        c[idx_y + j] = float(comp.get("startup_cost", 1500.0))
        ub[idx_y + j] = 1.0
        integrality[idx_y + j] = 1  # משתנה בינארי {0, 1}

    for i in range(n_nodes):
        c[idx_s + i] = BIG_M_SHED_COST

    # 1) אילוצי שימור זרימה (שוויון)
    A_eq = np.zeros((n_nodes, total_vars))
    b_eq = np.zeros(n_nodes)
    for k, arc in enumerate(arcs):
        A_eq[node_idx[arc["u"]], idx_f + k] = -1.0
        A_eq[node_idx[arc["v"]], idx_f + k] = +1.0
    for i, nid in enumerate(op_nodes):
        A_eq[i, idx_p + i] = +1.0
        A_eq[i, idx_s + i] = +1.0
        b_eq[i] = max(0.0, grid.demands_map.get(nid, 0.0) * demand_scale)
    for j, comp in enumerate(active_comps):
        A_eq[node_idx[comp["asset_id"]], idx_d + j] = +1.0

    constraints = [LinearConstraint(A_eq, b_eq, b_eq)]

    # 2) אילוצי קישור בינאריים: d_j - U_j * y_j <= 0
    if n_comps > 0:
        A_link = np.zeros((n_comps, total_vars))
        for j, comp in enumerate(active_comps):
            A_link[j, idx_d + j] = 1.0
            A_link[j, idx_y + j] = -float(comp["usable_mw"])
        constraints.append(LinearConstraint(A_link, -np.inf, np.zeros(n_comps)))

    res = milp(c=c, integrality=integrality, bounds=Bounds(lb, ub), constraints=constraints)
    if not res.success:
        fallback = solve_min_cost_flow_lp(grid, demand_scale=demand_scale)
        fallback["summary"] = f"(Fallback LP) {fallback['summary']}"
        return fallback

    x = res.x
    edge_flow_accum = {e["edge_id"]: 0.0 for e in grid.active_edges}
    for k, arc in enumerate(arcs):
        edge_flow_accum[arc["edge_id"]] += arc["sign"] * float(x[idx_f + k])

    edge_flows = {}
    bottleneck_edges = []
    for e in grid.active_edges:
        eid = e["edge_id"]
        net = round(edge_flow_accum[eid], 2)
        cap = float(e["capacity_mw"])
        util = round(abs(net) / cap * 100.0, 1) if cap > 0 else 0.0
        if util >= 98.5:
            bottleneck_edges.append(eid)
        edge_flows[eid] = {
            "edge_id": eid,
            "node_u": e["node_u"],
            "node_v": e["node_v"],
            "net_flow_mw": net,
            "abs_flow_mw": abs(net),
            "capacity_mw": cap,
            "utilization_pct": util,
            "transfer_cost": float(e["transfer_cost"]),
            "direction": f"{e['node_u']} ➔ {e['node_v']}" if net >= 0 else f"{e['node_v']} ➔ {e['node_u']}",
        }

    component_dispatch = {}
    committed_units = []
    for j, comp in enumerate(active_comps):
        y_val = int(round(float(x[idx_y + j])))
        disp = round(float(x[idx_d + j]), 2)
        if y_val == 1:
            committed_units.append(f"{comp['component_id']} ({disp:,.0f} MW)")
        component_dispatch[comp["component_id"]] = {
            "component_id": comp["component_id"],
            "asset_id": comp["asset_id"],
            "name": comp["name"],
            "committed": y_val,
            "dispatch_mw": disp,
            "usable_mw": round(float(comp["usable_mw"]), 1),
            "startup_cost": float(comp.get("startup_cost", 1500.0)),
        }

    total_shed = sum(float(x[idx_s + i]) for i in range(n_nodes))
    offline_demand = sum(grid.demands_map.get(n, 0.0) * demand_scale for n in grid.nodes if n not in op_nodes)
    total_demand = float(b_eq.sum()) + offline_demand
    total_shed_all = total_shed + offline_demand
    served = max(0.0, total_demand - total_shed_all)
    operating_cost = float(res.fun) - BIG_M_SHED_COST * total_shed

    return {
        "model_used": "MILP_UNIT_COMMITMENT",
        "status": "OPTIMAL" if total_shed_all <= 1e-3 else "OPTIMAL_WITH_LOAD_SHEDDING",
        "total_demand_mw": round(total_demand, 2),
        "total_served_mw": round(served, 2),
        "load_shed_mw": round(total_shed_all, 2),
        "total_cost": round(operating_cost, 2),
        "committed_units": committed_units,
        "edge_flows": edge_flows,
        "component_dispatch": component_dispatch,
        "bottleneck_edges": sorted(set(bottleneck_edges)),
        "summary": (
            f"MILP Unit Commitment (Branch & Bound): served {served:,.1f}/{total_demand:,.1f} MW | "
            f"total cost (incl. startup): ${operating_cost:,.0f} | "
            f"committed units (y=1): {', '.join(committed_units) or 'No reserves needed'}."
        ),
    }


# =========================================================================
# 5. מנוע החלטה דינמי: החלפת מידול בזמן תפעול אירוע (Dynamic Model Switching)
# =========================================================================

def run_dynamic_c2_optimization(
    db_path: str = DB_PATH,
    requested_model: str = "AUTO",
    demand_scale: float = 1.0,
    persist_to_db: bool = True,
) -> dict:
    """
    נקודת הכניסה המרכזית של מערכת השו"ב:
    1. שולפת מצב נוכחי מ-GC2.db (צמתים, קשתות, רכיבים וטלמטריה אחרונה כולל load_state).
    2. בוחנת קשירות (BFS/DFS) וחומרת עומס (LOW / MEDIUM / HIGH / CRITICAL).
    3. במצב AUTO — בוחרת אוטומטית את המודל האופטימלי לתרחיש (ומחליפה מידול בזמן אירוע קיצון).
    4. מעדכנת זרימות נוכחיות בטבלת grid_edges ורושמת לוג ב-optimization_runs.
    """
    conn = sqlite3.connect(db_path)
    try:
        assets_df = pd.read_sql_query("SELECT * FROM grid_assets", conn)
        edges_df = pd.read_sql_query("SELECT * FROM grid_edges", conn)
        components_df = pd.read_sql_query("SELECT * FROM grid_components", conn)

        latest_tel = pd.read_sql_query(
            """
            SELECT t1.asset_id, t1.timestamp, t1.load_mw, t1.load_pct, t1.load_state
            FROM asset_telemetry t1
            INNER JOIN (
                SELECT asset_id, MAX(timestamp) AS max_ts
                FROM asset_telemetry
                GROUP BY asset_id
            ) t2 ON t1.asset_id = t2.asset_id AND t1.timestamp = t2.max_ts
            """,
            conn,
        )

        grid_ts = str(latest_tel["timestamp"].max()) if not latest_tel.empty else datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        demands_map = {
            row["asset_id"]: float(row["load_mw"])
            for _, row in latest_tel.iterrows()
        }
        states_map = {row["asset_id"]: row["load_state"] for _, row in latest_tel.iterrows()}

        # קביעת משטר העומס הגלובלי החמור ביותר
        state_rank = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}
        worst_state = "LOW"
        for st_val in states_map.values():
            if state_rank.get(st_val, 0) > state_rank[worst_state]:
                worst_state = st_val

        grid = PowerGridGraph(assets_df, edges_df, components_df, demands_map)
        topo_diag = analyze_connectivity_bfs_dfs(grid)

        # בחירה דינמית של מודל בהתאם למצב האירוע
        switch_reason = ""
        if requested_model == "AUTO":
            if not topo_diag["is_connected"] or len(topo_diag["offline_edges"]) >= 3:
                chosen_model = "MST_RESTORATION"
                switch_reason = (
                    f"Islanding / multi-line outage detected ({topo_diag['num_components']} connected components, "
                    f"{len(topo_diag['offline_edges'])} offline edges) -> auto-switched to MST Restoration + LP."
                )
            elif worst_state == "CRITICAL" or len(topo_diag["offline_nodes"]) > 0 or demand_scale >= 1.15:
                chosen_model = "MAX_FLOW_MIN_CUT"
                switch_reason = (
                    f"Contingency / extreme stress detected (state={worst_state}, offline nodes={len(topo_diag['offline_nodes'])}) "
                    f"-> auto-switched to Max-Flow / Min-Cut (Edmonds-Karp) + Min-Cost Flow LP (Big-M)."
                )
            elif worst_state == "HIGH":
                chosen_model = "MILP_UNIT_COMMITMENT"
                switch_reason = (
                    "HIGH load regime detected -> auto-switched to MILP Unit Commitment (Branch & Bound) for optimal BESS/reserve startup."
                )
            else:
                chosen_model = "MIN_COST_FLOW_LP"
                switch_reason = (
                    f"Normal operating regime ({worst_state}) -> running Min-Cost Flow LP to minimize generation and transmission cost c_ij."
                )
        else:
            chosen_model = requested_model
            switch_reason = f"Manual operator override: {requested_model}."

        # הרצת המודלים הנדרשים
        lp_result = solve_min_cost_flow_lp(grid, demand_scale=demand_scale)
        maxflow_result = solve_max_flow_min_cut(grid, demand_scale=demand_scale)
        mst_result = solve_mst_restoration(grid)
        milp_result = solve_milp_unit_commitment(grid, demand_scale=demand_scale)

        # מציאת מסלול הסטה זול ביותר (Dijkstra) מהצומת עם עודף הייצור הגדול ביותר לצומת העמוס ביותר
        surplus_node = max(
            grid.operational_nodes,
            key=lambda n: float(grid.node_info[n].get("gen_capacity_mw", 0.0)) - demands_map.get(n, 0.0),
            default=None,
        )
        load_candidates = [
            n for n in grid.operational_nodes
            if n != surplus_node and grid.node_info[n].get("node_type") not in ("GENERATOR", "GENERATION")
        ]
        if not load_candidates:
            load_candidates = [n for n in grid.operational_nodes if n != surplus_node]
        stressed_node = max(
            load_candidates,
            key=lambda n: demands_map.get(n, 0.0) / float(grid.node_info[n].get("max_capacity_mva", 1.0)),
            default=surplus_node,
        )
        dijkstra_route = (
            dijkstra_shortest_cost_path(grid, surplus_node, stressed_node)
            if surplus_node and stressed_node and surplus_node != stressed_node
            else {"reachable": True, "cost": 0.0, "path": [stressed_node] if stressed_node else [], "bottleneck_mw": 0.0}
        )
        bellman_ford_res = (
            bellman_ford_shortest_paths(grid, surplus_node)
            if surplus_node
            else {"has_negative_cycle": False, "distances": {}, "paths": {}}
        )

        # קביעת התוצאה הראשית לפי המודל שנבחר
        if chosen_model == "MIN_COST_FLOW_LP":
            primary = lp_result
        elif chosen_model == "MAX_FLOW_MIN_CUT":
            primary = dict(maxflow_result)
            # מעשירים את Max-Flow בעלות התפעולית ומחירי הצל מה-LP לקבלת תמונת מצב שלמה
            primary["total_cost"] = lp_result["total_cost"]
            primary["shadow_prices_nodes"] = lp_result["shadow_prices_nodes"]
            primary["shadow_prices_edges"] = lp_result["shadow_prices_edges"]
            primary["node_dispatch"] = lp_result["node_dispatch"]
        elif chosen_model == "MILP_UNIT_COMMITMENT":
            primary = milp_result
            primary["shadow_prices_nodes"] = lp_result["shadow_prices_nodes"]
            primary["shadow_prices_edges"] = lp_result["shadow_prices_edges"]
        elif chosen_model == "MST_RESTORATION":
            primary = dict(mst_result)
            primary["total_demand_mw"] = lp_result["total_demand_mw"]
            primary["total_served_mw"] = lp_result["total_served_mw"]
            primary["load_shed_mw"] = lp_result["load_shed_mw"]
            primary["total_cost"] = lp_result["total_cost"]
            primary["edge_flows"] = lp_result["edge_flows"]
            primary["bottleneck_edges"] = lp_result["bottleneck_edges"]
        else:
            primary = lp_result

        # עדכון זרימות נוכחיות בטבלת grid_edges ותיעוד ב-optimization_runs
        if persist_to_db:
            cursor = conn.cursor()
            cursor.execute("UPDATE grid_edges SET current_flow_mw = 0.0;")
            for eid, ef in primary.get("edge_flows", {}).items():
                cursor.execute(
                    "UPDATE grid_edges SET current_flow_mw = ? WHERE edge_id = ?",
                    (float(ef["net_flow_mw"]), eid),
                )
            cursor.execute(
                """
                INSERT INTO optimization_runs (
                    grid_timestamp, trigger_regime, model_used, status,
                    total_demand_mw, total_served_mw, load_shed_mw, total_cost,
                    bottleneck_edges, summary
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    grid_ts,
                    worst_state if topo_diag["is_connected"] else "CONTINGENCY",
                    chosen_model,
                    primary.get("status", "OPTIMAL"),
                    float(primary.get("total_demand_mw", 0.0)),
                    float(primary.get("total_served_mw", 0.0)),
                    float(primary.get("load_shed_mw", 0.0)),
                    float(primary.get("total_cost", 0.0)),
                    ", ".join(primary.get("bottleneck_edges", [])),
                    primary.get("summary", ""),
                ),
            )
            conn.commit()

        return {
            "grid_timestamp": grid_ts,
            "worst_load_state": worst_state,
            "chosen_model": chosen_model,
            "switch_reason": switch_reason,
            "topology": topo_diag,
            "primary": primary,
            "all_models": {
                "MIN_COST_FLOW_LP": lp_result,
                "MAX_FLOW_MIN_CUT": maxflow_result,
                "MILP_UNIT_COMMITMENT": milp_result,
                "MST_RESTORATION": mst_result,
            },
            "dijkstra_reroute": {
                "source": surplus_node,
                "target": stressed_node,
                **dijkstra_route,
            },
            "bellman_ford": bellman_ford_res,
            "grid_obj": grid,
        }
    finally:
        conn.close()


if __name__ == "__main__":
    out = run_dynamic_c2_optimization(DB_PATH, requested_model="AUTO", persist_to_db=True)
    print("=== Dynamic C2 Optimization Test ===")
    print("Worst State:", out["worst_load_state"])
    print("Chosen Model:", out["chosen_model"])
    print("Reason:", out["switch_reason"])
    print("Primary Summary:", out["primary"]["summary"])
    print("Dijkstra Cheapest Reroute:", out["dijkstra_reroute"])
    sens = run_sensitivity_analysis(out["grid_obj"])
    print("\n=== Sensitivity Analysis (RHS Demand Scaling) ===")
    print(sens.to_string(index=False))
