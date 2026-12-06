# Power Grid C2 Simulator — Operations Research, Graph Algorithms & ML1

An interactive **Command & Control (C2) Power Grid Simulator** built in Python for real-time load-state classification, multi-day load forecasting, and optimal power flow decision-making across a dual-region transmission network (`PJM East` + `AEP West`).

---

## Key Capabilities

### 1. Data Engineering, ETL & Relational Database (`SQLite`)
- Cleans and profiles raw hourly load datasets (`PJME_hourly.csv` & `AEP_hourly.csv`): timestamp deduplication, continuous hourly reindexing, linear gap imputation, $3\times\text{IQR}$ outlier clipping, and automated audit logging (`etl_audit_log`).
- Models the grid inside a normalized 10-table SQLite schema (`data/GC2.db`): **6 regional nodes**, **9 undirected transmission lines** (with capacities $u_{ij}$, transfer costs $c_{ij}$, and dynamic direction enforcement), **4 BESS/Spinning Reserve units**, and **157,830 clean hourly records** labeled into **4 load regimes**:
  - `LOW` (<55%) | `MEDIUM` (55–70%) | `HIGH` (70–82%) | `CRITICAL` (≥82%).

### 2. Machine Learning — Built-in Model Selection & Validation (`train_model.py`)
- Chronological 80/20 Train/Test split (`125,452` / `31,364` hours) with 3-Fold `TimeSeriesSplit` cross-validation (zero temporal leakage) and **automatic selection** of the optimal model per task:
  - **4-Class Load State Classification (8 models):** Logistic Regression (L2), Soft-SVM (Linear & RBF), k-NN, Decision Tree (Gini), Random Forest, AdaBoost, and Gradient Boosting.
    - **Auto-Selected Winner:** `Gradient Boosting Classifier` — `CV Macro-F1 = 0.8348` | `Test Accuracy = 86.70%` | `Test Macro-F1 = 0.8558` | `CRITICAL Recall = 82.27%` | `OvR ROC-AUC = 0.9749`.
  - **Continuous Load Forecasting (MW) + 4-Class Forecast Mapping (5 models):** Ridge (L2), k-NN, Decision Tree (MSE), Random Forest, and Gradient Boosting.
    - **Auto-Selected Winner:** `Gradient Boosting Regressor` — `CV RMSE = 348.0 MW` | `Test RMSE = 347.0 MW` | $R^2 = 0.9914$ | `MAPE = 3.09%` | **4-Class Forecast Accuracy = `86.93%`**.
  - **Unsupervised Load Profiling:** `PCA` (2D projection) + `K-Means` ($k=4$) cluster alignment analysis.

### 3. Operations Research & Graph Decision Engine (`grid_optimizer.py`)
- Models the grid as an **undirected graph** $G=(V,E)$ by default (bidirectional flow for load shifting) with live support for **forced edge directions** (`FORCED_U_TO_V` / `FORCED_V_TO_U`) and transfer costs $c_{ij}$.
- **Dynamic Model Switching (`AUTO`)** adapts the mathematical formulation to live grid conditions:

| Grid Condition / Regime | Auto-Selected Model | Decision Output |
|---|---|---|
| Normal (`LOW` / `MEDIUM`) | `MIN_COST_FLOW_LP` | Minimizes generation + transmission cost $c_{ij}$ via HiGHS LP; extracts Nodal `LMP` ($\pi_v$) & Line Capacity ($\mu_{ij}$) Shadow Prices |
| Elevated Load (`HIGH`) | `MILP_UNIT_COMMITMENT` | Branch & Bound MILP with binary startup decisions $y_k \in \{0,1\}$ for BESS & spinning reserves |
| Contingency / `CRITICAL` / Stress ≥115% | `MAX_FLOW_MIN_CUT` | Edmonds-Karp Max-Flow & Labeling Min-Cut bottleneck identification + Big-M LP backup |
| Islanding / Multi-line Outage | `MST_RESTORATION` | Kruskal (Union-Find) & Prim (Min-Heap) minimum-cost radial backbone restoration |

- Also includes `BFS` connectivity/islanding detection, `DFS` cycle redundancy checks, `Dijkstra` minimum-cost rerouting, `Bellman-Ford` negative-rebate & negative-cycle detection, and `Sensitivity Analysis` (85%–160% RHS demand scaling).

### 4. Interactive C2 Dashboard (`app.py`)
4-tab `Streamlit + Plotly` workspace:
1. **C2 Grid Map & Optimal Flow** — geographic map of 4-class node states, live edge flows $f_{ij}/u_{ij}$, forced-direction lines, saturated bottlenecks, and C2 alerts console.
2. **Machine Learning (ML1)** — Model Selection leaderboards, 4×4 Confusion Matrix, OvR ROC curves, multi-day 4-class forecast with probability bands, and `PCA + K-Means`.
3. **Operations Research, Duality & Dynamic Switching** — model comparison, Nodal LMP & edge shadow prices, Sensitivity Analysis chart, and interactive `Dijkstra` vs. `Bellman-Ford` path inspector.
4. **Graph Control, ETL Audit & SQL Logs** — live node/line tripping, edge direction forcing, $c_{ij}$/$u_{ij}$ tuning, manual load shifting, BESS dispatch, `etl_audit_log`, and `optimization_runs`.

---

## Repository Structure

| File / Folder | Purpose |
|---|---|
| `db_setup.py` | Normalized 10-table SQLite schema (`data/GC2.db`) |
| `etl_pipeline.py` | Raw CSV cleaning, dual-region topology seeding, 4-class labeling & simulation controller |
| `check_data.py` | Pre/post-cleaning raw dataset inspection utility |
| `grid_optimizer.py` | Graph representation, BFS/DFS, Dijkstra, Bellman-Ford, MST, Max-Flow/Min-Cut, LP, Duality, Sensitivity, MILP & Dynamic Switching |
| `train_model.py` | Feature pipeline, 13-model ML1 selection benchmark, PCA/K-Means & SQLite evaluation logging |
| `alert_engine.py` | Unified autoregressive multi-day 4-class forecaster, thermal derating advisor & OR-backed alerts |
| `app.py` | Interactive 4-tab Streamlit + Plotly C2 Simulator dashboard |
| `algorithm_drafts/` | 4 standalone from-scratch reference implementations (`01` Graph Traversal/Paths, `02` MST/Edmonds-Karp, `03` LP/TU/Duality/MILP, `04` ML1 GD/Subgradient/PCA/K-Means in pure NumPy) |
| `USER_GUIDE.md` | Full operational & planning user guide (Hebrew) |

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Launch the C2 Simulator (auto-runs ETL, ML1 training, and optimization on first start)
streamlit run app.py
```

Or run the full pipeline explicitly step-by-step:

```bash
python db_setup.py
python etl_pipeline.py
python grid_optimizer.py
python train_model.py
python alert_engine.py
streamlit run app.py
```
