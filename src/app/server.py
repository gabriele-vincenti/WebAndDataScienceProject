import json
import os
import re
import urllib.request
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional

import duckdb
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

DB_PATH = Path("data/lombardy_rail.duckdb")
INDEX_DIR = Path("data/rag_index")

app = FastAPI(title="Lombardy Rail Delays — Network Analytics & Hybrid RAG/SQL")

RAG_CHUNKS = pd.read_parquet(INDEX_DIR / "chunks.parquet")
_rag_bundle = joblib.load(INDEX_DIR / "tfidf_index.joblib")
RAG_VECTORIZER = _rag_bundle["vectorizer"]
RAG_MATRIX = _rag_bundle["matrix"]

DB_SCHEMA_PROMPT = """
DuckDB database `lombardy_rail.duckdb` (period 2025-11-01 -> 2026-11-17, 382 days):
1. `train_runs` (1,448,525 rows): run_id, service_date, train_number, category, subcategory, is_trenord (BOOL), route_id (e.g. 'S5','S6','R16','RE_2','RE_51'), origin_station_id, dest_station_id, sched_dep, sched_arr, dep_delay_min, arr_delay_min, run_status ('regular','delayed','cancelled','partially_cancelled').
2. `stop_events` (18,268,372 rows): run_id, service_date, stop_sequence, station_id, arr_delay_min, dep_delay_min, planned_platform, actual_platform, stop_status ('regular','cancelled','unrecorded'), is_anomaly (BOOL).
3. `stations` (1,354 rows): station_id, gtfs_stop_id, canonical_name, lat, lon, is_lombardy_net (BOOL, 461 Lombardy stations).
4. `routes` (60 rows): route_id, route_short_name, route_long_name, service_type ('S','R','RE','MXP').
5. `rfi_notices` (7,326 rows): notice_id, notice_date, source ('RFI','TI'), title, body, event_category ('lavori','guasto_infrastruttura','investimento','forze_ordine_emergenza','sciopero','maltempo','altro'), is_lombardy_relevant (BOOL).
6. `agg_node_propagation`: station_id, canonical_name, total_stop_events, pct_cancelled_stops, avg_arr_delay, avg_dwell_delta, betweenness_centrality, pagerank_delay_risk, incoming_daily_delay_added, outgoing_daily_delay_added.
7. `agg_edge_propagation`: from_station, to_station, transits, avg_dep_delay_from, avg_arr_delay_to, mean_delta_delay, pct_amplified_2m, daily_delay_min_added.
8. `agg_node_turnaround`: station_id, canonical_name, turnaround_pairs, median_buffer_min, turnaround_gamma, avg_cascade_dep_delay, hourly_departures.
9. `agg_station_capacity`: station_id, canonical_name, total_stop_events, observed_platforms, peak_trains_per_hour, utilization_ratio, avg_arr_delay, avg_dwell_delta, pct_cancelled_stops.
10. `agg_olympics_did`: period, corridor_group, days, avg_daily_runs, mean_arr_delay, p90_arr_delay, disruption_pct, cancel_pct.
11. `agg_survival_km`: dimension, group_name, stop_step, at_risk, survival_prob, ci_lower, ci_upper.
12. `agg_notices_impact`: event_type, days_active, delta_delay_min, delay_p, delta_disruption_pct, delta_cancel_pct.
DuckDB SQL rules: use ONLY SELECT/WITH, ILIKE for string matching, limit to max 25 rows.
""".strip()


def get_con():
    return duckdb.connect(str(DB_PATH), read_only=True)


def detect_llm_backend() -> Dict[str, str]:
    if os.getenv("GEMINI_API_KEY"):
        return {"provider": "gemini", "model": os.getenv("GEMINI_MODEL", "gemini-2.5-flash")}
    if os.getenv("OPENAI_API_KEY"):
        return {"provider": "openai", "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini")}
    if os.getenv("OLLAMA_MODEL"):
        return {"provider": "ollama", "model": os.getenv("OLLAMA_MODEL")}
    return {"provider": "deterministic", "model": "Rule-SQL + TF-IDF RAG"}


def call_llm_text(prompt: str) -> Optional[str]:
    cfg = detect_llm_backend()
    prov = cfg["provider"]
    try:
        if prov == "gemini":
            api_key = os.environ["GEMINI_API_KEY"]
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{cfg['model']}:generateContent?key={api_key}"
            payload = {"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"temperature": 0.1}}
            req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return data["candidates"][0]["content"]["parts"][0]["text"]

        if prov == "openai":
            api_key = os.environ["OPENAI_API_KEY"]
            base = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
            payload = {
                "model": cfg["model"],
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.1,
            }
            req = urllib.request.Request(
                f"{base}/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
            )
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"]

        if prov == "ollama":
            base = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
            payload = {"model": cfg["model"], "prompt": prompt, "stream": False}
            req = urllib.request.Request(f"{base}/api/generate", data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return data.get("response")
    except Exception:
        return None
    return None


def retrieve_rag(query: str, top_k: int = 3) -> List[Dict[str, Any]]:
    q_vec = RAG_VECTORIZER.transform([query])
    scores = (RAG_MATRIX @ q_vec.T).toarray().ravel()
    top_idx = scores.argsort()[::-1][:top_k]
    results = []
    for idx in top_idx:
        if scores[idx] <= 0.01:
            continue
        row = RAG_CHUNKS.iloc[int(idx)]
        results.append({
            "chunk_id": int(row["chunk_id"]),
            "source": str(row["source"]),
            "doc_title": str(row["doc_title"]),
            "section": str(row["section"]),
            "score": round(float(scores[idx]), 3),
            "text": str(row["text"]),
        })
    return results


def extract_station_match(con, question: str) -> Optional[Dict[str, Any]]:
    q_up = re.sub(r"[^A-Z0-9\s]", " ", question.upper())
    q_tokens = set(q_up.split())
    stopwords = {"MILANO", "PORTA", "SAN", "DI", "DA", "PER", "IN", "A", "SU", "DEL", "DELLA", "TRAINS", "DELAY", "STATION"}
    stations = con.execute("""
        SELECT station_id, canonical_name, total_stop_events
        FROM agg_node_propagation
        ORDER BY total_stop_events DESC
    """).fetchall()
    for sid, cname, _ in stations:
        c_clean = re.sub(r"[^A-Z0-9\s]", " ", cname.upper()).strip()
        if len(c_clean) >= 5 and f" {c_clean} " in f" {q_up} ":
            return {"station_id": sid, "canonical_name": cname}
    for sid, cname, _ in stations:
        c_tokens = [t for t in re.sub(r"[^A-Z0-9\s]", " ", cname.upper()).split() if len(t) >= 5 and t not in stopwords]
        if any(t in q_tokens for t in c_tokens):
            return {"station_id": sid, "canonical_name": cname}
    return None


def extract_route_match(question: str) -> Optional[str]:
    m = re.search(r"\b(S\d{1,2}|RE[_\s]?\d{1,2}|R\d{1,2})\b", question.upper())
    if not m:
        return None
    code = m.group(1).replace(" ", "_")
    if code.startswith("RE") and "_" not in code:
        code = "RE_" + code[2:]
    return code


def run_safe_select(con, sql: str, limit: int = 50) -> Dict[str, Any]:
    cleaned = sql.strip().rstrip(";")
    if not re.match(r"^(SELECT|WITH)\b", cleaned, re.I):
        raise ValueError("Only read-only queries (SELECT / WITH) are allowed.")
    forbidden = re.compile(r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|ATTACH|COPY|EXPORT|IMPORT|PRAGMA)\b", re.I)
    if forbidden.search(cleaned):
        raise ValueError("SQL command not permitted in read-only mode.")
    wrapped = f"SELECT * FROM ({cleaned}) AS sub LIMIT {int(limit)}"
    df = con.execute(wrapped).fetchdf()
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]) or df[col].dtype == "object":
            df[col] = df[col].astype(str)
    return {
        "columns": list(df.columns),
        "rows": df.to_dict(orient="records"),
        "row_count": len(df),
    }


def simulate_contagion(
    con,
    origin_station_id: int,
    shock_min: float = 20.0,
    regime: str = "peak",
    include_turnaround: bool = True,
    max_hops: int = 6,
) -> Dict[str, Any]:
    nodes_df = con.execute("""
        SELECT
            n.station_id,
            n.canonical_name,
            n.lat,
            n.lon,
            n.avg_dwell_delta,
            n.pagerank_delay_risk,
            COALESCE(t.median_buffer_min, 15.0) AS median_buffer_min,
            COALESCE(t.turnaround_gamma, 0.0) AS turnaround_gamma,
            COALESCE(t.turnaround_pairs, 0) AS turnaround_pairs,
            COALESCE(t.hourly_departures, 0.5) AS hourly_departures
        FROM agg_node_propagation n
        LEFT JOIN agg_node_turnaround t ON n.station_id = t.station_id
    """).fetchdf()

    edges_df = con.execute("""
        SELECT
            from_station_id,
            from_station,
            to_station_id,
            to_station,
            transits,
            mean_delta_delay,
            transmission_beta,
            flow_share
        FROM agg_edge_transmission
    """).fetchdf()

    node_meta = {int(r.station_id): r for r in nodes_df.itertuples(index=False)}
    if origin_station_id not in node_meta:
        raise ValueError("Origin station not found in the Lombardy network graph.")

    adj: Dict[int, List[Any]] = {}
    for e in edges_df.itertuples(index=False):
        adj.setdefault(int(e.from_station_id), []).append(e)

    regime_mult = 1.08 if regime == "peak" else 0.86

    node_state: Dict[int, Dict[str, Any]] = {}
    edge_impacts: Dict[tuple[int, int], Dict[str, Any]] = {}

    orig_m = node_meta[origin_station_id]
    init_trains = max(1.0, float(orig_m.hourly_departures) * (1.35 if regime == "peak" else 0.75))
    node_state[origin_station_id] = {
        "station_id": origin_station_id,
        "canonical_name": orig_m.canonical_name,
        "lat": float(orig_m.lat or 0.0),
        "lon": float(orig_m.lon or 0.0),
        "delay_min": round(float(shock_min), 2),
        "hop": 0,
        "mechanism": "Primary Shock Epicenter",
        "affected_trains": round(init_trains, 1),
        "turnaround_triggered": False,
    }

    q = deque([(origin_station_id, float(shock_min), 0, init_trains, False)])

    while q:
        u, d_u, hop, trains_u, is_ta_wave = q.popleft()
        if hop >= max_hops or d_u < 1.0:
            continue

        u_meta = node_meta.get(u)
        dwell_pen = max(0.0, float(u_meta.avg_dwell_delta or 0.0)) * (0.35 if hop > 0 else 0.0)
        d_dep_u = d_u + dwell_pen

        for e in adj.get(u, []):
            v = int(e.to_station_id)
            if v == origin_station_id:
                continue
            v_meta = node_meta.get(v)
            if not v_meta:
                continue

            beta = float(e.transmission_beta) * regime_mult
            delta_struct = max(0.0, float(e.mean_delta_delay)) * 0.40
            branch_factor = 0.72 + 0.28 * float(e.flow_share)
            d_arr_v = max(0.0, d_dep_u * beta * branch_factor + delta_struct)

            if d_arr_v < 1.0:
                continue

            trains_v = max(0.5, trains_u * max(0.20, float(e.flow_share)))
            mech_label = "Rolling-Stock Turnaround Contagion" if is_ta_wave else "Direct Propagation"

            prev_edge = edge_impacts.get((u, v))
            if prev_edge is None or d_arr_v > prev_edge["propagated_delay_min"]:
                edge_impacts[(u, v)] = {
                    "from_station_id": u,
                    "from_station": e.from_station,
                    "to_station_id": v,
                    "to_station": e.to_station,
                    "lat1": float(u_meta.lat or 0.0),
                    "lon1": float(u_meta.lon or 0.0),
                    "lat2": float(v_meta.lat or 0.0),
                    "lon2": float(v_meta.lon or 0.0),
                    "propagated_delay_min": round(d_arr_v, 2),
                    "mechanism": mech_label,
                    "hop": hop + 1,
                }

            prev_v = node_state.get(v)
            if prev_v is None or d_arr_v > prev_v["delay_min"] + 0.4:
                node_state[v] = {
                    "station_id": v,
                    "canonical_name": v_meta.canonical_name,
                    "lat": float(v_meta.lat or 0.0),
                    "lon": float(v_meta.lon or 0.0),
                    "delay_min": round(d_arr_v, 2),
                    "hop": hop + 1,
                    "mechanism": mech_label,
                    "affected_trains": round(trains_v, 1),
                    "turnaround_triggered": prev_v["turnaround_triggered"] if prev_v else False,
                }
                q.append((v, d_arr_v, hop + 1, trains_v, is_ta_wave))

                if include_turnaround and not is_ta_wave and hop + 1 <= max_hops - 1:
                    buf_v = float(v_meta.median_buffer_min)
                    gamma_v = float(v_meta.turnaround_gamma) * regime_mult
                    excess_delay = d_arr_v - (buf_v * 0.65)
                    if gamma_v > 0.05 and excess_delay > 1.5:
                        d_ta = excess_delay * gamma_v
                        if d_ta >= 1.5:
                            node_state[v]["turnaround_triggered"] = True
                            ta_trains = max(1.0, float(v_meta.hourly_departures) * 0.85)
                            q.append((v, d_ta, hop + 1, ta_trains, True))

    impacted_nodes = sorted(node_state.values(), key=lambda x: (-x["delay_min"], x["hop"]))
    impacted_edges = sorted(edge_impacts.values(), key=lambda x: -x["propagated_delay_min"])

    total_train_minutes_lost = round(sum(n["delay_min"] * n["affected_trains"] for n in impacted_nodes), 1)
    total_affected_trains = round(sum(n["affected_trains"] for n in impacted_nodes), 1)
    turnaround_hubs_hit = [n["canonical_name"] for n in impacted_nodes if n["turnaround_triggered"]]

    return {
        "origin": {
            "station_id": origin_station_id,
            "canonical_name": orig_m.canonical_name,
            "shock_min": shock_min,
            "regime": regime,
            "include_turnaround": include_turnaround,
        },
        "kpis": {
            "impacted_stations_count": len(impacted_nodes) - 1,
            "total_affected_trains": total_affected_trains,
            "total_train_minutes_lost": total_train_minutes_lost,
            "max_downstream_delay": impacted_nodes[1]["delay_min"] if len(impacted_nodes) > 1 else 0.0,
            "turnaround_hubs_triggered": turnaround_hubs_hit,
        },
        "nodes": impacted_nodes[:60],
        "edges": impacted_edges[:80],
    }


def _queueing_congestion_index(rho: float) -> float:
    rho_c = min(0.92, max(0.03, rho))
    return (rho_c ** 2) / (1.0 - rho_c)


def simulate_platform_expansion(con, station_id: int, extra_platforms: int = 1) -> Dict[str, Any]:
    row = con.execute("""
        SELECT
            c.station_id,
            c.canonical_name,
            s.lat,
            s.lon,
            c.total_stop_events,
            c.observed_platforms,
            c.peak_trains_per_hour,
            c.turnaround_share,
            c.occ_min_per_train,
            c.utilization_ratio,
            c.avg_arr_delay,
            c.avg_dwell_delta,
            c.pct_cancelled_stops,
            c.pagerank_delay_risk,
            c.median_buffer_min,
            c.turnaround_gamma
        FROM agg_station_capacity c
        JOIN stations s ON c.station_id = s.station_id
        WHERE c.station_id = ?
    """, [station_id]).fetchone()

    if not row:
        raise ValueError("Station not found in the platform capacity table.")

    (
        sid, cname, lat, lon, total_events, k0, peak_tph, ta_share,
        occ_min, rho0, arr_delay0, dwell_delta0, cancel_pct0,
        pagerank0, buf0, gamma0
    ) = row

    k0 = int(k0)
    rho0 = float(rho0)
    arr_delay0 = float(arr_delay0)
    dwell_delta0 = float(dwell_delta0)
    cancel_pct0 = float(cancel_pct0)
    pagerank0 = float(pagerank0)
    buf0 = float(buf0)
    gamma0 = float(gamma0)
    ta_share = float(ta_share)
    daily_trains = float(total_events) / 380.0

    out_edges = con.execute("""
        SELECT
            e.to_station_id,
            e.to_station,
            s2.lat AS lat2,
            s2.lon AS lon2,
            e.transits,
            e.transmission_beta,
            e.flow_share
        FROM agg_edge_transmission e
        JOIN stations s2 ON e.to_station_id = s2.station_id
        WHERE e.from_station_id = ?
        ORDER BY e.transits DESC
    """, [station_id]).fetchdf()

    q0 = _queueing_congestion_index(rho0)
    local_delay_share = min(0.68, 0.30 + 0.36 * rho0 + 0.22 * ta_share)

    def eval_step(dk: int) -> Dict[str, Any]:
        k_new = k0 + dk
        rho_new = round(rho0 * (k0 / k_new), 4)
        q_new = _queueing_congestion_index(rho_new)
        relief = 0.0 if dk == 0 else max(0.0, min(0.95, 1.0 - (q_new / q0)))

        new_dwell = round(max(0.0, dwell_delta0 * (1.0 - 0.78 * relief)), 3)
        new_arr = round(max(0.25, arr_delay0 * (1.0 - local_delay_share * relief)), 2)
        new_cancel = round(max(0.0, cancel_pct0 * (1.0 - 0.35 * relief)), 2)
        new_gamma = round(gamma0 * (k0 / k_new), 4)
        new_buf = round(buf0 + (12.0 * dk) / (k_new + 0.5), 1)
        new_pr = round(pagerank0 * (1.0 - 0.45 * local_delay_share * relief), 6)

        saved_per_train = max(0.0, (arr_delay0 - new_arr) + 0.50 * (dwell_delta0 - new_dwell))
        station_daily_saved = daily_trains * saved_per_train

        dep_relief = 0.75 * saved_per_train
        downstream_daily_saved = 0.0
        ds_list = []
        for e in out_edges.itertuples(index=False):
            branch_factor = 0.72 + 0.28 * float(e.flow_share)
            v_saved_per_train = dep_relief * float(e.transmission_beta) * branch_factor
            v_daily_trains = float(e.transits) / 380.0
            v_daily_saved = v_daily_trains * v_saved_per_train
            downstream_daily_saved += v_daily_saved
            if dk > 0 and v_daily_saved >= 0.5:
                ds_list.append({
                    "to_station_id": int(e.to_station_id),
                    "to_station": e.to_station,
                    "lat1": float(lat or 0.0),
                    "lon1": float(lon or 0.0),
                    "lat2": float(e.lat2 or 0.0),
                    "lon2": float(e.lon2 or 0.0),
                    "daily_trains": round(v_daily_trains, 1),
                    "delay_saved_per_train_min": round(v_saved_per_train, 2),
                    "daily_min_saved": round(v_daily_saved, 1),
                })

        total_daily_saved = round(station_daily_saved + downstream_daily_saved, 1)
        annual_hours_saved = round((total_daily_saved * 365.0) / 60.0, 0)

        return {
            "extra_platforms": dk,
            "platforms": k_new,
            "utilization_pct": round(rho_new * 100.0, 1),
            "congestion_relief_pct": round(relief * 100.0, 1),
            "avg_arr_delay": new_arr,
            "delta_arr_delay": round(new_arr - arr_delay0, 2),
            "avg_dwell_delta": new_dwell,
            "delta_dwell_delay": round(new_dwell - dwell_delta0, 3),
            "pct_cancelled_stops": new_cancel,
            "turnaround_gamma": new_gamma,
            "median_buffer_min": new_buf,
            "pagerank_delay_risk": new_pr,
            "station_daily_min_saved": round(station_daily_saved, 1),
            "downstream_daily_min_saved": round(downstream_daily_saved, 1),
            "total_daily_min_saved": total_daily_saved,
            "annual_train_hours_saved": int(annual_hours_saved),
            "downstream_impacts": ds_list[:20],
        }

    curve = [eval_step(step) for step in range(0, 6)]
    baseline = curve[0]
    selected = curve[extra_platforms]

    return {
        "station": {
            "station_id": int(sid),
            "canonical_name": cname,
            "lat": float(lat or 0.0),
            "lon": float(lon or 0.0),
            "daily_trains": round(daily_trains, 1),
            "peak_trains_per_hour": float(peak_tph),
            "occ_min_per_train": float(occ_min),
        },
        "baseline": baseline,
        "upgraded": selected,
        "curve": [
            {
                "extra_platforms": c["extra_platforms"],
                "platforms": c["platforms"],
                "utilization_pct": c["utilization_pct"],
                "avg_arr_delay": c["avg_arr_delay"],
                "avg_dwell_delta": c["avg_dwell_delta"],
                "total_daily_min_saved": c["total_daily_min_saved"],
            }
            for c in curve
        ],
    }


def deterministic_sql_fallback(con, question: str) -> tuple[str, str]:
    q_low = question.lower()
    route_code = extract_route_match(question)
    station_hit = extract_station_match(con, question)

    if any(k in q_low for k in ("compensat", "refund", "60 min", "120 min", "season", "bonus", "indennizz", "rimbors")):
        route_filter = f"AND r.route_id = '{route_code}'" if route_code else "AND r.is_trenord = TRUE"
        label = f"line {route_code}" if route_code else "mapped Trenord network"
        sql = f"""
SELECT
    COALESCE(r.route_id, 'OTHER') AS line_id,
    COALESCE(rt.route_long_name, 'Unmapped') AS line_name,
    COUNT(*) AS total_runs,
    SUM(CASE WHEN r.arr_delay_min BETWEEN 60 AND 119 THEN 1 ELSE 0 END) AS delay_60_119m_comp_25pct,
    SUM(CASE WHEN r.arr_delay_min >= 120 THEN 1 ELSE 0 END) AS delay_120m_plus_comp_50pct,
    SUM(CASE WHEN r.run_status = 'cancelled' THEN 1 ELSE 0 END) AS cancelled_refund_100pct
FROM train_runs r
LEFT JOIN routes rt ON r.route_id = rt.route_id
WHERE 1=1 {route_filter}
GROUP BY 1, 2
ORDER BY (delay_60_119m_comp_25pct + delay_120m_plus_comp_50pct) DESC
LIMIT 15
""".strip()
        summary = (
            f"Breakdown of runs on **{label}** exceeding EU Regulation 2021/782 compensation thresholds "
            f"(**25%** compensation between 60 and 119 min, **50%** >= 120 min, **100%** refund if cancelled, excluding force majeure events)."
        )
        return sql, summary

    if any(k in q_low for k in ("platform", "track", "saturat", "capacit", "binari", "saturazion")):
        sql = """
SELECT canonical_name AS station, observed_platforms AS current_platforms, peak_trains_per_hour AS peak_trains_h,
       ROUND(utilization_ratio * 100, 1) AS saturation_pct, avg_arr_delay AS mean_arr_delay_m, avg_dwell_delta AS dwell_delta_m
FROM agg_station_capacity
WHERE total_stop_events >= 10000
ORDER BY (utilization_ratio * avg_arr_delay) DESC
LIMIT 15
""".strip()
        summary = "Lombardy stations ranked by peak-hour platform saturation and associated arrival delay."
        return sql, summary

    if any(k in q_low for k in ("turnaround", "rolling", "stock", "termin", "giro", "materiale", "capolinea")):
        sql = """
SELECT canonical_name AS station, turnaround_pairs AS observed_pairs, median_buffer_min,
       turnaround_gamma AS gamma_contagion_coeff, avg_cascade_dep_delay AS cascade_delay_min, hourly_departures AS departures_per_h
FROM agg_node_turnaround
WHERE turnaround_pairs >= 100
ORDER BY (turnaround_gamma * hourly_departures) DESC
LIMIT 15
""".strip()
        summary = "Stations and terminals with the highest **rolling-stock turnaround** contagion risk (incoming arrival delay eroding same-platform departure turnaround buffers)."
        return sql, summary

    if any(k in q_low for k in ("olympic", "paralympic", "cortina", "valtellina", "tirano", "sondrio", "olimpiad")):
        sql = "SELECT * FROM agg_olympics_did ORDER BY period, corridor_group"
        summary = (
            "**Difference-in-Differences** comparison between Olympic corridors (Valtellina + Malpensa) and control commuter corridors: "
            "mean arrival delay drops by **-0.60 min** (p=0.049) during the Olympics and **-1.11 min** (p=0.0014) during the Paralympics, returning to baseline post-Games."
        )
        return sql, summary

    if any(k in q_low for k in ("strike", "fault", "disrupt", "notice", "weather", "guarante", "sciopero", "guast", "avvis", "maltempo")):
        sql = "SELECT * FROM agg_notices_impact ORDER BY delta_delay_min DESC"
        summary = (
            "Estimated daily marginal impact (OLS with HC3 robust standard errors and month fixed effects) by RFI/TI notice category in Lombardy, "
            "paired with weekday guaranteed commuter service windows (**06:00–09:00** and **18:00–21:00**)."
        )
        return sql, summary

    if any(k in q_low for k in ("surviv", "recover", "absorb", "kaplan", "cox", "stop", "sopravvivenz", "riassorb")):
        sql = """
SELECT dimension, group_name, stop_step, at_risk, survival_prob, ci_lower, ci_upper
FROM agg_survival_km
WHERE stop_step IN (0, 2, 4, 6, 8, 10, 12)
ORDER BY dimension, group_name, stop_step
""".strip()
        summary = "Estimated probability (Kaplan-Meier with terminal right-censoring) that an initial delay >= 10 min persists (> 5 min) after K subsequent stops."
        return sql, summary

    if station_hit is not None:
        sid = int(station_hit["station_id"])
        cname = station_hit["canonical_name"]
        sql = f"""
SELECT canonical_name AS station, total_stop_events AS stop_events, avg_arr_delay AS mean_arr_delay_min,
       avg_dwell_delta AS dwell_delta_min, pct_cancelled_stops AS pct_cancelled_stops,
       ROUND(betweenness_centrality, 4) AS betweenness, ROUND(pagerank_delay_risk, 5) AS pagerank_risk
FROM agg_node_propagation
WHERE station_id = {sid}
""".strip()
        summary = f"Topological and congestion metrics recorded for **{cname}** across 382 days."
        return sql, summary

    if route_code is not None:
        sql = f"""
SELECT r.route_id AS line_id, rt.route_long_name AS corridor, COUNT(*) AS total_runs,
       ROUND(AVG(r.arr_delay_min), 2) AS mean_arr_delay_min,
       QUANTILE_CONT(r.arr_delay_min, 0.90) AS p90_delay_min,
       ROUND(100.0 * SUM(CASE WHEN r.run_status = 'delayed' THEN 1 ELSE 0 END) / COUNT(*), 2) AS pct_delayed_5m,
       ROUND(100.0 * SUM(CASE WHEN r.run_status IN ('cancelled', 'partially_cancelled') THEN 1 ELSE 0 END) / COUNT(*), 2) AS pct_cancelled
FROM train_runs r
JOIN routes rt ON r.route_id = rt.route_id
WHERE r.route_id = '{route_code}'
GROUP BY 1, 2
""".strip()
        summary = f"Operational KPIs for line **{route_code}**."
        return sql, summary

    sql = """
SELECT r.route_id AS line_id, rt.route_long_name AS corridor, rt.service_type, COUNT(*) AS total_runs,
       ROUND(AVG(r.arr_delay_min), 2) AS mean_arr_delay_min,
       ROUND(100.0 * SUM(CASE WHEN r.run_status = 'delayed' THEN 1 ELSE 0 END) / COUNT(*), 2) AS pct_delayed_5m,
       ROUND(100.0 * SUM(CASE WHEN r.run_status IN ('cancelled', 'partially_cancelled') THEN 1 ELSE 0 END) / COUNT(*), 2) AS pct_cancelled
FROM train_runs r
JOIN routes rt ON r.route_id = rt.route_id
WHERE r.is_trenord = TRUE
GROUP BY 1, 2, 3
HAVING COUNT(*) >= 1000
ORDER BY mean_arr_delay_min DESC
LIMIT 15
""".strip()
    summary = "Top 15 Trenord lines (>= 1,000 runs) ranked by mean arrival delay."
    return sql, summary


def build_hybrid_answer(con, question: str) -> Dict[str, Any]:
    rag_hits = retrieve_rag(question, top_k=3)
    llm_cfg = detect_llm_backend()
    mode_used = "deterministic"
    sql_query = ""
    sql_result = None
    summary = ""

    if llm_cfg["provider"] != "deterministic":
        sql_prompt = (
            f"{DB_SCHEMA_PROMPT}\n\n"
            f"Generate ONLY a valid DuckDB SQL query (no markdown or comments) to answer:\n"
            f"Question: {question}"
        )
        raw_sql = call_llm_text(sql_prompt)
        if raw_sql:
            candidate_sql = re.sub(r"^```(?:sql)?|```$", "", raw_sql.strip(), flags=re.I | re.M).strip()
            try:
                sql_result = run_safe_select(con, candidate_sql, limit=25)
                sql_query = candidate_sql
                mode_used = f"llm:{llm_cfg['provider']}"
            except Exception:
                sql_result = None

    if sql_result is None:
        sql_query, summary = deterministic_sql_fallback(con, question)
        sql_result = run_safe_select(con, sql_query, limit=30)

    if mode_used.startswith("llm:"):
        rag_ctx = "\n\n".join(f"[{h['source']} - {h['section']}]: {h['text']}" for h in rag_hits)
        data_preview = json.dumps(sql_result["rows"][:12], ensure_ascii=False)
        synth_prompt = (
            f"You are an expert railway operations analyst for Lombardy. Answer in clear, concise English (max 6 lines) "
            f"combining the SQL query output and the RAG regulatory context below.\n"
            f"Question: {question}\n"
            f"SQL Data ({sql_result['row_count']} rows): {data_preview}\n"
            f"RAG Context:\n{rag_ctx}"
        )
        llm_summary = call_llm_text(synth_prompt)
        if llm_summary:
            summary = llm_summary.strip()

    return {
        "question": question,
        "engine_mode": mode_used,
        "summary": summary,
        "sql_query": sql_query,
        "sql_result": sql_result,
        "rag_sources": rag_hits,
    }


class AskRequest(BaseModel):
    question: str


class SqlRequest(BaseModel):
    sql: str


class SimulateRequest(BaseModel):
    station_id: int
    shock_min: float = 20.0
    regime: str = "peak"
    include_turnaround: bool = True


class PlatformSimRequest(BaseModel):
    station_id: int
    extra_platforms: int = 1


@app.get("/api/llm-status")
def api_llm_status():
    return detect_llm_backend()


@app.get("/api/overview")
def api_overview():
    con = get_con()
    try:
        kpis = con.execute("""
            SELECT
                COUNT(*) AS total_runs,
                SUM(CASE WHEN is_trenord THEN 1 ELSE 0 END) AS trenord_runs,
                ROUND(AVG(arr_delay_min), 2) AS mean_arr_delay,
                ROUND(100.0 * SUM(CASE WHEN run_status = 'delayed' THEN 1 ELSE 0 END) / COUNT(*), 2) AS pct_delayed,
                ROUND(100.0 * SUM(CASE WHEN run_status IN ('cancelled', 'partially_cancelled') THEN 1 ELSE 0 END) / COUNT(*), 2) AS pct_cancelled
            FROM train_runs
        """).fetchone()

        daily = con.execute("""
            SELECT
                CAST(service_date AS VARCHAR) AS service_date,
                total_runs,
                mean_arr_delay_min,
                disruption_pct,
                notices_sciopero
            FROM agg_daily_kpis
            WHERE has_data_gap = FALSE
            ORDER BY service_date
        """).fetchdf().to_dict(orient="records")

        notices = con.execute("""
            SELECT event_category, COUNT(*) AS cnt
            FROM rfi_notices
            WHERE is_lombardy_relevant = TRUE
            GROUP BY 1
            ORDER BY 2 DESC
        """).fetchdf().to_dict(orient="records")

        return {
            "kpis": {
                "total_runs": int(kpis[0]),
                "trenord_runs": int(kpis[1]),
                "mean_arr_delay": float(kpis[2]),
                "pct_delayed": float(kpis[3]),
                "pct_cancelled": float(kpis[4]),
            },
            "daily": daily,
            "notices": notices,
        }
    finally:
        con.close()


@app.get("/api/network")
def api_network():
    con = get_con()
    try:
        nodes = con.execute("""
            SELECT
                n.station_id, n.canonical_name, n.lat, n.lon, n.total_stop_events,
                n.avg_arr_delay, n.avg_dwell_delta, n.pct_cancelled_stops,
                n.betweenness_centrality, n.pagerank_delay_risk,
                n.incoming_daily_delay_added, n.outgoing_daily_delay_added,
                COALESCE(t.median_buffer_min, 15.0) AS median_buffer_min,
                COALESCE(t.turnaround_gamma, 0.0) AS turnaround_gamma,
                COALESCE(c.observed_platforms, 2) AS observed_platforms,
                ROUND(COALESCE(c.utilization_ratio, 0.30) * 100.0, 1) AS utilization_pct
            FROM agg_node_propagation n
            LEFT JOIN agg_node_turnaround t ON n.station_id = t.station_id
            LEFT JOIN agg_station_capacity c ON n.station_id = c.station_id
            ORDER BY n.pagerank_delay_risk DESC
        """).fetchdf().fillna(0).to_dict(orient="records")

        edges = con.execute("""
            SELECT
                e.from_station_id, e.from_station, e.to_station_id, e.to_station,
                s1.lat AS lat1, s1.lon AS lon1, s2.lat AS lat2, s2.lon AS lon2,
                e.transits, e.avg_dep_delay_from, e.avg_arr_delay_to,
                e.mean_delta_delay, e.pct_amplified_2m, e.daily_delay_min_added
            FROM agg_edge_propagation e
            JOIN stations s1 ON e.from_station_id = s1.station_id
            JOIN stations s2 ON e.to_station_id = s2.station_id
            ORDER BY e.daily_delay_min_added DESC
            LIMIT 100
        """).fetchdf().fillna(0).to_dict(orient="records")

        turnaround_hubs = con.execute("""
            SELECT canonical_name, turnaround_pairs, median_buffer_min, turnaround_gamma, avg_cascade_dep_delay, hourly_departures
            FROM agg_node_turnaround
            WHERE turnaround_pairs >= 100
            ORDER BY (turnaround_gamma * hourly_departures) DESC
            LIMIT 20
        """).fetchdf().fillna(0).to_dict(orient="records")

        return {"nodes": nodes, "edges": edges, "turnaround_hubs": turnaround_hubs}
    finally:
        con.close()


@app.post("/api/simulate")
def api_simulate(req: SimulateRequest):
    con = get_con()
    try:
        shock = max(5.0, min(90.0, float(req.shock_min)))
        res = simulate_contagion(
            con,
            origin_station_id=int(req.station_id),
            shock_min=shock,
            regime=req.regime,
            include_turnaround=req.include_turnaround,
        )
        if req.include_turnaround:
            res_no_ta = simulate_contagion(
                con,
                origin_station_id=int(req.station_id),
                shock_min=shock,
                regime=req.regime,
                include_turnaround=False,
            )
            res["kpis"]["turnaround_extra_train_min"] = round(
                res["kpis"]["total_train_minutes_lost"] - res_no_ta["kpis"]["total_train_minutes_lost"], 1
            )
        else:
            res["kpis"]["turnaround_extra_train_min"] = 0.0
        return res
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    finally:
        con.close()


@app.post("/api/simulate-platform")
def api_simulate_platform(req: PlatformSimRequest):
    con = get_con()
    try:
        dk = max(0, min(5, int(req.extra_platforms)))
        return simulate_platform_expansion(con, station_id=int(req.station_id), extra_platforms=dk)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    finally:
        con.close()


@app.get("/api/experiments")
def api_experiments():
    con = get_con()
    try:
        did = con.execute("SELECT * FROM agg_olympics_did ORDER BY period, corridor_group").fetchdf().to_dict(orient="records")
        km = con.execute("SELECT * FROM agg_survival_km ORDER BY dimension, group_name, stop_step").fetchdf().to_dict(orient="records")
        cox = con.execute("SELECT * FROM agg_survival_cox").fetchdf().to_dict(orient="records")
        notices_imp = con.execute("SELECT * FROM agg_notices_impact").fetchdf().to_dict(orient="records")
        return {"did": did, "km": km, "cox": cox, "notices_impact": notices_imp}
    finally:
        con.close()


@app.post("/api/ask")
def api_ask(req: AskRequest):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Empty question.")
    con = get_con()
    try:
        return build_hybrid_answer(con, req.question)
    finally:
        con.close()


@app.post("/api/sql")
def api_sql(req: SqlRequest):
    con = get_con()
    try:
        return run_safe_select(con, req.sql, limit=100)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    finally:
        con.close()


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Lombardy Rail Delays — Network Analytics & Hybrid RAG/SQL</title>
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
  <style>
    :root {
      --bg: #0f172a; --card: #1e293b; --border: #334155;
      --text: #f1f5f9; --muted: #94a3b8; --accent: #38bdf8; --green: #22c55e; --amber: #f59e0b; --red: #ef4444;
    }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); }
    header { padding: 18px 28px; background: #020617; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; }
    header h1 { margin: 0; font-size: 1.25rem; letter-spacing: -0.02em; }
    header span { color: var(--muted); font-size: 0.85rem; }
    .badge { background: #1e293b; border: 1px solid var(--accent); color: var(--accent); padding: 4px 10px; border-radius: 999px; font-size: 0.78rem; font-weight: 600; }
    nav { display: flex; gap: 8px; padding: 12px 28px; background: #0b1120; border-bottom: 1px solid var(--border); flex-wrap: wrap; }
    nav button { background: var(--card); color: var(--text); border: 1px solid var(--border); padding: 8px 16px; border-radius: 8px; cursor: pointer; font-weight: 600; }
    nav button.active { background: var(--accent); color: #020617; border-color: var(--accent); }
    main { padding: 24px 28px; max-width: 1440px; margin: 0 auto; }
    .tab { display: none; }
    .tab.active { display: block; }
    .kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 16px; margin-bottom: 24px; }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 18px; margin-bottom: 20px; }
    .kpi-label { color: var(--muted); font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.04em; }
    .kpi-val { font-size: 1.65rem; font-weight: 700; margin-top: 6px; color: var(--accent); }
    .grid-2 { display: grid; grid-template-columns: 1.35fr 1fr; gap: 20px; }
    @media (max-width: 960px) { .grid-2 { grid-template-columns: 1fr; } }
    h2 { margin-top: 0; font-size: 1.05rem; color: #e2e8f0; }
    #map { height: 500px; border-radius: 10px; border: 1px solid var(--border); }
    .leaflet-tile-pane { filter: invert(100%) hue-rotate(180deg) brightness(92%) contrast(90%); }
    table { width: 100%; border-collapse: collapse; font-size: 0.84rem; }
    th, td { padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; }
    th { color: var(--muted); font-weight: 600; background: rgba(2,6,23,0.4); position: sticky; top: 0; }
    .scroll-box { max-height: 360px; overflow: auto; border: 1px solid var(--border); border-radius: 8px; }
    .input-row { display: flex; gap: 10px; margin-bottom: 14px; flex-wrap: wrap; align-items: center; }
    input[type="text"], select, textarea { background: #0f172a; color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 9px 12px; font-family: inherit; font-size: 0.9rem; }
    input[type="text"] { flex: 1; }
    textarea { flex: 1; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 0.84rem; min-height: 90px; }
    .btn-primary { background: var(--accent); color: #020617; border: none; padding: 9px 16px; border-radius: 8px; font-weight: 700; cursor: pointer; }
    .btn-green { background: var(--green); color: #020617; border: none; padding: 9px 16px; border-radius: 8px; font-weight: 700; cursor: pointer; }
    .btn-secondary { background: #0f172a; color: var(--text); border: 1px solid var(--border); padding: 9px 14px; border-radius: 8px; font-weight: 600; cursor: pointer; }
    .btn-secondary:hover { border-color: var(--accent); }
    .sim-controls { display: flex; gap: 14px; flex-wrap: wrap; align-items: center; background: #0f172a; padding: 14px; border-radius: 10px; border: 1px solid var(--border); margin-bottom: 14px; }
    .sim-group { display: flex; flex-direction: column; gap: 4px; font-size: 0.8rem; color: var(--muted); }
    .sim-kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 12px; margin-bottom: 14px; }
    .sim-kpi-box { background: #0f172a; border: 1px solid var(--border); border-radius: 8px; padding: 12px; }
    .sub-val { font-size: 0.78rem; color: var(--muted); margin-top: 4px; }
    .pill { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.75rem; font-weight: 600; }
    .pill-direct { background: rgba(56,189,248,0.15); color: #38bdf8; }
    .pill-ta { background: rgba(239,68,68,0.18); color: #f87171; }
    .pill-epic { background: rgba(245,158,11,0.2); color: #fbbf24; }
    .chips { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 16px; }
    .chip { background: #0f172a; border: 1px solid var(--border); color: var(--muted); padding: 5px 11px; border-radius: 999px; font-size: 0.8rem; cursor: pointer; }
    .chip:hover { color: var(--text); border-color: var(--accent); }
    pre { background: #020617; border: 1px solid var(--border); padding: 12px; border-radius: 8px; overflow-x: auto; font-size: 0.82rem; color: #7dd3fc; }
    .rag-item { background: #0f172a; border-left: 3px solid var(--amber); padding: 10px 14px; border-radius: 6px; margin-bottom: 10px; font-size: 0.85rem; }
    .rag-meta { color: var(--amber); font-weight: 600; font-size: 0.78rem; margin-bottom: 4px; }
  </style>
</head>
<body>
  <header>
    <div>
      <h1>Lombardy Rail Delays — Network Analytics, Milano Cortina 2026 & Hybrid Assistant</h1>
      <span>Dataset: 1,448,525 runs · 18.27M stop events · 2,782 RFI/TI notices (Nov 2025 – Nov 2026)</span>
    </div>
    <div class="badge" id="llm-badge">AI Engine: loading...</div>
  </header>
  <nav>
    <button class="active" onclick="showTab('overview', this)">1. Overview & Time Series</button>
    <button onclick="showTab('network', this)">2. Graph, Contagion & +1 Platform Simulator</button>
    <button onclick="showTab('experiments', this)">3. Olympics, Survival & Notices</button>
    <button onclick="showTab('assistant', this)">4. Hybrid SQL + RAG Assistant</button>
  </nav>

  <main>
    <!-- TAB 1 -->
    <section id="tab-overview" class="tab active">
      <div class="kpi-grid" id="kpi-cards"></div>
      <div class="grid-2">
        <div class="card">
          <h2>Daily Trend: Mean Arrival Delay (min) & Disruption (%)</h2>
          <canvas id="dailyChart" height="130"></canvas>
        </div>
        <div class="card">
          <h2>RFI / Trenitalia Service Notices in Lombardy by Cause</h2>
          <canvas id="noticesChart" height="190"></canvas>
        </div>
      </div>
    </section>

    <!-- TAB 2 -->
    <section id="tab-network" class="tab">
      <!-- INCREMENTAL +1 PLATFORM SIMULATOR -->
      <div class="card" style="border-color: rgba(34,197,94,0.45);">
        <h2>Infrastructure Capacity Simulator: Incremental +1 Platform at a Time (What-If Capacity)</h2>
        <div class="sim-controls">
          <div class="sim-group" style="min-width:260px;">
            <label for="plat-station">Station to upgrade (current platforms & saturation)</label>
            <select id="plat-station" onchange="onPlatformStationChange()"></select>
          </div>
          <div class="sim-group">
            <label>Add / Remove Platforms incrementally</label>
            <div style="display:flex; gap:8px; align-items:center; flex-wrap:wrap;">
              <button class="btn-secondary" onclick="stepPlatforms(-1)">-1 Platform</button>
              <button class="btn-green" onclick="stepPlatforms(1)">+1 Platform</button>
              <button class="btn-secondary" onclick="setExtraPlatforms(2)">+2</button>
              <button class="btn-secondary" onclick="setExtraPlatforms(3)">+3</button>
              <button class="btn-secondary" onclick="setExtraPlatforms(0)">Reset (0)</button>
              <span id="plat-badge" class="badge" style="border-color:var(--green); color:var(--green); font-size:0.85rem;">+0 platforms added</span>
            </div>
          </div>
          <div style="margin-left:auto;">
            <button class="btn-secondary" onclick="resetBaseMap()">Base Topology View</button>
          </div>
        </div>

        <div class="sim-kpis" id="plat-kpis"></div>

        <div class="grid-2" style="margin-top:10px;">
          <div style="background:#0f172a; border:1px solid var(--border); border-radius:10px; padding:12px;">
            <h3 style="margin:0 0 8px 0; font-size:0.9rem; color:#e2e8f0;">Marginal Returns Curve (+0 -> +5 Platforms): Mean Delay & Minutes Saved/Day</h3>
            <canvas id="platCurveChart" height="125"></canvas>
          </div>
          <div style="background:#0f172a; border:1px solid var(--border); border-radius:10px; padding:12px;">
            <h3 style="margin:0 0 8px 0; font-size:0.9rem; color:#e2e8f0;">Downstream Benefit on Connected Stations</h3>
            <div class="scroll-box" style="max-height:215px;">
              <table id="plat-downstream-table">
                <thead><tr><th>Downstream Station</th><th>Trains/day</th><th>Delay Saved/Train</th><th>Min/Day Saved</th></tr></thead>
                <tbody></tbody>
              </table>
            </div>
          </div>
        </div>
      </div>

      <!-- SHOCK CONTAGION SIMULATOR -->
      <div class="card">
        <h2>Interactive Contagion & Rolling-Stock Turnaround Simulator (What-If Shock Propagation)</h2>
        <div class="sim-controls">
          <div class="sim-group" style="min-width:240px;">
            <label for="sim-station">Epicenter Station (or click a node on the map)</label>
            <select id="sim-station"></select>
          </div>
          <div class="sim-group">
            <label for="sim-shock">Primary Shock: <b id="sim-shock-val" style="color:var(--accent);">+20 min</b></label>
            <input type="range" id="sim-shock" min="5" max="60" step="5" value="20" oninput="document.getElementById('sim-shock-val').textContent='+'+this.value+' min'" />
          </div>
          <div class="sim-group">
            <label for="sim-regime">Operating Regime</label>
            <select id="sim-regime">
              <option value="peak">Peak Hours / Weekday</option>
              <option value="offpeak">Off-Peak / Weekend</option>
            </select>
          </div>
          <div class="sim-group" style="justify-content:center;">
            <label style="color:var(--text); cursor:pointer; display:flex; align-items:center; gap:6px; margin-top:14px;">
              <input type="checkbox" id="sim-turnaround" checked />
              Include Rolling-Stock Turnaround Contagion at terminals
            </label>
          </div>
          <div style="margin-left:auto; display:flex; gap:8px;">
            <button class="btn-primary" onclick="runSimulation()">Simulate Propagation</button>
          </div>
        </div>
        <div id="sim-results-panel" style="display:none;">
          <div class="sim-kpis" id="sim-kpis"></div>
        </div>
      </div>

      <div class="grid-2">
        <div class="card">
          <h2 id="map-title">Topological Delay Propagation Risk Map (Click a node to select)</h2>
          <div id="map"></div>
        </div>
        <div class="card">
          <h2 id="right-net-title">Top 20 Edges Generating / Amplifying Delay</h2>
          <div class="scroll-box" id="default-edges-wrap">
            <table id="edges-table">
              <thead><tr><th>From</th><th>To</th><th>Transits</th><th>Mean Delta</th><th>% Ampl. >=2m</th><th>Min/Day</th></tr></thead>
              <tbody></tbody>
            </table>
          </div>
          <div class="scroll-box" id="sim-nodes-wrap" style="display:none;">
            <table id="sim-nodes-table">
              <thead><tr><th>Impacted Station</th><th>Hop</th><th>Est. Delay</th><th>Runs</th><th>Mechanism</th></tr></thead>
              <tbody></tbody>
            </table>
          </div>
        </div>
      </div>

      <div class="grid-2">
        <div class="card">
          <h2>Top 20 Critical Nodes in the Lombardy Network (PageRank & Betweenness)</h2>
          <div class="scroll-box">
            <table id="nodes-table">
              <thead><tr><th>Station</th><th>Events</th><th>Arr. Delay</th><th>Dwell Delta</th><th>Betweenness</th><th>PageRank</th></tr></thead>
              <tbody></tbody>
            </table>
          </div>
        </div>
        <div class="card">
          <h2>Top 20 Hubs for Rolling-Stock Turnaround Risk at Terminals (Same Platform)</h2>
          <div class="scroll-box">
            <table id="turnaround-table">
              <thead><tr><th>Terminal / Hub</th><th>Pairs</th><th>Median Buffer</th><th>Gamma Coeff.</th><th>Cascade Delay</th><th>Departures/h</th></tr></thead>
              <tbody></tbody>
            </table>
          </div>
        </div>
      </div>
    </section>

    <!-- TAB 3 -->
    <section id="tab-experiments" class="tab">
      <div class="grid-2">
        <div class="card">
          <h2>Milano Cortina 2026 Olympics Impact (Olympic Corridors vs Control)</h2>
          <canvas id="didChart" height="145"></canvas>
        </div>
        <div class="card">
          <h2>Kaplan-Meier Survival Curve (Delay Persistence >= 10 min)</h2>
          <canvas id="kmChart" height="145"></canvas>
        </div>
      </div>
      <div class="card">
        <h2>Daily Marginal Impact of RFI/TI Service Notices on Network (OLS with HC3 Robust SE + Month FE)</h2>
        <div class="scroll-box">
          <table id="notices-imp-table">
            <thead><tr><th>Event Type</th><th>Active Days</th><th>Mean Delay Delta</th><th>p-value (Delay)</th><th>Disruption Delta</th><th>Cancellation Delta</th></tr></thead>
            <tbody></tbody>
          </table>
        </div>
      </div>
      <div class="grid-2">
        <div class="card">
          <h2>DiD Summary by Time Window (Excluding Strikes & Data Gaps)</h2>
          <div class="scroll-box">
            <table id="did-table">
              <thead><tr><th>Period</th><th>Group</th><th>Days</th><th>Runs/day</th><th>Mean Delay</th><th>P90</th><th>% Disruption</th></tr></thead>
              <tbody></tbody>
            </table>
          </div>
        </div>
        <div class="card">
          <h2>Cox Proportional Hazards Model (Recovery Below 5 min)</h2>
          <div class="scroll-box">
            <table id="cox-table">
              <thead><tr><th>Covariate</th><th>Coef</th><th>Hazard Ratio</th><th>Std. Err</th><th>p-value</th></tr></thead>
              <tbody></tbody>
            </table>
          </div>
        </div>
      </div>
    </section>

    <!-- TAB 4 -->
    <section id="tab-assistant" class="tab">
      <div class="card">
        <h2>Hybrid Text-to-SQL (DuckDB) + Regulatory RAG Assistant (Trenord / EU Reg. 2021/782 / ART)</h2>
        <div class="chips">
          <span class="chip" onclick="setQ('Which lines have the most runs with delay >= 60 minutes eligible for compensation?')">Compensation >= 60 min by line</span>
          <span class="chip" onclick="setQ('Which stations have the most saturated platforms during peak hours?')">Most saturated stations by platform</span>
          <span class="chip" onclick="setQ('Which terminals have the highest rolling-stock turnaround contagion?')">Rolling-stock turnaround hubs</span>
          <span class="chip" onclick="setQ('What was the impact of the Milano Cortina 2026 Olympics on delays?')">Milano Cortina 2026 impact</span>
          <span class="chip" onclick="setQ('What is the impact of strikes and faults, and what are the guaranteed service hours?')">Strikes, faults & guaranteed hours</span>
        </div>
        <div class="input-row">
          <input type="text" id="q-input" placeholder="Ask a question about Lombardy rail performance data or passenger refund/compensation rules..." />
          <button class="btn-primary" onclick="askHybrid()">Ask</button>
        </div>
        <div id="hybrid-output" style="display:none;">
          <p id="hybrid-summary" style="line-height:1.5; color:#e2e8f0;"></p>
          <div class="grid-2">
            <div>
              <h3 style="font-size:0.9rem; color:var(--muted);">Generated SQL Query</h3>
              <pre id="hybrid-sql"></pre>
              <div class="scroll-box" id="hybrid-table-wrap"></div>
            </div>
            <div>
              <h3 style="font-size:0.9rem; color:var(--muted);">Regulatory & Methodological Sources (RAG)</h3>
              <div id="hybrid-rag"></div>
            </div>
          </div>
        </div>
      </div>

      <div class="card">
        <h2>Direct SQL Console (Read-Only on DuckDB)</h2>
        <div class="input-row">
          <textarea id="sql-input">SELECT route_id, COUNT(*) AS runs, ROUND(AVG(arr_delay_min), 2) AS mean_delay_min
FROM train_runs
WHERE is_trenord = TRUE
GROUP BY 1
ORDER BY 3 DESC
LIMIT 10;</textarea>
        </div>
        <button class="btn-primary" onclick="runDirectSql()">Run SELECT</button>
        <div class="scroll-box" id="direct-sql-wrap" style="margin-top:14px;"></div>
      </div>
    </section>
  </main>

  <script>
    let mapInstance = null;
    let mapLayerGroup = null;
    let cachedNetworkData = null;
    let platCurveChart = null;
    let currentExtraPlatforms = 0;

    const NOTICE_CAT_EN = {
      'lavori': 'Planned Works',
      'guasto_infrastruttura': 'Infrastructure Fault',
      'altro': 'Other',
      'investimento': 'Track Incident / Trespass',
      'forze_ordine_emergenza': 'Police / Onboard Emergency',
      'sciopero': 'Rail Strike',
      'maltempo': 'Severe Weather'
    };

    const EVENT_TYPE_EN = {
      'Sciopero ferroviario': 'Rail Strike',
      'Investimento / Autorità giudiziaria': 'Track Incident / Police',
      'Maltempo / Allerta meteo': 'Severe Weather Alert',
      'Guasto infrastruttura / RFI': 'Infrastructure Fault (RFI)',
      "Forze dell'ordine / Emergenza bordo": 'Police / Onboard Emergency',
      'Lavori / Cantieri programmati': 'Planned Maintenance Works',
      'Giorno festivo / Weekend': 'Public Holiday / Weekend'
    };

    const GROUP_NAME_EN = {
      'Trenord': 'Trenord Regional',
      'Lunga_Percorrenza': 'Long Distance (AV/IC)',
      'Regionale_Confine': 'Cross-Border Regional'
    };

    function showTab(name, btn) {
      document.querySelectorAll('.tab').forEach(el => el.classList.remove('active'));
      document.querySelectorAll('nav button').forEach(el => el.classList.remove('active'));
      document.getElementById('tab-' + name).classList.add('active');
      btn.classList.add('active');
      if (name === 'network' && mapInstance) {
        setTimeout(() => mapInstance.invalidateSize(), 150);
      }
    }

    function renderDynamicTable(containerId, data) {
      const wrap = document.getElementById(containerId);
      if (!data || !data.rows || data.rows.length === 0) {
        wrap.innerHTML = '<p style="padding:12px;color:#94a3b8;">No results found.</p>';
        return;
      }
      let html = '<table><thead><tr>' + data.columns.map(c => `<th>${c}</th>`).join('') + '</tr></thead><tbody>';
      for (const r of data.rows) {
        html += '<tr>' + data.columns.map(c => `<td>${r[c] ?? ''}</td>`).join('') + '</tr>';
      }
      html += '</tbody></table>';
      wrap.innerHTML = html;
    }

    async function loadStatus() {
      const res = await fetch('/api/llm-status');
      const data = await res.json();
      document.getElementById('llm-badge').textContent = `AI Engine: ${data.provider} (${data.model})`;
    }

    async function loadOverview() {
      const res = await fetch('/api/overview');
      const data = await res.json();
      const k = data.kpis;
      document.getElementById('kpi-cards').innerHTML = `
        <div class="card"><div class="kpi-label">Analyzed Runs</div><div class="kpi-val">${k.total_runs.toLocaleString('en-US')}</div></div>
        <div class="card"><div class="kpi-label">Mapped Trenord Runs</div><div class="kpi-val">${k.trenord_runs.toLocaleString('en-US')}</div></div>
        <div class="card"><div class="kpi-label">Mean Arrival Delay</div><div class="kpi-val">${k.mean_arr_delay} min</div></div>
        <div class="card"><div class="kpi-label">Delayed Runs (>5m)</div><div class="kpi-val" style="color:#f59e0b">${k.pct_delayed}%</div></div>
        <div class="card"><div class="kpi-label">Cancelled / Partial</div><div class="kpi-val" style="color:#ef4444">${k.pct_cancelled}%</div></div>
      `;

      new Chart(document.getElementById('dailyChart'), {
        type: 'line',
        data: {
          labels: data.daily.map(d => d.service_date),
          datasets: [
            { label: 'Mean Arrival Delay (min)', data: data.daily.map(d => d.mean_arr_delay_min), borderColor: '#38bdf8', borderWidth: 1.5, pointRadius: 0, yAxisID: 'y' },
            { label: '% Disrupted Runs', data: data.daily.map(d => d.disruption_pct), borderColor: '#f59e0b', borderWidth: 1.2, pointRadius: 0, yAxisID: 'y1' }
          ]
        },
        options: {
          responsive: true,
          scales: {
            x: { ticks: { color: '#94a3b8', maxTicksLimit: 12 } },
            y: { position: 'left', ticks: { color: '#38bdf8' } },
            y1: { position: 'right', grid: { drawOnChartArea: false }, ticks: { color: '#f59e0b' } }
          },
          plugins: { legend: { labels: { color: '#e2e8f0' } } }
        }
      });

      new Chart(document.getElementById('noticesChart'), {
        type: 'bar',
        data: {
          labels: data.notices.map(n => NOTICE_CAT_EN[n.event_category] || n.event_category),
          datasets: [{ label: 'Lombardy RFI/TI Notices', data: data.notices.map(n => n.cnt), backgroundColor: '#38bdf8' }]
        },
        options: {
          indexAxis: 'y',
          scales: { x: { ticks: { color: '#94a3b8' } }, y: { ticks: { color: '#e2e8f0' } } },
          plugins: { legend: { display: false } }
        }
      });
    }

    function renderBaseMapLayers() {
      if (!mapLayerGroup || !cachedNetworkData) return;
      mapLayerGroup.clearLayers();
      document.getElementById('map-title').textContent = 'Topological Delay Propagation Risk Map (Click a node to select)';
      document.getElementById('right-net-title').textContent = 'Top 20 Edges Generating / Amplifying Delay';
      document.getElementById('default-edges-wrap').style.display = 'block';
      document.getElementById('sim-nodes-wrap').style.display = 'none';
      document.getElementById('sim-results-panel').style.display = 'none';

      cachedNetworkData.edges.slice(0, 45).forEach(e => {
        if (e.lat1 && e.lon1 && e.lat2 && e.lon2) {
          const color = e.mean_delta_delay > 0.5 ? '#ef4444' : '#f59e0b';
          L.polyline([[e.lat1, e.lon1], [e.lat2, e.lon2]], { color, weight: 3, opacity: 0.75 })
            .bindPopup(`<b>${e.from_station} → ${e.to_station}</b><br>Mean delta: ${e.mean_delta_delay} min<br>Daily delay added: ${e.daily_delay_min_added} min`)
            .addTo(mapLayerGroup);
        }
      });

      cachedNetworkData.nodes.slice(0, 90).forEach(n => {
        if (n.lat && n.lon) {
          const r = Math.max(4.5, Math.min(16, n.pagerank_delay_risk * 900));
          const marker = L.circleMarker([n.lat, n.lon], {
            radius: r, fillColor: '#38bdf8', color: '#020617', weight: 1, fillOpacity: 0.88
          });
          marker.bindTooltip(`${n.canonical_name} (${n.observed_platforms} platforms · sat. ${n.utilization_pct}%)`);
          marker.on('click', () => {
            document.getElementById('sim-station').value = String(n.station_id);
            document.getElementById('plat-station').value = String(n.station_id);
            currentExtraPlatforms = 0;
            runPlatformSim(false);
          });
          marker.addTo(mapLayerGroup);
        }
      });
    }

    function resetBaseMap() {
      renderBaseMapLayers();
      if (mapInstance) mapInstance.setView([45.58, 9.45], 9);
    }

    function onPlatformStationChange() {
      currentExtraPlatforms = 0;
      runPlatformSim(false);
    }

    function stepPlatforms(delta) {
      currentExtraPlatforms = Math.max(0, Math.min(5, currentExtraPlatforms + delta));
      runPlatformSim(true);
    }

    function setExtraPlatforms(val) {
      currentExtraPlatforms = Math.max(0, Math.min(5, val));
      runPlatformSim(val > 0);
    }

    async function runPlatformSim(updateMapOverlay) {
      const stationId = parseInt(document.getElementById('plat-station').value, 10);
      if (!stationId) return;

      const res = await fetch('/api/simulate-platform', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ station_id: stationId, extra_platforms: currentExtraPlatforms })
      });
      const data = await res.json();
      if (!res.ok) return;

      const b = data.baseline;
      const u = data.upgraded;
      const dk = u.extra_platforms;

      document.getElementById('plat-badge').textContent =
        dk === 0
          ? `Baseline: ${b.platforms} platforms (none added)`
          : `+${dk} ${dk === 1 ? 'platform added' : 'platforms added'} (${b.platforms} → ${u.platforms} platforms)`;

      const delayColor = dk > 0 && u.delta_arr_delay < 0 ? '#22c55e' : '#38bdf8';
      const dwellColor = dk > 0 && u.delta_dwell_delay < 0 ? '#22c55e' : '#38bdf8';

      document.getElementById('plat-kpis').innerHTML = `
        <div class="sim-kpi-box">
          <div class="kpi-label">Platforms & Peak Saturation</div>
          <div class="kpi-val" style="font-size:1.3rem;">${u.platforms} plat. (${u.utilization_pct}%)</div>
          <div class="sub-val">Baseline: ${b.platforms} plat. (${b.utilization_pct}% sat.)</div>
        </div>
        <div class="sim-kpi-box">
          <div class="kpi-label">Mean Arrival Delay</div>
          <div class="kpi-val" style="font-size:1.3rem; color:${delayColor};">${u.avg_arr_delay} min</div>
          <div class="sub-val">Before: ${b.avg_arr_delay} min (${u.delta_arr_delay > 0 ? '+' : ''}${u.delta_arr_delay} min)</div>
        </div>
        <div class="sim-kpi-box">
          <div class="kpi-label">Extra Dwell Time (Dwell Delta)</div>
          <div class="kpi-val" style="font-size:1.3rem; color:${dwellColor};">+${u.avg_dwell_delta} min</div>
          <div class="sub-val">Before: +${b.avg_dwell_delta} min (${u.delta_dwell_delay} min)</div>
        </div>
        <div class="sim-kpi-box">
          <div class="kpi-label">Turnaround Contagion (γ)</div>
          <div class="kpi-val" style="font-size:1.3rem; color:#f59e0b;">${u.turnaround_gamma}</div>
          <div class="sub-val">Before: ${b.turnaround_gamma} · Buffer: ${u.median_buffer_min}m</div>
        </div>
        <div class="sim-kpi-box">
          <div class="kpi-label">Train-Minutes Saved / Day</div>
          <div class="kpi-val" style="font-size:1.3rem; color:#22c55e;">${u.total_daily_min_saved.toLocaleString('en-US')} min</div>
          <div class="sub-val">~${u.annual_train_hours_saved.toLocaleString('en-US')} train-hours / year</div>
        </div>
      `;

      const dsRows = u.downstream_impacts || [];
      document.querySelector('#plat-downstream-table tbody').innerHTML =
        dsRows.length === 0
          ? `<tr><td colspan="4" style="color:#94a3b8;">${dk === 0 ? 'Click "+1 Platform" to simulate downstream delay reduction.' : 'No significant downstream impact.'}</td></tr>`
          : dsRows.map(d => `
              <tr>
                <td><b>${d.to_station}</b></td>
                <td>${d.daily_trains}</td>
                <td style="color:#22c55e;">-${d.delay_saved_per_train_min} min</td>
                <td><b style="color:#22c55e;">-${d.daily_min_saved} min/d</b></td>
              </tr>
            `).join('');

      const ctx = document.getElementById('platCurveChart');
      if (platCurveChart) platCurveChart.destroy();
      platCurveChart = new Chart(ctx, {
        type: 'line',
        data: {
          labels: data.curve.map(c => `+${c.extra_platforms} (${c.platforms} plat.)`),
          datasets: [
            {
              label: 'Mean Arrival Delay (min)',
              data: data.curve.map(c => c.avg_arr_delay),
              borderColor: '#38bdf8',
              backgroundColor: 'rgba(56,189,248,0.15)',
              pointRadius: data.curve.map(c => c.extra_platforms === dk ? 7 : 3),
              pointBackgroundColor: data.curve.map(c => c.extra_platforms === dk ? '#ffffff' : '#38bdf8'),
              yAxisID: 'y',
              tension: 0.25
            },
            {
              label: 'Train-Minutes Saved / Day (Network)',
              data: data.curve.map(c => c.total_daily_min_saved),
              borderColor: '#22c55e',
              backgroundColor: 'rgba(34,197,94,0.15)',
              pointRadius: data.curve.map(c => c.extra_platforms === dk ? 7 : 3),
              pointBackgroundColor: data.curve.map(c => c.extra_platforms === dk ? '#ffffff' : '#22c55e'),
              yAxisID: 'y1',
              tension: 0.25
            }
          ]
        },
        options: {
          responsive: true,
          scales: {
            x: { ticks: { color: '#e2e8f0' } },
            y: { position: 'left', ticks: { color: '#38bdf8' }, title: { display: true, text: 'Delay (min)', color: '#38bdf8' } },
            y1: { position: 'right', grid: { drawOnChartArea: false }, ticks: { color: '#22c55e' }, title: { display: true, text: 'Min saved/day', color: '#22c55e' } }
          },
          plugins: { legend: { labels: { color: '#e2e8f0' } } }
        }
      });

      if (updateMapOverlay && mapLayerGroup) {
        mapLayerGroup.clearLayers();
        document.getElementById('map-title').textContent =
          `Upgrade Impact: ${data.station.canonical_name} (+${dk} ${dk === 1 ? 'platform' : 'platforms'} → ${u.platforms} total)`;

        dsRows.forEach(d => {
          if (d.lat1 && d.lon1 && d.lat2 && d.lon2) {
            L.polyline([[d.lat1, d.lon1], [d.lat2, d.lon2]], {
              color: '#22c55e',
              weight: Math.max(3, Math.min(7, d.daily_min_saved / 8)),
              opacity: 0.88
            }).bindPopup(`<b>${data.station.canonical_name} → ${d.to_station}</b><br>Saved: <b>-${d.daily_min_saved} min/day</b> (-${d.delay_saved_per_train_min} min/train)`)
              .addTo(mapLayerGroup);

            L.circleMarker([d.lat2, d.lon2], {
              radius: Math.max(6, Math.min(13, 5 + d.daily_min_saved / 10)),
              fillColor: '#38bdf8',
              color: '#020617',
              weight: 1.5,
              fillOpacity: 0.9
            }).bindPopup(`<b>${d.to_station}</b><br>Downstream benefit: <b>-${d.daily_min_saved} min/day</b>`)
              .addTo(mapLayerGroup);
          }
        });

        if (data.station.lat && data.station.lon) {
          L.circleMarker([data.station.lat, data.station.lon], {
            radius: 14,
            fillColor: '#22c55e',
            color: '#ffffff',
            weight: 3,
            fillOpacity: 0.95
          }).bindPopup(`<b>${data.station.canonical_name}</b><br>New platforms: <b>${u.platforms}</b> (+${dk})<br>Mean delay: ${b.avg_arr_delay}m → <b>${u.avg_arr_delay}m</b>`)
            .addTo(mapLayerGroup);
          mapInstance.setView([data.station.lat, data.station.lon], 10);
        }
      }
    }

    async function runSimulation() {
      const stationId = parseInt(document.getElementById('sim-station').value, 10);
      const shockMin = parseFloat(document.getElementById('sim-shock').value);
      const regime = document.getElementById('sim-regime').value;
      const includeTurnaround = document.getElementById('sim-turnaround').checked;

      const res = await fetch('/api/simulate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          station_id: stationId,
          shock_min: shockMin,
          regime: regime,
          include_turnaround: includeTurnaround
        })
      });
      const data = await res.json();
      if (!res.ok) return;

      const k = data.kpis;
      const hubsTxt = k.turnaround_hubs_triggered.length > 0 ? k.turnaround_hubs_triggered.slice(0, 4).join(', ') : 'None';
      document.getElementById('sim-results-panel').style.display = 'block';
      document.getElementById('sim-kpis').innerHTML = `
        <div class="sim-kpi-box"><div class="kpi-label">Contagion Stations</div><div class="kpi-val" style="font-size:1.35rem;">${k.impacted_stations_count}</div></div>
        <div class="sim-kpi-box"><div class="kpi-label">Affected Runs</div><div class="kpi-val" style="font-size:1.35rem; color:#f59e0b;">~${Math.round(k.total_affected_trains)}</div></div>
        <div class="sim-kpi-box"><div class="kpi-label">Train-Minutes Lost</div><div class="kpi-val" style="font-size:1.35rem; color:#ef4444;">${k.total_train_minutes_lost.toLocaleString('en-US')}</div></div>
        <div class="sim-kpi-box"><div class="kpi-label">Turnaround Extra Loss</div><div class="kpi-val" style="font-size:1.35rem; color:#a855f7;">+${k.turnaround_extra_train_min.toLocaleString('en-US')} min</div></div>
        <div class="sim-kpi-box"><div class="kpi-label">Triggered Terminals</div><div style="font-size:0.85rem; font-weight:600; margin-top:8px; color:#e2e8f0;">${hubsTxt}</div></div>
      `;

      document.getElementById('map-title').textContent = `Contagion Wave from ${data.origin.canonical_name} (+${shockMin} min)`;
      document.getElementById('right-net-title').textContent = `Impacted Stations (${data.nodes.length})`;
      document.getElementById('default-edges-wrap').style.display = 'none';
      document.getElementById('sim-nodes-wrap').style.display = 'block';

      document.querySelector('#sim-nodes-table tbody').innerHTML = data.nodes.slice(0, 25).map(n => {
        const pillClass = n.hop === 0 ? 'pill-epic' : (n.mechanism.includes('Turnaround') ? 'pill-ta' : 'pill-direct');
        return `<tr>
          <td><b>${n.canonical_name}</b></td>
          <td>${n.hop}</td>
          <td><b style="color:${n.delay_min >= 10 ? '#ef4444' : '#f59e0b'}">+${n.delay_min} min</b></td>
          <td>${n.affected_trains}</td>
          <td><span class="pill ${pillClass}">${n.mechanism}</span></td>
        </tr>`;
      }).join('');

      mapLayerGroup.clearLayers();
      data.edges.forEach(e => {
        if (e.lat1 && e.lon1 && e.lat2 && e.lon2) {
          const isTa = e.mechanism.includes('Turnaround');
          const color = isTa ? '#a855f7' : (e.propagated_delay_min >= 10 ? '#ef4444' : '#f59e0b');
          L.polyline([[e.lat1, e.lon1], [e.lat2, e.lon2]], {
            color,
            weight: Math.max(2.5, Math.min(6, e.propagated_delay_min / 3.5)),
            opacity: 0.85,
            dashArray: isTa ? '6, 6' : null
          }).bindPopup(`<b>${e.from_station} → ${e.to_station}</b><br>Propagated delay: <b>+${e.propagated_delay_min} min</b><br>Mechanism: ${e.mechanism}`)
            .addTo(mapLayerGroup);
        }
      });

      data.nodes.forEach(n => {
        if (n.lat && n.lon) {
          const isEpic = n.hop === 0;
          const fill = isEpic ? '#ffffff' : (n.delay_min >= 12 ? '#ef4444' : (n.delay_min >= 5 ? '#f59e0b' : '#38bdf8'));
          const stroke = isEpic ? '#ef4444' : '#020617';
          const r = isEpic ? 13 : Math.max(5, Math.min(14, n.delay_min * 0.75));
          const m = L.circleMarker([n.lat, n.lon], {
            radius: r, fillColor: fill, color: stroke, weight: isEpic ? 3 : 1, fillOpacity: 0.92
          });
          m.bindPopup(`<b>${n.canonical_name}</b> (Hop ${n.hop})<br>Est. delay: <b>+${n.delay_min} min</b><br>Mechanism: ${n.mechanism}`);
          m.on('click', () => {
            document.getElementById('sim-station').value = String(n.station_id);
            runSimulation();
          });
          m.addTo(mapLayerGroup);
        }
      });

      const origNode = data.nodes[0];
      if (origNode && origNode.lat && origNode.lon) {
        mapInstance.setView([origNode.lat, origNode.lon], 10);
      }
    }

    async function loadNetwork() {
      const res = await fetch('/api/network');
      const data = await res.json();
      cachedNetworkData = data;

      const sortedByName = [...data.nodes].sort((a, b) => a.canonical_name.localeCompare(b.canonical_name));
      const selShock = document.getElementById('sim-station');
      selShock.innerHTML = sortedByName.map(n => `<option value="${n.station_id}">${n.canonical_name}</option>`).join('');
      const defaultHub = data.nodes.find(n => n.canonical_name.includes('Rogoredo')) || data.nodes[0];
      if (defaultHub) selShock.value = String(defaultHub.station_id);

      const selPlat = document.getElementById('plat-station');
      selPlat.innerHTML = sortedByName.map(n =>
        `<option value="${n.station_id}">${n.canonical_name} (${n.observed_platforms} platforms · sat. ${n.utilization_pct}%)</option>`
      ).join('');
      const defaultBottleneck = data.nodes.find(n => n.canonical_name === 'Brescia') || data.nodes[0];
      if (defaultBottleneck) selPlat.value = String(defaultBottleneck.station_id);

      document.querySelector('#edges-table tbody').innerHTML = data.edges.slice(0, 20).map(e => `
        <tr><td>${e.from_station}</td><td>${e.to_station}</td><td>${e.transits}</td>
        <td>${e.mean_delta_delay > 0 ? '+' : ''}${e.mean_delta_delay}m</td><td>${e.pct_amplified_2m}%</td><td><b>${e.daily_delay_min_added}</b></td></tr>
      `).join('');

      document.querySelector('#nodes-table tbody').innerHTML = data.nodes.slice(0, 20).map(n => `
        <tr><td><b>${n.canonical_name}</b></td><td>${n.total_stop_events.toLocaleString('en-US')}</td><td>${n.avg_arr_delay}m</td>
        <td>+${n.avg_dwell_delta}m</td><td>${n.betweenness_centrality}</td><td><b>${n.pagerank_delay_risk}</b></td></tr>
      `).join('');

      document.querySelector('#turnaround-table tbody').innerHTML = (data.turnaround_hubs || []).map(t => `
        <tr><td><b>${t.canonical_name}</b></td><td>${t.turnaround_pairs.toLocaleString('en-US')}</td><td>${t.median_buffer_min} min</td>
        <td><b>${t.turnaround_gamma}</b></td><td>+${t.avg_cascade_dep_delay ?? 0}m</td><td>${t.hourly_departures}/h</td></tr>
      `).join('');

      mapInstance = L.map('map').setView([45.58, 9.45], 9);
      L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
        attribution: '&copy; OpenStreetMap'
      }).addTo(mapInstance);
      mapLayerGroup = L.layerGroup().addTo(mapInstance);
      renderBaseMapLayers();
      runPlatformSim(false);
    }

    async function loadExperiments() {
      const res = await fetch('/api/experiments');
      const data = await res.json();

      document.querySelector('#notices-imp-table tbody').innerHTML = (data.notices_impact || []).map(r => `
        <tr><td><b>${EVENT_TYPE_EN[r.event_type] || r.event_type}</b></td><td>${r.days_active}</td><td>${r.delta_delay_min > 0 ? '+' : ''}${r.delta_delay_min} min</td>
        <td>${r.delay_p}</td><td>${r.delta_disruption_pct > 0 ? '+' : ''}${r.delta_disruption_pct}%</td><td>${r.delta_cancel_pct > 0 ? '+' : ''}${r.delta_cancel_pct}%</td></tr>
      `).join('');

      document.querySelector('#did-table tbody').innerHTML = data.did.map(r => `
        <tr><td>${r.period}</td><td>${r.corridor_group}</td><td>${r.days}</td><td>${r.avg_daily_runs}</td>
        <td><b>${r.mean_arr_delay}m</b></td><td>${r.p90_arr_delay}m</td><td>${r.disruption_pct}%</td></tr>
      `).join('');

      document.querySelector('#cox-table tbody').innerHTML = data.cox.map(r => `
        <tr><td><b>${r.covariate}</b></td><td>${r.coef}</td><td><b>${r.hazard_ratio}</b></td><td>${r.se_coef}</td><td>${r.p_value}</td></tr>
      `).join('');

      const periods = ['1_Pre_Olympics', '2_Olympics', '3_Paralympics', '4_Post_Olympics'];
      const oly = periods.map(p => (data.did.find(d => d.period === p && d.corridor_group === 'Olympic_Corridors') || {}).mean_arr_delay);
      const ctrl = periods.map(p => (data.did.find(d => d.period === p && d.corridor_group === 'Control_Commuter') || {}).mean_arr_delay);

      new Chart(document.getElementById('didChart'), {
        type: 'bar',
        data: {
          labels: ['Pre-Olympics', 'Olympics (Feb 6–22)', 'Paralympics (Mar 6–15)', 'Post-Olympics'],
          datasets: [
            { label: 'Olympic Corridors (Valtellina + Malpensa)', data: oly, backgroundColor: '#22c55e' },
            { label: 'Control Commuter Corridors', data: ctrl, backgroundColor: '#64748b' }
          ]
        },
        options: {
          scales: { x: { ticks: { color: '#e2e8f0' } }, y: { ticks: { color: '#94a3b8' }, title: { display: true, text: 'Mean delay (min)', color: '#94a3b8' } } },
          plugins: { legend: { labels: { color: '#e2e8f0' } } }
        }
      });

      const kmSvc = data.km.filter(r => r.dimension === 'service_group' && r.stop_step <= 15);
      const steps = [...new Set(kmSvc.map(r => r.stop_step))];
      const colors = { 'Trenord': '#ef4444', 'Lunga_Percorrenza': '#38bdf8', 'Regionale_Confine': '#22c55e' };
      const datasets = Object.keys(colors).map(grp => ({
        label: GROUP_NAME_EN[grp] || grp,
        data: steps.map(s => (kmSvc.find(r => r.group_name === grp && r.stop_step === s) || {}).survival_prob),
        borderColor: colors[grp],
        tension: 0.2
      }));

      new Chart(document.getElementById('kmChart'), {
        type: 'line',
        data: { labels: steps, datasets },
        options: {
          scales: {
            x: { ticks: { color: '#94a3b8' }, title: { display: true, text: 'Subsequent stops after delay >= 10m', color: '#94a3b8' } },
            y: { min: 0, max: 1, ticks: { color: '#94a3b8' }, title: { display: true, text: 'Prob. delay persistence > 5m', color: '#94a3b8' } }
          },
          plugins: { legend: { labels: { color: '#e2e8f0' } } }
        }
      });
    }

    function setQ(txt) {
      document.getElementById('q-input').value = txt;
      askHybrid();
    }

    async function askHybrid() {
      const question = document.getElementById('q-input').value.trim();
      if (!question) return;
      const res = await fetch('/api/ask', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question })
      });
      const data = await res.json();
      document.getElementById('hybrid-output').style.display = 'block';
      document.getElementById('hybrid-summary').innerHTML = data.summary;
      document.getElementById('hybrid-sql').textContent = data.sql_query;
      renderDynamicTable('hybrid-table-wrap', data.sql_result);
      document.getElementById('hybrid-rag').innerHTML = data.rag_sources.map(s => `
        <div class="rag-item">
          <div class="rag-meta">${s.source} · ${s.section} (score: ${s.score})</div>
          <div>${s.text}</div>
        </div>
      `).join('');
    }

    async function runDirectSql() {
      const sql = document.getElementById('sql-input').value;
      const res = await fetch('/api/sql', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ sql })
      });
      const data = await res.json();
      if (!res.ok) {
        document.getElementById('direct-sql-wrap').innerHTML = `<p style="padding:12px;color:#ef4444;">Error: ${data.detail}</p>`;
        return;
      }
      renderDynamicTable('direct-sql-wrap', data);
    }

    loadStatus();
    loadOverview();
    loadNetwork();
    loadExperiments();
    runDirectSql();
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index():
    return DASHBOARD_HTML
