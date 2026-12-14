from pathlib import Path
import duckdb
import networkx as nx
import pyarrow as pa

DB_PATH = Path("data/lombardy_rail.duckdb")


def main():
    con = duckdb.connect(str(DB_PATH))

    print("1/3 Calcolo KPI giornalieri (agg_daily_kpis)...")
    con.execute("""
        CREATE OR REPLACE TABLE agg_daily_kpis AS
        WITH notice_counts AS (
            SELECT
                notice_date,
                COUNT(*) AS total_notices_lomb,
                SUM(CASE WHEN event_category = 'sciopero' THEN 1 ELSE 0 END) AS notices_sciopero,
                SUM(CASE WHEN event_category = 'guasto_infrastruttura' THEN 1 ELSE 0 END) AS notices_guasto,
                SUM(CASE WHEN event_category = 'investimento' THEN 1 ELSE 0 END) AS notices_investimento,
                SUM(CASE WHEN event_category = 'maltempo' THEN 1 ELSE 0 END) AS notices_maltempo,
                SUM(CASE WHEN event_category = 'lavori' THEN 1 ELSE 0 END) AS notices_lavori
            FROM rfi_notices
            WHERE is_lombardy_relevant = TRUE
            GROUP BY 1
        )
        SELECT
            q.service_date,
            EXTRACT(ISODOW FROM q.service_date) AS dow,
            CASE WHEN EXTRACT(ISODOW FROM q.service_date) IN (6, 7) THEN TRUE ELSE FALSE END AS is_weekend,
            q.has_data_gap,
            COUNT(r.run_id) AS total_runs,
            SUM(CASE WHEN r.is_trenord THEN 1 ELSE 0 END) AS trenord_runs,
            SUM(CASE WHEN r.run_status = 'delayed' THEN 1 ELSE 0 END) AS delayed_runs,
            SUM(CASE WHEN r.run_status = 'cancelled' THEN 1 ELSE 0 END) AS cancelled_runs,
            SUM(CASE WHEN r.run_status = 'partially_cancelled' THEN 1 ELSE 0 END) AS part_cancelled_runs,
            ROUND(100.0 * SUM(CASE WHEN r.run_status IN ('delayed', 'cancelled', 'partially_cancelled') THEN 1 ELSE 0 END)
                  / NULLIF(COUNT(r.run_id), 0), 2) AS disruption_pct,
            ROUND(AVG(r.arr_delay_min), 2) AS mean_arr_delay_min,
            QUANTILE_CONT(r.arr_delay_min, 0.90) AS p90_arr_delay_min,
            COALESCE(n.total_notices_lomb, 0) AS notices_lomb,
            COALESCE(n.notices_sciopero, 0) AS notices_sciopero,
            COALESCE(n.notices_guasto, 0) AS notices_guasto,
            COALESCE(n.notices_investimento, 0) AS notices_investimento,
            COALESCE(n.notices_maltempo, 0) AS notices_maltempo,
            COALESCE(n.notices_lavori, 0) AS notices_lavori
        FROM daily_ingestion_quality q
        LEFT JOIN train_runs r ON q.service_date = r.service_date
        LEFT JOIN notice_counts n ON q.service_date = n.notice_date
        GROUP BY ALL
        ORDER BY q.service_date;
    """)

    print("2/3 Calcolo propagazione su archi diretti (agg_edge_propagation)...")
    con.execute("""
        CREATE OR REPLACE TABLE agg_edge_propagation AS
        WITH ordered_lomb_stops AS (
            SELECT
                e.run_id,
                e.stop_sequence,
                e.station_id,
                e.arr_delay_min,
                e.dep_delay_min,
                LAG(e.stop_sequence) OVER (PARTITION BY e.run_id ORDER BY e.stop_sequence) AS prev_seq,
                LAG(e.station_id) OVER (PARTITION BY e.run_id ORDER BY e.stop_sequence) AS prev_station_id,
                LAG(e.dep_delay_min) OVER (PARTITION BY e.run_id ORDER BY e.stop_sequence) AS prev_dep_delay
            FROM stop_events e
            JOIN stations s ON e.station_id = s.station_id
            WHERE s.is_lombardy_net = TRUE
              AND e.stop_status = 'regular'
              AND e.is_anomaly = FALSE
        )
        SELECT
            o.prev_station_id AS from_station_id,
            s1.canonical_name AS from_station,
            o.station_id AS to_station_id,
            s2.canonical_name AS to_station,
            COUNT(*) AS transits,
            ROUND(AVG(o.prev_dep_delay), 2) AS avg_dep_delay_from,
            ROUND(AVG(o.arr_delay_min), 2) AS avg_arr_delay_to,
            ROUND(AVG(o.arr_delay_min - o.prev_dep_delay), 3) AS mean_delta_delay,
            ROUND(100.0 * SUM(CASE WHEN (o.arr_delay_min - o.prev_dep_delay) >= 2 THEN 1 ELSE 0 END) / COUNT(*), 2) AS pct_amplified_2m,
            ROUND(100.0 * SUM(CASE WHEN o.prev_dep_delay < 5 AND o.arr_delay_min >= 10 THEN 1 ELSE 0 END) / COUNT(*), 2) AS pct_primary_shock_10m,
            ROUND(SUM(GREATEST(o.arr_delay_min - o.prev_dep_delay, 0)) / 380.0, 2) AS daily_delay_min_added
        FROM ordered_lomb_stops o
        JOIN stations s1 ON o.prev_station_id = s1.station_id
        JOIN stations s2 ON o.station_id = s2.station_id
        WHERE o.prev_station_id IS NOT NULL
          AND o.prev_station_id <> o.station_id
          AND (o.stop_sequence - o.prev_seq) = 1
          AND o.prev_dep_delay IS NOT NULL
          AND o.arr_delay_min IS NOT NULL
        GROUP BY 1, 2, 3, 4
        HAVING COUNT(*) >= 100;
    """)

    print("3/3 Calcolo metriche nodi e centralita di rete NetworkX (agg_node_propagation)...")
    node_base = con.execute("""
        WITH stop_stats AS (
            SELECT
                e.station_id,
                COUNT(*) AS total_stop_events,
                SUM(CASE WHEN e.stop_status = 'cancelled' THEN 1 ELSE 0 END) AS cancelled_stops,
                ROUND(AVG(CASE WHEN e.stop_status = 'regular' AND NOT e.is_anomaly THEN e.arr_delay_min END), 2) AS avg_arr_delay,
                ROUND(AVG(CASE WHEN e.stop_status = 'regular' AND NOT e.is_anomaly THEN e.dep_delay_min END), 2) AS avg_dep_delay,
                ROUND(AVG(CASE WHEN e.stop_status = 'regular' AND NOT e.is_anomaly
                                AND e.arr_delay_min IS NOT NULL AND e.dep_delay_min IS NOT NULL
                           THEN e.dep_delay_min - e.arr_delay_min END), 3) AS avg_dwell_delta,
                ROUND(100.0 * SUM(CASE WHEN e.stop_status = 'regular' AND NOT e.is_anomaly AND e.arr_delay_min > 5 THEN 1 ELSE 0 END)
                      / NULLIF(SUM(CASE WHEN e.stop_status = 'regular' AND NOT e.is_anomaly THEN 1 ELSE 0 END), 0), 2) AS pct_arr_delayed_5m
            FROM stop_events e
            JOIN stations s ON e.station_id = s.station_id
            WHERE s.is_lombardy_net = TRUE
            GROUP BY 1
        ),
        in_edges AS (
            SELECT to_station_id AS station_id,
                   SUM(daily_delay_min_added) AS incoming_daily_delay_added,
                   ROUND(AVG(mean_delta_delay), 3) AS avg_in_edge_delta
            FROM agg_edge_propagation
            GROUP BY 1
        ),
        out_edges AS (
            SELECT from_station_id AS station_id,
                   SUM(daily_delay_min_added) AS outgoing_daily_delay_added,
                   ROUND(AVG(mean_delta_delay), 3) AS avg_out_edge_delta
            FROM agg_edge_propagation
            GROUP BY 1
        )
        SELECT
            s.station_id,
            s.canonical_name,
            s.lat,
            s.lon,
            st.total_stop_events,
            st.cancelled_stops,
            ROUND(100.0 * st.cancelled_stops / NULLIF(st.total_stop_events, 0), 2) AS pct_cancelled_stops,
            st.avg_arr_delay,
            st.avg_dep_delay,
            st.avg_dwell_delta,
            st.pct_arr_delayed_5m,
            COALESCE(ie.incoming_daily_delay_added, 0.0) AS incoming_daily_delay_added,
            COALESCE(oe.outgoing_daily_delay_added, 0.0) AS outgoing_daily_delay_added,
            ie.avg_in_edge_delta,
            oe.avg_out_edge_delta
        FROM stations s
        JOIN stop_stats st ON s.station_id = st.station_id
        LEFT JOIN in_edges ie ON s.station_id = ie.station_id
        LEFT JOIN out_edges oe ON s.station_id = oe.station_id
        WHERE s.is_lombardy_net = TRUE
    """).fetchdf()

    edges_df = con.execute("""
        SELECT from_station_id, to_station_id, transits, daily_delay_min_added, mean_delta_delay
        FROM agg_edge_propagation
    """).fetchdf()

    # Costruisci grafo diretto NetworkX
    G = nx.DiGraph()
    for row in node_base.itertuples(index=False):
        G.add_node(int(row.station_id), name=row.canonical_name)

    for row in edges_df.itertuples(index=False):
        w_delay = max(float(row.daily_delay_min_added), 0.01)
        # Distanza inversa al traffico per shortest-path betweenness strutturale
        inv_dist = 1.0 / max(float(row.transits), 1.0)
        G.add_edge(
            int(row.from_station_id),
            int(row.to_station_id),
            weight=w_delay,
            inv_dist=inv_dist,
            transits=int(row.transits),
        )

    betw = nx.betweenness_centrality(G, weight="inv_dist", normalized=True)
    pr_delay = nx.pagerank(G, alpha=0.85, weight="weight")

    node_base["in_degree"] = node_base["station_id"].map(lambda x: G.in_degree(int(x)))
    node_base["out_degree"] = node_base["station_id"].map(lambda x: G.out_degree(int(x)))
    node_base["betweenness_centrality"] = node_base["station_id"].map(lambda x: round(betw.get(int(x), 0.0), 6))
    node_base["pagerank_delay_risk"] = node_base["station_id"].map(lambda x: round(pr_delay.get(int(x), 0.0), 6))

    con.register("tmp_nodes", pa.Table.from_pandas(node_base, preserve_index=False))
    con.execute("CREATE OR REPLACE TABLE agg_node_propagation AS SELECT * FROM tmp_nodes")
    con.unregister("tmp_nodes")
    con.execute("CHECKPOINT")

    print("\n=== TOP 15 TRATTE CHE GENERANO/AMPLIFICANO PIU RITARDO (daily_delay_min_added) ===")
    print(con.execute("""
        SELECT from_station, to_station, transits, avg_dep_delay_from, avg_arr_delay_to,
               mean_delta_delay, pct_amplified_2m, daily_delay_min_added
        FROM agg_edge_propagation
        ORDER BY daily_delay_min_added DESC
        LIMIT 15
    """).fetchdf().to_string(index=False))

    print("\n=== TOP 15 NODI CRITICI PER RISCHIO PROPAGAZIONE (PageRank + Betweenness + Dwell Delta) ===")
    print(con.execute("""
        SELECT canonical_name, total_stop_events, avg_arr_delay, avg_dwell_delta,
               pct_cancelled_stops, betweenness_centrality, pagerank_delay_risk
        FROM agg_node_propagation
        ORDER BY pagerank_delay_risk DESC
        LIMIT 15
    """).fetchdf().to_string(index=False))

    con.close()


if __name__ == "__main__":
    main()
