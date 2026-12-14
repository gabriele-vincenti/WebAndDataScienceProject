from pathlib import Path
import duckdb

DB_PATH = Path("data/lombardy_rail.duckdb")


def main():
    con = duckdb.connect(str(DB_PATH))

    print("1/2 Stima coefficienti empirici di trasmissione su arco (agg_edge_transmission)...")
    con.execute("""
        CREATE OR REPLACE TABLE agg_edge_transmission AS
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
        ),
        raw_edges AS (
            SELECT
                o.prev_station_id AS from_station_id,
                s1.canonical_name AS from_station,
                o.station_id AS to_station_id,
                s2.canonical_name AS to_station,
                COUNT(*) AS transits,
                ROUND(AVG(o.arr_delay_min - o.prev_dep_delay), 3) AS mean_delta_delay,
                ROUND(
                    LEAST(1.20, GREATEST(0.20,
                        COALESCE(REGR_SLOPE(o.arr_delay_min, o.prev_dep_delay) FILTER (WHERE o.prev_dep_delay >= 3), 0.88)
                    )), 4
                ) AS transmission_beta
            FROM ordered_lomb_stops o
            JOIN stations s1 ON o.prev_station_id = s1.station_id
            JOIN stations s2 ON o.station_id = s2.station_id
            WHERE o.prev_station_id IS NOT NULL
              AND o.prev_station_id <> o.station_id
              AND (o.stop_sequence - o.prev_seq) = 1
              AND o.prev_dep_delay IS NOT NULL
              AND o.arr_delay_min IS NOT NULL
            GROUP BY 1, 2, 3, 4
            HAVING COUNT(*) >= 100
        )
        SELECT
            *,
            ROUND(1.0 * transits / SUM(transits) OVER (PARTITION BY from_station_id), 4) AS flow_share
        FROM raw_edges
    """)

    print("2/2 Stima accoppiamento Giro-Materiale ai capolinea (agg_node_turnaround)...")
    con.execute("""
        CREATE OR REPLACE TABLE agg_node_turnaround AS
        WITH ranked_stops AS (
            SELECT
                run_id,
                station_id,
                actual_platform,
                ROW_NUMBER() OVER (PARTITION BY run_id ORDER BY stop_sequence ASC) AS rn_first,
                ROW_NUMBER() OVER (PARTITION BY run_id ORDER BY stop_sequence DESC) AS rn_last
            FROM stop_events
            WHERE stop_status = 'regular'
        ),
        tn_runs AS (
            SELECT
                r.run_id,
                r.service_date,
                r.route_id,
                r.origin_station_id,
                r.dest_station_id,
                r.sched_dep,
                r.sched_arr,
                r.dep_delay_min,
                r.arr_delay_min,
                sf.actual_platform AS orig_platform,
                sl.actual_platform AS dest_platform
            FROM train_runs r
            JOIN stations so ON r.origin_station_id = so.station_id
            JOIN stations sd ON r.dest_station_id = sd.station_id
            LEFT JOIN ranked_stops sf ON r.run_id = sf.run_id AND sf.rn_first = 1
            LEFT JOIN ranked_stops sl ON r.run_id = sl.run_id AND sl.rn_last = 1
            WHERE r.is_trenord = TRUE
              AND r.run_status IN ('regular', 'delayed')
              AND r.sched_dep IS NOT NULL
              AND r.sched_arr IS NOT NULL
              AND (so.is_lombardy_net = TRUE OR sd.is_lombardy_net = TRUE)
        ),
        turnaround_pairs AS (
            SELECT
                a.dest_station_id AS station_id,
                a.arr_delay_min AS inc_arr_delay,
                b.dep_delay_min AS out_dep_delay,
                EPOCH(b.sched_dep - a.sched_arr) / 60.0 AS buffer_min
            FROM tn_runs a
            JOIN tn_runs b
              ON a.service_date = b.service_date
             AND a.dest_station_id = b.origin_station_id
             AND a.run_id <> b.run_id
             AND EPOCH(b.sched_dep - a.sched_arr) / 60.0 BETWEEN 4 AND 40
             AND (
                 (a.dest_platform IS NOT NULL AND b.orig_platform IS NOT NULL AND a.dest_platform = b.orig_platform)
                 OR (a.dest_platform IS NULL AND a.route_id IS NOT NULL AND a.route_id = b.route_id)
             )
            QUALIFY ROW_NUMBER() OVER (PARTITION BY a.run_id ORDER BY b.sched_dep ASC) = 1
        ),
        dep_volume AS (
            SELECT
                origin_station_id AS station_id,
                ROUND(COUNT(*) / (380.0 * 18.0), 2) AS hourly_departures
            FROM tn_runs
            GROUP BY 1
        )
        SELECT
            s.station_id,
            s.canonical_name,
            COALESCE(COUNT(tp.station_id), 0) AS turnaround_pairs,
            ROUND(COALESCE(MEDIAN(tp.buffer_min), 15.0), 1) AS median_buffer_min,
            ROUND(
                LEAST(0.95, GREATEST(0.0,
                    COALESCE(
                        REGR_SLOPE(tp.out_dep_delay, GREATEST(0.0, tp.inc_arr_delay - 8.0))
                        FILTER (WHERE tp.inc_arr_delay >= 5),
                        0.0
                    )
                )), 4
            ) AS turnaround_gamma,
            ROUND(AVG(CASE WHEN tp.inc_arr_delay >= 15 THEN tp.out_dep_delay END), 2) AS avg_cascade_dep_delay,
            COALESCE(dv.hourly_departures, 0.5) AS hourly_departures
        FROM stations s
        LEFT JOIN turnaround_pairs tp ON s.station_id = tp.station_id
        LEFT JOIN dep_volume dv ON s.station_id = dv.station_id
        WHERE s.is_lombardy_net = TRUE
        GROUP BY 1, 2, dv.hourly_departures
        HAVING COUNT(tp.station_id) >= 30 OR COALESCE(dv.hourly_departures, 0) >= 1.0
    """)

    con.execute("CHECKPOINT")

    print("\n=== TOP 15 HUB PER CONTAGIO DA GIRO-MATERIALE AI CAPOLINEA ===")
    print(con.execute("""
        SELECT
            canonical_name,
            turnaround_pairs,
            median_buffer_min,
            turnaround_gamma,
            avg_cascade_dep_delay,
            hourly_departures
        FROM agg_node_turnaround
        WHERE turnaround_pairs >= 100
        ORDER BY (turnaround_gamma * hourly_departures) DESC
        LIMIT 15
    """).fetchdf().to_string(index=False))

    con.close()


if __name__ == "__main__":
    main()
