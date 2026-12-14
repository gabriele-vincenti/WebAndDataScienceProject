from pathlib import Path
import duckdb

DB_PATH = Path("data/lombardy_rail.duckdb")


def main():
    con = duckdb.connect(str(DB_PATH))

    print("Calibrazione capacità binari e saturazione stazioni (agg_station_capacity)...")
    con.execute("""
        CREATE OR REPLACE TABLE agg_station_capacity AS
        WITH plat_counts AS (
            SELECT
                station_id,
                TRIM(actual_platform) AS plat,
                COUNT(*) AS plat_events
            FROM stop_events
            WHERE stop_status = 'regular'
              AND actual_platform IS NOT NULL
              AND TRIM(actual_platform) <> ''
            GROUP BY 1, 2
        ),
        station_plats AS (
            SELECT
                station_id,
                COUNT(*) FILTER (WHERE plat_events >= 15) AS active_platforms
            FROM plat_counts
            GROUP BY 1
        ),
        peak_load AS (
            SELECT
                e.station_id,
                SUM(
                    CASE
                        WHEN EXTRACT(ISODOW FROM e.service_date) BETWEEN 1 AND 5
                         AND (
                             EXTRACT(HOUR FROM r.sched_dep) IN (7, 8, 17, 18)
                             OR EXTRACT(HOUR FROM r.sched_arr) IN (7, 8, 17, 18)
                         )
                        THEN 1 ELSE 0
                    END
                ) AS peak_events
            FROM stop_events e
            JOIN train_runs r ON e.run_id = r.run_id
            JOIN stations s ON e.station_id = s.station_id
            WHERE s.is_lombardy_net = TRUE
              AND e.stop_status = 'regular'
            GROUP BY 1
        ),
        base AS (
            SELECT
                n.station_id,
                n.canonical_name,
                n.total_stop_events,
                n.avg_arr_delay,
                n.avg_dwell_delta,
                n.pct_cancelled_stops,
                n.pagerank_delay_risk,
                COALESCE(t.turnaround_pairs, 0) AS turnaround_pairs,
                COALESCE(t.median_buffer_min, 14.0) AS median_buffer_min,
                COALESCE(t.turnaround_gamma, 0.0) AS turnaround_gamma,
                ROUND(
                    GREATEST(
                        1.0,
                        COALESCE(pl.peak_events / 1040.0, n.total_stop_events / (380.0 * 14.0))
                    ), 2
                ) AS peak_trains_per_hour,
                sp.active_platforms AS raw_active_platforms
            FROM agg_node_propagation n
            LEFT JOIN agg_node_turnaround t ON n.station_id = t.station_id
            LEFT JOIN station_plats sp ON n.station_id = sp.station_id
            LEFT JOIN peak_load pl ON n.station_id = pl.station_id
        ),
        enriched AS (
            SELECT
                *,
                COALESCE(
                    NULLIF(raw_active_platforms, 0),
                    CASE
                        WHEN peak_trains_per_hour >= 12 THEN 4
                        WHEN peak_trains_per_hour >= 5 THEN 2
                        ELSE 1
                    END
                ) AS observed_platforms,
                LEAST(0.85, COALESCE(turnaround_pairs * 2.0 / NULLIF(total_stop_events, 0), 0.0)) AS turnaround_share
            FROM base
        )
        SELECT
            station_id,
            canonical_name,
            total_stop_events,
            observed_platforms,
            peak_trains_per_hour,
            ROUND(turnaround_share, 3) AS turnaround_share,
            ROUND(
                (1.0 - turnaround_share) * (3.5 + GREATEST(0.0, avg_dwell_delta))
                + turnaround_share * GREATEST(6.0, LEAST(15.0, median_buffer_min * 0.65)),
                2
            ) AS occ_min_per_train,
            ROUND(
                LEAST(
                    0.94,
                    GREATEST(
                        0.10,
                        (
                            peak_trains_per_hour * (
                                (1.0 - turnaround_share) * (3.5 + GREATEST(0.0, avg_dwell_delta))
                                + turnaround_share * GREATEST(6.0, LEAST(15.0, median_buffer_min * 0.65))
                            )
                        ) / (60.0 * observed_platforms)
                    )
                ), 4
            ) AS utilization_ratio,
            avg_arr_delay,
            avg_dwell_delta,
            pct_cancelled_stops,
            pagerank_delay_risk,
            median_buffer_min,
            turnaround_gamma
        FROM enriched
    """)

    con.execute("CHECKPOINT")

    print("\n=== TOP 15 STAZIONI PIU' SATURE PER OCCUPAZIONE BINARI ===")
    print(con.execute("""
        SELECT
            canonical_name,
            observed_platforms AS binari_attuali,
            peak_trains_per_hour AS treni_ora_punta,
            ROUND(utilization_ratio * 100, 1) AS saturazione_pct,
            avg_arr_delay AS ritardo_medio_m,
            avg_dwell_delta AS delta_sosta_m
        FROM agg_station_capacity
        WHERE total_stop_events >= 10000
        ORDER BY (utilization_ratio * avg_arr_delay) DESC
        LIMIT 15
    """).fetchdf().to_string(index=False))

    con.close()


if __name__ == "__main__":
    main()
