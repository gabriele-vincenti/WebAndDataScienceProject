import duckdb

con = duckdb.connect("data/lombardy_rail.duckdb", read_only=True)

print("=== 1. CONTINUITA TEMPORALE & DATA GAPS ===")
print(con.execute("""
    SELECT
        MIN(service_date) AS start_date,
        MAX(service_date) AS end_date,
        COUNT(*) AS total_days,
        SUM(CASE WHEN has_data_gap THEN 1 ELSE 0 END) AS gap_days,
        ROUND(AVG(pct_monitored) * 100, 2) AS avg_pct_monitored
    FROM daily_ingestion_quality
""").fetchdf().to_string(index=False))

print("\nGiorni con has_data_gap = TRUE:")
print(con.execute("""
    SELECT service_date, trains_lombardy, ROUND(pct_monitored*100,1) AS pct_mon, source_filename
    FROM daily_ingestion_quality
    WHERE has_data_gap = TRUE
    ORDER BY service_date
""").fetchdf().to_string(index=False))

print("\n=== 2. COPERTURA STAZIONI LOMBARDE vs ESTERNE ===")
print(con.execute("""
    SELECT
        s.is_lombardy_net,
        COUNT(DISTINCT s.station_id) AS n_stations,
        COUNT(*) AS n_stop_events,
        ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct_events
    FROM stop_events e
    JOIN stations s ON e.station_id = s.station_id
    GROUP BY 1
    ORDER BY 1 DESC
""").fetchdf().to_string(index=False))

print("\n=== 3. DISTRIBUZIONE STATI CORSE E ANOMALIE ===")
print(con.execute("""
    SELECT run_status, COUNT(*) AS n_runs, ROUND(AVG(arr_delay_min), 2) AS avg_arr_delay
    FROM train_runs
    GROUP BY 1
    ORDER BY 2 DESC
""").fetchdf().to_string(index=False))

print("\nAnomalie stop_events:")
print(con.execute("""
    SELECT stop_status, is_anomaly, COUNT(*) AS n
    FROM stop_events
    GROUP BY 1, 2
    ORDER BY 1, 2
""").fetchdf().to_string(index=False))

print("\n=== 4. COPERTURA MAPPING TRENORD / DIRETTRICI PER MESE ===")
print(con.execute("""
    SELECT
        STRFTIME(service_date, '%Y-%m') AS ym,
        COUNT(*) AS total_runs,
        SUM(CASE WHEN is_trenord THEN 1 ELSE 0 END) AS trenord_mapped,
        ROUND(100.0 * SUM(CASE WHEN is_trenord THEN 1 ELSE 0 END) / COUNT(*), 1) AS pct_mapped
    FROM train_runs
    GROUP BY 1
    ORDER BY 1
""").fetchdf().to_string(index=False))

print("\n=== 5. AVVISI RFI/TI LOMBARDIA PER CATEGORIA ===")
print(con.execute("""
    SELECT event_category, source, COUNT(*) AS n_notices
    FROM rfi_notices
    WHERE is_lombardy_relevant = TRUE
    GROUP BY 1, 2
    ORDER BY 3 DESC
""").fetchdf().to_string(index=False))

con.close()
